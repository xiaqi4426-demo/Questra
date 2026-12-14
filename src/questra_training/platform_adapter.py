"""Rank-zero platform integration, with the same publication protocol offline."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import tempfile
from urllib.parse import urlparse
import json
import math
import os
import re
from pathlib import Path
import selectors
import shutil
import subprocess
import sys
import threading
import time
import uuid

from questra_core.bundle import load_model_bundle, save_model_bundle
from questra_core.init_route_a import file_sha256
from .checkpointing import (CheckpointIntegrityError, LocalCheckpointRetention, _verify_checkpoint,
                            _write_json, _fsync_dir, find_latest_valid_checkpoint)


class NonFiniteMetricError(ValueError):
    """Standalone equivalent; platform mode propagates the SDK exception unchanged."""
    def __init__(self, key, step):
        self.key, self.step = key, step
        super().__init__(f"metric value must be finite: {key} at step {step}")


def is_nonfinite_metric_error(exc):
    return isinstance(exc, NonFiniteMetricError) or type(exc).__name__ == "NonFiniteMetricError"


class StaleUploadAttemptError(RuntimeError):
    pass


def _atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    try:
        _write_json(temp, value)
        os.replace(temp, path)
        _fsync_dir(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def _transient_stream_errors():
    errors = [OSError]
    try:
        import botocore.exceptions as be
        errors.extend([
            be.IncompleteReadError,
            be.ReadTimeoutError,
            be.ConnectionClosedError,
            be.EndpointConnectionError,
            be.ResponseStreamingError,
        ])
    except ImportError:
        pass
    try:
        import urllib3.exceptions as ue
        errors.extend([ue.ProtocolError, ue.ReadTimeoutError, ue.IncompleteRead])
    except ImportError:
        pass
    return tuple(errors)


def stream_s3_object_identity(s3_client, bucket, key, *, expected_size=None,
                              window_bytes=32 * 1024 * 1024, max_workers=6,
                              chunk_bytes=1024 * 1024, max_stall_retries=5,
                              max_resumes=64, backoff_fn=time.sleep):
    """Stream all bytes of an S3/R2 object for (size, sha256), using bounded HTTP Range windows on large blobs."""
    retryable = _transient_stream_errors()

    def stream_single(initial_range=None, etag=None):
        digest, actual_size = hashlib.sha256(), 0
        remote_total = None
        stall_retries, resumes = 0, 0
        while True:
            before_size = actual_size
            request = {"Bucket": bucket, "Key": key}
            if actual_size > 0:
                request["Range"] = f"bytes={actual_size}-"
                if etag:
                    request["IfMatch"] = etag
            elif initial_range is not None:
                request["Range"] = initial_range
            try:
                response = s3_client.get_object(**request)
                if etag is None and response.get("ETag"):
                    etag = response["ETag"]
                if actual_size == 0 and response.get("ContentLength") is not None and initial_range is None:
                    remote_total = int(response["ContentLength"])
                elif actual_size > 0:
                    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                    content_range = response.get("ContentRange", "")
                    if status == 200 or (content_range and not content_range.startswith(f"bytes {actual_size}-")):
                        digest, actual_size = hashlib.sha256(), 0
                        if response.get("ContentLength") is not None:
                            remote_total = int(response["ContentLength"])
                body = response["Body"]
                try:
                    while chunk := body.read(chunk_bytes):
                        actual_size += len(chunk)
                        digest.update(chunk)
                finally:
                    body.close()
                if remote_total is not None and actual_size < remote_total:
                    raise OSError(f"short S3 stream read ({actual_size}/{remote_total} bytes) for s3://{bucket}/{key}")
                return actual_size, digest.hexdigest()
            except retryable:
                resumes += 1
                stall_retries = 0 if actual_size > before_size else stall_retries + 1
                if stall_retries > max_stall_retries or resumes > max_resumes:
                    raise
                backoff_fn(min(0.5 * max(1, stall_retries), 4.0))

    if expected_size is None or expected_size <= window_bytes or window_bytes <= 0:
        return stream_single()

    def fetch_slice(start, end, etag=None):
        target_len = end - start + 1
        out = bytearray()
        stall_retries, resumes = 0, 0
        remote_total = None
        while len(out) < target_len:
            before_len = len(out)
            pos = start + before_len
            request = {"Bucket": bucket, "Key": key, "Range": f"bytes={pos}-{end}"}
            if etag:
                request["IfMatch"] = etag
            try:
                response = s3_client.get_object(**request)
                if etag is None and response.get("ETag"):
                    etag = response["ETag"]
                status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                content_range = response.get("ContentRange", "")
                if "/" in content_range:
                    total_part = content_range.rsplit("/", 1)[1]
                    if total_part.isdigit():
                        remote_total = int(total_part)
                body = response["Body"]
                try:
                    if status == 200 and not content_range and start == 0 and before_len == 0:
                        digest, size = hashlib.sha256(), 0
                        while chunk := body.read(chunk_bytes):
                            size += len(chunk)
                            digest.update(chunk)
                        return None, etag, size, (size, digest.hexdigest())
                    if content_range and not content_range.startswith(f"bytes {pos}-"):
                        raise OSError(f"unexpected ContentRange {content_range!r} for bytes {pos}-{end}")
                    while chunk := body.read(chunk_bytes):
                        out.extend(chunk)
                finally:
                    body.close()
                if remote_total is not None and remote_total != expected_size and start == 0:
                    return bytes(out), etag, remote_total, None
                if len(out) < target_len:
                    raise OSError(f"short S3 range read ({len(out)}/{target_len} bytes) for s3://{bucket}/{key}")
            except retryable:
                resumes += 1
                stall_retries = 0 if len(out) > before_len else stall_retries + 1
                if stall_retries > max_stall_retries or resumes > max_resumes:
                    raise
                backoff_fn(min(0.5 * max(1, stall_retries), 4.0))
        if len(out) != target_len:
            raise CheckpointIntegrityError(f"range slice length mismatch ({len(out)} != {target_len}): s3://{bucket}/{key}")
        return bytes(out), etag, remote_total, None

    first_end = min(window_bytes, expected_size) - 1
    first_bytes, etag, remote_total, full_fallback = fetch_slice(0, first_end)
    if full_fallback is not None:
        return full_fallback
    if remote_total is not None and remote_total != expected_size:
        return remote_total, ""
    digest = hashlib.sha256(first_bytes)
    actual_size = len(first_bytes)
    del first_bytes
    windows = [(pos, min(pos + window_bytes, expected_size) - 1)
               for pos in range(window_bytes, expected_size, window_bytes)]
    workers = max(1, min(max_workers, len(windows)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="questra-s3-read") as pool:
        inflight = deque()
        it = iter(windows)
        for _ in range(workers):
            w = next(it, None)
            if w is not None:
                inflight.append(pool.submit(fetch_slice, w[0], w[1], etag))
        while inflight:
            chunk_bytes_data, _, _, _ = inflight.popleft().result()
            w = next(it, None)
            if w is not None:
                inflight.append(pool.submit(fetch_slice, w[0], w[1], etag))
            actual_size += len(chunk_bytes_data)
            digest.update(chunk_bytes_data)
            del chunk_bytes_data
    return actual_size, digest.hexdigest()


RCLONE_STREAM_MIN_BYTES = 8 * 1024 * 1024


def stream_rclone_object_identity(bucket, key, rclone_env, *, remote_name="questra",
                                  chunk_bytes=1024 * 1024, timeout=3600, stall_timeout=120):
    """Stream all bytes of an S3/R2 object via `rclone cat` (HTTP/2) with zero disk writes."""
    rclone = shutil.which("rclone")
    if not rclone:
        raise FileNotFoundError("rclone binary not found")
    if timeout <= 0 or stall_timeout <= 0:
        raise ValueError("timeout and stall_timeout must be positive")
    env = {**os.environ, **rclone_env}
    cmd = [
        rclone, "--config", "/dev/null", "--s3-no-check-bucket",
        "--retries", "5", "--low-level-retries", "10",
        "cat", f"{remote_name}:{bucket}/{key}",
    ]
    digest, actual_size = hashlib.sha256(), 0
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_file, env=env)
        try:
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            os.set_blocking(fd, False)
            with selectors.DefaultSelector() as selector:
                selector.register(fd, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"rclone cat timed out for s3://{bucket}/{key}")
                    ready = selector.select(timeout=min(remaining, stall_timeout))
                    if not ready:
                        raise TimeoutError(f"rclone cat stalled/timed out for s3://{bucket}/{key}")
                    try:
                        chunk = os.read(fd, chunk_bytes)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        break
                    actual_size += len(chunk)
                    digest.update(chunk)
            proc.stdout.close()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"rclone cat timed out waiting for exit on s3://{bucket}/{key}")
            proc.wait(timeout=remaining)
        except BaseException:
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise
    if proc.returncode != 0:
        raise OSError(f"rclone cat failed (exit {proc.returncode}) for s3://{bucket}/{key}")
    return actual_size, digest.hexdigest()


class PlatformAdapter:
    """One bounded upload worker; enqueue only completed immutable local snapshots.

    upload_hook(event, source_dir, destination) is an optional fault-injection hook.
    Events: before_payload, after_payload, before_manifest, after_manifest.
    """
    def __init__(self, root_dir, *, rank=0, component=None, retention=None,
                 remote_mirror_dir=None, max_pending_uploads=1, upload_hook=None):
        if not isinstance(max_pending_uploads, int) or max_pending_uploads < 1:
            raise ValueError("max_pending_uploads must be positive")
        self.rank = rank
        self.root_dir = Path(root_dir)
        self.component = None
        self.retention = retention or LocalCheckpointRetention(self.root_dir / "checkpoints")
        self.remote_mirror_dir = Path(remote_mirror_dir) if remote_mirror_dir is not None else None
        self.max_pending_uploads = max_pending_uploads
        self.upload_hook = upload_hook
        self.latest_local_complete_step = None
        self.latest_remote_complete_step = None
        self.remote_checkpoints = []
        self.remote_bundles = []
        self.local_bundles = []
        self._pending = deque()
        self._closed = False
        self._error = None
        self._state_lock = threading.RLock()
        self._submitted = set()
        self._executor = None
        self.attempt_id = uuid.uuid4().hex
        if rank != 0:
            return
        if component is not None:
            self.component = component
        elif os.environ.get("QUESTRA_EXPERIMENT_ID"):
            from questra_component import Component
            self.component = Component()
        if self.component is not None and self.remote_mirror_dir is not None:
            raise ValueError("component and remote_mirror_dir are mutually exclusive")
        self.root_dir.mkdir(parents=True, exist_ok=True)
        if self.component is not None:
            self.attempt_id = self.component.attempt_id
        if self.remote_mirror_dir is not None:
            self.remote_mirror_dir.mkdir(parents=True, exist_ok=True)
            with self._mirror_control() as control:
                control.update(attempt_id=self.attempt_id, result=None)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="questra-upload")

    @contextmanager
    def _mirror_control(self):
        """Serialize mirror claims/commits across processes, including stale workers."""
        root = self.remote_mirror_dir
        with (root / ".control.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                path = root / "runtime-control.json"
                control = json.loads(path.read_text()) if path.exists() else {"checkpoints": [], "bundles": []}
                yield control
                _atomic_json(path, control)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _assert_mirror_attempt(self, control):
        if control.get("attempt_id") != self.attempt_id:
            raise StaleUploadAttemptError("upload belongs to an older attempt")

    def _hook(self, event, source, destination):
        if self.upload_hook is not None:
            self.upload_hook(event, source, destination)

    @property
    def pending_upload_count(self):
        return sum(not future.done() for future in self._pending)

    @property
    def has_remote(self):
        return self.component is not None or self.remote_mirror_dir is not None

    @property
    def remote_destination(self):
        if self.component is not None:
            prefix = getattr(self.component, "checkpoint_prefix", None)
            if prefix is not None:
                return f"component:{prefix}"
            return f"component-id:{id(self.component)}"
        if self.remote_mirror_dir is not None:
            return f"mirror:{self.remote_mirror_dir.resolve()}"
        return None

    def checkpoint_receipt(self, ckpt_dir):
        if not self.has_remote:
            return {}
        return self.retention.read_receipt(ckpt_dir, destination=self.remote_destination)

    def checkpoint_uploaded(self, ckpt_dir):
        return self.checkpoint_receipt(ckpt_dir) is not None

    def bundle_receipt(self, bundle_dir):
        bundle_dir = Path(bundle_dir).resolve()
        if not self.has_remote:
            return {} if (bundle_dir / "manifest.json").is_file() else None
        retention = LocalCheckpointRetention(bundle_dir.parent, self.retention.keep_last_n, kind="bundles")
        return retention.read_receipt(bundle_dir, destination=self.remote_destination)

    def bundle_uploaded(self, bundle_dir):
        return self.bundle_receipt(bundle_dir) is not None

    def remote_bundle_published(self, *, version, plan_sha256):
        if self.remote_mirror_dir is None:
            return None
        with self._mirror_control() as control:
            for entry in reversed(control.get("bundles", [])):
                meta_path = Path(entry["uri"]).parent / "init_metadata.json"
                if not meta_path.is_file():
                    continue
                try:
                    meta = json.loads(meta_path.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                if meta.get("weight_version") == version and meta.get("plan_sha256") == plan_sha256:
                    return entry["uri"]
        return None

    def _wait_first(self):
        future = self._pending[0]
        try:
            return future.result()
        except BaseException as exc:
            self._error = exc
            raise
        finally:
            self._pending.popleft()

    def _enqueue(self, function, *, snapshot=None, retention=None, step=None, get_uri=None):
        lock = None
        destination = self.remote_destination
        try:
            if retention is not None:
                state = retention.receipts
                state.mkdir(exist_ok=True)
                lock = (snapshot / "manifest.json").open("rb")
                fcntl.flock(lock, fcntl.LOCK_SH)
                retention.pin(snapshot)
                receipt = state / f"{snapshot.name}.json"
                receipt.unlink(missing_ok=True)
                _fsync_dir(state)
                manifest_sha256 = file_sha256(snapshot / "manifest.json")
            if self._error is not None:
                raise self._error
            while self._pending and (self._pending[0].done() or len(self._pending) >= self.max_pending_uploads):
                self._wait_first()

            def execute():
                try:
                    if self._error is not None:
                        raise self._error
                    result = function()
                    if retention is not None:
                        if file_sha256(snapshot / "manifest.json") != manifest_sha256:
                            raise CheckpointIntegrityError("local manifest changed during upload")
                        uri = get_uri() if get_uri is not None else (result if isinstance(result, str) else None)
                        _atomic_json(receipt, dict(manifest_sha256=manifest_sha256,
                                                  order=step if step is not None else time.time_ns(),
                                                  destination=destination, uri=uri))
                        retention.unpin(snapshot)
                        lock.close()
                        retention.prune()
                    return result
                except BaseException as exc:
                    self._error = exc
                    if lock is not None:
                        lock.close()
                    raise

            self._pending.append(self._executor.submit(execute))
        except BaseException:
            if lock is not None:
                lock.close()
            raise

    def _verify_remote_file(self, uri, *, size, sha256):
        """Read every remote byte; transfer metadata is not an integrity check."""
        component = self.component
        rclone_env = getattr(component, "_rclone_env", None)
        if isinstance(rclone_env, dict) and rclone_env and size >= RCLONE_STREAM_MIN_BYTES and shutil.which("rclone"):
            location = urlparse(uri)
            actual_size, actual_sha256 = stream_rclone_object_identity(
                location.netloc, location.path.lstrip("/"), rclone_env
            )
        elif getattr(component, "s3", None) is not None:
            location = urlparse(uri)
            actual_size, actual_sha256 = stream_s3_object_identity(
                component.s3, location.netloc, location.path.lstrip("/"), expected_size=size
            )
        else:
            with tempfile.TemporaryDirectory(prefix="questra-verify-") as directory:
                downloaded = Path(directory) / "payload"
                component._copy_checkpoint_file(uri, downloaded, upload=False)
                actual_size, actual_sha256 = downloaded.stat().st_size, file_sha256(downloaded)
        if (actual_size, actual_sha256) != (size, sha256):
            raise CheckpointIntegrityError(f"remote payload size/SHA-256 mismatch: {uri}")

    def submit_checkpoint(self, ckpt_dir, *, wait=False):
        if self.rank != 0:
            return None
        source = Path(ckpt_dir).resolve()
        data = _verify_checkpoint(source)
        step = data["checkpoint_meta"]["step"]
        self.latest_local_complete_step = max(step, self.latest_local_complete_step or 0)
        if source in self._submitted:
            raise ValueError("checkpoint was already submitted")
        self._submitted.add(source)
        uploaded_uri = [None]
        def upload():
            if _verify_checkpoint(source)["manifest"] != data["manifest"]:
                raise CheckpointIntegrityError("checkpoint changed while waiting to upload")
            identities = data["manifest"]
            expected = (identities["files_sha256"] if "files_sha256" in identities else
                        {e["name"]: e["sha256"] for e in identities["files"]})
            sizes = (identities["files_size"] if "files_size" in identities else
                     {e["name"]: e["size"] for e in identities["files"]})
            if self.component is not None:
                files = {name: source / name for name in expected}
                manifest = self.component.save_checkpoint(step, files, wait=True)
                # The SDK returns entries, while the committed runtime owns the actual URI.
                control = self.component._assert_current_attempt()
                entry = next(e for e in reversed(control["checkpoints"]) if e["step"] == step)
                uri = entry["uri"]
                prefix = uri.rsplit("/", 1)[0]
                for name, digest in expected.items():
                    self._verify_remote_file(f"{prefix}/{name}", size=sizes[name], sha256=digest)
                with tempfile.TemporaryDirectory(prefix="questra-verify-") as directory:
                    downloaded = Path(directory) / "manifest.json"
                    self.component._copy_checkpoint_file(uri, downloaded, upload=False)
                    remote = json.loads(downloaded.read_text())
                expected_entries = {name: (sizes[name], digest) for name, digest in expected.items()}
                entries = remote["files"]
                if (remote["step"] != step or len(entries) != len(expected_entries) or
                        {e["name"]: (e["size"], e["sha256"]) for e in entries} != expected_entries):
                    raise CheckpointIntegrityError(f"remote checkpoint manifest mismatch: {uri}")
                _verify_checkpoint(source)
                self.component._assert_current_attempt()
            elif self.remote_mirror_dir is not None:
                manifest = {"step": step, "files": [
                    {"name": name, "size": sizes[name], "sha256": digest}
                    for name, digest in sorted(expected.items())]}
                uri = self._mirror_upload(source, "checkpoints", f"{step:012d}", manifest, step=step)
            else:
                return None
            uploaded_uri[0] = uri
            with self._state_lock:
                self.latest_remote_complete_step = max(step, self.latest_remote_complete_step or 0)
                self.remote_checkpoints.append(dict(step=step, uri=uri))
            return manifest
        if self.component is not None or self.remote_mirror_dir is not None:
            self._enqueue(upload, snapshot=source, retention=self.retention, step=step,
                          get_uri=lambda: uploaded_uri[0])
        if wait:
            self.wait_for_uploads()
        return source

    def _mirror_upload(self, source, kind, name, manifest, *, step=None, manifest_bytes=None):
        destination = self.remote_mirror_dir / kind / "attempts" / self.attempt_id / f"{name}-{uuid.uuid4().hex}"
        destination.mkdir(parents=True)
        hashes = (manifest["files_sha256"] if kind == "bundles"
                  else {e["name"]: e["sha256"] for e in manifest["files"]})
        sizes = ({name: (source / name).stat().st_size for name in hashes}
                 if kind == "bundles" else {e["name"]: e["size"] for e in manifest["files"]})
        for name, digest in hashes.items():
            self._hook("before_payload", source, destination)
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
            with target.open("rb") as stream:
                os.fsync(stream.fileno())
            if (target.stat().st_size != sizes[name] or
                    file_sha256(target) != digest or file_sha256(source / name) != digest):
                raise CheckpointIntegrityError(f"payload changed during upload: {name}")
            self._hook("after_payload", source, destination)
        self._hook("before_manifest", source, destination)
        for name, digest in hashes.items():
            target = destination / name
            if (target.stat().st_size != sizes[name] or file_sha256(target) != digest or
                    file_sha256(source / name) != digest):
                raise CheckpointIntegrityError(f"payload changed before publication: {name}")
        # Commit the manifest and pointer under the attempt lock; late workers cannot publish.
        with self._mirror_control() as control:
            self._assert_mirror_attempt(control)
            if manifest_bytes is None:
                _atomic_json(destination / "manifest.json", manifest)
            else:
                temporary = destination / "manifest.json.part"
                with temporary.open("wb") as stream:
                    stream.write(manifest_bytes)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(destination / "manifest.json")
            self._hook("after_manifest", source, destination)
            committed = destination / "manifest.json"
            raw = committed.read_bytes()
            actual = json.loads(raw) if manifest_bytes is None else raw
            expected = manifest if manifest_bytes is None else manifest_bytes
            if actual != expected:
                raise CheckpointIntegrityError("remote manifest bytes changed")
            entry = {"uri": str(destination / "manifest.json"), "attempt_id": self.attempt_id}
            if step is not None:
                entry["step"] = step
            control[kind].append(entry)
        return str(destination / "manifest.json")

    def publish_model_bundle(self, bundle_dir, model, *, wait=False, **bundle_kwargs):
        if self.rank != 0:
            return None
        source = Path(bundle_dir).resolve()
        manifest = save_model_bundle(source, model, **bundle_kwargs)
        return self._publish_bundle(source, manifest, (source / "manifest.json").read_bytes(), wait=wait, managed=True)

    def publish_existing_model_bundle(self, bundle_dir, *, wait=False, managed=False):
        if self.rank != 0:
            return None
        source = Path(bundle_dir).resolve()
        model, manifest = load_model_bundle(source)
        del model
        return self._publish_bundle(source, manifest, (source / "manifest.json").read_bytes(), wait=wait, managed=managed)

    def _publish_bundle(self, source, manifest, manifest_bytes, *, wait, managed=False):
        self.local_bundles.append(str(source))
        def upload():
            if self.remote_mirror_dir is not None:
                uri = self._mirror_upload(source, "bundles", source.name, manifest, manifest_bytes=manifest_bytes)
            elif self.component is not None:
                component = self.component
                label = json.loads((source / "init_metadata.json").read_text()).get("starting_point", source.name)
                safe_label = re.sub(r"[^A-Za-z0-9_-]+", "_", str(label).replace("#", "sp_")).strip("_")
                prefix = f"{component.checkpoint_prefix}/bundles/attempts/{self.attempt_id}/{safe_label}-{uuid.uuid4().hex}"
                component._assert_current_attempt()
                for name, digest in manifest["files_sha256"].items():
                    path = source / name
                    size = path.stat().st_size
                    component._copy_checkpoint_file(f"{prefix}/{name}", path, upload=True)
                    if path.stat().st_size != size or file_sha256(path) != digest:
                        raise CheckpointIntegrityError(f"bundle changed during upload: {name}")
                    self._verify_remote_file(f"{prefix}/{name}", size=size, sha256=digest)
                for name, digest in manifest["files_sha256"].items():
                    if file_sha256(source / name) != digest:
                        raise CheckpointIntegrityError(f"bundle changed before manifest: {name}")
                component._assert_current_attempt()
                uri = f"{prefix}/manifest.json"
                component._put_immutable(uri, manifest_bytes)
                self._verify_remote_file(uri, size=len(manifest_bytes), sha256=hashlib.sha256(manifest_bytes).hexdigest())
                component._assert_current_attempt()
            else:
                return None
            with self._state_lock:
                self.remote_bundles.append(dict(local_path=str(source), uri=uri))
            return uri
        if self.component is not None or self.remote_mirror_dir is not None:
            if managed:
                retention = LocalCheckpointRetention(source.parent, self.retention.keep_last_n, kind="bundles")
                self._enqueue(upload, snapshot=source, retention=retention)
            else:
                self._enqueue(upload)
        if wait:
            self.wait_for_uploads()
        return source

    def wait_for_uploads(self):
        if self.rank != 0:
            return
        first_error = self._error
        while self._pending:
            try:
                self._wait_first()
            except BaseException as exc:
                first_error = first_error or exc
        if first_error is not None:
            raise first_error

    def checkpoint_model(self, step, experiment_id, plan_sha256):
        """Recover one historical version without restoring optimizer state or moving the cursor."""
        from safetensors.torch import load_file
        from questra_core.config import QuestraConfig
        from questra_core.model import QuestraModel

        local = self.retention.root_dir / f"step_{step:012d}"
        if local.is_dir():
            uri = str(local / "manifest.json")
        else:
            if self.component is not None:
                control = self.component._assert_current_attempt()
            elif self.remote_mirror_dir is not None:
                with self._mirror_control() as control:
                    self._assert_mirror_attempt(control)
            else:
                raise FileNotFoundError(local)
            uri = next((e["uri"] for e in reversed(control["checkpoints"]) if e["step"] == step), None)
            if uri is None:
                raise FileNotFoundError(f"no checkpoint for step {step}")

        with tempfile.TemporaryDirectory(dir=self.root_dir) as tmp:
            def read(name):
                if Path(name).name != name or name in (".", ".."):
                    raise CheckpointIntegrityError("unsafe checkpoint file name")
                if self.component is None or local.is_dir():
                    return Path(uri).parent / name
                path = Path(tmp) / name
                self.component._copy_checkpoint_file(uri.rsplit("/", 1)[0] + "/" + name, path, upload=False)
                return path

            manifest = json.loads(read("manifest.json").read_text())
            hashes = (manifest["files_sha256"] if "files_sha256" in manifest else
                      {e["name"]: e["sha256"] for e in manifest["files"]})

            def verified(name):
                path = read(name)
                if file_sha256(path) != hashes[name]:
                    raise CheckpointIntegrityError(f"historical checkpoint SHA-256 mismatch: {name}")
                return path

            meta = json.loads(verified("checkpoint_meta.json").read_text())
            plan = json.loads(verified("update_plan.json").read_text())
            if (meta["experiment_id"] != experiment_id or meta["step"] != step
                    or plan["plan_sha256"] != plan_sha256):
                raise CheckpointIntegrityError("historical checkpoint version mismatch")
            model = QuestraModel(QuestraConfig.from_json(verified("config.json")))
            weights = {}
            for name in meta["weights_files"]:
                weights.update(load_file(verified(name)))
            model.load_state_dict(weights)
            return model

    def latest_checkpoint(self, directory=None):
        if self.rank != 0:
            return None
        if self.component is not None:
            result = self.component.latest_checkpoint(directory=directory)
            if result is None:
                return None
            destination = Path(result["directory"])
            # Current SDK downloads payloads only; materialize its verified returned manifest.
            _atomic_json(destination / "manifest.json", {k: v for k, v in result.items() if k != "directory"})
            _verify_checkpoint(destination)
            self.latest_remote_complete_step = result["step"]
            return destination
        if self.remote_mirror_dir is None:
            return find_latest_valid_checkpoint(self.retention.root_dir)
        with self._mirror_control() as control:
            self._assert_mirror_attempt(control)
            candidates = sorted(control["checkpoints"][::-1], key=lambda x: x["step"], reverse=True)
        for entry in candidates:
            source = Path(entry["uri"]).parent
            try:
                _verify_checkpoint(source)
            except CheckpointIntegrityError:
                continue
            if directory is not None:
                destination = Path(directory)
                # Never merge a downloaded snapshot with old files.
                if destination.is_dir() and not any(destination.iterdir()):
                    destination.rmdir()
                shutil.copytree(source, destination)
                _verify_checkpoint(destination)
            else:
                destination = source
            self.latest_remote_complete_step = entry["step"]
            return destination
        return None

    def log_step_metrics(self, step, metrics_dict):
        if self.rank != 0:
            return
        metrics = {}
        for key, value in metrics_dict.items():
            key = key.replace('/', '.')
            if not 1 <= len(key) <= 250 or re.fullmatch(r"[\w. -]+", key) is None:
                raise ValueError(f"invalid metric key: {key!r}")
            if key in metrics:
                raise ValueError(f"duplicate normalized metric key: {key!r}")
            if value is not None:
                metrics[key] = value
        if self.component is not None:
            for key, value in metrics.items():
                self.component.log_metric(key, value, step)
        else:
            for key, value in metrics.items():
                if not math.isfinite(float(value)):
                    raise NonFiniteMetricError(key, step)
            with (self.root_dir / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(step=step, metrics=metrics), allow_nan=False) + "\n")

    def report_progress(self, done, total=None, unit=None):
        if self.rank == 0 and self.component is not None:
            return self.component.report_progress(done, total=total, unit=unit)

    def finalize(self, result_dict):
        if self.rank != 0:
            return None
        self.wait_for_uploads()
        if self.component is not None:
            self.component.flush_metrics()
        metrics_path = self.root_dir / "metrics.jsonl"
        if metrics_path.exists():
            with metrics_path.open("rb") as stream:
                os.fsync(stream.fileno())
        result = dict(result_dict, latest_local_complete_step=self.latest_local_complete_step,
                      latest_remote_complete_step=self.latest_remote_complete_step,
                      remote_checkpoints=list(self.remote_checkpoints), remote_bundles=list(self.remote_bundles),
                      local_bundles=[p for p in self.local_bundles if Path(p).is_dir()])
        if self.component is not None:
            self.component.write_result(result)
        elif self.remote_mirror_dir is not None:
            with self._mirror_control() as control:
                self._assert_mirror_attempt(control)
                path = self.remote_mirror_dir / f"{self.attempt_id}-result.json"
                _atomic_json(path, result)
                control["result"] = str(path)
        _atomic_json(self.root_dir / "result.json", result)
        return result

    def close(self, *, suppress_errors=False):
        if self._closed:
            return
        self._closed = True
        if self.rank != 0:
            return
        cleanup = [self.wait_for_uploads]
        if self._executor is not None:
            cleanup.append(lambda: self._executor.shutdown(wait=True))
        if self.component is not None:
            cleanup.append(self.component.close)
        first_error = None
        for close in cleanup:
            try:
                close()
            except BaseException as exc:
                if suppress_errors or first_error is not None:
                    print(f'Questra platform cleanup failed: {exc!r}', file=sys.stderr)
                else:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close(suppress_errors=exc_val is not None)
