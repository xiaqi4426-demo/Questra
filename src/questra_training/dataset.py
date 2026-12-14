"""Contract-checked Parquet access and a real-tokenizer offline test package."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess

import pyarrow.parquet as pq
from tokenizers import Tokenizer
from questra_core.protocol import CompiledSequence, compile_cold_start_window
from questra_data.constants import DOCUMENT_SPLITS, SEG_RULE_VERSION, ID_RULE_VERSION
from questra_data.ledger import IdentityLedger, LedgerRecord
from questra_data.plain_tokenizer import PlainTokenizer, sha256_file
from questra_data.schemas import (DOCUMENTS_SCHEMA, DEMONSTRATIONS_SCHEMA, CAPABILITY_PROBES_SCHEMA,
                                  EVAL_CASES_SCHEMA, write_parquet_table)
from questra_data.validator import validate_dataset

from .plan import WindowMeta

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK = ROOT / 'locks/c01_lock.json'
DEFAULT_PLAIN = ROOT / 'data_local/artifacts/tokenizers/60017021b1b2309396fc223613422d4a03f9c92ee479535e2e20c71fdd453e3a/tokenizer_plain.json'


class DatasetValidationError(ValueError):
    def __init__(self, report):
        self.report = report
        details = '; '.join(f'rule {i.rule} at {i.location}: {i.message}' for i in report.issues[:10])
        super().__init__(f'dataset validation failed ({len(report.issues)} issues): {details}')


class DatasetReader:
    def __init__(self, dataset_dir, *, c01_lock_path=None, ledger_path=None, validate=True):
        self.dataset_dir = Path(dataset_dir)
        self.validation_report = None
        if validate:
            self.validation_report = validate_dataset(self.dataset_dir, ledger_path=ledger_path,
                                                      c01_lock_path=c01_lock_path or DEFAULT_LOCK)
            if not self.validation_report.ok:
                raise DatasetValidationError(self.validation_report)
        manifest_path = self.dataset_dir / 'dataset_manifest.json'
        self.dataset_manifest_sha256 = sha256_file(manifest_path)
        self.manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.tokenizer_plain_path = self.dataset_dir / self.manifest['tokenizer']['plain_file']
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_plain_path))
        self.joint_calibration = self.manifest['joint_calibration']
        self.m_max = self.joint_calibration['M_max']
        self.s_win_max = self.joint_calibration['S_win_max']
        self._indexes = {}

    def _index(self, directory, columns):
        if directory not in self._indexes:
            self._indexes[directory] = _RowIndex(self.dataset_dir / directory, columns)
        return self._indexes[directory]

    def _document_index(self, split):
        if split not in DOCUMENT_SPLITS:
            raise ValueError(f'unknown document split: {split}')
        columns = list(_DOCUMENT_FIELDS)
        if split != 'train_cold_start':
            columns.append('units.list.element.n_tokens')
        return self._index(f'documents/{split}', columns)

    def _demo_index(self):
        return self._index('demonstrations/train_cold_start', [
            'window_id', 'total_self_tokens', 'n_insertions',
            'insertions.list.element.unsupervised_prefix_tokens'])

    def load_documents(self, split, window_ids):
        rows = self._document_index(split).load(window_ids)
        for row in rows:
            first = row['units'][0]
            # ByteLevel BPE maps each original byte to one vocabulary character.
            first['first_token_bytes'] = len(self.tokenizer.id_to_token(first['token_ids'][0]))
        return rows

    def documents(self, split):
        return _Rows(self._document_index(split), lambda ids: self.load_documents(split, ids))

    @property
    def demonstrations(self):
        index = self._demo_index()
        return _Rows(index, index.load)

    def load_cold_start(self, window_ids):
        ids = tuple(window_ids)
        documents = self.load_documents('train_cold_start', ids)
        demos = self._demo_index().load(ids)
        return (compile_cold_start_window(row, demo) for row, demo in zip(documents, demos))

    def compile_cold_start(self, window_id) -> CompiledSequence:
        return next(self.load_cold_start([window_id]))

    def build_window_metas(self, split, *, K=1) -> list[WindowMeta]:
        if type(K) is not int or K < 1:
            raise ValueError('K must be a positive integer')
        docs = self._document_index(split)
        demos = self._demo_index() if split == 'train_cold_start' else None
        result = []
        for wid in sorted(docs.metadata):
            fields = docs.metadata[wid]
            world = fields['n_world_tokens']
            targets = world - 1 + int(fields['is_doc_end'])
            supervised = targets
            work = world + targets
            if demos is not None:
                demo = demos.metadata[wid]
                supervised += demo['total_self_tokens'] + demo['n_insertions'] - demo['prefix_tokens']
                work += 2 * (demo['total_self_tokens'] + demo['n_insertions'])
            else:
                cuts = fields['n_units'] - 1
                work += K * (cuts * self.m_max + fields['prefix_work'])
            result.append(WindowMeta(**{key: fields[key] for key in _DOCUMENT_FIELDS},
                train_world_target_tokens=targets, n_sup_tokens=supervised, estimated_work_tokens=work))
        return result


_DOCUMENT_FIELDS = ('window_id', 'document_id', 'split', 'primary_bucket', 'sub_bucket', 'language',
                    'is_doc_end', 'is_core_letter', 'n_units', 'n_world_tokens', 'utf8_bytes', 'window_index')


class _RowIndex:
    def __init__(self, directory, columns):
        self.locations = {}
        self.metadata = {}
        for path in sorted(directory.glob('*.parquet')):
            with pq.ParquetFile(path) as shard:
                for group in range(shard.num_row_groups):
                    table = shard.read_row_group(group, columns=columns)
                    for offset, row in enumerate(table.to_pylist()):
                        wid = row['window_id']
                        if wid in self.locations:
                            raise ValueError(f'duplicate window_id in {directory}: {wid}')
                        self.locations[wid] = (path, group, offset)
                        if 'units' in row:
                            units = row.pop('units')
                            row['prefix_work'] = sum(unit['n_tokens'] * (len(units) - i - 1)
                                                     for i, unit in enumerate(units))
                        if 'insertions' in row:
                            row['prefix_tokens'] = sum(item['unsupervised_prefix_tokens']
                                                       for item in row.pop('insertions'))
                        self.metadata[wid] = row

    def load(self, window_ids):
        groups = defaultdict(lambda: defaultdict(list))
        ids = tuple(window_ids)
        for position, wid in enumerate(ids):
            path, group, offset = self.locations[wid]
            groups[path][group].append((position, offset))
        result = [None] * len(ids)
        for path, shard_groups in groups.items():
            with pq.ParquetFile(path) as shard:
                for group, entries in shard_groups.items():
                    offsets = [offset for _, offset in entries]
                    rows = shard.read_row_group(group).take(offsets).to_pylist()
                    for (position, _), row in zip(entries, rows):
                        result[position] = row
        return result


class _Rows(Mapping):
    def __init__(self, index, load):
        self.index = index
        self.load = load

    def __iter__(self):
        return iter(sorted(self.index.locations))

    def __len__(self):
        return len(self.index.locations)

    def __getitem__(self, wid):
        return self.load([wid])[0]


def _write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                    encoding='utf-8')


def build_tiny_compliant_dataset(target_dir, *, tokenizer_plain_path=DEFAULT_PLAIN,
                                 c01_lock_path=DEFAULT_LOCK, m_max=16, s_win_max=64,
                                 seed=20261206) -> Path:
    """Synthetic contract data, not training/calibration evidence. Never overwrite files.

    Two demonstrations (one with a one-token exempt prefix) require M>=2, S>=4.
    """
    if type(m_max) is not int or m_max < 2 or type(s_win_max) is not int or s_win_max < 4:
        raise ValueError('multi-insertion fixture requires m_max >= 2 and s_win_max >= 4')
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    target_dir, tokenizer_plain_path = Path(target_dir), Path(tokenizer_plain_path)
    lock = json.loads(Path(c01_lock_path).read_text(encoding='utf-8'))
    if sha256_file(tokenizer_plain_path) != lock['tokenizer']['plain_sha256']:
        raise ValueError('tokenizer_plain.json SHA-256 differs from C01 lock')
    tokenizer = PlainTokenizer(tokenizer_plain_path)
    if target_dir.exists() and any(target_dir.iterdir()):
        raise FileExistsError(f'fixture output must be empty: {target_dir}')

    def segment(text):
        text = tokenizer.normalize_text(text)
        ids = tokenizer.encode_plain(text)
        return dict(text_utf8=text.encode('utf-8'), token_ids=ids, n_tokens=len(ids),
                    utf8_bytes=len(text.encode('utf-8')))

    def units(text):
        texts, _ = tokenizer.propose_and_align_units(text)
        return [dict(unit_id=i, **segment(text)) for i, text in enumerate(texts)]

    docs, demos = [], []
    ledger = IdentityLedger()

    def add_document(name, split, bucket, *, core=False, exposure=0, multiwindow=False):
        # Newlines give exact tokenizer-aligned unit seams, independently checked below.
        text = f'{name} seed {seed}.\nRead carefully.\nCheck the result.\nFinish.\n'
        text = tokenizer.normalize_text(text)
        digest, n_bytes = tokenizer.canonical_doc_digest(text)
        all_units = units(text)
        if len(all_units) < 3:
            raise ValueError('fixture tokenizer must preserve at least three newline unit seams')
        document_id, family_id = f'tiny:{seed}:{name}', f'tiny-family:{seed}:{name}'
        ledger.add_record(LedgerRecord(digest, document_id, 'synthetic-offline-fixture',
                                      'tiny_v1', family_id, 'unique synthetic source', split))
        windows = [all_units[:3], all_units[3:]] if multiwindow else [all_units]
        if any(not chunk for chunk in windows):
            raise ValueError('multiwindow fixture requires at least four aligned units')
        for index, chunk in enumerate(windows):
            chunk = [dict(unit, unit_id=i) for i, unit in enumerate(chunk)]
            wid = f'{document_id}:exposure{exposure}:w{index}'
            row = dict(window_id=wid, document_id=document_id, family_id=family_id,
                doc_canonical_sha256=digest, doc_canonical_utf8_bytes=n_bytes, split=split,
                window_index=index, total_windows=len(windows), is_doc_end=index == len(windows) - 1,
                is_core_letter=core, primary_bucket=bucket,
                sub_bucket='core_letter' if core else ('5a_story' if bucket == 4 else None),
                language='en', n_units=len(chunk), n_world_tokens=sum(u['n_tokens'] for u in chunk),
                utf8_bytes=sum(u['utf8_bytes'] for u in chunk), units=chunk)
            docs.append(row)
            if split == 'train_cold_start':
                insertions = []
                if multiwindow and index == 0:
                    self_part = segment('I think')
                    if not 2 <= self_part['n_tokens'] <= m_max or 2 * self_part['n_tokens'] > s_win_max:
                        raise ValueError('fixture Self text exceeds requested budgets')
                    for cut in (0, 1):
                        insertions.append(dict(after_unit_id=cut, self_text_utf8=self_part['text_utf8'],
                            self_token_ids=self_part['token_ids'], n_self_tokens=self_part['n_tokens'],
                            unsupervised_prefix_tokens=1 if cut == 0 else 0,
                            teacher_model='synthetic-offline-fixture', finish_reason='stop',
                            screening_base_nll_sum=12.0, screening_cand_nll_sum=10.0, screening_n_tokens=2))
                demos.append(dict(window_id=wid, n_insertions=len(insertions), insertions=insertions,
                                  total_self_tokens=sum(item['n_self_tokens'] for item in insertions)))

    for split in DOCUMENT_SPLITS:
        for bucket in range(5):
            add_document(f'{split}-bucket{bucket}', split, bucket,
                         multiwindow=split == 'train_cold_start' and bucket == 0)
    for exposure in range(2):
        add_document('core-letter', 'train_autonomous', 4, core=True, exposure=exposure)

    probes, cases = [], []
    for split in ('val_dev', 'val_confirm'):
        probes.append(dict(probe_id=f'{split}-probe', family_id=f'{split}-probe-family', split=split,
            probe_type='natural_continuation', language='en', source='synthetic-offline-fixture',
            prefix_units=units('Read this.\n'), reference_continuation=segment('Done.\n'),
            expected_answer=None, test_code=None, max_gen_tokens=16))
        cases.append(dict(case_id=f'{split}-case', mother_case_id=f'{split}-case',
            family_id=f'{split}-case-family', split=split, variant_type='root', variant_note=None,
            language='en', prefix_units=units('Check this.\n'), good_continuation=segment('Good.\n'),
            bad_continuation=segment('Bad.\n'), max_gen_tokens=16))
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tokenizer_plain_path, target_dir / 'tokenizer_plain.json')
    for split in DOCUMENT_SPLITS:
        write_parquet_table([row for row in docs if row['split'] == split], DOCUMENTS_SCHEMA,
                            target_dir / f'documents/{split}/part-00000.parquet', ['window_id'])
    for directory, rows, schema, key in (
        ('demonstrations/train_cold_start', demos, DEMONSTRATIONS_SCHEMA, 'window_id'),
        ('eval/capability_probes', probes, CAPABILITY_PROBES_SCHEMA, 'probe_id'),
        ('eval/eval_cases', cases, EVAL_CASES_SCHEMA, 'case_id')):
        write_parquet_table(rows, schema, target_dir / directory / 'part-00000.parquet', [key])
    ledger.save_jsonl(target_dir / 'identity_ledger.jsonl')
    selected = [row for row in docs if row['split'] == 'train_autonomous']
    actual = sum(row['n_world_tokens'] for row in selected)
    counts = Counter()
    for row in selected:
        counts[row['primary_bucket']] += row['n_world_tokens']
    _write_json(target_dir / 'calibration_window_ids.json', dict(source_split='train_autonomous',
        target_world_tokens=actual, actual_world_tokens=actual,
        window_ids=sorted(row['window_id'] for row in selected),
        bucket_token_ratios={str(b): counts[b] / actual for b in range(5)}))
    selected = [row for row in docs if row['split'] == 'val_dev']
    _write_json(target_dir / 'val_probe_ids.json', dict(source_split='val_dev',
        checkpoint_slice_window_ids=sorted(row['window_id'] for row in selected),
        checkpoint_slice_n_boundaries=sum(row['n_units'] - 1 for row in selected),
        human_read_window_ids=sorted(row['window_id'] for row in selected)))
    core = [row for row in docs if row['is_core_letter']]
    manifest = dict(contract_version=lock['contract_version'], dataset_version='tiny_v1',
        created_at_utc='2026-12-06T00:00:00Z', base_model=lock['base_model'], tokenizer=lock['tokenizer'],
        identity_ledger_file='identity_ledger.jsonl',
        joint_calibration=dict(world_window_max_tokens=8192, world_window_max_tokens_doc_end=8191,
            M_max=m_max, S_win_max=s_win_max, cold_start_delta_W_nats_per_token=0.0,
            cold_start_screening_summary={'synthetic_fixture': True}),
        provenance=dict(seg_rule_version=SEG_RULE_VERSION, id_rule_version=ID_RULE_VERSION,
            git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            python_version=platform.python_version(), tokenizers_version=version('tokenizers'),
            pyarrow_version=version('pyarrow'), seed=seed, fixture_note='Synthetic offline contract fixture'),
        splits_summary={split: dict(n_windows=sum(row['split'] == split for row in docs),
            n_world_tokens=sum(row['n_world_tokens'] for row in docs if row['split'] == split))
            for split in DOCUMENT_SPLITS},
        core_letter_audit=dict(**{key: core[0][key] for key in ('document_id', 'family_id', 'doc_canonical_sha256')},
            exposure_count=2, window_ids=[[row['window_id']] for row in core],
            splits=[row['split'] for row in core]),
        files_sha256={path.relative_to(target_dir).as_posix(): sha256_file(path)
                      for path in sorted(target_dir.rglob('*')) if path.is_file()})
    _write_json(target_dir / 'dataset_manifest.json', manifest)
    report = validate_dataset(target_dir, c01_lock_path=Path(c01_lock_path))
    if not report.ok:
        raise DatasetValidationError(report)
    return target_dir
