"""C02 behavior checks, including the full-base path on a synthetic HF base."""
import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from questra_core.config import QuestraConfig
from questra_core.init_route_a import initialize_route_a_from_qwen3, file_sha256, verify_base_model_files, load_hf_qwen3_state_dict
from questra_core.bundle import load_model_bundle, model_state_sha256
from questra_core.protocol import compile_autonomous_trajectory
from questra_evaluation import c02_checks as checks
from questra_evaluation.qwen3_ref import ReferenceQwen3ForCausalLM


@pytest.fixture(autouse=True)
def cpu_threads():
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("check",[
    checks.check_1_compilation_and_event_goldens,
    checks.check_2_prefix_fork_consistency,
    checks.check_3_split_vocab_head_and_cap_zero_grad,
    checks.check_4_event_bias_attention,
    checks.check_5_gdn,
    checks.check_6_zero_step_equiv_and_open_gate_grad,
    checks.check_7_bundle_roundtrip_and_integrity,
])
def test_individual_acceptance_checks(check):
    result=check()
    assert result.passed, result
    assert result.status=="passed"
    assert set(result.to_dict())=={"id","name","passed","status","metrics","details"}
    for item in result.details:
        if isinstance(item,dict) and item.get("id","").startswith("T12"):
            if not torch.cuda.is_available():
                assert item["status"]=="skipped_no_cuda" and not item["passed"]
            else:
                assert item["status"]=="passed"


@pytest.mark.parametrize("dtype",["float32","bfloat16"])
def test_reference_zero_step_and_independent_storage(dtype):
    config=QuestraConfig.tiny(compute_dtype=dtype)
    base=checks.make_synthetic_base(config)
    model,_=initialize_route_a_from_qwen3(base,config, boundary_token_ids=(1, 2, 3, 4))
    ref=ReferenceQwen3ForCausalLM(base,config,compute_dtype=getattr(torch,dtype))
    for name,value in base.items():
        assert ref.weight(name).data_ptr()!=value.data_ptr()
    seq=compile_autonomous_trajectory([[1,2,3]],is_doc_end=False,insertions=[])
    out=model.forward_sequence(seq,backend="reference",return_layer_hiddens=True)
    expected=ref(seq.g_prev_id)
    tolerance=1e-5 if dtype=="float32" else .05
    for actual,wanted in zip(out.layer_hiddens["g"],expected.layer_hiddens):
        torch.testing.assert_close(actual,wanted,atol=tolerance,rtol=0)
        assert actual.dtype==getattr(torch,dtype)
    torch.testing.assert_close(out.g_hidden,expected.final_hidden,atol=tolerance,rtol=0)
    torch.testing.assert_close(model.compute_vdoc_logits(out.g_hidden),expected.vdoc_logits,atol=tolerance,rtol=0)
    assert expected.full_logits.shape==(2,config.vocab_size)
    assert expected.vdoc_logits.shape==(2,config.v_doc_size)
    torch.testing.assert_close(expected.vdoc_log_probs.exp().sum(-1),torch.ones(2))
    tree=ast.parse(Path(sys.modules[ReferenceQwen3ForCausalLM.__module__].__file__).read_text())
    assert not any(isinstance(n,ast.ImportFrom) and "questra_core" in (n.module or "") for n in ast.walk(tree))


def assert_report(report):
    assert report["passed"], json.dumps(report,indent=2)
    assert report["schema_version"]=="1.0" and report["suite"]=="C02"
    assert len(report["checks"])==7
    assert {c["id"] for c in report["checks"]}=={f"C02_{i}" for i in range(1,8)}
    assert all(c["passed"] for c in report["checks"])
    json.dumps(report,allow_nan=False)


def test_local_smoke_report_end_to_end(tmp_path):
    path=tmp_path/"report.json"
    report=checks.run_c02_suite(output_report_path=path)
    assert_report(report)
    assert json.loads(path.read_text())==report
    assert report["base_verification"] is report["bundle"] is None
    assert not report["eligible_for_starting_point_2"]
    if not torch.cuda.is_available(): assert not report["cloud_gpu_verified"]


def _cli_bin():
    candidate = Path(sys.executable).with_name("questra-eval")
    return str(candidate) if candidate.exists() else "questra-eval"


def test_cli_local_smoke_and_help(tmp_path):
    cli = _cli_bin()
    help_result=subprocess.run([cli,"--help"],capture_output=True,text=True)
    assert help_result.returncode==0 and "verify-c02" in help_result.stdout
    path=tmp_path/"cli-report.json"
    result=subprocess.run([cli,"verify-c02","--mode","local-smoke","--output-report",str(path)],
                          capture_output=True,text=True)
    assert result.returncode==0, result.stdout+result.stderr
    assert "C02 PASS" in result.stdout
    if not torch.cuda.is_available(): assert "skipped_no_cuda" in result.stdout
    assert_report(json.loads(path.read_text()))


@pytest.fixture
def synthetic_base_dir(tmp_path):
    config=QuestraConfig.tiny(num_hidden_layers=2,compute_dtype="bfloat16")
    base=checks.make_synthetic_base(config)
    directory=tmp_path/"base"
    directory.mkdir()
    save_file(base,directory/"model.safetensors")
    config.to_json(directory/"config.json")
    (directory/"tokenizer.json").write_text(json.dumps({"added_tokens": [
        {"content": token, "id": idx} for idx, token in enumerate(checks.BOUNDARY_TOKENS, 1)
    ]}))
    lock=json.loads(checks.DEFAULT_LOCK.read_text())
    lock["base_model"]={"repo_id":"synthetic/Qwen3","hf_revision":"test-only","files":{
        p.name:dict(size_bytes=p.stat().st_size,sha256=file_sha256(p)) for p in directory.iterdir()}}
    lock_path=tmp_path/"c01_lock.json"
    lock_path.write_text(json.dumps(lock))
    return directory,lock_path,config,base


def test_full_base_cpu_dry_run_is_explicitly_unverified(synthetic_base_dir,tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    directory,lock,config,base=synthetic_base_dir
    bundle=tmp_path/"bundle"
    report=checks.run_c02_suite(mode="full-base",base_dir=directory,c01_lock_path=lock,
                              output_bundle_dir=bundle,output_report_path=tmp_path/"full.json",allow_cpu_dry_run=True)
    assert_report(report)
    assert report["base_verification"]["weights_verified"]
    assert set(report["base_verification"]["files_sha256"])=={"config.json","model.safetensors","tokenizer.json"}
    assert report["bundle"]["starting_point"]=="cpu_dry_run_unverified"
    assert report["starting_point"]=="cpu_dry_run_unverified"
    assert not report["eligible_for_starting_point_2"] and not report["cloud_gpu_verified"]
    loaded,_=load_model_bundle(bundle)
    original,_=initialize_route_a_from_qwen3(base,config, boundary_token_ids=(1, 2, 3, 4))
    assert model_state_sha256(loaded)==model_state_sha256(original)
    metadata=json.loads((bundle/"init_metadata.json").read_text())
    assert metadata["starting_point"]=="cpu_dry_run_unverified"
    assert not metadata["eligible_for_starting_point_2"] and not metadata["cloud_gpu_verified"]
    numerics=json.loads((bundle/"numerics.json").read_text())
    assert numerics["attention"]["backend"]=="reference"
    assert numerics["gdn"]["buffers"]["backend"]=="reference"
    t11=report["checks"][5]["metrics"]["equivalence"]
    assert set(t11)=={"float32","bfloat16"}
    assert len(t11["float32"]["layer_hidden_max_errors"])==3


def test_full_base_sha_failure_never_publishes(synthetic_base_dir,tmp_path):
    directory,lock,_,_=synthetic_base_dir
    weights=directory/"model.safetensors"
    data=bytearray(weights.read_bytes()); data[-1]^=1; weights.write_bytes(data)
    bundle=tmp_path/"bundle"
    report=checks.run_c02_suite(mode="full-base",base_dir=directory,c01_lock_path=lock,output_bundle_dir=bundle)
    assert not report["passed"] and report["checks"][0]["id"]=="C01"
    assert "SHA-256" in report["checks"][0]["details"][0]
    assert not bundle.exists()


def test_failure_report_and_cli_exit_one(tmp_path):
    path=tmp_path/"failed.json"
    result=subprocess.run([_cli_bin(),"verify-c02","--mode","full-base","--base-dir",str(tmp_path/"missing"),
                           "--output-report",str(path)],capture_output=True,text=True)
    assert result.returncode==1 and "C02 FAIL" in result.stdout
    report=json.loads(path.read_text())
    assert not report["passed"] and report["checks"][0]["status"]=="failed"


def test_individual_check_returns_structured_failure(tmp_path):
    result=checks.check_1_compilation_and_event_goldens(c01_lock_path=tmp_path/"missing.json")
    assert result.id=="C02_1" and not result.passed and result.status=="failed"
    assert "FileNotFoundError" in result.details[0]


def test_unregistered_index_cannot_substitute_verified_single_weights(synthetic_base_dir,tmp_path):
    directory,lock,_,base=synthetic_base_dir
    altered={k:v+100 for k,v in base.items()}
    save_file(altered,directory/"injected.safetensors")
    (directory/"model.safetensors.index.json").write_text(json.dumps(
        {"weight_map":{k:"injected.safetensors" for k in base}}))
    with pytest.raises(ValueError,match="unregistered weight index"):
        verify_base_model_files(directory,lock)
    with pytest.raises(ValueError,match="unverified index"):
        load_hf_qwen3_state_dict(directory,verified_weight_files=["model.safetensors"],weight_loading_mode="single")
    bundle=tmp_path/"attacked-bundle"
    report=checks.run_c02_suite(mode="full-base",base_dir=directory,c01_lock_path=lock,
                               output_bundle_dir=bundle,allow_cpu_dry_run=True)
    assert not report["passed"] and not report["eligible_for_starting_point_2"]
    assert report["checks"][0]["id"]=="C01" and not bundle.exists()


def test_sharded_verification_binds_complete_weight_map(synthetic_base_dir):
    directory,lock,_,base=synthetic_base_dir
    (directory/"model.safetensors").unlink()
    names=list(base)
    for offset,filename in enumerate(("a.safetensors","b.safetensors")):
        save_file({k:base[k] for k in names[offset::2]},directory/filename)
    index=directory/"model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map":{k:"a.safetensors" if i%2==0 else "b.safetensors"
                                              for i,k in enumerate(names)}}))
    data=json.loads(lock.read_text())
    data["base_model"]["files"]={p.name:dict(size_bytes=p.stat().st_size,sha256=file_sha256(p))
                                  for p in directory.iterdir()}
    lock.write_text(json.dumps(data))
    verification=verify_base_model_files(directory,lock)
    assert verification["weight_loading_mode"]=="sharded" and verification["weights_verified"]
    assert verification["verified_weight_files"]==["a.safetensors","b.safetensors"]
    assert verification["verified_files"]==sorted(data["base_model"]["files"])
    kwargs={k:verification[k] for k in ("verified_weight_files","weight_loading_mode")}
    loaded=load_hf_qwen3_state_dict(directory,**kwargs)
    assert all(torch.equal(loaded[k],v) for k,v in base.items())
    with pytest.raises(ValueError,match="weight_map differs"):
        load_hf_qwen3_state_dict(directory,verified_weight_files=["a.safetensors"],weight_loading_mode="sharded")
    save_file({"injected":torch.ones(1)},directory/"extra.safetensors")
    with pytest.raises(ValueError,match="unverified weight sources"):
        load_hf_qwen3_state_dict(directory,**kwargs)
    (directory/"extra.safetensors").unlink()
    del data["base_model"]["files"]["b.safetensors"]
    lock.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="not registered"):
        verify_base_model_files(directory,lock)
    data["base_model"]["files"]["b.safetensors"]=dict(
        size_bytes=(directory/"b.safetensors").stat().st_size,sha256="0"*64)
    lock.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="SHA-256"):
        verify_base_model_files(directory,lock)


@pytest.mark.parametrize("columns",["single","all"])
@pytest.mark.parametrize("offset",[1000.0,0.5,1e-3])
def test_bf16_zero_step_rejects_logit_corruption(offset,columns,monkeypatch):
    original=checks.QuestraModel.compute_vdoc_logits
    def corrupted(self,h):
        logits=original(self,h)
        if h.dtype==torch.bfloat16:
            logits=logits.clone()
            logits[:,0 if columns=="single" else slice(None)]+=offset
        return logits
    monkeypatch.setattr(checks.QuestraModel,"compute_vdoc_logits",corrupted)
    result=checks.check_6_zero_step_equiv_and_open_gate_grad()
    assert not result.passed and result.status=="failed"
    assert "bfloat16_same_arithmetic reference independent_reference vdoc_logits_max_abs" in result.details[0]
    evidence=json.loads(result.details[0].split("; evidence=",1)[1])["bfloat16"]
    assert not evidence["passed"] and not evidence["same_arithmetic"]["passed"]
    if offset>=.5:
        assert not evidence["hf_eager"]["passed"]
        assert "bfloat16_hf_eager reference independent_reference vdoc_logits_max_abs" in result.details[0]


@pytest.mark.parametrize("hidden_size,query_heads,kv_heads",[(64,4,2),(128,8,4)])
def test_bf16_zero_step_accepts_normal_28_layer_rounding(hidden_size,query_heads,kv_heads):
    config=QuestraConfig.tiny(num_hidden_layers=28,hidden_size=hidden_size,
        num_attention_heads=query_heads,num_key_value_heads=kv_heads,head_dim=16,
        intermediate_size=3*hidden_size,compute_dtype="bfloat16")
    base=checks.make_synthetic_base(config,20261205)
    model,_=initialize_route_a_from_qwen3(base,config, boundary_token_ids=(1, 2, 3, 4),seed=20261205)
    modules=[(module,module.compute_dtype) for module in model.modules() if hasattr(module,"compute_dtype")]
    metrics=checks.compare_zero_step(model,base)
    assert config.compute_dtype=="bfloat16"
    assert all(module.compute_dtype==dtype for module,dtype in modules)
    for name in ("same_arithmetic","hf_eager"):
        values=metrics["bfloat16"][name]
        assert values["passed"]
        assert len(values["layer_hidden_max_errors"])==29
        assert all(error<=values["thresholds"][key] for key,error in values["measured"].items())
    same=metrics["bfloat16"]["same_arithmetic"]
    assert set(same["thresholds"].values())=={1e-5}
    assert all(error<=1e-5 for error in same["measured"].values())
    # This fixture must exceed the former fixed 0.002 hidden-state bound.
    eager=metrics["bfloat16"]["hf_eager"]
    assert eager["measured"]["layer_hidden_max_abs"]>.002


def test_bf16_zero_step_records_finite_thresholds_and_measured_errors():
    config=QuestraConfig.tiny(num_attention_heads=16,num_key_value_heads=8)
    base=checks.make_synthetic_base(config,20261205)
    model,_=initialize_route_a_from_qwen3(base,config, boundary_token_ids=(1, 2, 3, 4))
    metrics=checks.compare_zero_step(model,base)
    for dtype,values in metrics.items():
        assert values["residual_dtype"]==f"torch.{dtype}"
        assert values["thresholds"].keys()==values["measured"].keys()
        assert all(0<=values["measured"][key]<=limit<0.5 for key,limit in values["thresholds"].items())
    assert set(metrics["float32"]["thresholds"].values())=={1e-5}
    for name in ("same_arithmetic","hf_eager"):
        values=metrics["bfloat16"][name]
        assert values["passed"] and values["backend"]=="reference"
        assert values["residual_dtype"]=="torch.bfloat16"
        assert values["thresholds"].keys()==values["measured"].keys()
    same,eager=(metrics["bfloat16"][name] for name in ("same_arithmetic","hf_eager"))
    assert set(same["thresholds"].values())=={1e-5}
    logit_bound=max(.15,.02*eager["ref_logits_max_abs"])
    assert eager["thresholds"]==dict(
        layer_hidden_max_abs=max(.05,.02*eager["ref_hidden_max_abs"]),
        vdoc_logits_max_abs=logit_bound,
        vdoc_log_probs_max_abs=logit_bound,
        vdoc_probs_max_abs=.05,
        vdoc_ce_abs_diff=.05)
    assert metrics["bfloat16"]["measured"]==eager["measured"]


def test_full_base_without_cuda_never_publishes(synthetic_base_dir,tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    directory,lock,_,_=synthetic_base_dir
    bundle=tmp_path/"unverified-bundle"
    report=checks.run_c02_suite(mode="full-base",base_dir=directory,c01_lock_path=lock,output_bundle_dir=bundle)
    assert not report["passed"] and not report["eligible_for_starting_point_2"]
    assert not report["cloud_gpu_verified"] and report["bundle"] is None and not bundle.exists()
    gpu={item["id"]:item for c in report["checks"] for item in c["details"] if isinstance(item,dict)}
    for identifier in ("T12_attn_cuda","T12_gdn_cuda","T11_fast_backend"):
        assert gpu[identifier]["status"]=="skipped_no_cuda" and not gpu[identifier]["passed"]


@pytest.mark.parametrize("missing",["T12_attn_cuda","T12_gdn_cuda","T11_fast_backend"])
@pytest.mark.parametrize("status",["failed","skipped_no_cuda"])
def test_gpu_acceptance_requires_every_real_pass(synthetic_base_dir,tmp_path,monkeypatch,missing,status):
    # Isolate aggregation: parent checks claim success, one required child did not.
    monkeypatch.setattr(torch.cuda,"is_available",lambda:True)
    monkeypatch.setattr(checks.QuestraModel,"cuda",lambda self:self)
    for number in range(1,8):
        name=next(name for name in vars(checks) if name.startswith(f"check_{number}_"))
        details=[]
        identifier={4:"T12_attn_cuda",5:"T12_gdn_cuda",6:"T11_fast_backend"}.get(number)
        if identifier:
            details=[dict(id=identifier,passed=identifier!=missing,
                          status=status if identifier==missing else "passed")]
        monkeypatch.setattr(checks,name,lambda details=details,number=number,**kw:
                            checks._ok(number,"stub parent",details=details))
    directory,lock,_,_=synthetic_base_dir
    bundle=tmp_path/"blocked"
    report=checks.run_c02_suite(mode="full-base",base_dir=directory,c01_lock_path=lock,
                               output_bundle_dir=bundle,allow_cpu_dry_run=True)
    assert not report["passed"] and not report["eligible_for_starting_point_2"]
    assert not report["cloud_gpu_verified"] and not bundle.exists()


@pytest.mark.parametrize('cuda', [False, True])
def test_full_width_probe_selection_and_evidence(monkeypatch, cuda):
    config=QuestraConfig.tiny(num_hidden_layers=28,hidden_size=160,num_attention_heads=16,
        num_key_value_heads=8,head_dim=10,intermediate_size=192,compute_dtype='float32')
    base=checks.make_synthetic_base(config,20261205)
    model,_=initialize_route_a_from_qwen3(base,config, boundary_token_ids=(1, 2, 3, 4))
    before=model_state_sha256(model)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:cuda)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    monkeypatch.setattr(checks,'compare_zero_step',lambda *a,**kw:{})
    monkeypatch.setattr(checks,'_gpu_result',lambda *a,**kw:dict(status='skipped_no_cuda'))
    monkeypatch.setattr(checks.importlib.util,'find_spec',lambda name:None)
    cloned=[]; moved=[]
    clone=checks.clone_with_open_gates
    def spy(original,**kwargs):
        cloned.append(original)
        probe=clone(original,**kwargs)
        # Exercise full-width routing on CPU; production GPU execution stays separate.
        if cuda:
            probe.to=lambda device: moved.append(device) or probe
        return probe
    monkeypatch.setattr(checks,'clone_with_open_gates',spy)
    result=checks.check_6_zero_step_equiv_and_open_gate_grad(model=model,base_state_dict=base,boundary_token_ids=(1, 2, 3, 4))
    assert result.passed, result.details
    assert (cloned[0] is model)==cuda
    assert moved==(['cuda:0'] if cuda else [])
    assert result.metrics['gradient_probe_layers']==(28 if cuda else cloned[0].config.num_hidden_layers)
    assert result.metrics['gradient_probe_hidden_size']==(160 if cuda else cloned[0].config.hidden_size)
    assert result.metrics['gradient_probe_backend']=='reference'
    assert result.metrics['gradient_probe_device']=='cpu'
    assert model_state_sha256(model)==before


def test_fast_backend_fp32_scales_with_large_hidden_magnitude(monkeypatch):
    config=QuestraConfig.tiny(num_attention_heads=16,num_key_value_heads=8)
    base={k:v*500.0 if k=="model.embed_tokens.weight" else v for k,v in checks.make_synthetic_base(config,20261205).items()}
    model,_=initialize_route_a_from_qwen3(base,config, boundary_token_ids=(1, 2, 3, 4),seed=20261205)
    original_forward=model.forward_sequence
    def simulated_fast(seq,*,backend="auto",**kwargs):
        out=original_forward(seq,backend="reference",**kwargs)
        if backend=="fast" and out.g_hidden.dtype==torch.float32:
            # Simulate 2-ULP FP32 difference between online exp2 and reference softmax at high hidden scale.
            perturbed=[h.clone()+(2e-6*float(h.abs().max()) if i>0 else 0.0)
                       for i,h in enumerate(out.layer_hiddens["g"])]
            out.layer_hiddens["g"]=perturbed
            out.g_hidden=out.g_hidden.clone()+2e-6*float(out.g_hidden.abs().max())
        return out
    monkeypatch.setattr(model,"forward_sequence",simulated_fast)
    metrics=checks.compare_zero_step(model,base,backend="fast")
    fp32=metrics["float32"]
    assert fp32["passed"]
    assert fp32["ref_hidden_max_abs"]>10.0
    assert fp32["thresholds"]["layer_hidden_max_abs"]==pytest.approx(max(1e-4,1e-4*fp32["ref_hidden_max_abs"]))

