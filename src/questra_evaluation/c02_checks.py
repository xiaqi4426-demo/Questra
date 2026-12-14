"""Executable C02 acceptance checks. GPU results are reported independently.

Local smoke uses small transformer widths, real tokenizer fixtures and physical
vocabulary dimensions. It does not certify unexecuted CUDA kernels or base weights.
"""
import ast
import copy
from functools import wraps
from dataclasses import asdict, dataclass, field
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import traceback

import torch
from torch.nn import functional as F

from questra_core.config import QuestraConfig, build_numerics_spec
from questra_core.model import QuestraModel
from questra_core.init_route_a import (BOUNDARY_TOKENS, resolve_boundary_token_ids, initialize_route_a_from_qwen3, clone_with_open_gates,
                                      verify_base_model_files, load_hf_qwen3_state_dict)
from questra_core.bundle import (model_state_sha256, save_model_bundle, load_model_bundle,
                                 BundleIntegrityError)
from questra_core.protocol import (compile_autonomous_trajectory, compile_cold_start_window,
                                   validate_compiled_sequence, ExternalLoad, LossDomain, OutputMode)
from questra_core.state_machine import (init_cut_state, compute_g, commit_token,
                                       fork_boundary_decision, apply_force_return_world)
from questra_core.protocol import WindowFork, compile_packed_window
from questra_sampling import BoundaryScores
from questra_training.loss_and_metrics import packed_window_objective
from questra_core.ops.split_vocab_head import (split_vocab_head_stats, world_vdoc_nll,
                                              self_vself_nll, start_prob_from_stats)
from questra_core.ops.event_bias_attn import event_bias_attention
from questra_core.ops.gdn import gated_delta_net_recurrence as gdn
from questra_core.buckets import distance_to_bucket_int, distance_to_bucket_tensor
from questra_training.param_groups import bundle_param_group_map, build_optimizer_param_groups, audit_param_groups
from .qwen3_ref import ReferenceQwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK = ROOT / "locks/c01_lock.json"
DEFAULT_PLAIN = ROOT / "data_local/artifacts/tokenizers/60017021b1b2309396fc223613422d4a03f9c92ee479535e2e20c71fdd453e3a/tokenizer_plain.json"
DEFAULT_GOLDENS = ROOT / "fixtures/golden_v1"


@dataclass
class CheckResult:
    id: str
    name: str
    passed: bool
    status: str = "passed"
    metrics: dict = field(default_factory=dict)
    details: list = field(default_factory=list)

    def __post_init__(self):
        if self.status not in ("passed", "failed", "skipped_no_cuda"):
            raise ValueError("invalid check status")

    def to_dict(self):
        return asdict(self)


def _ok(number, name, metrics=None, details=None):
    return CheckResult(f"C02_{number}", name, True, metrics=metrics or {}, details=details or [])


def _acceptance_check(number):
    """Every public check returns a structured failure as well as success."""
    def decorate(function):
        @wraps(function)
        def checked(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except Exception as exc:
                return CheckResult(f"C02_{number}", function.__name__, False, "failed",
                    details=[f"{type(exc).__name__}: {exc}", traceback.format_exc()])
        return checked
    return decorate


def make_synthetic_base(config, seed=19):
    """HF-shaped weights generated independently of Questra modules."""
    c = config
    generator = torch.Generator().manual_seed(seed)
    def random(*shape):
        return torch.randn(*shape, generator=generator) * .02
    state = {"model.embed_tokens.weight": random(c.vocab_size, c.hidden_size),
             "model.norm.weight": torch.ones(c.hidden_size)}
    for i in range(c.num_hidden_layers):
        p = f"model.layers.{i}."
        for name, n in (("q_proj", c.num_attention_heads * c.head_dim),
                        ("k_proj", c.num_key_value_heads * c.head_dim),
                        ("v_proj", c.num_key_value_heads * c.head_dim)):
            state[p + f"self_attn.{name}.weight"] = random(n, c.hidden_size)
        state[p + "self_attn.o_proj.weight"] = random(c.hidden_size, c.num_attention_heads * c.head_dim)
        for name in ("q_norm", "k_norm"):
            state[p + f"self_attn.{name}.weight"] = torch.ones(c.head_dim)
        for name in ("gate_proj", "up_proj"):
            state[p + f"mlp.{name}.weight"] = random(c.intermediate_size, c.hidden_size)
        state[p + "mlp.down_proj.weight"] = random(c.hidden_size, c.intermediate_size)
        for name in ("input_layernorm", "post_attention_layernorm"):
            state[p + name + ".weight"] = torch.ones(c.hidden_size)
    return state


def _model(seed=20261205, **overrides):
    c = QuestraConfig.tiny(**overrides)
    return initialize_route_a_from_qwen3(make_synthetic_base(c, seed), c, boundary_token_ids=(1, 2, 3, 4), seed=seed)[0]


def _sequence(c, *, composite=False):
    if composite:
        seq = compile_autonomous_trajectory([[1, 2], [3, 4], [7, 8], [9, 10]], is_doc_end=True,
              insertions=[dict(after_unit_id=0, self_token_ids=[5, 6]),
                          dict(after_unit_id=1, self_token_ids=[11, 12], exit_kind="force_return_world")],
              external_loads=[ExternalLoad(1, [13, 14])])
    else:
        seq = compile_autonomous_trajectory([[1, 2], [3, 4]], is_doc_end=True,
              insertions=[dict(after_unit_id=0, self_token_ids=[5, 6])])
    return _remap(seq, c)


def _remap(seq, c):
    seq = copy.deepcopy(seq)
    ids = {151643: c.eos_token_id, 151669: c.to_self_token_id, 151670: c.to_world_token_id}
    for name in ("token_ids", "target_ids", "g_prev_id"):
        setattr(seq, name, [ids.get(y, y) for y in getattr(seq, name)])
    return seq


def _close(a, b, *, atol=2e-6, rtol=2e-5):
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    return float((a.detach().float() - b.detach().float()).abs().max()) if a.numel() else 0.0


def _gradients(loss, model, **kwargs):
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, allow_unused=True, **kwargs)
    return [torch.zeros_like(p) if g is None else g for p, g in zip(params, grads)]


@_acceptance_check(1)
def check_1_compilation_and_event_goldens(*, c01_lock_path=None, tokenizer_plain_path=None,
                                         golden_fixtures_dir=None, seed=20261205):
    from questra_data.golden_fixtures import build_golden_dataset, _read_rows
    from questra_data.plain_tokenizer import PlainTokenizer
    lock = json.loads(Path(c01_lock_path or DEFAULT_LOCK).read_text())
    plain = Path(tokenizer_plain_path or DEFAULT_PLAIN)
    expected = json.loads((Path(golden_fixtures_dir or DEFAULT_GOLDENS) / "expected_compilation.json").read_text())
    tokenizer = PlainTokenizer(plain)
    assert set(lock["t21_literal_token_ids"]) == {"<think>", "</think>", "<|endoftext|>", "<|to_self|>", "<|to_world|>", "<tool_call>", "<|im_start|>"}
    for literal, ids in lock["t21_literal_token_ids"].items():
        actual = tokenizer.encode_plain(literal)
        assert actual == ids and all(0 <= x < 151643 for x in actual), literal
    for literal in BOUNDARY_TOKENS:
        ids = tokenizer.encode_plain(literal)
        assert len(ids) > 1 and all(0 <= idx < 151643 for idx in ids), literal
    with tempfile.TemporaryDirectory() as directory:
        build_golden_dataset(directory, plain)
        docs = {r["window_id"]: r for r in _read_rows(Path(directory), "documents")}
        demos = {r["window_id"]: r for r in _read_rows(Path(directory), "demonstrations")}
        assert len(expected["windows"]) == 5
        for fixture in expected["windows"].values():
            wid = fixture["window_id"]
            seq = compile_cold_start_window(docs[wid], demos.get(wid))
            assert seq.to_contract_summary() == fixture["compilation"], wid
            validate_compiled_sequence(seq)
    # Handwritten event rows, independent of compiler-produced expected values.
    cases = [
        ([], False, [22], [11], [0], [1], [0, 1], [], [1], [0], []),
        ([], True, [22,151643], [11,22], [0,0], [1,2], [0,1], [], [1,2], [0,0], []),
        ([dict(after_unit_id=0,self_token_ids=[])], False,
         [151669,151670,22], [11,151669,11], [0,1,0], [1,2,3], [0,3], [], [1,1,1], [0,0,0], []),
        ([dict(after_unit_id=0,self_token_ids=[])], True,
         [151669,151670,22,151643], [11,151669,11,22], [0,1,0,0], [1,2,3,4], [0,3], [], [1,1,1,2], [0,0,0,0], []),
        ([dict(after_unit_id=0,self_token_ids=[33])], True,
         [151669,33,151670,22,151643], [11,151669,33,11,22], [0,1,1,0,0], [1,2,3,4,5], [0,4], [2], [1,1,1,1,2], [0,0,1,1,1], [1]),
        ([dict(after_unit_id=0,self_token_ids=[33],exit_kind="force_return_world")], True,
         [151669,33,22,151643], [11,151669,11,22], [0,1,0,0], [1,2,3,4], [0,3], [2], [1,1,1,2], [0,0,1,1], [1]),
    ]
    def assert_rows(s, targets, prev, modes, cuts, wb, sb, we, se, sw):
        assert s.target_ids == targets and s.g_prev_id == prev and s.mode == modes
        assert s.cut_clock == s.target_birth == cuts
        assert s.gdn_delta_tau == ([0] + [b-a for a,b in zip(cuts,cuts[1:])] if cuts else [])
        assert s.world_birth == wb and s.self_birth == sb
        assert s.g_world_end == we and s.g_self_end == se and s.self_world_end == sw
        assert s.world_pos == list(range(len(wb))) and s.self_pos == list(range(len(sb)))
        assert s.gw_rope_pos == [e-1 for e in we]
        assert s.gs_rope_pos == s.mod_self_index == [e-1 for e in se]
        assert s.sw_rope_pos == [e-1 for e in sw]
        validate_compiled_sequence(s)
    for ins, doc_end, *rows in cases:
        assert_rows(compile_autonomous_trajectory([[11],[22]], is_doc_end=doc_end, insertions=ins), *rows)
    external = compile_autonomous_trajectory([[10,11],[14]],is_doc_end=False,insertions=[],
                                            external_loads=[ExternalLoad(0,[12,13])])
    assert_rows(external, [11,14],[10,13],[0,0],[1,4],[0,1,2,3,4],[],[1,4],[0,0],[])
    return _ok(1,"Compilation and event goldens / T21",dict(windows=5,literals=len(set(lock["t21_literal_token_ids"]) | set(BOUNDARY_TOKENS)),event_cases=len(cases)+1))


@_acceptance_check(2)
def check_2_prefix_fork_consistency(*, seed=20261205):
    model = clone_with_open_gates(_model(seed), seed=seed+1)
    boundary = fork_boundary_decision(model, init_cut_state(model,1),3)
    shared_losses, replay_losses = [], []
    maximum = 0.0
    clocks = []
    for kind in ("none", "active", "empty", "forced"):
        state = boundary.no_self_state if kind == "none" else boundary.write_self_state
        incremental=[boundary.computed.g_hidden]
        def next_g(state):
            computed=compute_g(model,state)
            incremental.append(computed.g_hidden)
            return computed
        if kind in ("active", "forced"):
            for token in (5,6):
                state = commit_token(model, next_g(state), token, kind="self")
        if kind == "forced":
            state = apply_force_return_world(state)
        elif kind != "none":
            state = commit_token(model, next_g(state), model.config.to_world_token_id, kind="to_world")
        if kind != "none":
            state = commit_token(model, next_g(state), 3, kind="world")
        last = next_g(state)
        insertion = [] if kind == "none" else [dict(after_unit_id=0,
                         self_token_ids=[] if kind == "empty" else [5,6],
                         exit_kind="force_return_world" if kind == "forced" else "switch_to_world")]
        seq = _remap(compile_autonomous_trajectory([[1],[3,4]],is_doc_end=False,insertions=insertion),model.config)
        out = model.forward_sequence(seq,backend="reference")
        # GEMV (incremental) and GEMM (replay) can round differently in FP32.
        maximum = max(maximum,_close(torch.cat(incremental),out.g_hidden,atol=3e-5,rtol=3e-5))
        for a,b in zip(last.post_gdn_states,out.final_gdn_states):
            maximum=max(maximum,_close(a,b,atol=3e-5,rtol=3e-5))
        stats = model.compute_head_stats(out.g_hidden[:1],[3])
        _close(boundary.p_start,start_prob_from_stats(stats))
        _close(boundary.world_vdoc_nll,world_vdoc_nll(stats)[0])
        loss = world_vdoc_nll(model.compute_head_stats(last.g_hidden,[4]))[0]
        shared_losses.append(loss + boundary.world_vdoc_nll + boundary.p_start.sum())
        replay_losses.append(world_vdoc_nll(model.compute_head_stats(out.g_hidden[-1:],[4]))[0]
                              + world_vdoc_nll(stats)[0]+start_prob_from_stats(stats).sum())
        clocks.append(state.world_birth_clocks)
        assert state.world_birth_clocks == seq.world_birth[:-1]
    assert len({id(x) for x in clocks})==4
    snapshot = copy.deepcopy(clocks)
    clocks[0].append(999)
    assert clocks[1:] == snapshot[1:] and boundary.computed.world_birth_clocks==[0]
    ga,gb = _gradients(sum(shared_losses),model), _gradients(sum(replay_losses),model)
    gradient_error=max(_close(a,b,atol=2e-4,rtol=5e-4) for a,b in zip(ga,gb))
    return _ok(2,"Prefix fork replay",dict(branches=4,max_forward_error=maximum,max_gradient_error=gradient_error))


def _dense_head(values, targets, plain):
    h,e,s,ba,bb=values
    z=h@e.T
    a,b=h@s[0]+ba,h@s[1]+bb
    all_z=torch.cat((z,a[:,None],b[:,None]),-1)
    y=all_z[torch.arange(len(targets)),targets.clamp(min=0)]
    y=torch.where(targets==-100,torch.zeros_like(y),y)
    return z.logsumexp(-1),z[:,:plain].logsumexp(-1),y,a,b


@_acceptance_check(3)
def check_3_split_vocab_head_and_cap_zero_grad(*, seed=20261205):
    rng=torch.Generator().manual_seed(seed)
    xs=[(torch.randn(shape,generator=rng,dtype=torch.float64)*.2).requires_grad_()
        for shape in ((5,3),(7,3),(2,3),(),())]
    targets=torch.tensor([1,6,7,8,-100])
    upstream=[torch.randn(5,generator=rng,dtype=torch.float64) for _ in range(5)]
    stats=split_vocab_head_stats(*xs,targets,3,torch.float64,5)
    loss=sum((x*g).sum() for x,g in zip(stats,upstream))
    grads=torch.autograd.grad(loss,xs)
    def oracle(v):
        return sum((x*g).sum() for x,g in zip(_dense_head(v,targets,5),upstream))
    def actual_objective(v):
        return sum((x*g).sum() for x,g in zip(
            split_vocab_head_stats(*v,targets,3,torch.float64,5),upstream))
    fd_error=actual_fd_error=0.0
    for pi,x in enumerate(xs):
        numeric=torch.empty_like(x)
        for j in range(x.numel()):
            plus,minus=([z.detach().clone() for z in xs] for _ in range(2))
            plus[pi].reshape(-1)[j]+=1e-5
            minus[pi].reshape(-1)[j]-=1e-5
            numeric.reshape(-1)[j]=(oracle(plus)-oracle(minus))/(2e-5)
        fd_error=max(fd_error,_close(grads[pi],numeric,atol=2e-6,rtol=2e-5))
        # Actual outputs are FP32 by contract. A wider central difference
        # avoids mistaking output quantization for a broken backward.
        numeric_actual=torch.empty_like(x)
        for j in range(x.numel()):
            plus,minus=([z.detach().clone() for z in xs] for _ in range(2))
            plus[pi].reshape(-1)[j]+=.002
            minus[pi].reshape(-1)[j]-=.002
            numeric_actual.reshape(-1)[j]=(actual_objective(plus)-actual_objective(minus))/.004
        actual_fd_error=max(actual_fd_error,_close(grads[pi],numeric_actual,atol=5e-4,rtol=3e-3))
    # Independent plain partition stays finite when reserved legacy rows dominate.
    huge=[x.detach().float().clone() for x in xs]
    huge[0].fill_(1)
    huge[1][5:]=1e6
    stable=split_vocab_head_stats(*huge,targets,3,torch.float32,5)
    _close(stable[1],_dense_head(huge,targets,5)[1])
    assert torch.isfinite(stable[1]).all() and (stable[0]>1e6).all()
    # Physical full embedding size; reserve rows are present but excluded from stats.
    h=torch.randn(5,4,generator=rng,requires_grad=True)
    embedding=torch.randn(151936,4,generator=rng,requires_grad=True)
    switches=torch.randn(2,4,generator=rng,requires_grad=True)
    ba,bb=torch.tensor(.1,requires_grad=True),torch.tensor(-.2,requires_grad=True)
    values=[h,embedding[:151669],switches,ba,bb]
    y=torch.tensor([3,151650,151669,151670,-100])
    blocked=split_vocab_head_stats(*values,y,4096,torch.float32,151643)
    # FP64 dense reduction also avoids the long FP32 GEMM reduction error
    # when computing dh over 151669 vocabulary rows.
    dense=_dense_head([x.double() for x in values],y,151643)
    full_error=max(_close(a,b.float(),atol=4e-6) for a,b in zip(blocked,dense))
    ga=torch.autograd.grad(sum((a*g.float()).sum() for a,g in zip(blocked,upstream)),(h,embedding,switches,ba,bb),retain_graph=True)
    gb=torch.autograd.grad(sum((a*g.float()).sum() for a,g in zip(dense,upstream)),(h,embedding,switches,ba,bb))
    for a,b in zip(ga,gb):
        _close(a,b,atol=8e-6,rtol=5e-5)
    assert torch.count_nonzero(ga[1][151669:])==0
    # The tail has old Self and BOTH real switch tokens in the same window.
    c=QuestraConfig.tiny(num_hidden_layers=2,hidden_size=4,num_attention_heads=2,num_key_value_heads=1,
                        head_dim=2,intermediate_size=8,plain_vocab_size=151643,v_doc_size=151669,
                        reserved_size=265,head_chunk_size=4096)
    model=clone_with_open_gates(_model(seed,**{k:v for k,v in c.to_dict().items()
                                            if k not in ("version",)}),seed=seed+1)
    seq=_sequence(c)
    layout=compile_packed_window(seq, (WindowFork(len(seq.events)-1, (), False, None),), c)
    out=model.forward_packed(layout,backend="reference")
    last=out.g_hidden[-2:]
    stats=model.compute_head_stats(last,seq.target_ids[-2:])
    p=start_prob_from_stats(tuple(x[:1] for x in stats))
    n=layout.world.lengths[-1]
    score=BoundaryScores(out.world_nll[-n:].detach().sum().item(), (), 0., n)
    total,_,act=packed_window_objective(layout, out, [score])
    assert act.item()==0 and seq.self_token_ids and c.to_self_token_id in seq.g_prev_id
    assert c.to_world_token_id in seq.token_ids and c.to_world_token_id in seq.target_ids
    assert c.to_world_token_id not in seq.g_prev_id
    bias_grads=torch.autograd.grad(total,(model.b_to_self,model.b_to_world),
                                   retain_graph=True,materialize_grads=True)
    assert [x.item() for x in bias_grads]==[0.0,0.0]
    input_grad=torch.autograd.grad(total,model.vocab_switch,retain_graph=True)[0]
    assert input_grad.norm()>0
    # Deliberately wrong: ignore_index cannot remove switches from the denominator.
    logits=torch.cat((model.compute_vdoc_logits(last),stats[3][:,None],stats[4][:,None]),-1)
    wrong_softmax=F.cross_entropy(logits,model.ints(seq.target_ids[-2:]),ignore_index=-100)
    wrong_exit=total-torch.log1p(-p).sum()
    wrong=[float(torch.autograd.grad(z,model.b_to_self,retain_graph=True)[0])
           for z in (wrong_softmax,wrong_exit)]
    assert all(math.isfinite(x) and x!=0 for x in wrong)
    return _ok(3,"Split vocabulary joint backward and capped tail",dict(
        fp64_finite_difference_max_error=fd_error,actual_head_finite_difference_max_error=actual_fd_error,
        full_vocab_forward_error=full_error,
        physical_vocab_size=151936,v_doc_size=151669,plain_vocab_size=151643,
        cap_bias_gradients=[x.item() for x in bias_grads],historical_switch_input_grad_norm=float(input_grad.norm()),
        wrong_loss_b_to_self_gradients=wrong))


def _gpu_result(identifier, name, available, callback):
    if not torch.cuda.is_available():
        return CheckResult(identifier,name,False,"skipped_no_cuda",details=["CUDA is unavailable; no GPU kernel was executed."]).to_dict()
    if not available:
        return CheckResult(identifier,name,False,"failed",details=["CUDA exists but the required optional backend is not installed."]).to_dict()
    try:
        return CheckResult(identifier,name,True,metrics=callback()).to_dict()
    except Exception as exc:
        return CheckResult(identifier,name,False,"failed",
                           details=[f"{type(exc).__name__}: {exc}",traceback.format_exc()]).to_dict()


def _attention_oracle(q,k,v,qc,kc,end,bias):
    rows=[]
    for i in range(len(q)):
        heads=[]
        for h in range(q.shape[1]):
            kh=h//(q.shape[1]//k.shape[1])
            n=int(end[i])
            if not n:
                heads.append(q[i,h]*0+(k.sum()+v.sum()+bias.sum())*0)
            else:
                bins=[distance_to_bucket_int(int(qc[i]-kc[j])) for j in range(n)]
                scores=(k[:n,kh].float()@q[i,h].float())*q.shape[-1]**-.5+bias[h,bins]
                heads.append(scores.softmax(0)@v[:n,kh].float())
        rows.append(torch.stack(heads))
    return torch.stack(rows)


@_acceptance_check(4)
def check_4_event_bias_attention(*, seed=20261205):
    rng=torch.Generator().manual_seed(seed)
    q=torch.randn(9,4,6,generator=rng,requires_grad=True)
    k=torch.randn(8,2,6,generator=rng,requires_grad=True)
    v=torch.randn(8,2,6,generator=rng,requires_grad=True)
    bias=(torch.sin(torch.arange(240).reshape(4,60))*.3).requires_grad_()
    qc=torch.tensor([0,1,7,8,9,10,55108,55109,60000])
    kc=torch.arange(8)
    end=torch.tensor([0,2,3,4,5,6,7,8,8])
    args=(q,k,v,qc,kc,end,bias)
    out=event_bias_attention(*args,backend="reference")
    oracle=_attention_oracle(*args)
    err=_close(out,oracle)
    weights=torch.randn(out.shape,generator=rng)
    grads=torch.autograd.grad(out,(q,k,v,bias),weights,retain_graph=True)
    expected=torch.autograd.grad(oracle,(q,k,v,bias),weights)
    for a,b in zip(grads,expected):
        _close(a,b)
    assert out[0].count_nonzero()==grads[0][0].count_nonzero()==0
    _close(grads[3].sum(-1),torch.zeros(4),atol=2e-6,rtol=0)
    reachable=set(distance_to_bucket_int(int(qc[i]-kc[j])) for i in range(len(qc)) for j in range(int(end[i])))
    assert grads[3][:,[i for i in range(60) if i not in reachable]].count_nonzero()==0
    summed_k,summed_v=torch.zeros_like(k),torch.zeros_like(v)
    for h in range(4):
        one=event_bias_attention(q[:,h:h+1],k[:,h//2:h//2+1],v[:,h//2:h//2+1],qc,kc,end,bias[h:h+1])
        dk,dv=torch.autograd.grad(one,(k,v),weights[:,h:h+1])
        summed_k+=dk; summed_v+=dv
    _close(summed_k,grads[1]); _close(summed_v,grads[2])
    for ends in (end,torch.zeros_like(end)):
        empty=event_bias_attention(q,k,v,qc,kc,ends,bias)
        loss=empty[0].sum() if bool(ends.any()) else empty.sum()
        assert all(g.count_nonzero()==0 and torch.isfinite(g).all()
                   for g in torch.autograd.grad(loss,(q,k,v,bias)))
    # Use >1 key with different values so each distance-edge bias matters.
    edge_clock=torch.tensor([0,1,7,8,9,10,55108,55109])
    _close(distance_to_bucket_tensor(edge_clock).long(),torch.tensor([distance_to_bucket_int(int(x)) for x in edge_clock]))
    # Whole model isolation / causality uses genuinely open paths and nonconstant biases.
    model=clone_with_open_gates(_model(seed),seed=seed+1)
    with torch.no_grad():
        for name,p in model.named_parameters():
            if name.endswith("event_bias"):
                p.copy_(torch.sin(torch.arange(p.numel()).reshape(p.shape))*.2)
    seq=_sequence(model.config)
    modified=_remap(compile_autonomous_trajectory([[1,2],[3,4]],is_doc_end=True,
        insertions=[dict(after_unit_id=0,self_token_ids=[7,8])]),model.config)
    original=model.forward_sequence(seq,return_layer_hiddens=True,backend="reference")
    changed=model.forward_sequence(modified,return_layer_hiddens=True,backend="reference")
    for a,b in zip(original.world_kv,changed.world_kv):
        for x,y in zip(a,b):
            _close(x,y,atol=0,rtol=0)
    early=sum(c<=seq.self_birth[0] for c in seq.cut_clock)
    _close(original.g_hidden[:early],changed.g_hidden[:early],atol=0,rtol=0)
    future=_remap(compile_autonomous_trajectory([[1,2],[3,10]],is_doc_end=True,
        insertions=[dict(after_unit_id=0,self_token_ids=[5,9])]),model.config)
    changed=model.forward_sequence(future,return_layer_hiddens=True,backend="reference")
    cutoff=min(seq.world_birth[-1],seq.self_birth[-1])
    n=sum(c<=cutoff for c in seq.cut_clock)
    _close(original.g_hidden[:n],changed.g_hidden[:n],atol=0,rtol=0)
    _close(original.self_top_h[:1],changed.self_top_h[:1],atol=0,rtol=0)
    # Static validation does not count as a successful T12 CUDA run.
    from questra_core.ops import event_bias_attn_triton as triton_module
    tree=ast.parse(Path(triton_module.__file__).read_text())
    funcs={n.name:n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
    assert {"_distance_bucket","_forward","_backward_q","_backward_kv","_backward_bias"}<=funcs.keys()
    assert [a.arg for a in funcs["triton_event_bias_attention"].args.args]==["q","k","v","qc","kc","end","starts","bias","scale"]
    assert (triton_module.NUM_BUCKETS,triton_module.SATURATION_DISTANCE)==(60,55109)
    assert (triton_module.BUCKET_C1,triton_module.BUCKET_C2,triton_module.BUCKET_C3)==(1.1892071962356567,1.4142136573791504,1.6817928552627563)
    def cuda():
        cq,ck,cv,cb=[x.detach().cuda().requires_grad_() for x in (q,k,v,bias)]
        errors=[]
        for ends,table in ((end,cb),(torch.zeros_like(end),cb),(end,None)):
            a=(cq,ck,cv,qc.cuda(),kc.cuda(),ends.cuda(),table)
            fast,ref=(event_bias_attention(*a,backend=b) for b in ("fast","reference"))
            errors.append(_close(fast,ref,atol=3e-5,rtol=3e-5))
            ps=(cq,ck,cv,cb) if table is not None else (cq,ck,cv)
            fg=torch.autograd.grad(fast,ps,weights.cuda())
            rg=torch.autograd.grad(ref,ps,weights.cuda())
            errors.extend(_close(x,y,atol=4e-5,rtol=4e-4) for x,y in zip(fg,rg))
        return dict(max_error=max(errors))
    gpu=_gpu_result("T12_attn_cuda","Triton forward/backward",importlib.util.find_spec("triton") is not None,cuda)
    result=_ok(4,"Event bias attention / T01-T04 T08 T12",dict(max_oracle_error=err,reachable_buckets=sorted(reachable),triton_static_checked=True),[gpu])
    if gpu["status"]=="failed": result.passed=False; result.status="failed"
    return result


def _gdn_inputs(t, rng, *, h=16, kv=8, k=3, v=5):
    return [x.requires_grad_() for x in (
        torch.randn(t,h,k,generator=rng)*.3,
        torch.randn(t,kv,k,generator=rng)*.3,
        torch.randn(t,kv,v,generator=rng)*.3,
        -torch.rand(t,h,generator=rng)*.1-.01,
        torch.rand(t,h,generator=rng)*.5+.1,
        torch.randn(h,v,k,generator=rng)*.2)]


@_acceptance_check(5)
def check_5_gdn(*, seed=20261205):
    rng=torch.Generator().manual_seed(seed)
    xs=_gdn_inputs(1,rng)
    q,k,v,g,eta,state=xs
    qn=q[0].float()/torch.sqrt(q[0].float().square().sum(-1,keepdim=True)+1e-6)
    kn=k[0].float()/torch.sqrt(k[0].float().square().sum(-1,keepdim=True)+1e-6)
    kn=kn.repeat_interleave(2,0)
    ve=v[0].repeat_interleave(2,0)
    decayed=g[0].exp()[:,None,None]*state
    erase=torch.eye(3)[None]-eta[0,:,None,None]*kn[:,:,None]*kn[:,None,:]
    expected=decayed@erase+eta[0,:,None,None]*ve[:,:,None]*kn[:,None,:]
    out,final=gdn(*xs[:5],initial_state=state,backend="reference")
    _close(final,expected)
    _close(out[0],(expected@qn[:,:,None]).squeeze(-1))
    max_error=0.0
    for t in (63,64,65):
        for terminal_only in (False,True):
            xs=_gdn_inputs(t,rng)
            cut=32 if t<=64 else 64
            out,final=gdn(*xs[:5],initial_state=xs[5],backend="reference")
            chunk,cf=gdn(*xs[:5],initial_state=xs[5],backend="reference_chunk",chunk_size=64)
            _,middle=gdn(*(x[:cut] for x in xs[:5]),initial_state=xs[5],backend="reference")
            late,sf=gdn(*(x[cut:] for x in xs[:5]),initial_state=middle,backend="reference_chunk")
            _close(chunk,out,atol=0,rtol=0); _close(cf,final,atol=0,rtol=0)
            _close(late,out[cut:],atol=0,rtol=0); _close(sf,final,atol=0,rtol=0)
            losses=[z.square().sum() for z in ((final,cf,sf) if terminal_only else (out[cut:],chunk[cut:],late))]
            gs=[torch.autograd.grad(loss,xs,allow_unused=True) for loss in losses]
            gs=[[torch.zeros_like(x) if a is None else a for x,a in zip(xs,row)] for row in gs]
            for a,b,c in zip(*gs):
                max_error=max(max_error,_close(a,b,atol=0,rtol=0),_close(a,c,atol=0,rtol=0))
            assert gs[0][0][:cut].count_nonzero()==0
            assert all(z[:cut].count_nonzero()>0 for z in gs[0][1:5])
            assert gs[0][5].count_nonzero()>0
    xs=_gdn_inputs(4,rng)
    out,final=gdn(*xs[:5],initial_state=xs[5])
    grads=torch.autograd.grad(out.square().sum()+final.square().sum(),xs)
    q,k,v,g,beta,state=xs
    ke=k.detach().repeat_interleave(2,1).requires_grad_()
    ve=v.detach().repeat_interleave(2,1).requires_grad_()
    ref,rf=gdn(q,ke,ve,g,beta,initial_state=state)
    dk,dv=torch.autograd.grad(ref.square().sum()+rf.square().sum(),(ke,ve))
    _close(grads[1],dk.reshape(4,8,2,3).sum(2))
    _close(grads[2],dv.reshape(4,8,2,5).sum(2))
    def cuda():
        vals=[x.detach().cuda().bfloat16().requires_grad_() for x in _gdn_inputs(65,rng,k=16,v=32)]
        ref,rf=gdn(*vals[:5],initial_state=vals[5],backend="reference")
        fast,ff=gdn(*vals[:5],initial_state=vals[5],backend="fast")
        errors=[_close(fast.float(),ref,atol=.04,rtol=.08),_close(ff,rf,atol=.04,rtol=.08)]
        fg=torch.autograd.grad(fast.float().square().sum()+ff.square().sum(),vals)
        rg=torch.autograd.grad(ref.square().sum()+rf.square().sum(),vals)
        errors.extend(_close(a,b,atol=.08,rtol=.12) for a,b in zip(fg,rg))
        return dict(max_error=max(errors),sequence_length=65,compute_dtype="bfloat16")
    gpu=_gpu_result("T12_gdn_cuda","FLA forward/backward",importlib.util.find_spec("fla") is not None,cuda)
    result=_ok(5,"GDN update, grouped heads and cross-segment gradients / T05 T06 T12",
               dict(chunk_lengths=[63,64,65],late_loss_variants=["output","final_state"],
                    max_split_gradient_error=max_error,query_heads=16,kv_heads=8,key_dim=3,value_dim=5),[gpu])
    if gpu["status"]=="failed": result.passed=False; result.status="failed"
    return result


def compare_zero_step(model, base_state_dict, *, backend="reference"):
    """T11: strict FP32, BF16 structure, and independent HF eager rounding evidence."""
    original=model.config.compute_dtype
    modules=[(module,module.compute_dtype) for module in model.modules() if hasattr(module,"compute_dtype")]
    # Only backbone/compute projections change: gate/condition projections stay FP32.
    compute_modules=[module for name,module in model.named_modules()
                     if hasattr(module,"compute_dtype") and not any(
                         s in name for s in ("mod.","eta_proj","rho_proj","out_gate_"))]
    results={}
    failures=[]
    try:
        for dtype_name in ("float32","bfloat16"):
            dtype=getattr(torch,dtype_name)
            model.config.compute_dtype=dtype_name
            for module in compute_modules: module.compute_dtype=dtype
            seq=_remap(compile_autonomous_trajectory([[1,2,3,4]],is_doc_end=True,insertions=[]),model.config)
            inserted=_sequence(model.config)
            world_rows=[t for t,mode in enumerate(inserted.mode) if mode==OutputMode.WORLD]
            ref_rows=[inserted.g_world_end[t]-1 for t in world_rows]
            assert inserted.world_token_ids==seq.world_token_ids
            assert [inserted.g_prev_id[t] for t in world_rows]==[inserted.world_token_ids[i] for i in ref_rows]
            with torch.no_grad():
                actual=model.forward_sequence(seq,backend=backend,return_layer_hiddens=True)
                assert len(actual.layer_hiddens["g"])==model.config.num_hidden_layers+1
                assert all(x.dtype==dtype for group in actual.layer_hiddens.values() for x in group)
                assert actual.g_hidden.dtype==dtype
                logits=model.compute_vdoc_logits(actual.g_hidden)
                log_probs=logits.log_softmax(-1)
                targets=model.ints(seq.target_ids)
                ce=F.cross_entropy(logits,targets)
                assert all(torch.isfinite(t).all() for t in (*actual.layer_hiddens["g"], logits, log_probs, ce))

                with_self=model.forward_sequence(inserted,backend=backend,return_layer_hiddens=True)
                world_hiddens=[h[world_rows] for h in with_self.layer_hiddens["g"]]
                world_logits=model.compute_vdoc_logits(with_self.g_hidden[world_rows])
                world_targets=model.ints([inserted.target_ids[t] for t in world_rows])

                def measure(hiddens, ref_logits, *, got_hiddens=actual.layer_hiddens["g"],
                            got_logits=logits, target_ids=targets):
                    assert len(hiddens)==len(got_hiddens)
                    assert all(torch.isfinite(t).all() for t in (*hiddens,ref_logits))
                    errors=[float((a.float()-b.float()).abs().max())
                            for a,b in zip(got_hiddens,hiddens)]
                    got_log_probs=got_logits.log_softmax(-1)
                    # A WORLD cut can predict entry into Self, outside V_doc.
                    ignore=model.config.to_self_token_id
                    measured=dict(layer_hidden_max_abs=max(errors),
                        vdoc_logits_max_abs=float((got_logits-ref_logits).abs().max()),
                        vdoc_log_probs_max_abs=float((got_log_probs-ref_logits.log_softmax(-1)).abs().max()),
                        vdoc_probs_max_abs=float((got_log_probs.exp()-ref_logits.softmax(-1)).abs().max()),
                        vdoc_ce_abs_diff=float((F.cross_entropy(got_logits,target_ids,ignore_index=ignore)
                                               -F.cross_entropy(ref_logits,target_ids,ignore_index=ignore)).abs()))
                    return dict(layer_hidden_max_errors=errors,measured=measured,
                                ref_hidden_max_abs=max(float(t.float().abs().max()) for t in hiddens),
                                ref_logits_max_abs=float(ref_logits.abs().max()))

                core_reference=None
                if backend=="fast":
                    core=model.forward_sequence(seq,backend="reference",return_layer_hiddens=True)
                    core_reference=measure(core.layer_hiddens["g"],model.compute_vdoc_logits(core.g_hidden))
                variants=(("float32",False),) if dtype==torch.float32 else (("same_arithmetic",True),("hf_eager",False))
                evidence={}
                for name,attention_accum_fp32 in variants:
                    reference=ReferenceQwen3ForCausalLM(base_state_dict,model.config,compute_dtype=dtype,
                                                       attention_accum_fp32=attention_accum_fp32).to(model.device)
                    expected=reference(seq.world_token_ids)
                    values=measure(expected.layer_hiddens,expected.vdoc_logits)
                    inserted_values=measure([h[ref_rows] for h in expected.layer_hiddens],
                        expected.vdoc_logits[ref_rows],got_hiddens=world_hiddens,
                        got_logits=world_logits,target_ids=world_targets)
                    # The strict same-arithmetic comparison catches structural drift.
                    # Fast Triton FP32 kernels use online exp2(score * LOG2E) softmax
                    # (at 28-layer hidden scale ~1.3e4, 1 FP32 ULP is ~1e-3), so FP32
                    # fast backend bounds use 1e-4 relative scaling with a 1e-4 floor.
                    # HF eager and fused BF16 kernels additionally round intermediate
                    # GEMMs: allow 2% of reference scale on hidden states, raw logits,
                    # and additive log-probabilities (log p_v = z_v - log Z), while
                    # probability and CE bounds stay scale-free at 0.05.
                    strict=backend=="reference" and (dtype==torch.float32 or name=="same_arithmetic")
                    if strict:
                        limits=dict.fromkeys(values["measured"],1e-5)
                    elif dtype==torch.float32:
                        fp32_logit_bound=max(1e-4,1e-4*values["ref_logits_max_abs"])
                        limits=dict(layer_hidden_max_abs=max(1e-4,1e-4*values["ref_hidden_max_abs"]),
                                    vdoc_logits_max_abs=fp32_logit_bound,
                                    vdoc_log_probs_max_abs=fp32_logit_bound,
                                    vdoc_probs_max_abs=1e-4,
                                    vdoc_ce_abs_diff=1e-4)
                    else:
                        logit_bound=max(.15,.02*values["ref_logits_max_abs"])
                        limits=dict(layer_hidden_max_abs=max(.05,.02*values["ref_hidden_max_abs"]),
                                    vdoc_logits_max_abs=logit_bound,
                                    vdoc_log_probs_max_abs=logit_bound,
                                    vdoc_probs_max_abs=.05,
                                    vdoc_ce_abs_diff=.05)
                    label=dtype_name if dtype==torch.float32 else f"bfloat16_{name}"
                    def validate(measured, comparison):
                        failed=[f"{label} {backend} {comparison} {metric}: {measured[metric]} > {limit}"
                                for metric,limit in limits.items() if not measured[metric]<=limit]
                        failures.extend(failed)
                        return not failed
                    passed=validate(values["measured"],"independent_reference")
                    inserted_passed=validate(inserted_values["measured"],"world_rows_after_self_insertion")
                    core_values=None
                    if core_reference is not None:
                        core_values=dict(core_reference,thresholds=limits,
                                         passed=validate(core_reference["measured"],"core_reference"))
                        passed=passed and core_values["passed"]
                    evidence[name]=dict(values,thresholds=limits,passed=passed and inserted_passed,
                        self_insertion_world_rows=dict(inserted_values,world_rope_positions=ref_rows,
                                                       passed=inserted_passed),
                        raw_vdoc_logits_max_error=values["measured"]["vdoc_logits_max_abs"],
                        vdoc_log_probs_max_error=values["measured"]["vdoc_log_probs_max_abs"],
                        vdoc_ce_error=values["measured"]["vdoc_ce_abs_diff"],
                        residual_dtype=str(actual.g_hidden.dtype),backend=backend,
                        core_reference=core_values,
                        core_reference_errors=core_values["measured"] if core_values is not None else None,
                        v_doc_size=model.config.v_doc_size)
                    del reference,expected
                # Legacy BF16 convenience fields continue to describe the HF comparison.
                results[dtype_name]=(evidence["float32"] if dtype==torch.float32 else
                                     dict(evidence["hf_eager"],**evidence,
                                          passed=all(v["passed"] for v in evidence.values())))
    finally:
        model.config.compute_dtype=original
        for module,dtype in modules: module.compute_dtype=dtype
    assert not failures, "; ".join(failures)+"; evidence="+json.dumps(results)
    return results


@_acceptance_check(6)
def check_6_zero_step_equiv_and_open_gate_grad(*, model=None, base_state_dict=None, boundary_token_ids=None, seed=20261205):
    if model is None:
        config=QuestraConfig.tiny(num_attention_heads=16,num_key_value_heads=8)
        base_state_dict=make_synthetic_base(config,seed)
        boundary_token_ids = (1, 2, 3, 4)
        model,_=initialize_route_a_from_qwen3(base_state_dict,config,boundary_token_ids=boundary_token_ids,seed=seed)
    if base_state_dict is None:
        raise ValueError("T11 requires independent HF base_state_dict")
    hash_before=model_state_sha256(model)
    equivalence=compare_zero_step(model,base_state_dict)
    def fast_equivalence():
        orig=model.device
        try:
            model.cuda()
            return dict(equivalence=compare_zero_step(model,base_state_dict,backend="fast"),
                        attn_backend="fast",gdn_backend="fast")
        finally:
            model.to(orig)
    fast=_gpu_result("T11_fast_backend","Production whole-model zero-step equivalence",
                     all(importlib.util.find_spec(name) is not None for name in ("triton","fla")),
                     fast_equivalence)
    c=model.config
    assert not model.vocab_reserved.requires_grad
    assert [n for n,_ in model.named_parameters() if "self_mod_norm" in n]==["self_mod_norm.weight"]
    assert model.layers[-1].ss_event_bias is model.layers[-1].sw_event_bias is None
    assert all(getattr(model.layers[-1],"sw_"+n) is None for n in ("q_a","q_b","o_a","o_b","gate_w","gate_b"))
    boundary_rows = base_state_dict["model.embed_tokens.weight"][list(boundary_token_ids)]
    expected_norm = boundary_rows.float().norm(dim=-1).quantile(0.5)
    _close(model.vocab_switch.norm(dim=-1), expected_norm.expand(2), atol=2e-6)
    norm_product=model.vocab_switch[0].norm()*model.vocab_switch[1].norm()
    assert abs(float((model.vocab_switch[0].dot(model.vocab_switch[1])/norm_product).detach()))<1e-5
    for layer in model.layers:
        rho=(-layer.gdn.A_log.exp()*F.softplus(layer.gdn.rho_proj.bias)).exp()
        assert rho.min()>=.90-1e-7 and rho.max()<=.995+1e-7
        rates=-rho.double().log()
        _close((rates[1:]/rates[:-1]).float(),(rates[1]/rates[0]).float().expand(len(rates)-1),atol=3e-5,rtol=3e-5)
        for name in ("q_proj","k_proj","v_proj"):
            assert getattr(layer.gdn,name).weight.data_ptr()!=getattr(layer,name).weight.data_ptr()
    # Instantiate exact production shapes without allocating 28-layer FP32 weights.
    with torch.device("meta"):
        topology=QuestraModel(QuestraConfig())
    assert len(topology.layers)==28 and topology.layers[-1].ss_event_bias is topology.layers[-1].sw_q_a is None
    assert topology.layers[-1].k_proj.weight.shape==(1024,2048)
    assert topology.layers[-1].v_proj.weight.shape==(1024,2048)
    del topology
    # Only a CPU rehearsal may substitute reduced shapes for the full-base probe.
    full_cuda=c.hidden_size>128 and torch.cuda.is_available()
    probe_original=model if c.hidden_size<=128 or full_cuda else _model(seed,num_attention_heads=16,num_key_value_heads=8)
    probe_hash=model_state_sha256(probe_original)
    probe=clone_with_open_gates(probe_original,seed=seed+1)
    for a,b in zip(probe.parameters(),probe_original.parameters()):
        assert a.untyped_storage().data_ptr()!=b.untyped_storage().data_ptr()
    probe_backend="reference"
    if full_cuda:
        assert model.device.type=="cpu"
        probe.to("cuda:0")
        if all(importlib.util.find_spec(name) is not None for name in ("triton","fla")):
            probe_backend="fast"
    probe_details=dict(gradient_probe_layers=probe.config.num_hidden_layers,
        gradient_probe_hidden_size=probe.config.hidden_size,gradient_probe_device=str(probe.device),
        gradient_probe_backend=probe_backend)
    seq=_sequence(probe.config,composite=True)
    out=probe.forward_sequence(seq,backend=probe_backend)
    stats=probe.compute_head_stats(out.g_hidden,seq.target_ids)
    wm=probe.ints([x==LossDomain.WORLD_VDOC for x in seq.target_loss_domain]).bool()
    sm=probe.ints([x==LossDomain.SELF_VSELF for x in seq.target_loss_domain]).bool()
    loss=world_vdoc_nll(stats,wm)[0]+self_vself_nll(stats,sm)[0]+start_prob_from_stats(stats)[wm].sum()
    loss.backward()
    # Every new tensor must receive a finite, nonzero gradient; individual bias
    # bucket entries are checked only in the reachable, nonconstant subspace.
    backbone=("q_proj.","k_proj.","v_proj.","o_proj.","q_norm.","k_norm.",
              "gate_proj.","up_proj.","down_proj.","input_layernorm.","post_attention_layernorm.")
    checked={}
    def reachable(qc,kc,ends):
        return sorted({distance_to_bucket_int(q-kc[j]) for q,end in zip(qc,ends) for j in range(end)})
    event_reachable={
        "gw":reachable(seq.cut_clock,seq.world_birth,seq.g_world_end),
        "gs":reachable(seq.cut_clock,seq.self_birth,seq.g_self_end),
        "sw":reachable(seq.self_birth,seq.world_birth,seq.self_world_end),
        "ss":reachable(seq.self_birth,seq.self_birth,list(range(1,len(seq.self_birth)+1))),
    }
    kappa_buckets=sorted({distance_to_bucket_int(int(x)) for x in seq.gdn_delta_tau[1:]})
    assert any(x>1 for x in seq.gdn_delta_tau)
    for name,p in probe.named_parameters():
        assert torch.isfinite(p).all(),name
        if not p.requires_grad: continue
        is_backbone=name in ("vocab_legacy","final_norm.weight") or (
            name.startswith("layers.") and name.split(".",2)[2].startswith(backbone))
        if p.grad is not None: assert torch.isfinite(p.grad).all(),name
        if not is_backbone:
            assert p.grad is not None and p.grad.float().norm()>0,f"new parameter has no gradient: {name}"
            checked[name]=float(p.grad.float().norm())
            if name.endswith("kappa"):
                assert all(p.grad[:,b].norm()>0 for b in kappa_buckets),(name,kappa_buckets)
                assert p.grad[:,[b for b in range(60) if b not in kappa_buckets]].count_nonzero()==0
            if name.endswith("event_bias"):
                path=name.split(".")[-1].split("_")[0]
                accessible=event_reachable[path]
                assert len(accessible)>=2 and p.grad[:,accessible].norm()>0
                assert p.grad[:,[b for b in range(60) if b not in accessible]].count_nonzero()==0
                _close(p.grad.sum(-1),torch.zeros(p.shape[0],device=p.device),
                       atol=max(1e-4,1e-3*float(p.grad.detach().float().abs().max())),rtol=0)
    assert model_state_sha256(probe_original)==probe_hash
    del probe, out, stats, loss, p, a, b
    if full_cuda:
        torch.cuda.empty_cache()
    audit={}
    bias_requires_grad=model.b_to_self.requires_grad
    for stage,count in (("cold_start",18),("autonomous",19)):
        groups=build_optimizer_param_groups(model,stage)
        report=audit_param_groups(model,groups,stage)
        assert report["active_group_count"]==count
        assert "vocab_reserved" in report["excluded_parameters"]
        for group in groups:
            if group["name"] in ("backbone_linear","backbone_norm","vocab_legacy"):
                assert group["lr"]==5e-6
            if group["name"]=="gdn_gate_decay":
                assert group["weight_decay"]==0
                assert any(n.endswith("A_log") for n in group["param_names"])
        audit[stage]=dict(active_groups=count,unclassified=report["unclassified_parameters"])
    model.b_to_self.requires_grad_(bias_requires_grad)
    assert model_state_sha256(model)==hash_before
    result=_ok(6,"Zero-step T11, open-gate T14/T15 and T18 groups",dict(
        equivalence=equivalence,production_structure_layers=28,new_parameter_gradient_norms=checked,
        kappa_visited_nonzero_buckets=kappa_buckets,event_bias_reachable_buckets=event_reachable,
        param_groups=audit,original_hash=hash_before,
        original_unchanged=True,**probe_details),[fast,dict(id="T14_T15_gradient_probe",status="passed",passed=True,**probe_details)])
    if fast["status"]=="failed": result.passed=False; result.status="failed"
    return result


@_acceptance_check(7)
def check_7_bundle_roundtrip_and_integrity(*, tokenizer_plain_path=None, seed=20261205):
    import shutil
    model=clone_with_open_gates(_model(seed),seed=seed+1)
    seq=_sequence(model.config)
    with torch.no_grad():
        original_cell=float(model.vocab_legacy[1,0])
        bf16=torch.tensor(original_cell,dtype=torch.bfloat16)
        bf16_ulp=float(torch.nextafter(bf16,torch.tensor(float("inf"),dtype=torch.bfloat16)).float()-bf16.float())
        assert abs(bf16_ulp)>1e-7
        model.vocab_legacy[1,0].add_(1e-7)
        perturbed=model.vocab_legacy[1,0].clone()
        assert float(perturbed)!=original_cell
        assert torch.equal(perturbed.bfloat16(),bf16)
        model.b_to_self.fill_(.1234567)
        model.b_to_world.fill_(-.2345678)
    expected_hash=model_state_sha256(model)
    params=[p for p in model.parameters() if p.requires_grad]
    a=model.forward_sequence(seq,capture_observables=False,backend="reference")
    b=model.forward_sequence(seq,capture_observables=True,backend="reference")
    _close(a.g_hidden,b.g_hidden,atol=0,rtol=0)
    for x,y in zip(a.final_gdn_states,b.final_gdn_states): _close(x,y,atol=0,rtol=0)
    assert a.observables is None and b.observables is not None
    assert not b.observables["g_rms"].requires_grad
    def objective(out):
        return out.g_hidden[:,0].sum()+sum(t.square().sum() for t in out.final_gdn_states)
    ga=torch.autograd.grad(objective(a),params,allow_unused=True)
    gb=torch.autograd.grad(objective(b),params,allow_unused=True)
    for x,y in zip(ga,gb):
        assert (x is None and y is None) or (x is not None and y is not None and torch.equal(x,y))
    counts=[]
    rejected=[]
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        for label,shard in (("single",None),("sharded",8192)):
            directory=root/label
            manifest=save_model_bundle(directory,model,
                param_group_map=bundle_param_group_map(model),base_metadata={"test":"synthetic"},
                init_metadata={"seed":seed},tokenizer_plain_path=tokenizer_plain_path or DEFAULT_PLAIN,
                max_shard_bytes=shard,attn_backend="reference",gdn_backend="reference")
            loaded,_=load_model_bundle(directory)
            assert model_state_sha256(loaded)==expected_hash
            assert torch.equal(loaded.vocab_legacy[1,0],perturbed)
            for name,value in model.state_dict().items():
                assert value.dtype==torch.float32 and torch.equal(value,loaded.state_dict()[name]),name
            assert json.loads((directory/"numerics.json").read_text())==build_numerics_spec(
                model.config,attn_backend="reference",gdn_backend="reference")
            roundtrip=loaded.forward_sequence(seq,backend="reference")
            _close(roundtrip.g_hidden,a.g_hidden,atol=0,rtol=0)
            for x,y in zip(roundtrip.final_gdn_states,a.final_gdn_states): _close(x,y,atol=0,rtol=0)
            counts.append(len(manifest["weights_files"]))
        assert counts[0]==1 and counts[1]>1
        for corruption in ("missing_manifest","weight_byte","config_byte","version"):
            damaged=root/corruption
            shutil.copytree(root/"single",damaged)
            if corruption=="missing_manifest": (damaged/"manifest.json").unlink()
            elif corruption=="version":
                path=damaged/"manifest.json"
                data=json.loads(path.read_text()); data["bundle_format_version"]="unsupported"
                path.write_text(json.dumps(data))
            else:
                path=damaged/("config.json" if corruption=="config_byte" else "weights/model.safetensors")
                data=bytearray(path.read_bytes()); data[-1]^=1; path.write_bytes(data)
            try:
                load_model_bundle(damaged)
            except BundleIntegrityError:
                rejected.append(corruption)
            else:
                raise AssertionError(f"bundle accepted corruption: {corruption}")
    return _ok(7,"Bundle FP32 roundtrip, observables and integrity / T16 T17 T19",dict(
        shard_counts=counts,requested_fp32_perturbation=1e-7,
        represented_fp32_perturbation=float(perturbed)-original_cell,old_cell_bf16_ulp=abs(bf16_ulp),
        hash=expected_hash,corruptions_rejected=rejected,observables_bitwise_invariant=True))


def run_c02_suite(*, mode="local-smoke", base_dir=None, c01_lock_path=None,
                  tokenizer_plain_path=None, golden_fixtures_dir=None, output_bundle_dir=None,
                  output_report_path=None, seed=20261205, allow_cpu_dry_run=False):
    if mode not in ("local-smoke","full-base"):
        raise ValueError("mode must be local-smoke or full-base")
    report=dict(schema_version="1.0",suite="C02",mode=mode,seed=seed,
                environment=dict(torch_version=torch.__version__,cuda_available=torch.cuda.is_available()),
                passed=False,checks=[],base_verification=None,bundle=None,
                cloud_gpu_verified=False,eligible_for_starting_point_2=False,
                allow_cpu_dry_run=allow_cpu_dry_run,starting_point=None)
    thread_count=torch.get_num_threads()
    if not torch.cuda.is_available(): torch.set_num_threads(1)
    model=base=None
    init_metadata=None
    boundary_token_ids=None
    try:
        if mode=="full-base":
            try:
                if base_dir is None: raise ValueError("full-base requires base_dir")
                verification=verify_base_model_files(base_dir,c01_lock_path or DEFAULT_LOCK,require_weights=True)
                if not verification["weights_verified"]: raise ValueError("C01 did not verify any weight files")
                base=load_hf_qwen3_state_dict(base_dir,
                    verified_weight_files=verification["verified_weight_files"],
                    weight_loading_mode=verification["weight_loading_mode"])
                config=QuestraConfig.from_qwen3_config(Path(base_dir)/"config.json")
                if "tokenizer.json" not in verification["verified_files"]:
                    raise ValueError("base tokenizer.json must be registered in the C01 lock")
                boundary_token_ids=resolve_boundary_token_ids(Path(base_dir)/"tokenizer.json")
                model,init_metadata=initialize_route_a_from_qwen3(base,config,boundary_token_ids=boundary_token_ids,seed=seed)
                report["base_verification"]=verification
            except Exception as exc:
                report["checks"].append(CheckResult("C01","Full-base verification and initialization",False,"failed",
                      details=[f"{type(exc).__name__}: {exc}"]).to_dict())
                return _write_report(report,output_report_path)
        checks=[
            (check_1_compilation_and_event_goldens,dict(c01_lock_path=c01_lock_path,
                tokenizer_plain_path=tokenizer_plain_path,golden_fixtures_dir=golden_fixtures_dir)),
            (check_2_prefix_fork_consistency,{}),
            (check_3_split_vocab_head_and_cap_zero_grad,{}),
            (check_4_event_bias_attention,{}),
            (check_5_gdn,{}),
            (check_6_zero_step_equiv_and_open_gate_grad,dict(model=model,base_state_dict=base,boundary_token_ids=boundary_token_ids)),
            (check_7_bundle_roundtrip_and_integrity,dict(tokenizer_plain_path=tokenizer_plain_path)),
        ]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for i,(check,kwargs) in enumerate(checks,1):
                try:
                    result=check(seed=seed,**kwargs)
                except Exception as exc:
                    result=CheckResult(f"C02_{i}",check.__name__,False,"failed",
                                       details=[f"{type(exc).__name__}: {exc}",traceback.format_exc()])
                report["checks"].append(result.to_dict())
        required_gpu={"T12_attn_cuda","T12_gdn_cuda","T11_fast_backend"}
        gpu_checks={item["id"]:item for check in report["checks"] for item in check["details"]
                    if isinstance(item,dict) and item.get("id") in required_gpu}
        gpu_verified=(torch.cuda.is_available() and set(gpu_checks)==required_gpu
                      and all(c["passed"] and c["status"]=="passed" for c in gpu_checks.values()))
        checks_passed=all(c["passed"] for c in report["checks"])
        cpu_dry_run=allow_cpu_dry_run and not torch.cuda.is_available()
        report["cloud_gpu_verified"]=gpu_verified
        report["eligible_for_starting_point_2"]=mode=="full-base" and checks_passed and gpu_verified
        report["passed"]=checks_passed and (mode=="local-smoke" or gpu_verified or cpu_dry_run)
        if mode=="full-base":
            report["starting_point"]=("#2" if report["eligible_for_starting_point_2"] else
                                      "cpu_dry_run_unverified" if cpu_dry_run else None)
            if not gpu_verified and not cpu_dry_run:
                report["checks"].append(CheckResult("gpu_acceptance","Required GPU acceptance",False,"failed",
                    details=["Full-base requires passed T12_attn_cuda, T12_gdn_cuda and T11_fast_backend."]).to_dict())
        if report["passed"] and mode=="full-base" and output_bundle_dir is not None:
            try:
                backend="fast" if gpu_verified else "reference"
                starting_point=report["starting_point"]
                manifest=save_model_bundle(output_bundle_dir,model,
                    param_group_map=bundle_param_group_map(model),base_metadata=report["base_verification"]["base_model"],
                    init_metadata=init_metadata|{"starting_point":starting_point,"c02_seed":seed,
                        "eligible_for_starting_point_2":report["eligible_for_starting_point_2"],
                        "cloud_gpu_verified":gpu_verified},
                    tokenizer_plain_path=tokenizer_plain_path or DEFAULT_PLAIN,
                    attn_backend=backend,gdn_backend=backend)
                report["bundle"]=dict(path=str(Path(output_bundle_dir).resolve()),starting_point=starting_point,
                    eligible_for_starting_point_2=report["eligible_for_starting_point_2"],manifest=manifest)
            except Exception as exc:
                report["passed"]=False
                report["eligible_for_starting_point_2"]=False
                report["checks"].append(CheckResult("bundle_publish","Starting point #2",False,"failed",
                                      details=[f"{type(exc).__name__}: {exc}"]).to_dict())
        return _write_report(report,output_report_path)
    finally:
        if torch.get_num_threads()!=thread_count: torch.set_num_threads(thread_count)


def _write_report(report,path):
    if path is not None:
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(report,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n")
    return report
