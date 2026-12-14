from pathlib import Path
import json
import math

import pytest
import torch

from questra_core.config import QuestraConfig, build_numerics_spec
from questra_core.model import QuestraModel, Qwen3RMSNorm, apply_rope
from questra_core.init_route_a import BOUNDARY_TOKENS, resolve_boundary_token_ids, initialize_route_a_from_qwen3, clone_with_open_gates, verify_base_model_files, load_hf_qwen3_state_dict, file_sha256
from questra_core.bundle import model_state_sha256
from questra_core.protocol import compile_autonomous_trajectory


def make_base_state(c, seed=19):
    """Independent HF-shaped fixture; no Questra implementation generates it."""
    rng = torch.Generator().manual_seed(seed)
    def random(*shape):
        return torch.randn(*shape, generator=rng) * 0.02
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


def make_model(**overrides):
    c = QuestraConfig.tiny(**overrides)
    return initialize_route_a_from_qwen3(make_base_state(c), c, boundary_token_ids=(1, 2, 3, 4))[0]


def example_seq():
    # The compiler uses the real physical switch IDs; tiny models below use a
    # remapped copy at the boundary, preserving all clocks and coordinates.
    return remap_seq(compile_autonomous_trajectory([[1, 2], [3, 4]], is_doc_end=True,
                         insertions=[dict(after_unit_id=0, self_token_ids=[5, 6])]))


def remap_seq(seq, c=None):
    import copy
    c = c or QuestraConfig.tiny()
    seq = copy.deepcopy(seq)
    mapping = {151643: c.eos_token_id, 151669: c.to_self_token_id, 151670: c.to_world_token_id}
    for name in ("token_ids", "target_ids", "g_prev_id"):
        setattr(seq, name, [mapping.get(y, y) for y in getattr(seq, name)])
    return seq


def test_config_defaults_json_hf_and_numerics(tmp_path):
    c = QuestraConfig()
    assert (c.num_hidden_layers, c.hidden_size, c.num_attention_heads, c.num_key_value_heads,
            c.head_dim, c.intermediate_size) == (28, 2048, 16, 8, 128, 6144)
    assert (c.plain_vocab_size, c.v_doc_size, c.vocab_size, c.reserved_size) == (151643, 151669, 151936, 265)
    path = tmp_path / 'config.json'
    c.to_json(path)
    assert QuestraConfig.from_json(path) == c == QuestraConfig.from_json(c.to_json())
    hf = Path(__file__).parents[1] / 'data_local/artifacts/base/ea980cb0a6c2ae4b936e82123acc929f1cec04c1/metadata_files/config.json'
    if hf.exists():
        assert QuestraConfig.from_qwen3_config(hf) == c
    hf_sample = tmp_path / 'qwen3_config.json'
    hf_sample.write_text('{"architectures":["Qwen3ForCausalLM"],"attention_bias":false,"bos_token_id":151643,'
                         '"eos_token_id":151643,"head_dim":128,"hidden_act":"silu","hidden_size":2048,'
                         '"intermediate_size":6144,"max_position_embeddings":32768,"model_type":"qwen3",'
                         '"num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,'
                         '"rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":true,"vocab_size":151936}')
    assert QuestraConfig.from_qwen3_config(hf_sample) == c
    spec = build_numerics_spec(c, attn_backend='reference', gdn_backend='reference')
    assert spec['residual_stream'] == spec['rms_norm']['output'] == 'bfloat16'
    assert spec['gdn']['buffers']['inter_chunk_snapshot'] == 'float32'
    assert build_numerics_spec(c, attn_backend='fast', gdn_backend='fast')['gdn']['buffers']['inter_chunk_snapshot'] == 'bfloat16'
    assert 'reference' in build_numerics_spec(c, attn_backend='auto', gdn_backend='auto')['gdn']['buffers']
    with pytest.raises(ValueError):
        QuestraConfig(compute_dtype='float16')


@pytest.mark.parametrize('layers', [4, 28])
def test_topology_tied_segments_final_layer_and_gdn_storage(layers):
    model = make_model(num_hidden_layers=layers)
    c = model.config
    last = model.layers[-1]
    assert last.ss_event_bias is last.sw_q_a is last.sw_event_bias is None
    assert all(getattr(last, 'sw_' + name) is None for name in ('q_b', 'o_a', 'o_b', 'gate_w', 'gate_b'))
    names = dict(model.named_parameters())
    assert [n for n in names if 'self_mod_norm' in n] == ['self_mod_norm.weight']
    assert not any(n.startswith(f'layers.{layers-1}.sw_') or n == f'layers.{layers-1}.ss_event_bias' for n in names)
    for layer in model.layers:
        assert layer.q_norm.weight.shape == layer.k_norm.weight.shape == (c.head_dim,)
        for proj in ('q_proj', 'k_proj', 'v_proj'):
            backbone, gdn = getattr(layer, proj).weight, getattr(layer.gdn, proj).weight
            assert torch.equal(backbone, gdn)
            assert backbone is not gdn and backbone.untyped_storage().data_ptr() != gdn.untyped_storage().data_ptr()
    ids = torch.tensor([0, c.eos_token_id, c.to_self_token_id, c.to_world_token_id])
    embedded = model.embed_tokens(ids)
    torch.testing.assert_close(embedded[:2], model.vocab_legacy[ids[:2]])
    torch.testing.assert_close(embedded[2:], model.vocab_switch)
    for bad in (-1, c.v_doc_size + 2, c.vocab_size, c.vocab_size + 1):
        with pytest.raises(ValueError, match='reserved|out-of-range'):
            model.embed_tokens(torch.tensor([bad]))
    output = model.forward_sequence(example_seq())
    assert len(output.world_kv) == len(output.self_kv) == layers
    assert output.world_kv[-1][0].shape[0] == 4 and output.self_kv[-1][0].shape[0] == 2
    assert not model.vocab_reserved.requires_grad


def test_switch_norm_and_mode_scale_use_their_own_vocabularies(tmp_path):
    c = QuestraConfig.tiny(num_hidden_layers=1, hidden_size=4)
    base = make_base_state(c)
    embed = base["model.embed_tokens.weight"]
    embed.zero_()
    embed[:, 0] = torch.arange(c.vocab_size)
    ids = (5, 7, 13, 16)
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text(json.dumps({"added_tokens": [
        {"content": name, "id": idx} for name, idx in reversed(list(zip(BOUNDARY_TOKENS, ids)))
    ]}))
    resolved = resolve_boundary_token_ids(tokenizer)
    model, metadata = initialize_route_a_from_qwen3(base, c, boundary_token_ids=resolved)
    assert metadata["boundary_token_ids"] == dict(zip(BOUNDARY_TOKENS, ids))
    assert metadata["n_boundary"] == 10
    torch.testing.assert_close(model.vocab_switch.norm(dim=-1), torch.full((2,), 10.0))
    assert metadata["sigma_mode"] == pytest.approx(.075 * 9.5 / 2)
    assert abs(torch.nn.functional.cosine_similarity(*model.vocab_switch, dim=0).item()) < 1e-6
    assert torch.equal(model.vocab_reserved, embed[c.v_doc_size + 2:])
    assert metadata["eos_norm_diagnostic"] == embed[c.eos_token_id].norm().item()


def test_route_a_mode_rng_decay_and_independent_hf_mapping():
    c = QuestraConfig.tiny(hidden_size=512, num_hidden_layers=2, num_attention_heads=16,
                           num_key_value_heads=8, head_dim=4, intermediate_size=16)
    base = make_base_state(c)
    model, metadata = initialize_route_a_from_qwen3(base, c, boundary_token_ids=(1, 2, 3, 4))
    again, same = initialize_route_a_from_qwen3(base, c, boundary_token_ids=(1, 2, 3, 4))
    assert metadata == same and model_state_sha256(model) == model_state_sha256(again)
    assert torch.count_nonzero(model.e_pred) == torch.count_nonzero(model.e_mode[0]) == 0
    assert model.e_mode[1].std().item() == pytest.approx(metadata['sigma_mode'], rel=0.12)
    rates = -torch.tensor(metadata['gdn_init_rho'], dtype=torch.float64).log()
    torch.testing.assert_close(rates[1:] / rates[:-1], (rates[1] / rates[0]).expand(15), rtol=1e-12, atol=1e-12)
    assert metadata['gdn_init_rho'][0] == pytest.approx(.9)
    assert metadata['gdn_init_rho'][-1] == pytest.approx(.995)
    for i, layer in enumerate(model.layers):
        assert torch.equal(layer.q_proj.weight, base[f'model.layers.{i}.self_attn.q_proj.weight'])
        rho = torch.exp(-layer.gdn.A_log.exp() * torch.nn.functional.softplus(layer.gdn.dt_bias))
        torch.testing.assert_close(rho.double(), torch.tensor(metadata['gdn_init_rho'], dtype=torch.float64), atol=5e-8, rtol=0)
        torch.testing.assert_close(torch.sigmoid(layer.gdn.eta_proj.bias), torch.full((16,), .1))
        assert layer.gdn.alpha_gg.item() == 0 and layer.mod.gate_b.item() == 0
    base['lm_head.weight'] = base['model.embed_tokens.weight'].clone()
    base['lm_head.weight'][0, 0] += 1
    with pytest.raises(ValueError, match='tied'):
        initialize_route_a_from_qwen3(base, c, boundary_token_ids=(1, 2, 3, 4))


def test_rmsnorm_and_half_paired_rope_arbitrary_positions():
    x = torch.tensor([[[1., 2., 3., 4.]], [[2., 3., 4., 5.]]], dtype=torch.bfloat16)
    norm = Qwen3RMSNorm(4)
    norm.weight.data.copy_(torch.tensor([.75, 1.25, 1.5, .5]))
    ref = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * norm.weight.to(x.dtype)
    assert norm(x).dtype == torch.bfloat16 and torch.equal(norm(x), ref)
    positions = torch.tensor([7, 101])
    inv = torch.tensor([1., 1e-3])
    freq = positions.float()[:, None] * inv
    angles = torch.cat((freq, freq), -1)[:, None, :]
    rotated = torch.cat((-x[..., 2:], x[..., :2]), -1)
    expected = x * angles.cos().to(x.dtype) + rotated * angles.sin().to(x.dtype)
    assert torch.equal(apply_rope(x, positions), expected)


def test_bf16_all_residuals_stay_bf16_with_open_gates():
    model = clone_with_open_gates(make_model(compute_dtype='bfloat16'))
    out = model.forward_sequence(example_seq(), return_layer_hiddens=True)
    assert out.g_hidden.dtype == out.self_top_h.dtype == torch.bfloat16
    for key in ('world', 'self', 'g'):
        assert all(t.dtype == torch.bfloat16 for t in out.layer_hiddens[key])
    assert all(s.dtype == torch.float32 for s in out.final_gdn_states)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    out.g_hidden.float().square().sum().backward()
    assert model.layers[0].gs_gate_b.grad is not None


def test_observables_are_detached_and_bitwise_invariant_and_clone_preserves_original():
    original = make_model()
    original_hash = model_state_sha256(original)
    model = clone_with_open_gates(original)
    assert model_state_sha256(original) == original_hash
    for a, b in zip(model.parameters(), original.parameters()):
        assert a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
    a = model.forward_sequence(example_seq(), capture_observables=False)
    b = model.forward_sequence(example_seq(), capture_observables=True)
    assert torch.equal(a.g_hidden, b.g_hidden)
    assert b.observables is not None and not b.observables['g_rms'].requires_grad
    params = list(model.parameters())
    def gradients(out):
        return torch.autograd.grad(out.g_hidden.float().square().sum() + sum(t.square().sum() for t in out.final_gdn_states),
                                   [p for p in params if p.requires_grad], allow_unused=True)
    for ga, gb in zip(gradients(a), gradients(b)):
        assert ga is gb is None or (ga is not None and gb is not None and torch.equal(ga, gb))
    assert model_state_sha256(original) == original_hash


def test_base_hash_verification_and_single_sharded_loading(tmp_path):
    import json
    from safetensors.torch import save_file
    root = tmp_path / 'hf'
    root.mkdir()
    base = make_base_state(QuestraConfig.tiny(num_hidden_layers=1))
    save_file(base, root / 'model.safetensors')
    (root / 'config.json').write_text('{}')
    files = {p.name: dict(size_bytes=p.stat().st_size, sha256=file_sha256(p)) for p in root.iterdir()}
    lock = tmp_path / 'lock.json'
    lock.write_text(json.dumps(dict(base_model=dict(files=files))))
    assert verify_base_model_files(root, lock)['weights_verified']
    loaded = load_hf_qwen3_state_dict(root)
    assert all(torch.equal(loaded[k], v) and loaded[k].dtype == torch.float32 for k, v in base.items())
    names = list(base)
    save_file({k: base[k] for k in names[::2]}, root / 'a.safetensors')
    save_file({k: base[k] for k in names[1::2]}, root / 'b.safetensors')
    (root / 'model.safetensors.index.json').write_text(json.dumps(dict(weight_map={k: 'a.safetensors' if i % 2 == 0 else 'b.safetensors' for i, k in enumerate(names)})))
    with pytest.raises(ValueError, match='ambiguous'):
        load_hf_qwen3_state_dict(root)
    with pytest.raises(ValueError, match='unregistered weight index'):
        verify_base_model_files(root, lock)
    (root / 'model.safetensors').unlink()
    loaded = load_hf_qwen3_state_dict(root)
    assert all(torch.equal(loaded[k], v) for k, v in base.items())
    for name in ('model.safetensors.index.json', 'a.safetensors', 'b.safetensors'):
        (root / name).unlink()
    assert verify_base_model_files(root, lock, require_weights=False)['skipped_files'] == ['model.safetensors']
    with pytest.raises(ValueError, match='missing'):
        verify_base_model_files(root, lock)
    (root / 'config.json').write_text('[]')
    with pytest.raises(ValueError, match='SHA-256'):
        verify_base_model_files(root, lock, require_weights=False)


def test_zero_gates_still_receive_first_step_gradients_and_empty_self_is_zero():
    model = make_model()
    out = model.forward_sequence(example_seq())
    # A feature-dependent objective, unlike the nearly invariant final RMS.
    # SW has no G-loss path while the outer GS gate is closed. Probe its
    # content-stream output directly without altering the route A gates.
    (out.g_hidden[:, 0].sum() + out.self_top_h[:, 0].sum()).backward()
    for layer in model.layers:
        assert layer.gs_gate_b.grad is not None and layer.gs_gate_b.grad.abs().sum() > 0
        assert layer.gdn.alpha_gg.grad is not None and layer.gdn.alpha_gg.grad.abs() > 0
        if layer.sw_gate_b is not None:
            assert layer.sw_gate_b.grad is not None and layer.sw_gate_b.grad.abs().sum() > 0
    opened = clone_with_open_gates(model)
    seq = example_seq()
    # Future Self exists in the full cache, but the first cuts see none.
    x = opened.embed_tokens(opened.ints(seq.g_prev_id[:3]))
    layer = opened.layers[0]
    zero = layer.attention(x, out.self_kv[0], opened.ints([-1, -1, -1]),
                           opened.ints(seq.cut_clock[:3]), opened.ints(seq.self_birth),
                           opened.ints([0, 0, 0]), path='gs', backend='reference')
    assert torch.equal(zero, torch.zeros_like(x))


def test_self_mod_uses_per_position_visible_top_self_and_shared_norm():
    model = clone_with_open_gates(make_model())
    c = model.config
    rng = torch.Generator().manual_seed(35)
    dbar = torch.randn(3, c.hidden_size, generator=rng)
    source = torch.randn(2, c.hidden_size, generator=rng)
    indices = torch.tensor([-1, 0, 1])
    mod = model.layers[0].mod
    with torch.no_grad():
        mod.gate_w.fill_(.03)
        mod.gate_b.fill_(.2)
    actual = mod(dbar, source, indices, model.self_mod_norm)
    expected = dbar.clone()
    for row, index in ((1, 0), (2, 1)):
        sbar = model.self_mod_norm(source[index])
        gamma, beta = mod.up(mod.down(sbar)).chunk(2)
        alpha = torch.sigmoid(torch.cat((dbar[row], sbar)) @ mod.gate_w + mod.gate_b)
        expected[row] = dbar[row] * (1 + alpha * gamma) + alpha * beta
    torch.testing.assert_close(actual, expected)
    assert torch.equal(actual[0], dbar[0])
