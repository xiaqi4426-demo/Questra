import json
import pytest
import torch

from questra_training.param_groups import bundle_param_group_map
from questra_core.bundle import save_model_bundle, load_model_bundle, model_state_sha256, BundleIntegrityError
from questra_core.init_route_a import file_sha256
from test_model_and_init import make_model


def save(tmp_path, *, shard=None, model=None):
    model = model or make_model(num_hidden_layers=2)
    tokenizer = tmp_path / 'source_tokenizer.json'
    tokenizer.write_text('{"test_fixture":true}')
    root = tmp_path / 'bundle'
    manifest = save_model_bundle(root, model,
        param_group_map=bundle_param_group_map(model), base_metadata=dict(repo_id='test-only'),
        init_metadata=dict(seed=20261205), tokenizer_plain_path=tokenizer,
        max_shard_bytes=shard)
    return model, root, manifest


@pytest.mark.parametrize('shard', [None, 4096])
def test_fp32_bundle_single_and_sharded_exact_roundtrip(tmp_path, shard):
    model = make_model(num_hidden_layers=2)
    with torch.no_grad():
        model.layers[0].q_proj.weight[0, 0] = 1.0 + 1e-7
        model.b_to_self.fill_(.1234567)
        model.b_to_world.fill_(-.7654321)
        model.vocab_reserved[0, 0] = .9876543
    model.b_to_self.requires_grad_(False)
    before = model_state_sha256(model)
    _, root, manifest = save(tmp_path, shard=shard, model=model)
    loaded, restored_manifest = load_model_bundle(root)
    assert manifest == restored_manifest and model_state_sha256(loaded) == before
    assert (len(manifest['weights_files']) == 1) if shard is None else (len(manifest['weights_files']) > 1)
    assert manifest['tokenizer_plain_sha256'] == file_sha256(root / 'tokenizer_plain.json')
    assert not loaded.vocab_reserved.requires_grad and not loaded.b_to_self.requires_grad
    for name, value in model.state_dict().items():
        assert loaded.state_dict()[name].dtype == torch.float32
        assert torch.equal(value, loaded.state_dict()[name]), name
    assert loaded.layers[0].q_proj.weight[0, 0].item() != loaded.layers[0].q_proj.weight[0, 0].bfloat16().item()


@pytest.mark.parametrize('corruption', ['missing_manifest', 'missing_file', 'byte', 'version', 'arch', 'unregistered', 'unlisted_weight', 'bad_config'])
def test_bundle_integrity_rejects_incomplete_tampered_and_unsupported(tmp_path, corruption):
    _, root, manifest = save(tmp_path)
    if corruption == 'missing_manifest':
        (root / 'manifest.json').unlink()
    elif corruption == 'missing_file':
        (root / 'init_metadata.json').unlink()
    elif corruption == 'byte':
        path = root / manifest['weights_files'][0]
        with path.open('r+b') as f:
            f.seek(-1, 2)
            value = f.read(1)
            f.seek(-1, 2)
            f.write(bytes([value[0] ^ 1]))
    elif corruption in ('version', 'arch'):
        manifest['bundle_format_version' if corruption == 'version' else 'arch_version'] = '9.9'
        (root / 'manifest.json').write_text(json.dumps(manifest))
    elif corruption == 'unregistered':
        (root / 'extra.txt').write_text('injected')
    elif corruption == 'unlisted_weight':
        manifest['weights_files'] = ['weights/no-such-file.safetensors']
        (root / 'manifest.json').write_text(json.dumps(manifest))
    else:
        (root / 'config.json').write_text('bad json')
    with pytest.raises(BundleIntegrityError):
        load_model_bundle(root)


def test_bundle_rejects_reduced_precision_master_weights_and_existing_destination(tmp_path):
    model = make_model(num_hidden_layers=1).bfloat16()
    with pytest.raises(ValueError, match='FP32'):
        save(tmp_path, model=model)
    _, root, _ = save(tmp_path)
    before = (root / 'manifest.json').read_bytes()
    with pytest.raises(FileExistsError):
        save(tmp_path)
    assert (root / 'manifest.json').read_bytes() == before
