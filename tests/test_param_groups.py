import pytest
import torch

from questra_training.param_groups import (
    STAGE_COLD_START, STAGE_AUTONOMOUS, PARAM_GROUP_SPECS,
    build_optimizer_param_groups, audit_param_groups,
)
from test_model_and_init import make_model


@pytest.mark.parametrize('stage,count', [(STAGE_COLD_START, 18), (STAGE_AUTONOMOUS, 19)])
def test_all_physical_groups_exact_rates_no_duplicates_or_omissions(stage, count):
    model = make_model()
    groups = build_optimizer_param_groups(model, stage)
    result = audit_param_groups(model, groups, stage)
    assert len(groups) == result['active_group_count'] == count
    assert result['physical_group_count'] == 19
    assert result['unclassified_parameters'] == result['duplicate_parameters'] == []
    assert model.b_to_self.requires_grad == (stage == STAGE_AUTONOMOUS)
    assert not model.vocab_reserved.requires_grad
    seen = []
    for group in groups:
        cold, auto, wd = PARAM_GROUP_SPECS[group['name']]
        assert group['lr'] == (cold if stage == STAGE_COLD_START else auto)
        assert group['weight_decay'] == wd
        seen.extend(id(p) for p in group['params'])
    assert len(seen) == len(set(seen))
    assert set(seen) == {id(p) for p in model.parameters() if p.requires_grad}
    assert id(model.vocab_reserved) not in seen
    assert all(g['lr'] == 5e-6 for g in groups if g['name'] in ('backbone_linear', 'backbone_norm', 'vocab_legacy'))
    decay = next(g for g in groups if g['name'] == 'gdn_gate_decay')
    assert decay['weight_decay'] == 0
    assert all(any(p is layer.gdn.A_log for p in decay['params']) for layer in model.layers)
    torch.optim.AdamW(groups)


@pytest.mark.parametrize('alias', ['object', 'storage'])
def test_illegal_gdn_backbone_alias_is_detected_before_dedup(alias):
    model = make_model()
    groups = build_optimizer_param_groups(model, STAGE_AUTONOMOUS)
    base = model.layers[0].q_proj.weight
    model.layers[0].gdn.q_proj.weight = base if alias == 'object' else torch.nn.Parameter(base.data)
    with pytest.raises(ValueError, match='sharing'):
        audit_param_groups(model, groups, STAGE_AUTONOMOUS)
    with pytest.raises(ValueError, match='sharing'):
        build_optimizer_param_groups(model, STAGE_AUTONOMOUS)


def test_audit_rejects_unclassified_missing_duplicate_and_unfrozen_reserved():
    model = make_model()
    groups = build_optimizer_param_groups(model, STAGE_COLD_START)
    groups[0]['params'].append(groups[0]['params'][0])
    with pytest.raises(ValueError, match='duplicate'):
        audit_param_groups(model, groups, STAGE_COLD_START)
    groups[0]['params'].pop()
    groups[0]['params'].pop()
    with pytest.raises(ValueError, match='missing'):
        audit_param_groups(model, groups, STAGE_COLD_START)
    model.register_parameter('unexpected', torch.nn.Parameter(torch.zeros(1)))
    with pytest.raises(ValueError, match='unclassified'):
        build_optimizer_param_groups(model, STAGE_COLD_START)
    del model.unexpected
    model.vocab_reserved.requires_grad_(True)
    with pytest.raises(ValueError, match='reserved'):
        build_optimizer_param_groups(model, STAGE_COLD_START)


def test_stage_transition_and_backbone_override():
    model = make_model()
    build_optimizer_param_groups(model, STAGE_COLD_START)
    assert not model.b_to_self.requires_grad
    groups = build_optimizer_param_groups(model, STAGE_AUTONOMOUS, backbone_lr_override=7e-6)
    assert model.b_to_self.requires_grad
    assert all(g['lr'] == 7e-6 for g in groups if g['name'] in ('backbone_linear', 'backbone_norm', 'vocab_legacy'))


def test_legal_tied_output_alias_is_checked_then_deduplicated():
    model = make_model()
    model.lm_head = torch.nn.Linear(model.config.hidden_size, model.config.v_doc_size, bias=False)
    model.lm_head.weight = model.vocab_legacy
    groups = build_optimizer_param_groups(model, STAGE_AUTONOMOUS)
    legacy = next(g for g in groups if g['name'] == 'vocab_legacy')
    assert len(legacy['params']) == 1 and legacy['params'][0] is model.vocab_legacy
    assert audit_param_groups(model, groups, STAGE_AUTONOMOUS)['duplicate_parameters'] == []
