"""The 19 physical parameter groups in experiment plan §5.4.2."""
import torch

STAGE_COLD_START = "cold_start"
STAGE_AUTONOMOUS = "autonomous"
# name -> (cold-start LR, autonomous LR, weight decay); None means frozen.
PARAM_GROUP_SPECS = {
    "backbone_linear": (5e-6, 5e-6, 0.01),
    "backbone_norm": (5e-6, 5e-6, 0.0),
    "vocab_legacy": (5e-6, 5e-6, 0.0),
    "cross_attn_gate": (3e-5, 1e-5, 0.0),
    "cross_attn_lora_a": (5e-5, 2.5e-5, 0.01),
    "cross_attn_lora_b": (2e-4, 1e-4, 0.01),
    "gdn_qkv": (1e-4, 5e-5, 0.01),
    "gdn_gate_decay": (3e-5, 2e-5, 0.0),
    "gdn_out_gate_down": (5e-5, 2.5e-5, 0.0),
    "gdn_out_gate_up": (2e-4, 1e-4, 0.0),
    "gdn_outer_gate": (3e-4, 1e-4, 0.0),
    "gdn_out_norm": (1e-4, 5e-5, 0.0),
    "self_mod_down": (5e-5, 2.5e-5, 0.01),
    "self_mod_up": (2e-4, 1e-4, 0.01),
    "self_mod_gate": (3e-5, 2e-5, 0.0),
    "self_cond_and_bias": (1e-4, 5e-5, 0.0),
    "switch_embeddings": (3e-4, 1e-4, 0.0),
    "bias_to_self": (None, 3e-4, 0.0),
    "bias_to_world": (1e-3, 3e-4, 0.0),
}
PHYSICAL_GROUP_NAMES = tuple(PARAM_GROUP_SPECS)


def _stage_index(stage):
    if stage not in (STAGE_COLD_START, STAGE_AUTONOMOUS):
        raise ValueError(f"unknown training stage: {stage}")
    return int(stage == STAGE_AUTONOMOUS)


def _checked_parameters(model):
    """Audit aliases BEFORE identity deduplication, including overlapping storage."""
    named = list(model.named_parameters(remove_duplicate=False))
    by_storage = {}
    allowed_tied = {"vocab_legacy", "embed_tokens.weight", "lm_head.weight"}
    for name, parameter in named:
        if parameter.device.type == "meta":
            raise ValueError("cannot audit storage aliases on meta parameters")
        storage = parameter.untyped_storage()
        key = (parameter.device, storage.data_ptr()) if parameter.numel() else ("empty", id(parameter))
        by_storage.setdefault(key, []).append((name, parameter))
    for aliases in by_storage.values():
        if len(aliases) < 2:
            continue
        names = {n for n, _ in aliases}
        if not (names <= allowed_tied and "vocab_legacy" in names
                and all(p is model.vocab_legacy for _, p in aliases)):
            raise ValueError(f"illegal parameter object/storage sharing: {sorted(names)}")
    unique, seen = [], set()
    for name, p in named:
        if id(p) not in seen:
            unique.append(("vocab_legacy" if p is model.vocab_legacy else name, p))
            seen.add(id(p))
    return unique


def _group(name):
    top = {"vocab_legacy": "vocab_legacy", "vocab_switch": "switch_embeddings",
           "b_to_self": "bias_to_self", "b_to_world": "bias_to_world",
           "e_pred": "self_cond_and_bias", "e_mode": "self_cond_and_bias",
           "self_mod_norm.weight": "self_cond_and_bias", "final_norm.weight": "backbone_norm",
           "vocab_reserved": None}
    if name in top:
        return top[name]
    parts = name.split(".")
    if len(parts) < 3 or parts[0] != "layers" or not parts[1].isdigit():
        raise ValueError(f"unclassified parameter: {name}")
    rest = ".".join(parts[2:])
    if rest.startswith("gdn."):
        component = parts[3]
        if component in ("q_proj", "k_proj", "v_proj"):
            return "gdn_qkv"
        if component in ("eta_proj", "rho_proj", "A_log"):
            return "gdn_gate_decay"
        if component == "kappa":
            return "self_cond_and_bias"
        return {"out_gate_down": "gdn_out_gate_down", "out_gate_up": "gdn_out_gate_up",
                "alpha_gg": "gdn_outer_gate", "out_norm": "gdn_out_norm"}.get(component) or _unknown(name)
    if rest.startswith("mod."):
        return {"down": "self_mod_down", "up": "self_mod_up", "gate_w": "self_mod_gate",
                "gate_b": "self_mod_gate"}.get(parts[3]) or _unknown(name)
    component = parts[2]
    if component in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        return "backbone_linear"
    if component in ("input_layernorm", "post_attention_layernorm", "q_norm", "k_norm"):
        return "backbone_norm"
    if component.endswith("_event_bias"):
        return "self_cond_and_bias"
    if component in ("gs_gate_w", "gs_gate_b", "sw_gate_w", "sw_gate_b"):
        return "cross_attn_gate"
    if component in ("gs_q_a", "gs_o_a", "sw_q_a", "sw_o_a"):
        return "cross_attn_lora_a"
    if component in ("gs_q_b", "gs_o_b", "sw_q_b", "sw_o_b"):
        return "cross_attn_lora_b"
    return _unknown(name)


def _unknown(name):
    raise ValueError(f"unclassified parameter: {name}")


def build_optimizer_param_groups(model, stage, *, backbone_lr_override=None, apply_freeze=True,
                                  group_overrides=None):
    index = _stage_index(stage)
    named = _checked_parameters(model)
    if model.vocab_reserved.requires_grad:
        raise ValueError("vocab_reserved must remain frozen")
    if apply_freeze:
        model.b_to_self.requires_grad_(stage == STAGE_AUTONOMOUS)
    groups = {}
    for name, (cold, auto, wd) in PARAM_GROUP_SPECS.items():
        lr = (cold, auto)[index]
        if backbone_lr_override is not None and name in ("backbone_linear", "backbone_norm", "vocab_legacy"):
            lr = backbone_lr_override
        groups[name] = dict(name=name, params=[], param_names=[], lr=lr, weight_decay=wd)
        if group_overrides and name in group_overrides:
            overrides = group_overrides[name]
            if set(overrides) - {"lr", "weight_decay"}:
                raise ValueError("only lr and weight_decay may be overridden")
            groups[name].update(overrides)
    if group_overrides and set(group_overrides) - set(groups):
        raise ValueError("unknown parameter group override")
    for name, parameter in named:
        group = _group(name)
        if group is None:
            continue
        if stage == STAGE_COLD_START and group == "bias_to_self":
            if parameter.requires_grad:
                raise ValueError("cold-start b_to_self must be frozen")
            continue
        if not parameter.requires_grad:
            raise ValueError(f"unexpected frozen parameter: {name}")
        groups[group]["params"].append(parameter)
        groups[group]["param_names"].append(name)
    result = [g for name, g in groups.items() if name != "bias_to_self" or index]
    audit_param_groups(model, result, stage)
    return result


def audit_param_groups(model, param_groups, stage):
    index = _stage_index(stage)
    named = _checked_parameters(model)
    if model.vocab_reserved.requires_grad:
        raise ValueError("vocab_reserved must remain frozen and excluded")
    if model.b_to_self.requires_grad != bool(index):
        raise ValueError("b_to_self freeze state differs from training stage")
    expected_names = set(PARAM_GROUP_SPECS) - ({"bias_to_self"} if not index else set())
    actual_names = [g["name"] for g in param_groups]
    if set(actual_names) != expected_names or len(actual_names) != len(expected_names):
        raise ValueError("expected 18 cold-start or 19 autonomous physical groups")
    by_id = {id(p): (n, p) for n, p in named}
    seen, serialized = set(), []
    for group in param_groups:
        entries = []
        for p in group["params"]:
            if id(p) not in by_id or id(p) in seen:
                raise ValueError("foreign or duplicate optimizer parameter")
            seen.add(id(p))
            name, _ = by_id[id(p)]
            if not p.requires_grad or _group(name) != group["name"]:
                raise ValueError(f"incorrect/frozen optimizer parameter: {name}")
            entries.append(name)
        if not entries:
            raise ValueError(f"empty physical parameter group: {group['name']}")
        serialized.append(dict(name=group["name"], parameter_names=entries,
                               lr=group["lr"], weight_decay=group["weight_decay"]))
    all_classified = {n: _group(n) for n, _ in named}
    wanted = {id(p) for n, p in named if p.requires_grad}
    if seen != wanted:
        raise ValueError("optimizer has missing or unexpected trainable parameters")
    frozen = [n for n, p in named if not p.requires_grad]
    if set(frozen) != ({"vocab_reserved", "b_to_self"} if not index else {"vocab_reserved"}):
        raise ValueError("unexpected frozen parameter(s)")
    return dict(stage=stage, active_group_count=len(param_groups), physical_group_count=19,
                parameter_count=len(named), active_parameter_count=len(seen),
                unclassified_parameters=[], duplicate_parameters=[], excluded_parameters=frozen,
                param_group_map=dict(groups=serialized, parameter_to_group=all_classified,
                                     frozen_parameters=frozen))


def bundle_param_group_map(model):
    """Audit a standalone export without changing the model's freeze state."""
    stage = STAGE_AUTONOMOUS if model.b_to_self.requires_grad else STAGE_COLD_START
    groups = build_optimizer_param_groups(model, stage, apply_freeze=False)
    return audit_param_groups(model, groups, stage)["param_group_map"]
