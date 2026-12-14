"""Small-input reference. Advance the independent Core state machine one event at a time."""
import torch

from questra_core.protocol import OutputMode, compile_model_events
from questra_core.state_machine import (
    apply_external_load, apply_force_return_world, commit_token, compute_g, init_cut_state,
)


@torch.no_grad()
def replay_steps(model, events, *, is_doc_end=False, backend="reference"):
    seq = compile_model_events(events, model.config, is_doc_end=is_doc_end)
    state = init_cut_state(model, seq.world_token_ids[0], backend=backend)
    c = model.config
    controls = {c.to_self_token_id: "to_self", c.to_world_token_id: "to_world", c.eos_token_id: "eos"}
    for clock, mode, target in zip(seq.cut_clock, seq.mode, seq.target_ids):
        if state.mode != mode:
            state = apply_force_return_world(state)
        if state.clock < clock:
            state = apply_external_load(model, state, seq.token_ids[state.clock:clock], backend=backend)
        computed = compute_g(model, state, backend=backend)
        yield computed, target
        kind = controls.get(target, "world" if mode == OutputMode.WORLD else "self")
        state = commit_token(model, computed, target, kind=kind, backend=backend)
