"""Build the compact set of replay targets from a sealed sampling trajectory."""
from questra_core.protocol import WindowFork, compile_model_events, compile_packed_window
from .loss_and_metrics import packed_window_objective, reading_window_metrics


def compile_reading_window(model, window):
    main = compile_model_events(window.main_events, model.config, is_doc_end=window.row['is_doc_end'])
    forks = tuple(WindowFork(b.parent, b.suffixes, b.entered_self, b.selected_idx)
                  for b in window.boundaries)
    return compile_packed_window(main, forks, model.config)


def backward_reading_window_packed(model, window, scores, *, denominator, lambda_act=1.,
                                   backend='auto', gradient_checkpointing=None):
    """One differentiable replay and one backward for the whole recorded window."""
    layout = compile_reading_window(model, window)
    out = model.forward_packed(layout, backend=backend, gradient_checkpointing=gradient_checkpointing)
    loss, pred, act = packed_window_objective(layout, out, scores, lambda_act=lambda_act)
    if denominator and loss.requires_grad:
        (loss / denominator).backward()
    initial_count = layout.world.lengths[0] if scores else out.world_nll.numel()
    targets = initial_count + sum(score.target_count for score in scores)
    main_nll = window.initial_nll + sum(b.main_nll for b in window.boundaries)
    return reading_window_metrics(model, window, scores, loss.item(), pred.item(), act.item(),
                                 main_nll, targets, window.main_eos_nll)
