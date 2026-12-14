"""Independent full-prefix and branch recomputation for small numerical checks."""
import math
import torch
from questra_core.protocol import (EventKind, ProtocolEvent, LossDomain,
    compile_model_events as _compile, prediction_positions as _prediction_positions)
from questra_sampling import BoundaryScores
from questra_training.loss_and_metrics import reading_window_metrics


def branch_values(model, prefix, suffix=(), world_events=(), *, is_doc_end=False,
                  backend='auto', gradient_checkpointing=None, return_eos=False):
    """Complete differentiable replay; score only this boundary's new choices/World."""
    events = (*prefix, *suffix, *world_events)
    seq = _compile(events, model.config, is_doc_end=is_doc_end)
    out = model.forward_sequence(seq, backend=backend, gradient_checkpointing=gradient_checkpointing)
    stats = model.compute_head_stats(out.g_hidden, seq.target_ids, validate=False)
    positions = _prediction_positions(events, is_doc_end=is_doc_end)
    device = out.g_hidden.device
    world_start = len(prefix) + len(suffix)
    wm = torch.tensor([event >= world_start and dom == LossDomain.WORLD_VDOC
        for (event, _), dom in zip(positions, seq.target_loss_domain)], device=device, dtype=torch.bool)
    qm = torch.tensor([len(prefix) <= event < world_start and mode == 1
        for (event, _), mode in zip(positions, seq.mode)], device=device, dtype=torch.bool)
    zero = out.g_hidden.new_zeros((), dtype=torch.float32)
    world_nll = (stats[0] - stats[2])[wm]
    nll = world_nll.sum() if world_nll.numel() else zero
    q_terms = (stats[2] - torch.logaddexp(stats[1], stats[4]))[qm]
    logq = q_terms.sum() if q_terms.numel() else zero
    first = next((t for t, (event, _) in enumerate(positions) if event >= len(prefix)), None)
    p = torch.sigmoid(stats[3][first] - stats[0][first]) if first is not None else None
    if prefix and not suffix and world_events and world_events[0].kind == EventKind.EXTERNAL_LOAD:
        # EXTERNAL_LOAD has no G row. Evaluate the sampling decision before the
        # load, separately from the baseline's first actual World prediction.
        decision = _compile((*prefix, ProtocolEvent(EventKind.SWITCH_TO_SELF),
                             ProtocolEvent(EventKind.SWITCH_TO_WORLD)), model.config)
        decision_h = model.forward_sequence(decision, backend=backend,
            gradient_checkpointing=gradient_checkpointing).g_hidden[-2:-1]
        head = model.compute_head_stats(decision_h, [-100], validate=False)
        p = torch.sigmoid(head[3][0] - head[0][0])
    values = nll, world_nll.numel(), logq, p
    return (*values, world_nll[-1]) if return_eos else values


def _world(window, idx):
    b = window.boundaries[idx]
    start = b.parent + (len(b.suffixes[0]) if b.entered_self else 0)
    stop = window.boundaries[idx + 1].parent if idx + 1 < len(window.boundaries) else len(window.main_events)
    return window.main_events[start:stop], window.row['is_doc_end'] and idx + 1 == len(window.boundaries)


def _score_boundary(boundary, end, evaluate):
    # Only the realized main tail contributes terminal EOS to reporting.
    main_index = 1 if boundary.entered_self else 0
    nll_values, logq = [], []
    eos = 0.
    for index, suffix in enumerate(((), *boundary.suffixes)):
        want_eos = end and index == main_index
        result = evaluate(suffix, want_eos)
        nll_values.append(result[0].item())
        if index == 0:
            count, p = result[1], result[3].item()
        else:
            logq.append(result[2].item())
        if want_eos:
            eos = result[-1].item()
    base, *values = nll_values
    return BoundaryScores(base, tuple(values), p, count, tuple(logq), main_eos_nll=eos)


@torch.no_grad()
def score_reading_window(model, window, *, backend='auto'):
    scores = []
    for idx, boundary in enumerate(window.boundaries):
        world, end = _world(window, idx)
        score = _score_boundary(boundary, end, lambda suffix, eos: branch_values(model,
            window.main_events[:boundary.parent], suffix, world, is_doc_end=end, backend=backend,
            return_eos=eos))
        scores.append(score)
    return scores


def iter_window_objectives(model, window, scores, *, lambda_act=1., backend='auto',
                           gradient_checkpointing=None, main_metrics=None):
    """Yield (loss, prediction, action), with at most one differentiable branch live.

    The caller must consume/backward each item before advancing the iterator.
    Recomputing shared history costs FLOPs but avoids retaining sibling graphs.
    """
    first = window.main_events[:window.boundaries[0].parent] if window.boundaries else window.main_events
    is_end = window.row['is_doc_end'] and len(window.row['units']) == 1
    first_values = branch_values(model, (), world_events=first, is_doc_end=is_end, backend=backend,
        gradient_checkpointing=gradient_checkpointing, return_eos=is_end and main_metrics is not None)
    nll = first_values[0]
    if main_metrics is not None:
        main_metrics.update(initial_nll=nll.detach().item(), initial_count=first_values[1],
                            eos_nll=first_values[-1].detach().item() if is_end else 0.)
    del first_values
    yield nll, nll, nll.new_zeros(())
    del nll
    for idx, (boundary, score) in enumerate(zip(window.boundaries, scores, strict=True)):
        world, end = _world(window, idx)
        nll, _, _, p = branch_values(model, window.main_events[:boundary.parent],
            world_events=world, is_doc_end=end, backend=backend,
            gradient_checkpointing=gradient_checkpointing)
        if not boundary.can_add_self:
            # No policy expression here: both switch biases have zero direct derivative.
            yield nll, nll, nll.new_zeros(())
            del nll, p
            continue
        k = len(boundary.candidates)
        mean = math.fsum(score.delta) / k
        pred = (1 - score.p_start) * nll
        act = -score.target_count * mean * p
        loss = pred + lambda_act * act if lambda_act else pred
        yield loss, pred, act
        del loss, pred, act, nll, p
        for index, suffix in enumerate(boundary.suffixes):
            selected = index == boundary.selected_idx
            nll, _, logq, _ = branch_values(model, window.main_events[:boundary.parent], suffix,
                world if selected else (), is_doc_end=end if selected else False,
                backend=backend, gradient_checkpointing=gradient_checkpointing)
            advantage = ((score.delta[index] - mean) * k / (k - 1) if k > 1 else score.delta[index])
            pred = score.p_start * nll if selected else nll.new_zeros(())
            act = -score.target_count * score.p_start * advantage * logq / k
            loss = pred + lambda_act * act if lambda_act else pred
            yield loss, pred, act
            del loss, pred, act, logq, nll


def backward_reading_window_recompute(model, window, scores, *, denominator, lambda_act=1.,
                            backend='auto', gradient_checkpointing=None):
    total = pred_sum = act_sum = 0.
    main_metrics = {}
    # No list(losses) and no retain_graph: release each branch before constructing another.
    for loss, pred, act in iter_window_objectives(model, window, scores, lambda_act=lambda_act,
            backend=backend, gradient_checkpointing=gradient_checkpointing, main_metrics=main_metrics):
        total += loss.detach().item()
        pred_sum += pred.detach().item()
        act_sum += act.detach().item()
        if denominator and loss.requires_grad:
            (loss / denominator).backward()
        del loss, pred, act
    main_nll = main_metrics['initial_nll'] + sum(
        score.candidate_nll[0] if boundary.entered_self else score.baseline_nll
        for boundary, score in zip(window.boundaries, scores, strict=True))
    targets = main_metrics['initial_count'] + sum(score.target_count for score in scores)
    eos = scores[-1].main_eos_nll if scores else main_metrics['eos_nll']
    return reading_window_metrics(model, window, scores, total, pred_sum, act_sum, main_nll, targets, eos)
