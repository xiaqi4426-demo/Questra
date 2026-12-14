"""One differentiable loss per window; denominator-aware scalar step metrics."""
from dataclasses import dataclass, field
import math

import torch
import torch.distributed as dist

from questra_core.protocol import LossDomain, world_byte_counts


@dataclass
class ColdStartWindowLossOutput:
    total_loss_sum: torch.Tensor
    sup_target_count: int
    world_vdoc_nll_sum: torch.Tensor
    world_target_count: int
    world_non_eos_nll_sum: torch.Tensor
    bpb_w_target_tokens: int
    bpb_w_utf8_bytes: int
    self_vself_nll_sum: torch.Tensor
    self_vself_target_count: int
    self_content_nll_sum: torch.Tensor
    self_content_target_count: int
    to_world_nll_sum: torch.Tensor
    to_world_target_count: int
    diagnostics: dict[str, float] = field(default_factory=dict)
    diagnostic_weights: dict[str, int] = field(default_factory=dict)
    pred_loss_sum: torch.Tensor | float = 0.0
    act_loss_sum: torch.Tensor | float = 0.0

    @property
    def loss_sum(self):
        return self.total_loss_sum

    @property
    def world_nll_sum(self):
        return self.world_vdoc_nll_sum

    @property
    def bpb_w_nll_sum(self):
        return self.world_non_eos_nll_sum

    @property
    def bpb_w(self):
        if self.bpb_w_utf8_bytes > 0:
            return float(self.bpb_w_nll_sum.detach()) / (self.bpb_w_utf8_bytes * math.log(2))
        return None


def compute_cold_start_window_loss(model, compiled_seq, *, backend='auto',
                                   gradient_checkpointing=None, capture_diagnostics=True):
    out = model.forward_packed(compiled_seq, backend=backend,
        gradient_checkpointing=gradient_checkpointing, capture_observables=capture_diagnostics)
    world_ids = [y for y, dom in zip(compiled_seq.target_ids, compiled_seq.target_loss_domain)
                 if dom == LossDomain.WORLD_VDOC]
    self_ids = [y for y, dom in zip(compiled_seq.target_ids, compiled_seq.target_loss_domain)
                if dom == LossDomain.SELF_VSELF]
    non_eos = [i for i, y in enumerate(world_ids) if y != model.config.eos_token_id]
    returns = [i for i, y in enumerate(self_ids) if y == model.config.to_world_token_id]
    content = [i for i, y in enumerate(self_ids) if y != model.config.to_world_token_id]
    world_count, self_count = len(world_ids), len(self_ids)
    sup_count = world_count + self_count
    world_sum, self_sum = out.world_nll.sum(), out.self_nll.sum()
    content_sum, content_count = out.self_nll[content].sum(), len(content)
    return_sum, return_count = out.self_nll[returns].sum(), len(returns)
    non_eos_sum, non_eos_count = out.world_nll[non_eos].sum(), len(non_eos)
    diagnostics, weights = {}, {}
    if capture_diagnostics:
        with torch.no_grad():
            for i, layer in enumerate(model.layers):
                alpha = layer.gdn.alpha_gg.detach().float().tanh().abs()
                diagnostics[f'layer_{i}/alpha_gg_abs_mean'] = float(alpha.mean())
                diagnostics[f'layer_{i}/alpha_gg_abs_max'] = float(alpha.max())
                for name, parameter in layer.named_parameters():
                    if name.startswith(('gs_gate_', 'sw_gate_', 'mod.gate_')):
                        diagnostics[f'layer_{i}/{name}_norm'] = float(parameter.detach().float().norm())
            obs = out.observables or {}
            for name in ('g_rms', 'gdn_state_rms'):
                values = obs.get(name)
                if isinstance(values, tuple):
                    values = torch.stack(values) if values else None
                if values is not None and values.numel():
                    diagnostics[name] = float(values.detach().double().mean())
                    weights[name] = values.numel()
            diagnostics['empty_self_read_steps'] = sum(end == 0 for end in compiled_seq.g_self_end)
    return ColdStartWindowLossOutput(world_sum + self_sum, sup_count, world_sum, world_count,
        non_eos_sum, int(non_eos_count), compiled_seq.bpb_w_utf8_bytes,
        self_sum, self_count, content_sum, int(content_count), return_sum, int(return_count),
        diagnostics, weights, pred_loss_sum=world_sum + self_sum)


_SUM_FIELDS = ('total_loss_sum', 'sup_target_count', 'world_vdoc_nll_sum', 'world_target_count',
               'world_non_eos_nll_sum', 'bpb_w_target_tokens', 'bpb_w_utf8_bytes',
               'self_vself_nll_sum', 'self_vself_target_count', 'self_content_nll_sum',
               'self_content_target_count', 'to_world_nll_sum', 'to_world_target_count',
               'pred_loss_sum', 'act_loss_sum')
_COUNT_FIELDS = {name for name in _SUM_FIELDS if name.endswith(('_count', '_tokens', '_bytes'))}


class StepMetricsAccumulator:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sums = dict.fromkeys(_SUM_FIELDS, 0.0)
        self.missing_bpb_bytes = 0
        self.diagnostic_sums = {}
        self.diagnostic_counts = {}

    def add(self, output: ColdStartWindowLossOutput):
        if output.bpb_w_target_tokens and not output.bpb_w_utf8_bytes:
            self.missing_bpb_bytes += 1
        for name in _SUM_FIELDS:
            value = getattr(output, name)
            self.sums[name] += float(value.detach().double()) if isinstance(value, torch.Tensor) else value
        for name, value in output.diagnostics.items():
            weight = output.diagnostic_weights.get(name, 1)
            self.diagnostic_sums[name] = self.diagnostic_sums.get(name, 0.0) + value * weight
            self.diagnostic_counts[name] = self.diagnostic_counts.get(name, 0) + weight

    update = add

    def compute(self, *, distributed=True, process_group=None, device=None):
        """Reduce detached FP64 numerators/counts, including participation by empty ranks.

        No state is changed: repeated reads never re-reduce previously reduced totals.
        Non-finite real measurements are preserved for the caller's failure policy.
        """
        reduce = distributed and dist.is_available() and dist.is_initialized()
        keys = sorted(self.diagnostic_sums)
        if reduce:
            rank_keys = [None] * dist.get_world_size(process_group)
            dist.all_gather_object(rank_keys, keys, group=process_group)
            keys = sorted({key for rank in rank_keys for key in rank})
        values = [self.sums[name] for name in _SUM_FIELDS]
        for key in keys:
            values.extend((self.diagnostic_sums.get(key, 0.0), self.diagnostic_counts.get(key, 0)))
        values.append(self.missing_bpb_bytes)
        if reduce:
            if device is None:
                device = torch.device('cuda', torch.cuda.current_device()) if dist.get_backend(process_group) == 'nccl' else 'cpu'
            packed = torch.tensor(values, dtype=torch.float64, device=device)
            dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=process_group)
            values = packed.cpu().tolist()
        missing_bpb_bytes = values.pop()
        metrics = dict(zip(_SUM_FIELDS, values))
        for name in _COUNT_FIELDS:
            metrics[name] = int(metrics[name])
        metrics['loss_sum'] = metrics['total_loss_sum']
        metrics['world_nll_sum'] = metrics['world_vdoc_nll_sum']
        metrics['bpb_w_nll_sum'] = metrics['world_non_eos_nll_sum']
        for key, numerator, denominator in (
            ('loss/ce', 'total_loss_sum', 'sup_target_count'),
            ('loss/pred', 'pred_loss_sum', 'sup_target_count'),
            ('loss/act', 'act_loss_sum', 'sup_target_count'),
            ('loss/world_vdoc_ce', 'world_vdoc_nll_sum', 'world_target_count'),
            ('loss/self_vself_ce', 'self_vself_nll_sum', 'self_vself_target_count'),
            ('loss/self_content_ce', 'self_content_nll_sum', 'self_content_target_count'),
            ('loss/to_world_ce', 'to_world_nll_sum', 'to_world_target_count')):
            if metrics[denominator] > 0:
                metrics[key] = metrics[numerator] / metrics[denominator]
        if missing_bpb_bytes:
            metrics['bpb_w_utf8_bytes'] = 0
        if metrics['bpb_w_utf8_bytes'] > 0:
            metrics['bpb_w'] = metrics['bpb_w_nll_sum'] / (metrics['bpb_w_utf8_bytes'] * math.log(2))
        offset = len(_SUM_FIELDS)
        for index, key in enumerate(keys):
            numerator, count = values[offset + 2 * index:offset + 2 * index + 2]
            if key in ('empty_self_read_steps', 'budget_masked_boundaries'):
                metrics['diagnostics/' + key] = numerator
            elif count > 0:
                metrics['diagnostics/' + key] = numerator / count
        return metrics

    finalize = compute


def packed_window_objective(layout, out, scores, *, lambda_act=1.):
    """Unnormalized sums. Only the replayed p and conditional logq carry policy gradients."""
    pred_weights, start_weights, action_weights = [1.], [], []
    for score in scores:
        deltas = score.delta
        k = len(deltas)
        if not k:
            pred_weights.append(1.)
            continue
        pbar, n = score.p_start, score.target_count
        pred_weights.extend((1 - pbar, pbar))
        mean = math.fsum(deltas) / k
        start_weights.append(-n * mean)
        for delta in deltas:
            advantage = (delta - mean) * k / (k - 1) if k > 1 else delta
            action_weights.append(-n * pbar * advantage / k)
    terms = out.world_nll
    if scores:
        sums = torch.segment_reduce(terms, 'sum', lengths=terms.new_tensor(layout.world.lengths,
                                    dtype=torch.long), unsafe=True)
        pred = sums @ terms.new_tensor(pred_weights)
    else:
        pred = terms.sum() if terms.numel() else terms.new_zeros(())
    act = terms.new_zeros(())
    if start_weights:
        act = (out.p_start[layout.start_g] @ terms.new_tensor(start_weights)
               + out.logq @ terms.new_tensor(action_weights))
    return pred + lambda_act * act if lambda_act else pred, pred, act


def reading_window_metrics(model, window, scores, total, pred_sum, act_sum, main_nll, targets, eos_nll):
    row = window.row
    active = [s.p_start for b, s in zip(window.boundaries, scores) if b.can_add_self]
    scalar = model.vocab_legacy.new_tensor
    zeros = scalar(0.)
    return ColdStartWindowLossOutput(scalar(total), targets, scalar(main_nll), targets,
        scalar(main_nll - eos_nll), targets - int(row['is_doc_end']),
        world_byte_counts(row['units'])[1],
        zeros, 0, zeros, 0, zeros, 0,
        diagnostics={'p_start': sum(active) / len(active) if active else 0.,
            'budget_masked_boundaries': sum(not b.can_add_self for b in window.boundaries)},
        diagnostic_weights={'p_start': len(active)},
        pred_loss_sum=scalar(pred_sum), act_loss_sum=scalar(act_sum))
