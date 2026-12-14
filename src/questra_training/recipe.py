"""Validated, serializable training inputs shared by the CLI and platform."""
from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
from typing import Literal

from .param_groups import PARAM_GROUP_SPECS


@dataclass
class TrainingRecipe:
    recipe_kind: Literal['cold_start', 'autonomous', 'overfit', 'perf_bench'] = 'cold_start'
    stage: Literal['cold_start', 'autonomous'] = 'cold_start'
    init_mode: Literal['initialize_from', 'resume', 'auto'] = 'initialize_from'
    init_bundle_dir: str | None = None
    checkpoints_dir: str = 'checkpoints'
    bundles_dir: str = 'bundles'
    output_result_path: str = 'result.json'
    target_batch_world_tokens: int = 16384
    schedule_total_world_tokens: int | None = None  # Resolve from the complete split, never max_steps.
    betas: tuple[float, float] = (0.9, 0.98)
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.065
    decay_ratio: float = 0.10
    min_lr_ratio: float = 0.20
    lambda_act: float = 1.0
    num_candidates_k: int = 4
    backbone_lr_override: float | None = None
    group_overrides: dict[str, dict[str, float]] = field(default_factory=dict)
    max_steps: int | None = None
    keep_local_checkpoints: int = 3
    checkpoint_every_steps: int | None = None
    checkpoint_every_world_tokens: int | None = None
    gradient_checkpointing: bool = True
    run_seed: int = 20261206
    plan_seed: int = 20261206

    def __post_init__(self):
        for name, choices in (('recipe_kind', ('cold_start', 'autonomous', 'overfit', 'perf_bench')),
                              ('stage', ('cold_start', 'autonomous')),
                              ('init_mode', ('initialize_from', 'resume', 'auto'))):
            if getattr(self, name) not in choices:
                raise ValueError(f'{name} must be one of {choices}')
        if self.recipe_kind in ('cold_start', 'autonomous') and self.recipe_kind != self.stage:
            raise ValueError('recipe_kind and stage disagree')
        for name in ('init_bundle_dir', 'checkpoints_dir', 'bundles_dir', 'output_result_path'):
            value = getattr(self, name)
            if value is None and name == 'init_bundle_dir':
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} must be a nonempty path string')
        for name in ('target_batch_world_tokens', 'schedule_total_world_tokens', 'num_candidates_k',
                     'max_steps', 'keep_local_checkpoints', 'checkpoint_every_steps',
                     'checkpoint_every_world_tokens', 'run_seed', 'plan_seed'):
            value = getattr(self, name)
            if value is None and name in ('schedule_total_world_tokens', 'max_steps',
                                         'checkpoint_every_steps', 'checkpoint_every_world_tokens'):
                continue
            minimum = 0 if name in ('run_seed', 'plan_seed') else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        if type(self.gradient_checkpointing) is not bool:
            raise ValueError('gradient_checkpointing must be boolean')
        for name in ('eps', 'max_grad_norm', 'backbone_lr_override', 'lambda_act',
                     'warmup_ratio', 'decay_ratio', 'min_lr_ratio'):
            value = getattr(self, name)
            if value is None and name == 'backbone_lr_override':
                continue
            _number(name, value, positive=name in ('eps', 'max_grad_norm', 'backbone_lr_override'))
            if name.endswith('_ratio') and value > 1:
                raise ValueError(f'{name} must be <= 1')
        if self.warmup_ratio + self.decay_ratio > 1:
            raise ValueError('warmup and decay overlap')
        if not isinstance(self.betas, (list, tuple)) or len(self.betas) != 2:
            raise ValueError('betas must contain exactly two numbers')
        for beta in self.betas:
            _number('beta', beta)
            if beta >= 1:
                raise ValueError('betas must be < 1')
        self.betas = tuple(self.betas)
        if not isinstance(self.group_overrides, dict) or set(self.group_overrides) - PARAM_GROUP_SPECS.keys():
            raise ValueError('unknown parameter group override')
        for group, overrides in self.group_overrides.items():
            if not isinstance(overrides, dict) or set(overrides) - {'lr', 'weight_decay'}:
                raise ValueError(f'{group}: only lr and weight_decay may be overridden')
            if self.stage == 'cold_start' and group == 'bias_to_self' and overrides:
                raise ValueError('cold-start b_to_self must stay frozen')
            for key, value in overrides.items():
                _number(f'{group}.{key}', value)
        # No writes here. A fresh initialization must not share a continuation directory.
        if self.init_mode == 'initialize_from':
            directory = Path(self.checkpoints_dir)
            if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
                raise ValueError('initialize_from requires an empty checkpoints_dir')

    def to_dict(self):
        result = asdict(self)
        result['betas'] = list(self.betas)
        return result

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) - {f.name for f in fields(cls)}:
            raise ValueError('recipe must be an object containing only known fields')
        return cls(**data)

    def to_json(self, path=None):
        text = json.dumps(self.to_dict(), sort_keys=True, indent=2, allow_nan=False) + '\n'
        if path is not None:
            Path(path).write_text(text, encoding='utf-8')
        return text

    @classmethod
    def from_json(cls, path_or_json):
        text = str(path_or_json)
        return cls.from_dict(json.loads(text if text.lstrip().startswith('{')
                                        else Path(text).read_text(encoding='utf-8')))


def _number(name, value, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')


def make_cold_start_recipe(**overrides):
    return TrainingRecipe(**(dict(recipe_kind='cold_start', stage='cold_start') | overrides))


def make_autonomous_recipe(**overrides):
    return TrainingRecipe(**(dict(recipe_kind='autonomous', stage='autonomous',
        target_batch_world_tokens=65536, betas=(0.9, 0.95), warmup_ratio=6.55 / 196.0,
        decay_ratio=0.20, min_lr_ratio=0.10, checkpoint_every_world_tokens=5_000_000) | overrides))


def make_overfit_recipe(**overrides):
    return make_cold_start_recipe(**(dict(recipe_kind='overfit') | overrides))


def make_perf_bench_recipe(**overrides):
    return make_cold_start_recipe(**(dict(recipe_kind='perf_bench') | overrides))


def recipe_json_schema():
    """Draft 2020-12 schema; cross-field and filesystem checks also run on load."""
    defaults = TrainingRecipe(init_mode='auto').to_dict()
    defaults['init_mode'] = 'initialize_from'
    properties = {}
    optional_ints = {'schedule_total_world_tokens', 'max_steps', 'checkpoint_every_steps',
                     'checkpoint_every_world_tokens'}
    for name, value in defaults.items():
        if name in optional_ints:
            spec = dict(type=['integer', 'null'], minimum=1)
        elif name == 'init_bundle_dir':
            spec = dict(type=['string', 'null'], minLength=1)
        elif name == 'backbone_lr_override':
            spec = dict(type=['number', 'null'], exclusiveMinimum=0)
        elif name == 'betas':
            spec = dict(type='array', minItems=2, maxItems=2,
                        items=dict(type='number', minimum=0, exclusiveMaximum=1))
        elif name == 'group_overrides':
            spec = dict(type='object', additionalProperties=False, properties={
                group: dict(type='object', additionalProperties=False, properties={
                    key: dict(type='number', minimum=0) for key in ('lr', 'weight_decay')})
                for group in PARAM_GROUP_SPECS})
        elif type(value) is bool:
            spec = dict(type='boolean')
        elif type(value) is int:
            spec = dict(type='integer', minimum=0 if name.endswith('_seed') else 1)
        elif type(value) is float:
            spec = dict(type='number', minimum=0)
            if name in ('eps', 'max_grad_norm'):
                spec = dict(type='number', exclusiveMinimum=0)
            if name.endswith('_ratio'):
                spec['maximum'] = 1
        else:
            spec = dict(type='string', minLength=1)
        properties[name] = spec | {'default': value}
    for name, choices in (('recipe_kind', ['cold_start', 'autonomous', 'overfit', 'perf_bench']),
                          ('stage', ['cold_start', 'autonomous']),
                          ('init_mode', ['initialize_from', 'resume', 'auto'])):
        properties[name]['enum'] = choices
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'type': 'object',
            'additionalProperties': False, 'properties': properties}
