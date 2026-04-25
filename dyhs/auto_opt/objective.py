from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ObjectiveWeights:
    accuracy_loss: float = 1.0
    dsp: float = 1.0
    bram: float = 1.0
    lut: float = 0.5
    ff: float = 0.25
    latency: float = 0.1
    clock: float = 0.1
    violation: float = 100.0


def _float_or_none(value: Any) -> float | None:
    if value in (None, '', 'N/A'):
        return None
    try:
        return float(str(value).replace(',', ''))
    except ValueError:
        return None


def _ratio(metrics: dict[str, Any], used_key: str, available_key: str) -> float:
    used = _float_or_none(metrics.get(used_key))
    available = _float_or_none(metrics.get(available_key))
    if used is None:
        return 0.0
    if available is None or available <= 0:
        return used
    return used / available


def score_record(
    record: dict[str, Any],
    weights: ObjectiveWeights | None = None,
    budgets: dict[str, float] | None = None,
) -> dict[str, Any]:
    weights = weights or ObjectiveWeights()
    budgets = budgets or {}
    metrics = record.get('metrics', {})

    accuracy_loss = float(record.get('accuracy_loss', metrics.get('accuracy_loss', 0.0)) or 0.0)
    dsp = _ratio(metrics, 'dsp', 'available_dsp')
    bram = _ratio(metrics, 'bram_18k', 'available_bram_18k')
    lut = _ratio(metrics, 'lut', 'available_lut')
    ff = _ratio(metrics, 'ff', 'available_ff')

    latency_value = _float_or_none(metrics.get('latency_worst') or metrics.get('latency_best')) or 0.0
    latency_budget = budgets.get('latency') or max(latency_value, 1.0)
    latency = latency_value / latency_budget

    estimated_clock = _float_or_none(metrics.get('estimated_clock'))
    target_clock = _float_or_none(metrics.get('target_clock'))
    clock = 0.0
    if estimated_clock is not None and target_clock is not None and target_clock > 0:
        clock = estimated_clock / target_clock

    violations = {
        'dsp': max(0.0, dsp - budgets.get('dsp_ratio', 1.0)),
        'bram': max(0.0, bram - budgets.get('bram_ratio', 1.0)),
        'lut': max(0.0, lut - budgets.get('lut_ratio', 1.0)),
        'ff': max(0.0, ff - budgets.get('ff_ratio', 1.0)),
        'latency': max(0.0, latency_value - budgets['latency']) if 'latency' in budgets else 0.0,
        'clock': max(0.0, clock - 1.0),
    }
    violation_penalty = sum(violations.values())

    score = (
        weights.accuracy_loss * accuracy_loss
        + weights.dsp * dsp
        + weights.bram * bram
        + weights.lut * lut
        + weights.ff * ff
        + weights.latency * latency
        + weights.clock * clock
        + weights.violation * violation_penalty
    )

    return {
        'objective': score,
        'terms': {
            'accuracy_loss': accuracy_loss,
            'dsp_ratio': dsp,
            'bram_ratio': bram,
            'lut_ratio': lut,
            'ff_ratio': ff,
            'latency_ratio': latency,
            'clock_ratio': clock,
            'violation_penalty': violation_penalty,
        },
        'violations': violations,
        'weights': asdict(weights),
    }
