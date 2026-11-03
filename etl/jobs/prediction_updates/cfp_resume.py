"""Transparent CFP selection scores in regular-season win equivalents.

Power inputs are frozen at the ranking snapshot, not recomputed from simulated
playoff selections. Championship losses never enter regular-season loss counts.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ResumeWeights:
    schedule: float = 2.0
    quality_win: float = 0.5
    bad_loss: float = 0.0
    third_loss: float = 1.0
    power: float = 0.5


DEFAULT_WEIGHTS = ResumeWeights()


def frozen_power_inputs(team_names, fbs_mask, ranking_projection):
    """Return tied percentiles, top-25 flags, and weak-opponent flags.

    Unknown FBS ratings are neutral and cannot earn a quality-win bonus.
    FCS opponents have zero schedule power and always count as weak opponents.
    """
    raw = np.array([
        pd.to_numeric(ranking_projection.get(team, {}).get('power_score'), errors='coerce')
        for team in team_names
    ], dtype=float)
    known = np.asarray(fbs_mask, dtype=bool) & np.isfinite(raw)
    power = np.where(fbs_mask, 0.5, 0.0)
    quality = np.zeros(len(team_names), dtype=bool)
    weak = ~np.asarray(fbs_mask, dtype=bool)
    if known.any():
        values = pd.Series(raw[known])
        # Average ranks prevent alphabetical ordering from deciding tied ratings.
        percentiles = (values.rank(method='average') - 1) / max(len(values) - 1, 1)
        if len(values) == 1:
            percentiles[:] = 0.5
        power[known] = percentiles.to_numpy()
        quality[known] = values.rank(method='min', ascending=False).to_numpy() <= 25
        weak[known] = percentiles.to_numpy() < 0.5
    return power, quality, weak


def resume_scores(wins, losses, schedule_power, quality_wins, bad_losses,
                  power, weights=DEFAULT_WEIGHTS):
    """Score only observed/simulated outcomes, never deviations from forecasts."""
    losses = np.asarray(losses)
    return (
        np.asarray(wins, dtype=float)
        + weights.schedule * np.asarray(schedule_power)
        + weights.quality_win * np.asarray(quality_wins)
        - weights.bad_loss * np.asarray(bad_losses)
        - weights.third_loss * np.maximum(losses - 2, 0)
        + weights.power * np.asarray(power)
    )


def ranked_indices(scores, indices, team_names):
    """Deterministic ties; independent of input row ordering and RNG draws."""
    return sorted(indices, key=lambda idx: (-float(scores[idx]), team_names[idx]))
