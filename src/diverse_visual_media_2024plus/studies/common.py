"""Result-bundle helpers shared across task adapters."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..metrics import paired_bootstrap
from ..runtime import DEFAULT_SEED


def finalize(frame: pd.DataFrame, output: Path, *, metric: str, higher_is_better: bool, short: str) -> pd.DataFrame:
    required = {"sample_id", "condition", "baseline_value", "improvement_value"}
    if not required.issubset(frame.columns):
        raise ValueError(f"per-sample frame missing {sorted(required - set(frame.columns))}")
    rows = []
    for offset, (condition, group) in enumerate(frame.groupby("condition", sort=False)):
        before = group.baseline_value.to_numpy(float)
        after = group.improvement_value.to_numpy(float)
        oriented_before = before if higher_is_better else -before
        oriented_after = after if higher_is_better else -after
        delta, low, high = paired_bootstrap(oriented_before, oriented_after, seed=DEFAULT_SEED + offset)
        rows.append({
            "condition": condition,
            "samples": len(group),
            "metric": metric,
            "higher_is_better": higher_is_better,
            "baseline": before.mean(),
            "improvement": after.mean(),
            "benefit_delta": delta,
            "benefit_ci_low": low,
            "benefit_ci_high": high,
        })
    summary = pd.DataFrame(rows)
    frame.to_csv(output / "per_sample.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)

    x = np.arange(len(summary))
    fig, axis = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    bars_a = axis.bar(x - 0.18, summary.baseline, 0.36, label="Baseline", color="#B64A50")
    bars_b = axis.bar(x + 0.18, summary.improvement, 0.36, label="Intervention", color="#187C7A")
    axis.bar_label(bars_a, fmt="%.3f", fontsize=8, padding=2)
    axis.bar_label(bars_b, fmt="%.3f", fontsize=8, padding=2)
    axis.set_xticks(x, [value.replace("_", " ").title() for value in summary.condition])
    axis.set_ylabel(metric)
    axis.set_title(f"{short}: paired baseline and intervention")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(output / "metric_by_condition.png", dpi=180)
    plt.close(fig)
    return summary
