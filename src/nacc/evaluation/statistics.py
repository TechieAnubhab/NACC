"""Statistical evaluation utilities (Wilcoxon signed-rank + Holm-Bonferroni)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


def paired_wilcoxon_holm(
    comparisons: dict[str, tuple[Sequence[float], Sequence[float]]],
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run paired Wilcoxon signed-rank tests with Holm-Bonferroni correction."""
    names = list(comparisons.keys())
    stats, pvals = [], []
    for name in names:
        a, b = comparisons[name]
        a_arr = np.asarray(a, dtype=float)
        b_arr = np.asarray(b, dtype=float)
        if np.allclose(a_arr, b_arr):
            stats.append(0.0)
            pvals.append(1.0)
        else:
            res = wilcoxon(a_arr, b_arr)
            stats.append(float(res.statistic))
            pvals.append(float(res.pvalue))

    reject, pvals_corr, _, _ = multipletests(pvals, alpha=alpha, method="holm")
    return pd.DataFrame({
        "Comparison": names,
        "Statistic": stats,
        "p_value": pvals,
        "p_value_holm": pvals_corr,
        "Significant": reject,
    })
