"""Binary Particle Swarm Optimization (BPSO) for unsupervised feature selection."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from nacc.config import BPSO_CONFIG
from nacc.feature_selection.ga import evaluate_feature_subset_fitness


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def run_bpso_feature_selection(
    X: np.ndarray,
    feature_names: list[str],
    n_particles: int = BPSO_CONFIG["n_particles"],
    iterations: int = BPSO_CONFIG["iterations"],
    inertia: float = BPSO_CONFIG["inertia"],
    cognitive: float = BPSO_CONFIG["cognitive"],
    social: float = BPSO_CONFIG["social"],
    min_features: int = BPSO_CONFIG["min_features"],
    alpha: float = BPSO_CONFIG["alpha"],
    beta: float = BPSO_CONFIG["beta"],
    selection_ratio: float = 0.10,
    random_state: int = 42,
) -> Tuple[list[str], list[Dict[str, float]]]:
    """Run BPSO feature selection and return (selected_feature_names, history)."""
    rng = np.random.default_rng(random_state)
    n_features = X.shape[1]
    n_init_sel = max(min_features, int(n_features * selection_ratio))

    positions = np.zeros((n_particles, n_features), dtype=int)
    for i in range(n_particles):
        idx = rng.choice(n_features, size=min(n_init_sel, n_features), replace=False)
        positions[i, idx] = 1
    velocities = rng.uniform(-1.0, 1.0, size=(n_particles, n_features))

    pbest_pos = positions.copy()
    pbest_fit = np.full(n_particles, -np.inf)
    gbest_pos = positions[0].copy()
    gbest_fit = -np.inf

    history: list[Dict[str, float]] = []

    for it in range(iterations):
        fits = np.array([
            evaluate_feature_subset_fitness(
                X, positions[i], min_features=min_features, alpha=alpha, beta=beta, random_state=random_state
            )
            for i in range(n_particles)
        ])

        improved = fits > pbest_fit
        pbest_fit[improved] = fits[improved]
        pbest_pos[improved] = positions[improved].copy()

        best_idx = int(np.argmax(pbest_fit))
        if pbest_fit[best_idx] > gbest_fit:
            gbest_fit = float(pbest_fit[best_idx])
            gbest_pos = pbest_pos[best_idx].copy()

        history.append({
            "iteration": it + 1,
            "best_fitness": float(gbest_fit),
            "mean_fitness": float(np.mean(fits)),
            "n_selected": int(gbest_pos.sum()),
        })

        r1 = rng.random(positions.shape)
        r2 = rng.random(positions.shape)
        velocities = np.clip(
            inertia * velocities
            + cognitive * r1 * (pbest_pos - positions)
            + social * r2 * (gbest_pos - positions),
            -6.0,
            6.0,
        )
        probs = _sigmoid(velocities)
        positions = (rng.random(positions.shape) < probs).astype(int)

        for i in range(n_particles):
            if positions[i].sum() < min_features:
                zero_idx = np.flatnonzero(positions[i] == 0)
                need = min(min_features - int(positions[i].sum()), len(zero_idx))
                if need > 0:
                    positions[i, rng.choice(zero_idx, size=need, replace=False)] = 1

    selected_names = [feature_names[i] for i in np.flatnonzero(gbest_pos)]
    return selected_names, history
