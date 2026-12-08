# Contributing to NACC

Thank you for contributing to NACC (**Noise-Aware Consensus Clustering**)!

## Development Setup

```bash
git clone https://github.com/TechieAnubhab/NACC.git
cd NACC
pip install -e ".[dev]"
```

Run the test suite before and after your changes:

```bash
python -m pytest -v
```

## Guidelines

1. **Zero Label Leakage:** Ground-truth labels (`y`) must never be read or referenced inside preprocessing (`src/nacc/data/preprocess.py`), feature scoring, sample reliability estimation, $K$ selection (`n_clusters=None`), or clustering algorithms. Labels are permitted strictly post-hoc in `src/nacc/evaluation/`.
2. **Adding a New Clustering Method:**
   - Implement a `fit_predict_<name>(X: np.ndarray, n_clusters: int | None, random_state: int = 42) -> np.ndarray` function in [`src/nacc/clustering/methods.py`](src/nacc/clustering/methods.py).
   - Register it in `ALL_METHODS`, `METHOD_REGISTRY`, and update `check_method_feasibility` if it has $O(N^2)$ memory or runtime limits.
   - Ensure unit tests in [`tests/test_methods.py`](tests/test_methods.py) cover both `fixed_k` and `unknown_k` execution.
3. **Pull Requests:** Keep commits focused, include docstrings and type annotations for new functions, and verify GitHub Actions CI passes cleanly across Python `3.10–3.12`.
