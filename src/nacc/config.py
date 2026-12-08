"""Central configuration and default parameters for the NACC pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

DATASETS = ["prostate", "leukemia", "colon", "srbct", "lung"]

DEFAULT_K_VALUES = {
    "prostate": {"GA": 2, "BPSO": 3},
    "leukemia": {"GA": 2, "BPSO": 4},
    "colon": {"GA": 2, "BPSO": 2},
    "srbct": {"GA": 6, "BPSO": 6},
    "lung": {"GA": 2, "BPSO": 2},
}

GA_CONFIG = {
    "population_size": 20,
    "generations": 10,
    "mutation_rate": 0.05,
    "crossover_rate": 0.8,
    "min_features": 5,
    "alpha": 0.7,
    "beta": 0.3,
}

BPSO_CONFIG = {
    "n_particles": 20,
    "iterations": 10,
    "inertia": 0.7,
    "cognitive": 1.5,
    "social": 1.5,
    "min_features": 5,
    "alpha": 0.7,
    "beta": 0.3,
}

NOISE_LEVELS = [0.05, 0.10, 0.20, 0.30]
N_REPEATS = 10
RANDOM_SEED = 42
