"""Scenario sampling for ML training."""
import numpy as np
from ml_framework_types import ScenarioConfig


def loguniform(rng, low, high):
    """Sample from LogUniform(low, high)."""
    return np.exp(rng.uniform(np.log(low), np.log(high)))


def sample_scenario(rng, avg_df_path="avg_df.pkl"):
    """Generate one random scenario for training."""
    return ScenarioConfig(
        background_mode=rng.choice(['day', 'night']),
        enhancement_lat0_deg=rng.uniform(-6.0, 6.0),
        enhancement_h0_km=rng.uniform(200.0, 500.0),
        enhancement_sigma_lat_deg=rng.uniform(0.3, 2.0),
        enhancement_sigma_h_km=rng.uniform(10.0, 80.0),
        enhancement_amplitude=loguniform(rng, 1e10, 8e11),
        avg_df_path=avg_df_path,
    )


def make_splits(n_total=1000, seed=0, train_frac=0.8, val_frac=0.1, avg_df_path="avg_df.pkl"):
    """Generate train/val/test splits of scenarios.
    
    Returns (train_scenarios, val_scenarios, test_scenarios).
    """
    rng = np.random.default_rng(seed)
    
    # Generate all scenarios
    scenarios = [sample_scenario(rng, avg_df_path) for _ in range(n_total)]
    
    # Compute split sizes
    n_train = int(n_total * train_frac)
    n_val = int(n_total * val_frac)
    
    # Split deterministically
    train = scenarios[:n_train]
    val = scenarios[n_train:n_train + n_val]
    test = scenarios[n_train + n_val:]
    
    return train, val, test
