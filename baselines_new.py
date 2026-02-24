"""Baseline measurement strategies for comparison."""
import numpy as np
import pandas as pd
from ml_framework_types import DesignConfig
from simulator_core import run_simulation
from dataset_build_optimized import compute_score
from design_sampling import design_to_features


def uniform_baseline():
    """Standard fixed design."""
    return DesignConfig(
        N_pass=90,
        number_of_points=90,
        theta_list=[45.0, 55.0, 65.0, 75.0],
        SNR_HF_DB=30.0,
        SNR_VHF_DB=30.0,
        ADD_DELAY_NOISE=False,
        ADD_VTEC_NOISE=False
    )


def max_rays_baseline():
    """Maximum coverage design."""
    return DesignConfig(
        N_pass=120,
        number_of_points=120,
        theta_list=[45.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 88.0],
        SNR_HF_DB=30.0,
        SNR_VHF_DB=30.0,
        ADD_DELAY_NOISE=False,
        ADD_VTEC_NOISE=False
    )


def hf_heavy_baseline():
    """HF-focused design with many angles."""
    return DesignConfig(
        N_pass=60,
        number_of_points=60,
        theta_list=[45.0, 55.0, 60.0, 65.0, 70.0, 75.0],
        SNR_HF_DB=25.0,
        SNR_VHF_DB=30.0,
        ADD_DELAY_NOISE=False,
        ADD_VTEC_NOISE=False
    )


def vhf_heavy_baseline():
    """VHF-focused design with few angles."""
    return DesignConfig(
        N_pass=120,
        number_of_points=120,
        theta_list=[60.0, 70.0, 80.0],
        SNR_HF_DB=30.0,
        SNR_VHF_DB=30.0,
        ADD_DELAY_NOISE=False,
        ADD_VTEC_NOISE=False
    )


def evaluate_baselines(scenarios, seed=0, avg_df_path="avg_df.pkl"):
    """Evaluate all baseline designs on scenarios.
    
    Returns DataFrame with columns:
    [baseline_name, scenario_id, score, rmse, peak_lat_err, peak_alt_err, total_rays]
    """
    baselines = {
        'uniform': uniform_baseline(),
        'max_rays': max_rays_baseline(),
        'hf_heavy': hf_heavy_baseline(),
        'vhf_heavy': vhf_heavy_baseline()
    }
    
    rows = []
    for scenario_id, scenario in enumerate(scenarios):
        if hasattr(scenario, 'avg_df_path'):
            scenario.avg_df_path = avg_df_path
        
        for baseline_name, design in baselines.items():
            try:
                result = run_simulation(scenario, design, seed=seed+scenario_id)
                metrics = result['metrics']
                design_feats = design_to_features(design)
                score = compute_score(metrics, design_feats)
                
                rows.append({
                    'baseline_name': baseline_name,
                    'scenario_id': scenario_id,
                    'background': scenario.background_mode,
                    'score': score,
                    'rmse': metrics['rmse_map'],
                    'peak_lat_err': metrics['peak_lat_err_deg'],
                    'peak_alt_err': metrics['peak_alt_err_km'],
                    'total_rays': design_feats['total_rays']
                })
            except Exception as e:
                print(f"  {baseline_name} scenario {scenario_id}: {str(e)[:50]}")
    
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from scenario_sampling import make_splits
    
    _, _, test_scen = make_splits(n_total=10, seed=0)
    df = evaluate_baselines(test_scen[:3], seed=0)
    print(df)
