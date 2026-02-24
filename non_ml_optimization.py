"""Non-ML optimization strategies using physics evaluations."""
import numpy as np
import pandas as pd
from ml_framework_types import DesignConfig
from simulator_core import run_simulation
from design_sampling import sample_design, design_to_features
from dataset_build_optimized import compute_score
from baselines_new import uniform_baseline


def random_search_optimizer(scenario, rng, n_trials=50, seed=0):
    """Sample random designs and return best.
    
    Returns (best_design, best_score).
    """
    best_design = None
    best_score = np.inf
    
    for i in range(n_trials):
        design = sample_design(rng)
        try:
            result = run_simulation(scenario, design, seed=seed+i)
            score = compute_score(result['metrics'], design_to_features(design))
            
            if score < best_score:
                best_score = score
                best_design = design
        except Exception:
            pass
    
    return best_design, best_score


def small_grid_search(scenario, seed=0):
    """Evaluate small hand-defined grid.
    
    Returns (best_design, best_score).
    """
    N_pass_options = [40, 90, 120]
    theta_sets = {
        'low': [45.0, 55.0, 65.0],
        'mid': [55.0, 65.0, 75.0],
        'wide': [45.0, 60.0, 75.0, 88.0]
    }
    
    best_design = None
    best_score = np.inf
    
    trial_id = 0
    for N_pass in N_pass_options:
        for theta_name, theta_list in theta_sets.items():
            design = DesignConfig(
                N_pass=N_pass,
                number_of_points=N_pass,
                theta_list=theta_list,
                SNR_HF_DB=30.0,
                SNR_VHF_DB=30.0,
                ADD_DELAY_NOISE=False,
                ADD_VTEC_NOISE=False
            )
            
            try:
                result = run_simulation(scenario, design, seed=seed+trial_id)
                score = compute_score(result['metrics'], design_to_features(design))
                
                if score < best_score:
                    best_score = score
                    best_design = design
            except Exception:
                pass
            
            trial_id += 1
    
    return best_design, best_score


def compare_optimizers(scenarios, seed=0, avg_df_path="avg_df.pkl"):
    """Compare baseline vs random_search vs grid_search.
    
    Returns DataFrame with improvement metrics.
    """
    rows = []
    
    for scenario_id, scenario in enumerate(scenarios):
        if hasattr(scenario, 'avg_df_path'):
            scenario.avg_df_path = avg_df_path
        
        print(f"Optimizing scenario {scenario_id} ({scenario.background_mode})...")
        
        # Baseline
        baseline_design = uniform_baseline()
        try:
            result_baseline = run_simulation(scenario, baseline_design, seed=seed+scenario_id)
            score_baseline = compute_score(result_baseline['metrics'], 
                                          design_to_features(baseline_design))
        except Exception:
            score_baseline = np.inf
        
        # Random search
        rng = np.random.default_rng(seed + scenario_id * 1000)
        design_random, score_random = random_search_optimizer(scenario, rng, n_trials=50, 
                                                               seed=seed+scenario_id)
        
        # Grid search
        design_grid, score_grid = small_grid_search(scenario, seed=seed+scenario_id)
        
        rows.append({
            'scenario_id': scenario_id,
            'background': scenario.background_mode,
            'baseline_score': score_baseline,
            'random_score': score_random if score_random != np.inf else np.nan,
            'grid_score': score_grid if score_grid != np.inf else np.nan,
            'random_improvement_pct': ((score_baseline - score_random) / score_baseline * 100) 
                                      if score_random != np.inf else np.nan,
            'grid_improvement_pct': ((score_baseline - score_grid) / score_baseline * 100) 
                                    if score_grid != np.inf else np.nan
        })
    
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from scenario_sampling import make_splits
    
    _, _, test_scen = make_splits(n_total=10, seed=0)
    df = compare_optimizers(test_scen[:3], seed=0)
    print(df)
