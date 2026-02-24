"""ML planner using supervised imitation of non-ML optimizer."""
import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

from ml_framework_types import DesignConfig
from simulator_core import run_simulation
from scenario_features import scenario_to_features
from design_sampling import design_to_features
from dataset_build_optimized import compute_score
from non_ml_optimization import random_search_optimizer
from baselines_new import uniform_baseline


def scenario_to_planner_features(scenario):
    """Extract scenario features WITHOUT true enhancement center.
    
    Only priors: background_mode, scale parameters, amplitude.
    """
    return {
        'background_mode': float(scenario.background_mode == 'night'),
        'sigma_lat': scenario.enhancement_sigma_lat_deg,
        'sigma_h': scenario.enhancement_sigma_h_km,
        'log10_amplitude': float(np.log10(scenario.enhancement_amplitude))
    }


def build_planner_dataset(scenarios, seed=0, n_trials=30, avg_df_path="avg_df.pkl"):
    """Build dataset of (scenario_features, optimal_design_features).
    
    Uses random_search_optimizer to find near-optimal designs.
    """
    os.makedirs("data", exist_ok=True)
    
    rows = []
    for i, scenario in enumerate(scenarios):
        if hasattr(scenario, 'avg_df_path'):
            scenario.avg_df_path = avg_df_path
        
        print(f"Building planner data {i+1}/{len(scenarios)}...")
        
        rng = np.random.default_rng(seed + i * 1000)
        optimal_design, optimal_score = random_search_optimizer(scenario, rng, 
                                                                 n_trials=n_trials, 
                                                                 seed=seed+i)
        
        if optimal_design is None:
            continue
        
        scen_feats = scenario_to_planner_features(scenario)
        design_feats = design_to_features(optimal_design)
        
        row = {**scen_feats, 
               'N_pass': design_feats['N_pass'],
               'num_angles': design_feats['num_angles'],
               'mean_theta': design_feats['mean_theta'],
               'SNR_HF_DB': design_feats['SNR_HF_DB'],
               'SNR_VHF_DB': design_feats['SNR_VHF_DB'],
               'optimal_score': optimal_score}
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv("data/planner_dataset.csv", index=False)
    print(f"Saved {len(df)} planner training samples")
    return df


def train_planner_model(planner_csv="data/planner_dataset.csv"):
    """Train RandomForest to predict design parameters from scenario.
    
    Targets: N_pass, num_angles, mean_theta.
    Returns trained models dict.
    """
    os.makedirs("models", exist_ok=True)
    
    df = pd.read_csv(planner_csv)
    
    feature_cols = ['background_mode', 'sigma_lat', 'sigma_h', 'log10_amplitude']
    target_cols = ['N_pass', 'num_angles', 'mean_theta']
    
    X = df[feature_cols].values
    
    models = {}
    for target in target_cols:
        y = df[target].values
        
        rf = RandomForestRegressor(n_estimators=100, random_state=0, max_depth=10)
        rf.fit(X, y)
        
        y_pred = rf.predict(X)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        print(f"{target}: RMSE={rmse:.4f}")
        
        models[target] = rf
    
    # Save models
    if HAS_JOBLIB:
        joblib.dump(models, "models/planner_models.joblib")
    else:
        import pickle
        with open("models/planner_models.pkl", "wb") as f:
            pickle.dump(models, f)
    
    with open("models/planner_features.json", "w") as f:
        json.dump(feature_cols, f, indent=2)
    
    return models, feature_cols


def propose_design_from_planner(scenario, models=None, feature_cols=None):
    """Predict design from scenario using trained planner.
    
    Returns DesignConfig.
    """
    if models is None:
        if HAS_JOBLIB and os.path.exists("models/planner_models.joblib"):
            models = joblib.load("models/planner_models.joblib")
        elif os.path.exists("models/planner_models.pkl"):
            import pickle
            with open("models/planner_models.pkl", "rb") as f:
                models = pickle.load(f)
        else:
            raise FileNotFoundError("No planner models found")
    
    if feature_cols is None:
        with open("models/planner_features.json", "r") as f:
            feature_cols = json.load(f)
    
    scen_feats = scenario_to_planner_features(scenario)
    X = np.array([scen_feats[col] for col in feature_cols]).reshape(1, -1)
    
    N_pass_pred = models['N_pass'].predict(X)[0]
    num_angles_pred = models['num_angles'].predict(X)[0]
    mean_theta_pred = models['mean_theta'].predict(X)[0]
    
    # Clip to valid ranges
    N_pass = int(np.clip(N_pass_pred, 40, 120))
    num_angles = int(np.clip(num_angles_pred, 3, 8))
    mean_theta = np.clip(mean_theta_pred, 50, 80)
    
    # Generate theta_list centered around mean_theta
    theta_span = 30
    theta_min = max(45, mean_theta - theta_span/2)
    theta_max = min(88, mean_theta + theta_span/2)
    theta_list = np.linspace(theta_min, theta_max, num_angles).tolist()
    
    return DesignConfig(
        N_pass=N_pass,
        number_of_points=N_pass,
        theta_list=theta_list,
        SNR_HF_DB=30.0,
        SNR_VHF_DB=30.0,
        ADD_DELAY_NOISE=False,
        ADD_VTEC_NOISE=False
    )


def evaluate_planner(scenarios, seed=0, avg_df_path="avg_df.pkl"):
    """Compare baseline vs non-ML optimized vs ML planner.
    
    Returns DataFrame with scores and improvements.
    """
    models, feature_cols = train_planner_model() if not os.path.exists("models/planner_models.joblib") else (None, None)
    
    rows = []
    for scenario_id, scenario in enumerate(scenarios):
        if hasattr(scenario, 'avg_df_path'):
            scenario.avg_df_path = avg_df_path
        
        print(f"Evaluating scenario {scenario_id} ({scenario.background_mode})...")
        
        # Baseline
        design_baseline = uniform_baseline()
        try:
            result_baseline = run_simulation(scenario, design_baseline, seed=seed+scenario_id)
            score_baseline = compute_score(result_baseline['metrics'], 
                                          design_to_features(design_baseline))
        except Exception:
            score_baseline = np.inf
        
        # Non-ML optimized
        rng = np.random.default_rng(seed + scenario_id * 1000)
        design_opt, score_opt = random_search_optimizer(scenario, rng, n_trials=30, 
                                                        seed=seed+scenario_id)
        
        # ML planner
        try:
            design_ml = propose_design_from_planner(scenario, models, feature_cols)
            result_ml = run_simulation(scenario, design_ml, seed=seed+scenario_id+500)
            score_ml = compute_score(result_ml['metrics'], design_to_features(design_ml))
        except Exception as e:
            print(f"  ML planner error: {str(e)[:50]}")
            score_ml = np.inf
        
        rows.append({
            'scenario_id': scenario_id,
            'background': scenario.background_mode,
            'baseline_score': score_baseline,
            'optimized_score': score_opt if score_opt != np.inf else np.nan,
            'ml_planner_score': score_ml if score_ml != np.inf else np.nan,
            'ml_vs_baseline_pct': ((score_baseline - score_ml) / score_baseline * 100) 
                                  if score_ml != np.inf else np.nan,
            'ml_vs_optimized_pct': ((score_opt - score_ml) / score_opt * 100) 
                                   if score_ml != np.inf and score_opt != np.inf else np.nan
        })
    
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from scenario_sampling import make_splits
    
    train_scen, _, test_scen = make_splits(n_total=20, seed=0)
    
    # Build dataset
    df_planner = build_planner_dataset(train_scen[:10], seed=0, n_trials=20)
    
    # Train
    models, feature_cols = train_planner_model()
    
    # Evaluate
    df_eval = evaluate_planner(test_scen[:3], seed=0)
    print("\n" + "="*70)
    print("ML PLANNER EVALUATION")
    print("="*70)
    print(df_eval)
