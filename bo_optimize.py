"""Bayesian optimization to propose best designs for scenarios."""
import json
import numpy as np
from design_sampling import sample_design, design_to_features
from scenario_features import scenario_to_features
from simulator_core import run_simulation
from dataset_build_optimized import compute_score

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False


def propose_design_for_scenario(scenario, rng, rf, feature_cols, n_candidates=500, kappa=2.0):
    """Propose best design for a scenario using Bayesian optimization.
    
    1. Generate n_candidates random designs
    2. For each, predict score using surrogate + uncertainty
    3. Select design with best LCB = mean - kappa*std
    4. Return (best_design, predicted_score, predicted_std)
    """
    candidates = []
    predictions = []
    
    scen_features = scenario_to_features(scenario)
    
    for _ in range(n_candidates):
        d = sample_design(rng)
        design_features = design_to_features(d)
        
        # Merge features and convert to numpy array in correct order
        combined = {**scen_features, **design_features}
        X = np.array([combined[col] for col in feature_cols]).reshape(1, -1)
        
        # Predict mean and std across trees
        preds = np.array([tree.predict(X)[0] for tree in rf.estimators_])
        mean_pred = np.mean(preds)
        std_pred = np.std(preds)
        
        candidates.append(d)
        predictions.append((mean_pred, std_pred))
    
    # LCB acquisition: minimize (lower is better)
    lcbs = [mean - kappa * std for mean, std in predictions]
    best_idx = np.argmin(lcbs)
    
    best_design = candidates[best_idx]
    best_mean, best_std = predictions[best_idx]
    
    return best_design, best_mean, best_std


if __name__ == "__main__":
    from ml_framework_types import ScenarioConfig
    from scenario_sampling import sample_scenario
    
    if HAS_JOBLIB:
        rf = joblib.load("models/surrogate_rf.joblib")
    else:
        import pickle
        with open("models/surrogate_rf.joblib", "rb") as f:
            rf = pickle.load(f)
    
    with open("models/feature_columns.json", "r") as f:
        feature_cols = json.load(f)
    
    scenario = sample_scenario(np.random.default_rng(42))
    rng = np.random.default_rng(100)
    
    best_design, mean, std = propose_design_for_scenario(scenario, rng, rf, feature_cols)
    print(f"Proposed design: N_pass={best_design.N_pass}, SNR_VHF={best_design.SNR_VHF_DB}")
    print(f"Predicted score: {mean:.4f} ± {std:.4f}")
