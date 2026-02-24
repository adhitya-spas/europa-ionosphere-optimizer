"""Train surrogate model on dataset."""
import os
import json
import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, r2_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("WARNING: scikit-learn not available. Install with: pip install scikit-learn")

try:
    import joblib
except ImportError:
    joblib = None


def train_surrogate(train_csv="data/train_dataset.csv", val_csv="data/val_dataset.csv", results_dir="results"):
    """Train RandomForest surrogate and evaluate on validation set (if available).
    
    Returns (model, feature_columns, train_metrics, val_metrics).
    """
    if not SKLEARN_AVAILABLE:
        raise ImportError("scikit-learn is required for training. Install with: pip install scikit-learn")
    
    os.makedirs("models", exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    # Load training dataset
    train_df = pd.read_csv(train_csv)
    print(f"Training set: {len(train_df)} samples")
    
    # Try to load validation dataset (optional)
    val_df = None
    has_validation = False
    if os.path.exists(val_csv):
        try:
            val_df = pd.read_csv(val_csv)
            if len(val_df) > 0:
                has_validation = True
                print(f"Validation set: {len(val_df)} samples")
            else:
                print("Validation file exists but is empty - using train-only mode")
        except Exception as e:
            print(f"Could not load validation file: {e} - using train-only mode")
    else:
        print("No validation file found - using train-only mode")
    
    # Prepare X, y
    score_col = 'score'
    exclude_cols = {'score', 'job_key', 'design_sig'}
    feature_cols = [
        c for c in train_df.columns
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(train_df[c])
    ]
    
    # If validation data exists, ensure feature consistency
    if has_validation:
        feature_cols = [
            c for c in feature_cols
            if c in val_df.columns and pd.api.types.is_numeric_dtype(val_df[c])
        ]
    
    if not feature_cols:
        raise ValueError("No numeric feature columns found after filtering")
    
    X_train = train_df[feature_cols].values
    y_train = train_df[score_col].values
    
    if has_validation:
        X_val = val_df[feature_cols].values
        y_val = val_df[score_col].values
    
    # Train RandomForest
    rf = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1, max_depth=15)
    rf.fit(X_train, y_train)
    
    # Evaluate
    y_train_pred = rf.predict(X_train)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_r2 = r2_score(y_train, y_train_pred)
    
    val_metrics = None
    if has_validation:
        y_val_pred = rf.predict(X_val)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        val_r2 = r2_score(y_val, y_val_pred)
        val_metrics = {'rmse': val_rmse, 'r2': val_r2}
        
        print(f"\nTrain RMSE: {train_rmse:.4f}, R2: {train_r2:.4f}")
        print(f"Val RMSE: {val_rmse:.4f}, R2: {val_r2:.4f}")
        
        # Save validation predictions
        pred_df = pd.DataFrame({
            'y_true': y_val,
            'y_pred': y_val_pred
        })
        pred_df.to_csv(os.path.join(results_dir, 'surrogate_val_pred.csv'), index=False)
    else:
        print(f"\nTrain RMSE: {train_rmse:.4f}, R2: {train_r2:.4f}")
        print("No validation data available for evaluation")

    # Feature importances
    importances = rf.feature_importances_
    top_indices = np.argsort(importances)[-15:][::-1]
    print(f"\nTop 15 feature importances:")
    for i, idx in enumerate(top_indices, 1):
        print(f"  {i}. {feature_cols[idx]}: {importances[idx]:.4f}")

    # Save feature importance diagnostics
    top_k = min(50, len(feature_cols))
    top_import_idx = np.argsort(importances)[-top_k:][::-1]
    feat_df = pd.DataFrame({
        'feature': [feature_cols[i] for i in top_import_idx],
        'importance': [importances[i] for i in top_import_idx]
    })
    feat_df.to_csv(os.path.join(results_dir, 'surrogate_feature_importance.csv'), index=False)
    
    # Save model and features
    if joblib is not None:
        joblib.dump(rf, "models/surrogate_rf.joblib")
    else:
        print("Warning: joblib not available, model not saved")
    
    with open("models/feature_columns.json", "w") as f:
        json.dump(feature_cols, f, indent=2)
    
    return rf, feature_cols, {
        'rmse': train_rmse,
        'r2': train_r2
    }, val_metrics


if __name__ == "__main__":
    train_surrogate()
