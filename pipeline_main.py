#!/usr/bin/env python3
"""
Europa Ionosphere ML Optimization Pipeline - Main
Clean, cached, checkpointed pipeline with progress tracking.

Usage:
  python pipeline_main.py                    # Run with defaults
  python pipeline_main.py --steps dataset,train,bo
  python pipeline_main.py --resume           # Resume from checkpoints
  python pipeline_main.py --n_total 500 --seed 42
"""
import os
import sys
import json
import time
import hashlib
import logging
import argparse
import numpy as np
import signal
from datetime import datetime
from pathlib import Path

# Global flag for graceful shutdown
_SHUTDOWN_REQUESTED = False

def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully."""
    global _SHUTDOWN_REQUESTED
    _SHUTDOWN_REQUESTED = True
    print("\n[INTERRUPT] Graceful shutdown requested. Finishing current operation...")
    print("[INTERRUPT] Press Ctrl+C again to force exit.")

# Register signal handler
signal.signal(signal.SIGINT, signal_handler)

# ============================================================================
# MAIN CONFIGURATION - Edit these constants
# ============================================================================

# Scenario and Design Parameters
N_TOTAL = 50                     # Total scenarios to sample (start small for testing)
M_TRAIN = 3                      # Designs per training scenario  
M_VAL = 2                        # Designs per validation scenario
M_TEST = 1                       # Designs per test scenario
SEED = 0                         # Master random seed

# Hardware Configuration
MAX_WORKERS = 2                  # Conservative worker count for memory safety
CONTINUE_ON_ERROR = False        # Stop on first error vs continue

# File Paths
AVG_DF_PATH = "avg_df.pkl"      # Pre-computed background ionosphere data
DATA_DIR = "data"               # Training datasets
MODELS_DIR = "models"           # Trained models
CACHE_DIR = "cache"             # Simulation cache (geometry, etc.)
CHECKPOINT_DIR = "checkpoints"   # Step completion markers
LOGS_DIR = "logs"               # Pipeline logs  
RESULTS_DIR = "results"         # Final results and figures

# Step Control (set False to skip)
RUN_DATASET = True              # Step 1: Build training dataset
RUN_TRAIN = True                # Step 2: Train surrogate model
RUN_BO = True                   # Step 3: Bayesian optimization
RUN_BASELINES = False           # Step 4: Baseline strategies
RUN_NONML = False               # Step 5: Non-ML optimization
RUN_PLANNER = False             # Step 6: ML planner

# Simulation Parameters (for faster testing)
FAST_MODE = True                 # Use reduced iterations for testing
N_ITERS_FAST = 10               # Reduced iterations for fast testing
N_ITERS_FULL = 50               # Full iterations for production
BO_N_TEST = 3                   # Test scenarios for BO
BO_N_CANDIDATES = 100           # Candidate designs per scenario (500 for production)
BASELINE_N_TEST = 5             # Test scenarios for baselines
NONML_N_TEST = 5               # Test scenarios for non-ML

# Surrogate Model Parameters  
RF_N_ESTIMATORS = 200           # RandomForest trees
RF_MAX_DEPTH = 15               # Tree depth
RF_RANDOM_STATE = 0             # Model reproducibility

# Progress Reporting
PROGRESS_INTERVAL = 5           # Show progress every N samples
LOG_LEVEL = "INFO"              # DEBUG, INFO, WARNING, ERROR

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def setup_directories():
    """Create all required directories."""
    dirs = [DATA_DIR, MODELS_DIR, CACHE_DIR, CHECKPOINT_DIR, LOGS_DIR, RESULTS_DIR]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, 'figures'), exist_ok=True)


def setup_logger():
    """Setup logger with file and console output."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    
    log_file = os.path.join(LOGS_DIR, f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    logger = logging.getLogger('pipeline')
    logger.setLevel(getattr(logging, LOG_LEVEL))
    
    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(getattr(logging, LOG_LEVEL))
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger, log_file


def compute_config_hash():
    """Compute hash of key configuration parameters for cache validation."""
    config_str = f"{N_TOTAL}_{M_TRAIN}_{M_VAL}_{SEED}_{AVG_DF_PATH}"
    return hashlib.md5(config_str.encode()).hexdigest()[:8]


def save_checkpoint(step_name, data=None):
    """Save step completion checkpoint."""
    checkpoint_file = os.path.join(CHECKPOINT_DIR, f"{step_name}.json")
    checkpoint_data = {
        'step': step_name,
        'timestamp': datetime.now().isoformat(),
        'config_hash': compute_config_hash(),
        'data': data or {}
    }
    with open(checkpoint_file, 'w') as f:
        json.dump(checkpoint_data, f, indent=2)


def load_checkpoint(step_name):
    """Load step checkpoint if exists and valid."""
    checkpoint_file = os.path.join(CHECKPOINT_DIR, f"{step_name}.json")
    if not os.path.exists(checkpoint_file):
        return None
    
    try:
        with open(checkpoint_file, 'r') as f:
            checkpoint = json.load(f)
        
        # Validate config hash
        if checkpoint.get('config_hash') == compute_config_hash():
            return checkpoint
        else:
            return None  # Config changed, checkpoint invalid
    except Exception:
        return None


def check_prerequisites(logger):
    """Check all prerequisites before running."""
    logger.info("[INIT] Checking prerequisites...")
    
    # Check avg_df.pkl
    if not os.path.exists(AVG_DF_PATH):
        logger.error(f"[INIT] MISSING: {AVG_DF_PATH}")
        logger.error("[INIT] Please generate it using the averaging script.")
        return False
    
    logger.info(f"[INIT] Found {AVG_DF_PATH}")
    setup_directories()
    logger.info("[INIT] Output directories ready")
    return True


# ============================================================================
# STEP IMPLEMENTATIONS
# ============================================================================

def step_dataset(logger):
    """Step 1: Build or resume training dataset with caching."""
    step_name = "dataset"
    logger.info("\n" + "="*60)
    logger.info("[DATASET] STEP 1: BUILDING TRAINING DATASET")
    logger.info("="*60)
    
    # Check checkpoint
    checkpoint = load_checkpoint(step_name)
    train_file = os.path.join(DATA_DIR, 'train_dataset.csv')
    val_file = os.path.join(DATA_DIR, 'val_dataset.csv')
    
    if checkpoint and os.path.exists(train_file) and os.path.exists(val_file):
        logger.info("[DATASET] Found valid checkpoint and datasets, skipping...")
        return True
    
    try:
        logger.info("[DATASET] Starting dataset generation...")
        logger.info(f"[DATASET] Config: n_total={N_TOTAL}, M_train={M_TRAIN}, M_val={M_VAL}")
        logger.info(f"[DATASET] Using {MAX_WORKERS} workers for parallel processing")
        
        from dataset_build_optimized import build_dataset
        
        start_time = time.time()
        train_df, val_df = build_dataset(
            n_total=N_TOTAL,
            M_train=M_TRAIN,
            M_val=M_VAL,
            seed=SEED,
            avg_df_path=AVG_DF_PATH,
            max_workers=MAX_WORKERS
        )
        elapsed = time.time() - start_time
        
        if train_df is None or val_df is None:
            logger.error("[DATASET] Dataset building failed")
            return False
        
        # Save checkpoint
        save_checkpoint(step_name, {
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'elapsed_min': elapsed / 60
        })
        
        logger.info(f"[DATASET] ✓ Complete: {len(train_df)} train, {len(val_df)} val samples")
        logger.info(f"[DATASET] Time: {elapsed/60:.1f} minutes")
        return True
        
    except Exception as e:
        logger.error(f"[DATASET] ✗ FAILED: {str(e)}")
        return False


def step_train(logger):
    """Step 2: Train surrogate model with caching."""
    step_name = "train"
    logger.info("\n" + "="*60)
    logger.info("[TRAIN] STEP 2: TRAINING SURROGATE MODEL")
    logger.info("="*60)
    
    # Check checkpoint
    checkpoint = load_checkpoint(step_name)
    model_file = os.path.join(MODELS_DIR, 'surrogate_rf.joblib')
    features_file = os.path.join(MODELS_DIR, 'feature_columns.json')
    
    if checkpoint and os.path.exists(model_file) and os.path.exists(features_file):
        logger.info("[TRAIN] Found valid checkpoint and model, skipping...")
        return True
    
    try:
        logger.info("[TRAIN] Training RandomForest surrogate...")
        logger.info(f"[TRAIN] Config: {RF_N_ESTIMATORS} trees, max_depth={RF_MAX_DEPTH}")
        
        from surrogate_train import train_surrogate
        
        train_csv = os.path.join(DATA_DIR, 'train_dataset.csv')
        val_csv = os.path.join(DATA_DIR, 'val_dataset.csv')
        
        start_time = time.time()
        models, feature_cols, train_m, val_m = train_surrogate(
            train_csv=train_csv,
            val_csv=val_csv,
            results_dir=RESULTS_DIR
        )
        elapsed = time.time() - start_time
        
        # Save metrics
        metrics_file = os.path.join(RESULTS_DIR, 'surrogate_metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump({
                'train': train_m,
                'validation': val_m,  # Will be None if no validation data
                'config': {
                    'n_total': N_TOTAL,
                    'M_train': M_TRAIN,
                    'M_val': M_VAL,
                    'seed': SEED,
                    'rf_n_estimators': RF_N_ESTIMATORS,
                    'rf_max_depth': RF_MAX_DEPTH
                }
            }, f, indent=2)
        
        # Save checkpoint
        checkpoint_data = {
            'train_rmse': train_m['rmse'],
            'train_r2': train_m['r2'],
            'n_features': len(feature_cols),
            'elapsed_min': elapsed / 60
        }
        if val_m is not None:
            checkpoint_data.update({
                'val_rmse': val_m['rmse'],
                'val_r2': val_m['r2']
            })
        save_checkpoint(step_name, checkpoint_data)
        
        logger.info(f"[TRAIN] ✓ Model trained in {elapsed/60:.1f} minutes")
        logger.info(f"[TRAIN] Train RMSE: {train_m['rmse']:.4f}, R²: {train_m['r2']:.4f}")
        if val_m is not None:
            logger.info(f"[TRAIN] Val RMSE: {val_m['rmse']:.4f}, R²: {val_m['r2']:.4f}")
        else:
            logger.info("[TRAIN] No validation metrics (no validation data)")
        return True
        
    except Exception as e:
        logger.error(f"[TRAIN] ✗ FAILED: {str(e)}")
        return False


def step_bo(logger):
    """Step 3: Bayesian optimization with caching."""
    step_name = "bo"
    logger.info("\n" + "="*60)
    logger.info("[BO] STEP 3: BAYESIAN OPTIMIZATION")
    logger.info("="*60)
    
    # Check checkpoint
    checkpoint = load_checkpoint(step_name)
    results_file = os.path.join(RESULTS_DIR, 'bo.csv')
    
    if checkpoint and os.path.exists(results_file):
        logger.info("[BO] Found valid checkpoint and results, skipping...")
        return True
    
    try:
        import pandas as pd
        import json
        from scenario_sampling import make_splits
        from bo_optimize import propose_design_for_scenario
        from design_sampling import sample_design, design_to_features
        from simulator_core import run_simulation
        from dataset_build_optimized import compute_score
        from baselines_new import uniform_baseline
        
        logger.info(f"[BO] Loading test scenarios (evaluating {BO_N_TEST} scenarios)...")
        
        _, _, test_scen = make_splits(
            n_total=N_TOTAL,
            seed=SEED,
            avg_df_path=AVG_DF_PATH
        )
        
        if len(test_scen) == 0:
            logger.warning("[BO] No test scenarios available")
            return True
        
        n_eval = min(BO_N_TEST, len(test_scen))
        logger.info(f"[BO] Testing on {n_eval} scenarios with {BO_N_CANDIDATES} candidates each")
        
        # Load trained model
        try:
            import joblib
            rf = joblib.load(os.path.join(MODELS_DIR, 'surrogate_rf.joblib'))
        except:
            import pickle
            with open(os.path.join(MODELS_DIR, 'surrogate_rf.joblib'), 'rb') as f:
                rf = pickle.load(f)
        
        with open(os.path.join(MODELS_DIR, 'feature_columns.json'), 'r') as f:
            feature_cols = json.load(f)
        
        logger.info("[BO] Model loaded, running optimization...")
        
        rng = np.random.default_rng(SEED + 1000)
        improvements = []
        rows = []
        baseline_design = uniform_baseline()
        
        start_time = time.time()
        for i, s in enumerate(test_scen[:n_eval]):
            logger.info(f"[BO] Processing scenario {i+1}/{n_eval}...")
            
            d_random = sample_design(rng)
            
            try:
                # Baseline
                logger.info(f"[SIM] Running baseline simulation {i+1}/{n_eval}...")
                result_baseline = run_simulation(s, baseline_design, seed=SEED + i + 1000)
                baseline_feats = design_to_features(baseline_design)
                score_baseline = compute_score(result_baseline['metrics'], baseline_feats)
                
                # Random
                logger.info(f"[SIM] Running random simulation {i+1}/{n_eval}...")
                result_random = run_simulation(s, d_random, seed=SEED + i)
                random_feats = design_to_features(d_random)
                score_random = compute_score(result_random['metrics'], random_feats)
                
                # BO
                logger.info(f"[SIM] Running BO optimization {i+1}/{n_eval}...")
                d_bo, pred_score, _ = propose_design_for_scenario(
                    s, rng, rf, feature_cols, n_candidates=BO_N_CANDIDATES
                )
                result_bo = run_simulation(s, d_bo, seed=SEED + i + 100)
                bo_feats = design_to_features(d_bo)
                score_bo = compute_score(result_bo['metrics'], bo_feats)
                
                improvement = None
                if score_random > 0:
                    improvement = (score_random - score_bo) / score_random * 100
                    improvements.append(improvement)
                
                row = {
                    'scenario_id': int(i),
                    'background_mode': str(s.background_mode),
                    'baseline_score': float(score_baseline),
                    'random_score': float(score_random),
                    'bo_score': float(score_bo),
                    'improvement_pct': float(improvement) if improvement is not None else None,
                    'bo_N_pass': int(d_bo.N_pass),
                    'bo_theta_list': json.dumps([int(x) for x in d_bo.theta_list]),
                    'bo_SNR_HF_DB': float(d_bo.SNR_HF_DB),
                    'bo_SNR_VHF_DB': float(d_bo.SNR_VHF_DB),
                    'baseline_total_rays': int(baseline_feats.get('total_rays', 0)) if baseline_feats.get('total_rays') is not None else None,
                    'random_total_rays': int(random_feats.get('total_rays', 0)) if random_feats.get('total_rays') is not None else None,
                    'bo_total_rays': int(bo_feats.get('total_rays', 0)) if bo_feats.get('total_rays') is not None else None,
                }
                rows.append(row)
                
                logger.info(f"[BO] Scenario {i+1}: baseline={score_baseline:.4f}, "
                           f"random={score_random:.4f}, BO={score_bo:.4f}")
                if improvement is not None:
                    logger.info(f"[BO] Improvement: {improvement:.1f}%")
                    
            except Exception as e:
                logger.warning(f"[BO] Scenario {i+1} failed: {str(e)[:50]}")
        
        elapsed = time.time() - start_time
        
        # Save results
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(results_file, index=False)
        
        # Save checkpoint
        mean_improvement = np.mean(improvements) if improvements else 0
        save_checkpoint(step_name, {
            'n_scenarios': len(rows),
            'mean_improvement_pct': mean_improvement,
            'elapsed_min': elapsed / 60
        })
        
        if improvements:
            logger.info(f"[BO] ✓ Complete: mean improvement = {mean_improvement:.1f}%")
        else:
            logger.warning("[BO] ✓ Complete with errors")
        logger.info(f"[BO] Time: {elapsed/60:.1f} minutes")
        return True
        
    except Exception as e:
        logger.error(f"[BO] ✗ FAILED: {str(e)}")
        return False


def step_baselines(logger):
    """Step 4: Baseline strategies with caching."""
    step_name = "baselines"
    logger.info("\n" + "="*60)
    logger.info("[BASELINES] STEP 4: BASELINE STRATEGIES")
    logger.info("="*60)
    
    # Check checkpoint
    checkpoint = load_checkpoint(step_name)
    results_file = os.path.join(RESULTS_DIR, 'baselines.csv')
    
    if checkpoint and os.path.exists(results_file):
        logger.info("[BASELINES] Found valid checkpoint and results, skipping...")
        return True
    
    try:
        import pandas as pd
        from scenario_sampling import make_splits
        from baselines_new import evaluate_baselines
        
        logger.info(f"[BASELINES] Evaluating baseline strategies on {BASELINE_N_TEST} scenarios...")
        
        _, _, test_scen = make_splits(
            n_total=N_TOTAL,
            seed=SEED,
            avg_df_path=AVG_DF_PATH
        )
        
        start_time = time.time()
        df = evaluate_baselines(
            test_scen[:BASELINE_N_TEST], 
            seed=SEED, 
            avg_df_path=AVG_DF_PATH
        )
        elapsed = time.time() - start_time
        
        df.to_csv(results_file, index=False)
        
        # Save checkpoint
        save_checkpoint(step_name, {
            'n_samples': len(df),
            'elapsed_min': elapsed / 60
        })
        
        logger.info(f"[BASELINES] ✓ Complete: {len(df)} samples in {elapsed/60:.1f} minutes")
        return True
        
    except Exception as e:
        logger.error(f"[BASELINES] ✗ FAILED: {str(e)}")
        return False


def step_nonml(logger):
    """Step 5: Non-ML optimization with caching."""
    step_name = "nonml"
    logger.info("\n" + "="*60)
    logger.info("[NONML] STEP 5: NON-ML OPTIMIZATION")
    logger.info("="*60)
    
    # Check checkpoint
    checkpoint = load_checkpoint(step_name)
    results_file = os.path.join(RESULTS_DIR, 'nonml.csv')
    
    if checkpoint and os.path.exists(results_file):
        logger.info("[NONML] Found valid checkpoint and results, skipping...")
        return True
    
    try:
        import pandas as pd
        from scenario_sampling import make_splits
        from non_ml_optimization import compare_optimizers
        
        logger.info(f"[NONML] Running non-ML optimizers on {NONML_N_TEST} scenarios...")
        
        _, _, test_scen = make_splits(
            n_total=N_TOTAL,
            seed=SEED,
            avg_df_path=AVG_DF_PATH
        )
        
        start_time = time.time()
        df = compare_optimizers(
            test_scen[:NONML_N_TEST], 
            seed=SEED,
            avg_df_path=AVG_DF_PATH
        )
        elapsed = time.time() - start_time
        
        df.to_csv(results_file, index=False)
        
        # Save checkpoint
        save_checkpoint(step_name, {
            'n_scenarios': len(df),
            'elapsed_min': elapsed / 60
        })
        
        logger.info(f"[NONML] ✓ Complete: {len(df)} scenarios in {elapsed/60:.1f} minutes")
        return True
        
    except Exception as e:
        logger.error(f"[NONML] ✗ FAILED: {str(e)}")
        return False


def step_planner(logger):
    """Step 6: ML planner with caching."""
    step_name = "planner"
    logger.info("\n" + "="*60)
    logger.info("[PLANNER] STEP 6: ML PLANNER")
    logger.info("="*60)
    
    # Check checkpoint
    checkpoint = load_checkpoint(step_name)
    
    if checkpoint:
        logger.info("[PLANNER] Found valid checkpoint, skipping...")
        return True
    
    try:
        from scenario_sampling import make_splits
        from ml_planner import build_planner_dataset, train_planner_model, evaluate_planner
        
        logger.info("[PLANNER] Building planner dataset...")
        train_scen, _, test_scen = make_splits(
            n_total=N_TOTAL,
            seed=SEED,
            avg_df_path=AVG_DF_PATH
        )
        
        start_time = time.time()
        
        logger.info("[PLANNER] Building training data...")
        df_data = build_planner_dataset(
            train_scen[:10], seed=SEED, n_trials=20,
            avg_df_path=AVG_DF_PATH
        )
        
        logger.info("[PLANNER] Training model...")
        models, feature_cols = train_planner_model()
        
        logger.info("[PLANNER] Evaluating...")
        df_eval = evaluate_planner(test_scen[:5], seed=SEED,
                                  avg_df_path=AVG_DF_PATH)
        
        elapsed = time.time() - start_time
        
        # Save checkpoint
        save_checkpoint(step_name, {
            'elapsed_min': elapsed / 60
        })
        
        logger.info(f"[PLANNER] ✓ Complete in {elapsed/60:.1f} minutes")
        return True
        
    except Exception as e:
        logger.error(f"[PLANNER] ✗ FAILED: {str(e)}")
        return False


# ============================================================================
# MAIN PIPELINE ORCHESTRATION
# ============================================================================

def create_summary_report(logger):
    """Create consolidated summary of all results."""
    logger.info("\n[SUMMARY] Creating results summary...")
    
    try:
        import pandas as pd
        
        # Load available results
        results_files = {
            'baselines': os.path.join(RESULTS_DIR, 'baselines.csv'),
            'nonml': os.path.join(RESULTS_DIR, 'nonml.csv'),
            'bo': os.path.join(RESULTS_DIR, 'bo.csv')
        }
        
        summary_data = {}
        for name, file_path in results_files.items():
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                summary_data[name] = df
        
        if summary_data:
            # Create consolidated summary
            summary_path = os.path.join(RESULTS_DIR, 'pipeline_summary.json')
            
            summary = {
                'config': {
                    'n_total': N_TOTAL,
                    'seed': SEED,
                    'timestamp': datetime.now().isoformat()
                },
                'results': {}
            }
            
            for name, df in summary_data.items():
                summary['results'][name] = {
                    'n_samples': len(df),
                    'columns': list(df.columns)
                }
            
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2)
                
            logger.info(f"[SUMMARY] ✓ Summary saved to {summary_path}")
        else:
            logger.info("[SUMMARY] No results files found to summarize")
            
    except Exception as e:
        logger.warning(f"[SUMMARY] Failed to create summary: {str(e)}")


def run_pipeline(logger, config, dry_run=False):
    """Execute the main pipeline."""
    
    logger.info("\n" + "="*60)
    logger.info("EUROPA IONOSPHERE ML OPTIMIZATION PIPELINE")
    logger.info("="*60)
    logger.info(f"Configuration Hash: {compute_config_hash()}")
    logger.info(f"N_TOTAL: {config['n_total']}, Seed: {config['seed']}")
    logger.info(f"Workers: {config['max_workers']}, Continue on error: {config['continue_on_error']}")
    
    if dry_run:
        logger.info("\n[DRY RUN] Would execute these steps:")
        steps = []
        if config['run_dataset']: steps.append("1:DATASET")
        if config['run_train']: steps.append("2:TRAIN") 
        if config['run_bo']: steps.append("3:BO")
        if config['run_baselines']: steps.append("4:BASELINES")
        if config['run_nonml']: steps.append("5:NONML")
        if config['run_planner']: steps.append("6:PLANNER")
        logger.info(f"Steps: {' → '.join(steps)}")
        return True
    
    # Check prerequisites
    if not check_prerequisites(logger):
        return False
    
    # Set fast mode environment variable for testing
    if FAST_MODE:
        os.environ['FAST_MODE'] = 'true'
        logger.info(f"[INIT] Fast mode enabled (reduced iterations for testing)")
    else:
        os.environ.pop('FAST_MODE', None)
    
    np.random.seed(config['seed'])
    start_time = time.time()
    
    # Define steps
    steps = [
        ('dataset', 'Dataset Building', config['run_dataset'], step_dataset),
        ('train', 'Surrogate Training', config['run_train'], step_train),
        ('bo', 'Bayesian Optimization', config['run_bo'], step_bo),
        ('baselines', 'Baseline Strategies', config['run_baselines'], step_baselines),
        ('nonml', 'Non-ML Optimization', config['run_nonml'], step_nonml),
        ('planner', 'ML Planner', config['run_planner'], step_planner),
    ]
    
    # Execute steps
    passed = 0
    failed = 0
    
    for step_id, step_desc, enabled, step_fn in steps:
        if not enabled:
            logger.info(f"\n[SKIP] {step_desc}")
            continue
        
        success = step_fn(logger)
        
        if success:
            passed += 1
        else:
            failed += 1
            if not config['continue_on_error']:
                logger.error(f"\n[STOP] Pipeline halted due to error (use --continue_on_error to continue)")
                break
    
    # Create summary
    total_time = time.time() - start_time
    create_summary_report(logger)
    
    # Final summary
    logger.info("\n" + "="*60)
    logger.info("PIPELINE SUMMARY")
    logger.info("="*60)
    logger.info(f"Total time: {total_time/60:.1f} minutes")
    logger.info(f"Steps completed: {passed}")
    logger.info(f"Steps failed: {failed}")
    
    if failed == 0:
        logger.info("[SUCCESS] ✓ All executed steps completed successfully!")
        return True
    else:
        logger.error(f"[PARTIAL] ✗ {failed} steps failed")
        return False


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Europa Ionosphere ML Optimization Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline_main.py                    # Run all enabled steps
  python pipeline_main.py --steps dataset,train,bo
  python pipeline_main.py --resume          # Resume from checkpoints  
  python pipeline_main.py --n_total 500 --seed 42
  python pipeline_main.py --dry_run         # Preview execution
  python pipeline_main.py --continue_on_error
        """
    )
    
    # Step selection
    parser.add_argument('--steps', type=str, 
                       help='Comma-separated steps: dataset,train,bo,baselines,nonml,planner')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from existing checkpoints')
    parser.add_argument('--dry_run', action='store_true',
                       help='Preview steps without execution')
    
    # Configuration overrides
    parser.add_argument('--n_total', type=int, help='Total scenarios to sample')
    parser.add_argument('--seed', type=int, help='Random seed')
    parser.add_argument('--max_workers', type=int, help='Parallel workers')
    parser.add_argument('--M_train', type=int, help='Designs per training scenario')
    parser.add_argument('--M_val', type=int, help='Designs per validation scenario')
    
    # Execution control
    parser.add_argument('--continue_on_error', action='store_true',
                       help='Continue on errors instead of stopping')
    
    return parser.parse_args()


def main():
    """Main entry point."""
    # Declare globals first before any usage
    global N_TOTAL, M_TRAIN, M_VAL, SEED, MAX_WORKERS, CONTINUE_ON_ERROR
    
    args = parse_args()
    
    # Create configuration
    config = {
        'n_total': args.n_total or N_TOTAL,
        'M_train': args.M_train or M_TRAIN,
        'M_val': args.M_val or M_VAL,
        'seed': args.seed or SEED,
        'max_workers': args.max_workers or MAX_WORKERS,
        'continue_on_error': args.continue_on_error or CONTINUE_ON_ERROR,
        'run_dataset': RUN_DATASET,
        'run_train': RUN_TRAIN,
        'run_bo': RUN_BO,
        'run_baselines': RUN_BASELINES,
        'run_nonml': RUN_NONML,
        'run_planner': RUN_PLANNER,
    }
    
    # Handle step selection
    if args.steps:
        # Disable all first
        config.update({
            'run_dataset': False,
            'run_train': False,
            'run_bo': False, 
            'run_baselines': False,
            'run_nonml': False,
            'run_planner': False,
        })
        
        # Enable selected steps
        step_map = {
            'dataset': 'run_dataset',
            'train': 'run_train',
            'bo': 'run_bo',
            'baselines': 'run_baselines',
            'nonml': 'run_nonml',
            'planner': 'run_planner',
        }
        
        for step in args.steps.split(','):
            step = step.strip().lower()
            if step in step_map:
                config[step_map[step]] = True
            else:
                print(f"Error: Unknown step '{step}'", file=sys.stderr)
                return 1
    
    # Update globals with config (for checkpoint validation)
    N_TOTAL = config['n_total']
    M_TRAIN = config['M_train']
    M_VAL = config['M_val']
    SEED = config['seed']
    MAX_WORKERS = config['max_workers']
    CONTINUE_ON_ERROR = config['continue_on_error']
    
    # Setup logging
    logger, log_file = setup_logger()
    logger.info(f"Pipeline started - Log: {log_file}")
    
    # Run pipeline
    success = run_pipeline(logger, config, dry_run=args.dry_run)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())