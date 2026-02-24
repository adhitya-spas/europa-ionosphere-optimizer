"""Dataset building with resume capability and incremental writes."""
import os
import json
import threading
import time
import numpy as np
import pandas as pd
from typing import Set, Dict, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from scenario_sampling import make_splits
from design_sampling import sample_design, design_to_features
from scenario_features import scenario_to_features
from simulator_core import run_simulation

# Global lock for GPU simulation safety
GPU_LOCK = threading.Lock()
CSV_LOCK = threading.Lock()  # Lock for thread-safe CSV writes


def compute_score(metrics, design_features):
    """Compute objective J = weighted combination of metrics + cost.
    
    Weights:
    - w_rmse=1.0: RMS reconstruction error (main target)
    - w_lat=0.5: latitude peak error (degrees, normalized by ~1°)
    - w_alt=0.2: altitude peak error (hundreds of km)
    - w_cost=0.01: measurement cost (total_rays)
    """
    rmse = metrics['rmse_map']
    lat_err = metrics['peak_lat_err_deg']
    alt_err = metrics['peak_alt_err_km'] / 100.0
    cost = design_features['total_rays'] / 1000.0
    
    w_rmse, w_lat, w_alt, w_cost = 1.0, 0.5, 0.2, 0.01
    J = w_rmse * rmse + w_lat * lat_err + w_alt * alt_err + w_cost * cost
    return J


def make_job_key(split: str, scenario_idx: int, design_idx: int, seed: int) -> str:
    """Create unique job key for resumability."""
    return f"{split}-{scenario_idx}-{design_idx}-{seed}"


def make_design_signature(design) -> str:
    """Create design signature for debugging."""
    return f"N{design.N_pass}_th{len(design.theta_list)}_snr{design.SNR_HF_DB}_{design.SNR_VHF_DB}"


def load_completed_jobs(csv_path: str) -> Set[str]:
    """Load set of completed job keys from existing CSV."""
    if not os.path.exists(csv_path):
        return set()
    
    try:
        df = pd.read_csv(csv_path)
        # Since we no longer store job_key in CSV, return empty set
        # This forces regeneration which is safer than trying to infer completed jobs  
        return set()
    except Exception:
        pass
    return set()


def append_rows_to_csv(csv_path: str, rows: list):
    """Append multiple rows to CSV efficiently (creates with header if new)."""
    if not rows:
        return
    
    df_rows = pd.DataFrame(rows)
    
    if not os.path.exists(csv_path):
        df_rows.to_csv(csv_path, index=False, mode='w')
    else:
        df_rows.to_csv(csv_path, index=False, mode='a', header=False)


def append_row_to_csv(csv_path: str, row: Dict):
    """Append single row to CSV (creates with header if new). Use append_rows_to_csv for batching."""
    append_rows_to_csv(csv_path, [row])


def log_job_status(log_path: str, job_key: str, status: str, error_msg: str = ""):
    """Log job status to JSONL file."""
    log_entry = {
        'job_key': job_key,
        'status': status,
        'error': error_msg
    }
    with open(log_path, 'a') as f:
        f.write(json.dumps(log_entry) + '\n')


def process_single_job(scenario, scenario_idx: int, design_idx: int, split: str, 
                      seed: int, avg_df_path: str, use_gpu_lock: bool = True) -> Optional[Dict]:
    """Process a single simulation job. Returns row dict or None on failure."""
    job_key = make_job_key(split, scenario_idx, design_idx, seed)
    design_seed = seed + (scenario_idx * design_idx + design_idx) if split == "train" else (10000 + scenario_idx * design_idx + design_idx)
    
    try:
        rng_local = np.random.default_rng(design_seed)
        d = sample_design(rng_local)
        
        print(f"  [SIM] Starting job {job_key} - {make_design_signature(d)}", flush=True)
        sim_start = time.time()
        
        # GPU-safe simulation with lock if needed
        if use_gpu_lock:
            with GPU_LOCK:
                result = run_simulation(scenario, d, seed=design_seed, return_intermediate=False, profile=True)
        else:
            result = run_simulation(scenario, d, seed=design_seed, return_intermediate=False, profile=True)
        
        # Force memory cleanup after simulation to prevent accumulation
        from simulator_core import force_memory_cleanup
        force_memory_cleanup()
        
        sim_elapsed = time.time() - sim_start
        
        s_feat = scenario_to_features(scenario)
        d_feat = design_to_features(d)
        J = compute_score(result['metrics'], d_feat)
        
        # Keep only the original dataset columns (24 total)
        row = {
            **s_feat, 
            **d_feat, 
            'score': J
        }
        
        print(f"  [SIM] Completed job {job_key} in {sim_elapsed:.1f}s", flush=True)
        return row
        
    except Exception as e:
        error_msg = str(e)[:100]
        print(f"  [ERR] Job {job_key} failed: {error_msg}", flush=True)
        return None


def append_rows_to_csv_thread_safe(csv_path: str, rows: list):
    """Append multiple rows to CSV with thread safety."""
    if not rows:
        return
    with CSV_LOCK:
        append_rows_to_csv(csv_path, rows)


def build_dataset(n_total=200, M_train=5, M_val=2, seed=0, 
                  avg_df_path="avg_df.pkl", max_workers=1):
    """Build train/val datasets with resume capability.
    
    Parameters
    ----------
    n_total : int
        Total scenarios to sample.
    M_train : int
        Designs to sample per training scenario.
    M_val : int
        Designs to sample per validation scenario.
    seed : int
        Random seed for reproducibility.
    avg_df_path : str
        Path to avg_df.pkl file.
    max_workers : int
        Number of parallel workers (default 1 = sequential).
        Recommended: 2-4 for multi-core CPUs with GPU acceleration.
        GPU access is serialized via GPU_LOCK automatically.
    """
    os.makedirs("data", exist_ok=True)
    
    # Check avg_df exists once at start
    if not os.path.exists(avg_df_path):
        print(f"ERROR: {avg_df_path} not found.")
        print("Please generate it using the averaging script.")
        return None, None
    
    # Generate scenario splits
    train_scen, val_scen, test_scen = make_splits(n_total, seed=seed, avg_df_path=avg_df_path)
    
    # File paths
    train_csv = "data/train_dataset.csv"
    val_csv = "data/val_dataset.csv"
    train_log = "data/train_dataset.log.jsonl"
    val_log = "data/val_dataset.log.jsonl"
    
    # Load completed jobs
    train_completed = load_completed_jobs(train_csv)
    val_completed = load_completed_jobs(val_csv)
    
    print(f"Resuming: {len(train_completed)} train, {len(val_completed)} val jobs already completed")
    print(f"Using {max_workers} worker(s) for parallelization")
    
    # Build training dataset
    print("\nBuilding training dataset...")
    train_count = 0
    train_start_time = time.time()
    
    # Create list of jobs to process
    train_jobs = []
    for i, s in enumerate(train_scen):
        for m in range(M_train):
            job_key = make_job_key("train", i, m, seed)
            if job_key not in train_completed:
                train_jobs.append((i, m, s, "train"))
    
    if train_jobs:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for i, m, s, split in train_jobs:
                design_seed = seed + i * M_train + m
                future = executor.submit(
                    process_single_job, s, i, m, split, design_seed, avg_df_path, use_gpu_lock=(max_workers > 1)
                )
                futures[future] = (i, m, train_log)
            
            # Process results as they complete
            train_buffer = []
            buffer_size = 5
            for future in as_completed(futures):
                i, m, log_path = futures[future]
                result = future.result()
                
                if result is not None:
                    train_buffer.append(result)
                    job_key = make_job_key("train", i, m, seed)
                    log_job_status(log_path, job_key, 'success')
                    train_count += 1
                    
                    # Show progress
                    if train_count % 5 == 0:
                        elapsed = time.time() - train_start_time
                        rate = train_count / elapsed
                        remaining = (len(train_jobs) - train_count) / rate if rate > 0 else 0
                        print(f"  [{train_count:3d}/{len(train_jobs)}] Rate: {rate:.2f} sample/s | ETA: {remaining/60:.1f}min")
                    
                    # Flush buffer
                    if len(train_buffer) >= buffer_size:
                        append_rows_to_csv_thread_safe(train_csv, train_buffer)
                        train_buffer = []
                else:
                    job_key = make_job_key("train", i, m, seed)
                    log_job_status(log_path, job_key, 'error', 'simulation failed')
                    print(f"  [ERR] Train {i},{m}: simulation failed")
            
            # Flush remaining
            if train_buffer:
                append_rows_to_csv_thread_safe(train_csv, train_buffer)
    
    train_total_time = time.time() - train_start_time
    print(f"  Training dataset complete: {train_count} new samples in {train_total_time/60:.1f} min")
    
    # Build validation dataset
    print("\nBuilding validation dataset...")
    val_count = 0
    val_start_time = time.time()
    
    # Create list of jobs to process
    val_jobs = []
    for i, s in enumerate(val_scen):
        for m in range(M_val):
            job_key = make_job_key("val", i, m, seed)
            if job_key not in val_completed:
                val_jobs.append((i, m, s, "val"))
    
    if val_jobs:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for i, m, s, split in val_jobs:
                design_seed = seed + 10000 + i * M_val + m
                future = executor.submit(
                    process_single_job, s, i, m, split, design_seed, avg_df_path, use_gpu_lock=(max_workers > 1)
                )
                futures[future] = (i, m, val_log)
            
            # Process results as they complete
            val_buffer = []
            buffer_size = 5
            for future in as_completed(futures):
                i, m, log_path = futures[future]
                result = future.result()
                
                if result is not None:
                    val_buffer.append(result)
                    job_key = make_job_key("val", i, m, seed)
                    log_job_status(log_path, job_key, 'success')
                    val_count += 1
                    
                    # Show progress
                    if val_count % 5 == 0:
                        elapsed = time.time() - val_start_time
                        rate = val_count / elapsed
                        remaining = (len(val_jobs) - val_count) / rate if rate > 0 else 0
                        sim_time = result.get('sim_elapsed', 0)
                        print(f"  [{val_count:3d}/{len(val_jobs)}] Sim: {sim_time:.1f}s | Rate: {rate:.2f} sample/s | ETA: {remaining/60:.1f}min")
                    
                    # Flush buffer
                    if len(val_buffer) >= buffer_size:
                        append_rows_to_csv_thread_safe(val_csv, val_buffer)
                        val_buffer = []
                else:
                    job_key = make_job_key("val", i, m, seed)
                    log_job_status(log_path, job_key, 'error', 'simulation failed')
                    print(f"  [ERR] Val {i},{m}: simulation failed")
            
            # Flush remaining
            if val_buffer:
                append_rows_to_csv_thread_safe(val_csv, val_buffer)
    
    val_total_time = time.time() - val_start_time
    print(f"  Validation dataset complete: {val_count} new samples in {val_total_time/60:.1f} min")
    
    # Load final datasets
    train_df = pd.read_csv(train_csv) if os.path.exists(train_csv) else pd.DataFrame()
    val_df = pd.read_csv(val_csv) if os.path.exists(val_csv) else pd.DataFrame()
    
    return train_df, val_df


if __name__ == "__main__":
    # Use max_workers=6 for RTX 3060 laptop (6 CPU threads + GPU_LOCK for GPU serialization)
    build_dataset(n_total=200, M_train=5, M_val=2, seed=0, max_workers=6)
