"""
ML Simulator Core - runs one complete ionosphere simulation.
Reuses functions from ionosphere_design.py, ray_trace_passive.py, modify_df.py.

Optimizations:
- Caches avg_df.pkl load
- Caches background ionosphere per (day/night, grid)
- Caches ray geometry per design
- Bounded LRU-like cache for design geometries
"""

import gc
import os
import json
import time
import hashlib
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from functools import lru_cache


def force_memory_cleanup():
    """Force memory cleanup - call between simulations to prevent accumulation.""" 
    global _DESIGN_GEOMETRY_CACHE
    
    # Clear in-memory geometry cache if it's getting large
    if len(_DESIGN_GEOMETRY_CACHE) > 8:
        _DESIGN_GEOMETRY_CACHE.clear()
    
    # Force garbage collection
    gc.collect()

from ionosphere_design import build_ionosphere, add_gaussian_enhancement
from ray_trace_passive import (
    trace_passive_nadir,
    trace_passive_oblique,
    compute_STEC_along_path,
    dualfreq_to_VTEC,
    reconstruct_art,
)
from modify_df import load_mission_df
from ml_framework_types import ScenarioConfig, DesignConfig

# Module-level caches
_AVG_DF_CACHE = {}
_IONO_BG_CACHE = {}
_DESIGN_GEOMETRY_CACHE = {}
_MAX_GEOMETRY_CACHE_SIZE = 15  # Reduced for memory conservation
_CACHE_DIR = "cache"
_CACHE_INDEX_PATH = os.path.join(_CACHE_DIR, "index.json")
_CACHE_INDEX = None


def get_avg_df(path: str) -> pd.DataFrame:
    """Load avg_df.pkl with caching to avoid repeated disk I/O."""
    if path not in _AVG_DF_CACHE:
        _AVG_DF_CACHE[path] = load_mission_df(path)
    return _AVG_DF_CACHE[path]


def _ensure_cache_dir():
    os.makedirs(_CACHE_DIR, exist_ok=True)


def _load_cache_index():
    global _CACHE_INDEX
    if _CACHE_INDEX is not None:
        return _CACHE_INDEX
    _ensure_cache_dir()
    if os.path.exists(_CACHE_INDEX_PATH):
        try:
            with open(_CACHE_INDEX_PATH, "r", encoding="utf-8") as f:
                _CACHE_INDEX = json.load(f)
        except Exception:
            _CACHE_INDEX = {}
    else:
        _CACHE_INDEX = {}
    _CACHE_INDEX.setdefault("iono_bg", {})
    _CACHE_INDEX.setdefault("geom", {})
    return _CACHE_INDEX


def _save_cache_index():
    if _CACHE_INDEX is None:
        return
    _ensure_cache_dir()
    with open(_CACHE_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(_CACHE_INDEX, f, indent=2)


def _hash_key(data: dict) -> str:
    payload = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _record_cache_entry(kind: str, key_hash: str, filename: str, key_data: dict):
    def _normalize(obj):
        if isinstance(obj, dict):
            return {str(k): _normalize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_normalize(v) for v in obj]
        if hasattr(obj, "item"):
            try:
                return obj.item()
            except Exception:
                pass
        return obj

    index = _load_cache_index()
    index[kind][key_hash] = {
        "file": filename,
        "key": _normalize(key_data),
        "ts": time.time()
    }
    _save_cache_index()


def _evict_geom_cache_files():
    index = _load_cache_index()
    geom = index.get("geom", {})
    if len(geom) <= _MAX_GEOMETRY_CACHE_SIZE:
        return

    # More aggressive eviction - keep only the most recent files
    items = sorted(geom.items(), key=lambda kv: kv[1].get("ts", 0.0))
    to_remove = items[:max(0, len(geom) - _MAX_GEOMETRY_CACHE_SIZE)]
    for key_hash, meta in to_remove:
        path = meta.get("file")
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass
        geom.pop(key_hash, None)
        # Also clear from memory cache
        _DESIGN_GEOMETRY_CACHE.pop(key_hash, None)
    _save_cache_index()
    
    # Force garbage collection after cache eviction
    import gc
    gc.collect()


def _load_bg_from_disk(key_hash: str):
    index = _load_cache_index()
    meta = index.get("iono_bg", {}).get(key_hash)
    if not meta:
        return None
    path = meta.get("file")
    if not path or not os.path.exists(path):
        return None
    try:
        data = np.load(path, allow_pickle=True)
        lats = data["lats"]
        alts_m = data["alts_m"]
        iono_orig = data["iono_orig"]
        return lats, alts_m, iono_orig
    except Exception:
        return None


def _save_bg_to_disk(key_hash: str, key_data: dict, lats, alts_m, iono_orig):
    _ensure_cache_dir()
    filename = os.path.join(_CACHE_DIR, f"iono_bg_{key_hash}.npz")
    np.savez_compressed(filename, lats=lats, alts_m=alts_m, iono_orig=iono_orig)
    _record_cache_entry("iono_bg", key_hash, filename, key_data)


def _load_geom_from_disk(key_hash: str):
    index = _load_cache_index()
    meta = index.get("geom", {}).get(key_hash)
    if not meta:
        return None
    path = meta.get("file")
    if not path or not os.path.exists(path):
        return None
    try:
        data = np.load(path, allow_pickle=True)
        theta_list = data["theta_list"].tolist()
        rays_vhf = data["rays_vhf"].tolist()
        D_vhf = data["D_vhf"]
        sat_lats_vhf = data["sat_lats_vhf"]
        rays_hf_list = data["rays_hf_by_theta"].tolist()
        D_hf_list = data["D_hf_parts"].tolist()
        sat_lats_hf = data["sat_lats_hf"]
        integration_times_hf_arr = data["integration_times_hf"]

        rays_hf_by_theta = {theta: rays_hf_list[i] for i, theta in enumerate(theta_list)}
        D_hf_parts = {theta: D_hf_list[i] for i, theta in enumerate(theta_list)}
        integration_times_hf = {theta: float(integration_times_hf_arr[i]) for i, theta in enumerate(theta_list)}

        return {
            "rays_vhf": rays_vhf,
            "D_vhf": D_vhf,
            "sat_lats_vhf": sat_lats_vhf,
            "rays_hf_by_theta": rays_hf_by_theta,
            "D_hf_parts": D_hf_parts,
            "sat_lats_hf": sat_lats_hf,
            "integration_times_hf": integration_times_hf
        }
    except Exception:
        return None


def _save_geom_to_disk(key_hash: str, key_data: dict, geom: dict):
    _ensure_cache_dir()
    filename = os.path.join(_CACHE_DIR, f"geom_{key_hash}.npz")
    theta_list = list(geom["rays_hf_by_theta"].keys())
    np.savez_compressed(
        filename,
        theta_list=np.array(theta_list),
        rays_vhf=np.array(geom["rays_vhf"], dtype=object),
        D_vhf=geom["D_vhf"],
        sat_lats_vhf=geom["sat_lats_vhf"],
        rays_hf_by_theta=np.array([geom["rays_hf_by_theta"][t] for t in theta_list], dtype=object),
        D_hf_parts=np.array([geom["D_hf_parts"][t] for t in theta_list], dtype=object),
        sat_lats_hf=geom["sat_lats_hf"],
        integration_times_hf=np.array([geom["integration_times_hf"][t] for t in theta_list])
    )
    _record_cache_entry("geom", key_hash, filename, key_data)
    _evict_geom_cache_files()


def _make_grid_key(lats, alts_m):
    """Create hashable key for grid dimensions."""
    return (tuple(lats[[0, -1]]), len(lats), tuple(alts_m[[0, -1]]), len(alts_m))


def _make_design_geometry_key(design: DesignConfig) -> Tuple:
    """Create hashable key for design geometry."""
    return (
        design.N_pass,
        tuple(sorted(design.theta_list)),
        design.vhf_lat_range,
        design.hf_lat_range,
        design.vhf_npts,
        design.hf_npts,
        design.hf_integration_time_theta_min,
        design.hf_integration_time_theta_max,
    )


def _evict_old_geometry_cache():
    """Simple LRU eviction: keep only most recent MAX entries."""
    if len(_DESIGN_GEOMETRY_CACHE) > _MAX_GEOMETRY_CACHE_SIZE:
        # Remove oldest 20% of entries
        keys_to_remove = list(_DESIGN_GEOMETRY_CACHE.keys())[:10]
        for key in keys_to_remove:
            del _DESIGN_GEOMETRY_CACHE[key]


def add_delay_noise(delta_t, bw, integration_time, snr_linear=None):
    """Add AWGN to group delay. Uses physics-based SNR if provided."""
    BASE_NOISE_SCALE_DT = 2e-7
    if snr_linear is not None and snr_linear > 0:
        sigma_dt = 1.0 / (2.0 * np.pi * bw * np.sqrt(integration_time) * snr_linear)
    else:
        sigma_dt = BASE_NOISE_SCALE_DT / np.sqrt(bw * integration_time)
    return delta_t + np.random.normal(0, sigma_dt, size=delta_t.shape)

def add_awgn_by_snr_power(x, snr_db):
    """Add AWGN where noise power = signal variance / SNR."""
    snr_linear = 10 ** (snr_db / 10.0)
    sig_var = float(np.var(x))
    if not np.isfinite(sig_var) or sig_var <= 0:
        sig_var = float(np.mean(x**2))
        if not np.isfinite(sig_var) or sig_var <= 0:
            sig_var = 1e-24
    noise_var = sig_var / max(snr_linear, 1e-12)
    sigma = np.sqrt(noise_var)
    return x + np.random.normal(0.0, sigma, size=x.shape)

def run_simulation(scenario, design, seed=None, return_intermediate=False, profile=False):
    """Run one complete ionosphere simulation.
    
    Returns dict with reconstructions (Ne_rec_*), truth_delta, metrics, lats, alts_m.
    If return_intermediate=True, also includes D matrices, data vectors, and rays.
    
    Optimizations:
    - Caches avg_df.pkl load
    - Caches background ionosphere construction
    - Caches ray geometry and D matrices per design
    """
    if seed is not None:
        np.random.seed(seed)

    timings = {}
    t0_total = time.perf_counter() if profile else None
    
    if profile:
        print(f"    [SIM] Starting simulation with profiling enabled", flush=True)
    
    # Load avg_df with caching (no repeated prints)
    try:
        df = get_avg_df(scenario.avg_df_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Could not find '{scenario.avg_df_path}'. "
            "Please run the averaging script to generate avg_df.pkl with 'Avg Day' and 'Avg Night' profiles."
        )
    
    if profile:
        print(f"    [SIM] Loaded avg_df", flush=True)
    
    # Build/retrieve cached background ionosphere
    t0_bg = time.perf_counter() if profile else None
    row = df[df["Mission"] == f"Avg {scenario.background_mode.capitalize()}"].iloc[0]
    alt_km_1d, Ne_1d = row["Altitude"], row["Ne"]
    
    mask = alt_km_1d <= scenario.alt_max_km
    alt_km_1d = alt_km_1d[mask]
    Ne_1d = Ne_1d[mask]
    
    # Grid key for caching
    grid_spec = (scenario.lat_extent, scenario.lat_res, scenario.alt_max_km)
    bg_key = (scenario.avg_df_path, scenario.background_mode, grid_spec)
    bg_key_data = {
        "avg_df_path": scenario.avg_df_path,
        "background_mode": scenario.background_mode,
        "lat_extent": scenario.lat_extent,
        "lat_res": scenario.lat_res,
        "alt_max_km": scenario.alt_max_km
    }
    bg_key_hash = _hash_key(bg_key_data)

    if bg_key not in _IONO_BG_CACHE:
        loaded = _load_bg_from_disk(bg_key_hash)
        if loaded is not None:
            _IONO_BG_CACHE[bg_key] = loaded
        else:
            lats, alt_km, iono_orig = build_ionosphere(
                pd.DataFrame({"altitude": alt_km_1d, "ne": Ne_1d}),
                lat_extent=scenario.lat_extent,
                lat_res=scenario.lat_res
            )
            alts_m = alt_km * 1e3

            # Ensure (alt, lat) shape for consistency
            if iono_orig.shape[0] == len(lats):
                iono_orig = iono_orig.T

            _IONO_BG_CACHE[bg_key] = (lats, alts_m, iono_orig)
            _save_bg_to_disk(bg_key_hash, bg_key_data, lats, alts_m, iono_orig)

    if profile:
        timings["build_background_time"] = time.perf_counter() - t0_bg
    
    lats, alts_m, iono_orig = _IONO_BG_CACHE[bg_key]
    
    # Add enhancement on top of cached background
    t0_inject = time.perf_counter() if profile else None
    iono = add_gaussian_enhancement(
        ionosphere_map=iono_orig.copy(),  # Copy to avoid modifying cache
        latitudes=lats,
        altitude=alts_m / 1e3,
        lat_center=scenario.enhancement_lat0_deg,
        alt_center=scenario.enhancement_h0_km,
        lat_width=scenario.enhancement_sigma_lat_deg,
        alt_width=scenario.enhancement_sigma_h_km,
        amplitude=scenario.enhancement_amplitude
    )
    
    if profile:
        timings["inject_enhancement_time"] = time.perf_counter() - t0_inject

    n_lat, n_alt = len(lats), len(alts_m)
    n_pix = n_lat * n_alt
    delta_ne_truth = iono - iono_orig
    
    # Build/retrieve cached design geometry
    design_key = _make_design_geometry_key(design)
    geom_key_data = {
        "N_pass": design.N_pass,
        "theta_list": sorted(design.theta_list),
        "vhf_lat_range": design.vhf_lat_range,
        "hf_lat_range": design.hf_lat_range,
        "vhf_npts": design.vhf_npts,
        "hf_npts": design.hf_npts,
        "sat_alt_km": float(alts_m.max() / 1e3),
        "lat_extent": scenario.lat_extent,
        "lat_res": scenario.lat_res,
        "alt_max_km": scenario.alt_max_km,
        "hf_integration_time_theta_min": design.hf_integration_time_theta_min,
        "hf_integration_time_theta_max": design.hf_integration_time_theta_max,
    }
    geom_key_hash = _hash_key(geom_key_data)
    
    t0_geom = time.perf_counter() if profile else None
    geom_cached = False
    d_build_time = None
    if design_key not in _DESIGN_GEOMETRY_CACHE:
        loaded_geom = _load_geom_from_disk(geom_key_hash)
        if loaded_geom is not None:
            _DESIGN_GEOMETRY_CACHE[design_key] = loaded_geom
            geom_cached = True
        else:
            # Trace VHF nadir rays
            t0_dbuild = time.perf_counter() if profile else None
            sat_lats_vhf = np.linspace(design.vhf_lat_range[0], design.vhf_lat_range[1], design.N_pass)
            rays_vhf = trace_passive_nadir(sat_lats_vhf, alts_m, npts=design.vhf_npts)

            # Build D_vhf matrix
            D_vhf = np.zeros((len(rays_vhf), n_pix))
            deg2m_vhf = (np.pi / 180.0) * 1569e3

            for i, ray in enumerate(rays_vhf):
                lat0 = ray[:-1, 0]
                lat1 = ray[1:, 0]
                alt0 = ray[:-1, 1]
                alt1 = ray[1:, 1]

                dlat = (lat1 - lat0) * deg2m_vhf
                dalt = alt1 - alt0
                ds = np.sqrt(dlat**2 + dalt**2)

                # Accumulate at segment midpoints
                lat_mid = (lat0 + lat1) / 2.0
                alt_mid = (alt0 + alt1) / 2.0

                for k in range(len(ds)):
                    if (lat_mid[k] < lats.min()) or (lat_mid[k] > lats.max()):
                        continue
                    if (alt_mid[k] < alts_m.min()) or (alt_mid[k] > alts_m.max()):
                        continue

                    jφ = int(np.argmin(np.abs(lats - lat_mid[k])))
                    jh = int(np.argmin(np.abs(alts_m - alt_mid[k])))
                    D_vhf[i, jh * n_lat + jφ] += ds[k]

            # Trace HF oblique rays
            sat_lats_hf = np.linspace(design.hf_lat_range[0], design.hf_lat_range[1], design.N_pass)
            rays_hf_by_theta = {}
            D_hf_parts = {}
            integration_times_hf = {}

            for theta in design.theta_list:
                T_hf = np.interp(
                    theta,
                    [design.hf_integration_time_theta_min, design.hf_integration_time_theta_max],
                    [design.hf_integration_time_t_max, design.hf_integration_time_t_min]
                )
                integration_times_hf[theta] = T_hf

                rays_hf = trace_passive_oblique(
                    sat_lats=sat_lats_hf,
                    h0=alts_m.max(),
                    hsat=alts_m.max(),
                    theta_i_deg=theta,
                    npts=design.hf_npts
                )
                rays_hf_by_theta[theta] = rays_hf

                # Build D_hf for this angle
                D_theta = np.zeros((len(rays_hf), n_pix))
                deg2m_hf = (np.pi / 180.0) * 1569e3

                for i, ray in enumerate(rays_hf):
                    lat0 = ray[:-1, 0]
                    lat1 = ray[1:, 0]
                    alt0 = ray[:-1, 1]
                    alt1 = ray[1:, 1]

                    dlat = (lat1 - lat0) * deg2m_hf
                    dalt = alt1 - alt0
                    ds = np.sqrt(dlat**2 + dalt**2)

                    lat_mid = (lat0 + lat1) / 2.0
                    alt_mid = (alt0 + alt1) / 2.0

                    for k in range(len(ds)):
                        if (lat_mid[k] < lats.min()) or (lat_mid[k] > lats.max()):
                            continue
                        if (alt_mid[k] < alts_m.min()) or (alt_mid[k] > alts_m.max()):
                            continue

                        jφ = int(np.argmin(np.abs(lats - lat_mid[k])))
                        jh = int(np.argmin(np.abs(alts_m - alt_mid[k])))
                        D_theta[i, jh * n_lat + jφ] += ds[k]

                D_hf_parts[theta] = D_theta

            # Cache the geometry
            geom_obj = {
                'rays_vhf': rays_vhf,
                'D_vhf': D_vhf,
                'sat_lats_vhf': sat_lats_vhf,
                'rays_hf_by_theta': rays_hf_by_theta,
                'D_hf_parts': D_hf_parts,
                'sat_lats_hf': sat_lats_hf,
                'integration_times_hf': integration_times_hf
            }
            _DESIGN_GEOMETRY_CACHE[design_key] = geom_obj
            _save_geom_to_disk(geom_key_hash, geom_key_data, geom_obj)
            _evict_old_geometry_cache()
            if profile:
                d_build_time = time.perf_counter() - t0_dbuild
    else:
        geom_cached = True

    if profile:
        timings["geometry_fetch_time"] = time.perf_counter() - t0_geom
        timings["D_build_time"] = d_build_time
        timings["geometry_cached"] = geom_cached
    
    # Retrieve cached geometry
    geom = _DESIGN_GEOMETRY_CACHE[design_key]
    rays_vhf = geom['rays_vhf']
    D_vhf = geom['D_vhf']
    sat_lats_vhf = geom['sat_lats_vhf']
    rays_hf_by_theta = geom['rays_hf_by_theta']
    D_hf_parts = geom['D_hf_parts']
    sat_lats_hf = geom['sat_lats_hf']
    integration_times_hf = geom['integration_times_hf']
    
    # Compute STEC along cached rays (this depends on scenario ionosphere)
    t0_stec_vhf = time.perf_counter() if profile else None
    stec_vhf = np.array([
        compute_STEC_along_path(iono, lats, alts_m, ray)
        for ray in rays_vhf
    ])
    stec_vhf_bg = np.array([
        compute_STEC_along_path(iono_orig, lats, alts_m, ray)
        for ray in rays_vhf
    ])
    if profile:
        timings["stec_vhf_time"] = time.perf_counter() - t0_stec_vhf
    
    # Compute VTEC and group delay for each pass
    # VHF integration time: linspace from 0.05 to 0.15 (as in main script)
    integration_times_vhf = np.linspace(0.05, 0.15, len(sat_lats_vhf))
    
    vtec_vhf = []
    vtec_vhf_bg = []
    delta_t_vhf = []
    
    for i, (stec_enh, stec_bg) in enumerate(zip(stec_vhf, stec_vhf_bg)):
        T = integration_times_vhf[i]
        
        # Enhanced ionosphere
        vtec_i, dt_i = dualfreq_to_VTEC(
            stec_slant=np.array([stec_enh]),
            f_c=design.vhf_f_center_hz,
            bw=design.vhf_bw_hz,
            theta_deg=0.0,
            integration_time=T,
            return_deltat=True
        )
        
        # Background ionosphere
        vtec_bg_i, _ = dualfreq_to_VTEC(
            stec_slant=np.array([stec_bg]),
            f_c=design.vhf_f_center_hz,
            bw=design.vhf_bw_hz,
            theta_deg=0.0,
            integration_time=T,
            return_deltat=True
        )
        
        vtec_vhf.append(vtec_i[0])
        vtec_vhf_bg.append(vtec_bg_i[0])
        delta_t_vhf.append(dt_i[0])
    
    vtec_vhf = np.array(vtec_vhf)
    vtec_vhf_bg = np.array(vtec_vhf_bg)
    delta_t_vhf = np.array(delta_t_vhf)
    
    # Enhancement-only VTEC
    delta_vtec_vhf = vtec_vhf - vtec_vhf_bg
    
    # Apply noise to VHF delays
    if design.ADD_DELAY_NOISE:
        if design.NOISE_METHOD == 'snr_power':
            delta_t_vhf_noisy = add_awgn_by_snr_power(delta_t_vhf, design.SNR_VHF_DB)
        else:
            delta_t_vhf_noisy = np.array([
                add_delay_noise(
                    delta_t_vhf[i:i+1],
                    design.vhf_bw_hz,
                    integration_times_vhf[i],
                    snr_linear=10**(design.SNR_VHF_DB/10.0)
                )[0]
                for i in range(len(delta_t_vhf))
            ])
    else:
        delta_t_vhf_noisy = delta_t_vhf.copy()
    
    # Apply noise to VHF VTEC
    if design.ADD_VTEC_NOISE:
        vtec_vhf_noise = np.random.normal(
            0, design.VTEC_NOISE_FRAC_VHF * np.max(delta_vtec_vhf),
            size=delta_vtec_vhf.shape
        )
        delta_vtec_vhf_noisy = delta_vtec_vhf + vtec_vhf_noise
    else:
        delta_vtec_vhf_noisy = delta_vtec_vhf.copy()
    
    # HF oblique rays (use cached geometry)
    t0_stec_hf = time.perf_counter() if profile else None
    all_rays_hf = []
    all_vtec_hf = []
    all_vtec_hf_bg = []
    all_deltat_hf = []
    
    for theta in design.theta_list:
        T_hf = integration_times_hf[theta]
        rays_hf = rays_hf_by_theta[theta]
        
        # Compute STEC for enhanced and background ionospheres
        stec_enh = np.array([
            compute_STEC_along_path(iono, lats, alts_m, ray)
            for ray in rays_hf
        ])
        stec_bg = np.array([
            compute_STEC_along_path(iono_orig, lats, alts_m, ray)
            for ray in rays_hf
        ])
        
        # Compute VTEC and group delay
        vtec_enh, delta_t = dualfreq_to_VTEC(
            stec_slant=stec_enh,
            f_c=design.hf_f_center_hz,
            bw=design.hf_bw_hz,
            theta_deg=theta,
            integration_time=T_hf,
            return_deltat=True
        )
        
        vtec_bg, _ = dualfreq_to_VTEC(
            stec_slant=stec_bg,
            f_c=design.hf_f_center_hz,
            bw=design.hf_bw_hz,
            theta_deg=theta,
            integration_time=T_hf,
            return_deltat=True
        )
        
        # Accumulate
        all_rays_hf.extend(rays_hf)
        all_vtec_hf.append(vtec_enh)
        all_vtec_hf_bg.append(vtec_bg)
        all_deltat_hf.append(delta_t)
    
    # Flatten lists
    all_vtec_hf = np.hstack(all_vtec_hf)
    all_vtec_hf_bg = np.hstack(all_vtec_hf_bg)
    all_deltat_hf = np.hstack(all_deltat_hf)
    if profile:
        timings["stec_hf_time"] = time.perf_counter() - t0_stec_hf
    
    # Enhancement-only HF VTEC
    delta_vtec_hf = all_vtec_hf - all_vtec_hf_bg
    
    # Apply noise to HF delays
    if design.ADD_DELAY_NOISE:
        if design.NOISE_METHOD == 'snr_power':
            all_deltat_hf_noisy = add_awgn_by_snr_power(all_deltat_hf, design.SNR_HF_DB)
        else:
            T_hf_mean = 0.125  # approximate mean integration time
            all_deltat_hf_noisy = add_delay_noise(
                all_deltat_hf,
                design.hf_bw_hz,
                T_hf_mean,
                snr_linear=10**(design.SNR_HF_DB/10.0)
            )
    else:
        all_deltat_hf_noisy = all_deltat_hf.copy()
    
    # Apply noise to HF VTEC
    if design.ADD_VTEC_NOISE:
        vtec_hf_noise = np.random.normal(
            0, design.VTEC_NOISE_FRAC_HF * np.max(delta_vtec_hf),
            size=delta_vtec_hf.shape
        )
        delta_vtec_hf_noisy = delta_vtec_hf + vtec_hf_noise
    else:
        delta_vtec_hf_noisy = delta_vtec_hf.copy()
    
    # Build D_hf from cached geometry
    D_hf_list = [D_hf_parts[theta] for theta in design.theta_list]
    D_hf = np.vstack(D_hf_list) if len(D_hf_list) > 0 else np.zeros((0, n_pix))
    
    # ART inversions - configurable for fast testing
    n_iters = 10 if os.environ.get('FAST_MODE', 'False').lower() == 'true' else 50
    relax = 0.1 if os.environ.get('FAST_MODE', 'False').lower() == 'true' else 0.05
    
    if profile:
        print(f"    [SIM] Using n_iters={n_iters}, relax={relax}", flush=True)
    
    data_vtec_vhf = delta_vtec_vhf_noisy if design.ADD_VTEC_NOISE else delta_vtec_vhf
    data_vtec_hf = delta_vtec_hf_noisy if design.ADD_VTEC_NOISE else delta_vtec_hf
    
    # VHF-only
    t0_inv_vhf = time.perf_counter() if profile else None
    if profile:
        print(f"    [SIM] Starting VHF inversion", flush=True)
    Ne_rec_vhf = reconstruct_art(D_vhf, data_vtec_vhf, n_lat, n_alt, n_iters, relax, use_gpu=True)
    if profile:
        timings["inversion_vhf_time"] = time.perf_counter() - t0_inv_vhf
        print(f"    [SIM] VHF inversion done ({timings['inversion_vhf_time']:.2f}s)", flush=True)
    
    # HF-only
    t0_inv_hf = time.perf_counter() if profile else None
    if profile:
        print(f"    [SIM] Starting HF inversion", flush=True)
    Ne_rec_hf = reconstruct_art(D_hf, data_vtec_hf, n_lat, n_alt, n_iters, relax, use_gpu=True)
    if profile:
        timings["inversion_hf_time"] = time.perf_counter() - t0_inv_hf
        print(f"    [SIM] HF inversion done ({timings['inversion_hf_time']:.2f}s)", flush=True)
    
    # Combined HF+VHF
    t0_inv_all = time.perf_counter() if profile else None
    if profile:
        print(f"    [SIM] Starting combined (HF+VHF) inversion", flush=True)
    D_all = np.vstack([D_vhf, D_hf])
    delta_vtec_all = np.concatenate([data_vtec_vhf, data_vtec_hf])
    Ne_rec_all = reconstruct_art(D_all, delta_vtec_all, n_lat, n_alt, n_iters, relax, use_gpu=True)
    # Clear the stacked arrays but keep original components
    del D_all
    if profile:
        timings["inversion_all_time"] = time.perf_counter() - t0_inv_all
        print(f"    [SIM] Combined inversion done ({timings['inversion_all_time']:.2f}s)", flush=True)
    
    # δ(Δt)-based reconstruction using Peters Eq. 6/9 style
    f1_h = 8.5e6
    f2_h = 9.5e6
    freq_factor_h = (f1_h**2 * f2_h**2) / (f2_h**2 - f1_h**2)
    
    # Tile VHF delays to match HF set
    delta_t_vhf_tiled = np.tile(delta_t_vhf_noisy, len(design.theta_list))
    
    # Compute ΔΔt and TEC estimate
    delta_dt_all = -(delta_t_vhf_tiled - all_deltat_hf_noisy)
    c = 3e8  # speed of light
    tec_est_ddt_all = (c * delta_dt_all / 80.6) * freq_factor_h
    
    # Reconstruct using HF geometry
    t0_inv_ddt = time.perf_counter() if profile else None
    if profile:
        print(f"    [SIM] Starting DDT inversion", flush=True)
    Ne_rec_ddt = reconstruct_art(D_hf, tec_est_ddt_all, n_lat, n_alt, n_iters, relax, use_gpu=True)
    if profile:
        timings["inversion_ddt_time"] = time.perf_counter() - t0_inv_ddt
        print(f"    [SIM] DDT inversion done ({timings['inversion_ddt_time']:.2f}s)", flush=True)
    
    # Compute metrics
    t0_metrics = time.perf_counter() if profile else None
    if profile:
        print(f"    [SIM] Computing metrics", flush=True)
    k_max_rec, j_max_rec = np.unravel_index(np.argmax(Ne_rec_ddt), Ne_rec_ddt.shape)
    lat_max_rec = lats[j_max_rec]
    alt_max_rec_m = alts_m[k_max_rec]
    
    k_max_truth, j_max_truth = np.unravel_index(np.argmax(delta_ne_truth), delta_ne_truth.shape)
    lat_max_truth = lats[j_max_truth]
    alt_max_truth_m = alts_m[k_max_truth]
    
    peak_lat_err_deg = abs(lat_max_rec - lat_max_truth)
    peak_alt_err_km = abs(alt_max_rec_m - alt_max_truth_m) / 1e3
    
    truth_norm = delta_ne_truth / (np.max(delta_ne_truth) + 1e-12)
    recon_norm = Ne_rec_ddt / (np.max(Ne_rec_ddt) + 1e-12)
    rmse_map = np.sqrt(np.mean((truth_norm - recon_norm)**2))
    
    metrics_dict = {
        "rmse_map": float(rmse_map),
        "peak_lat_err_deg": float(peak_lat_err_deg),
        "peak_alt_err_km": float(peak_alt_err_km),
    }
    if profile:
        timings["metrics_time"] = time.perf_counter() - t0_metrics
        timings["total_time"] = time.perf_counter() - t0_total
    
    result = {
        "lats": lats,
        "alts_m": alts_m,
        "truth_delta": delta_ne_truth,
        "Ne_rec_vhf": Ne_rec_vhf,
        "Ne_rec_hf": Ne_rec_hf,
        "Ne_rec_all": Ne_rec_all,
        "Ne_rec_ddt": Ne_rec_ddt,
        "metrics": metrics_dict,
    }

    if profile:
        result["timings"] = timings
    
    if return_intermediate:
        result.update({
            "D_vhf": D_vhf,
            "D_hf": D_hf,
            "delta_vtec_vhf": data_vtec_vhf,
            "delta_vtec_hf": data_vtec_hf,
            "delta_vtec_all": delta_vtec_all,
            "tec_est_ddt_all": tec_est_ddt_all,
            "rays_vhf": rays_vhf,
            "rays_hf": all_rays_hf,
        })
    else:
        # Memory cleanup - only when we don't need intermediate results
        try:
            del D_vhf, D_hf, delta_vtec_all, tec_est_ddt_all
            del data_vtec_vhf, data_vtec_hf
        except:
            pass  # Variables may already be cleaned up
    
    return result