# reconstruction_main_both_HF_VHF.py

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
from typing import Dict
import os
import matplotlib.colors as mcolors

from modify_df import load_mission_df
from ionosphere_design import build_ionosphere, add_gaussian_enhancement, plot_ionosphere
from ray_trace_passive import (
    trace_passive_nadir,
    trace_passive_oblique,
    compute_STEC_along_path,
    dualfreq_to_VTEC,
    reconstruct_art,
    reconstruct_art_delt,
    plot_ray_tracing
)

# ============================================================================
# NOISE CONFIGURATION
# ============================================================================
ADD_DELAY_NOISE = False              # Add AWGN to group delay measurements
ADD_VTEC_NOISE = False              # Add Gaussian noise to VTEC (optional)
BASE_NOISE_SCALE_DT = 2e-7          # Base sigma_dt scale in seconds (used when SNR not specified)
VTEC_NOISE_FRAC_VHF = 0.02          # 2% noise on VHF VTEC
VTEC_NOISE_FRAC_HF = 0.05           # 5% noise on HF VTEC (weaker signal)

# SNR configuration (use dB inputs for clarity)
SNR_VHF_DB = 30.0                   # VHF SNR in dB (upper end of passive range)
SNR_HF_DB = 30.0                    # HF SNR in dB (upper end of passive range)
SNR_VHF = 10**(SNR_VHF_DB/10.0)     # linear power ratio
SNR_HF  = 10**(SNR_HF_DB/10.0)      # linear power ratio

# Choose how to add measurement noise:
#  - 'snr_power': AWGN with noise power set by signal variance / SNR (Peters et al. 2020 style)
#  - 'bw_time'  : AWGN with sigma_dt scaled by BW, T, SNR (legacy/physics formula)
NOISE_METHOD = 'snr_power'


timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
os.makedirs(timestamp, exist_ok=True)
os.makedirs("plots_for_paper", exist_ok=True)


def add_delay_noise(delta_t: np.ndarray, bw: float, integration_time: float, snr_linear: float | None = None) -> np.ndarray:
    """Add AWGN to group delay.

    If `snr_linear` is provided, use a physics-based SNR scaling:
        sigma_dt = 1 / (2π · BW · √T · SNR)
    Otherwise, fall back to empirical BASE_NOISE_SCALE_DT / √(BW · T).
    """
    if snr_linear is not None and snr_linear > 0:
        sigma_dt = 1.0 / (2.0 * np.pi * bw * np.sqrt(integration_time) * snr_linear)
    else:
        sigma_dt = BASE_NOISE_SCALE_DT / np.sqrt(bw * integration_time)
    noise = np.random.normal(0, sigma_dt, size=delta_t.shape)
    return delta_t + noise


def add_awgn_by_snr_power(x: np.ndarray, snr_db: float) -> np.ndarray:
    """Add AWGN where noise power = signal variance / SNR.

    This mirrors the measurement-level noise injection used in Peters et al. (2020).
    If the variance is numerically zero, fall back to mean-square or small epsilon
    to avoid zero-noise edge cases.
    """
    snr_linear = 10 ** (snr_db / 10.0)
    sig_var = float(np.var(x))
    if not np.isfinite(sig_var) or sig_var <= 0:
        sig_var = float(np.mean(x**2))
        if not np.isfinite(sig_var) or sig_var <= 0:
            sig_var = 1e-24
    noise_var = sig_var / max(snr_linear, 1e-12)
    sigma = np.sqrt(noise_var)
    noise = np.random.normal(0.0, sigma, size=x.shape)
    return x + noise


def add_tec_noise_power(tec: np.ndarray, snr_db: float) -> np.ndarray:
    """Add AWGN to TEC measurements based on SNR via power ratio."""
    snr_linear = 10 ** (snr_db / 10.0)
    sig_var = float(np.var(tec))
    if not np.isfinite(sig_var) or sig_var <= 0:
        sig_var = float(np.mean(tec**2))
        if not np.isfinite(sig_var) or sig_var <= 0:
            sig_var = 1e-24
    noise_var = sig_var / max(snr_linear, 1e-12)
    sigma = np.sqrt(noise_var)
    return tec + np.random.normal(0.0, sigma, size=tec.shape)


def print_noise_config():
    """Print noise configuration summary."""
    print("\n" + "="*70)
    print("NOISE CONFIGURATION SUMMARY")
    print("="*70)
    print(f"Add delay noise (AWGN):       {ADD_DELAY_NOISE}")
    if ADD_DELAY_NOISE:
        print(f"  Base sigma_dt scale:        {BASE_NOISE_SCALE_DT:.2e} s")
    print(f"Add VTEC noise:              {ADD_VTEC_NOISE}")
    if ADD_VTEC_NOISE:
        print(f"  VHF noise fraction:        {VTEC_NOISE_FRAC_VHF*100:.1f}%")
        print(f"  HF noise fraction:         {VTEC_NOISE_FRAC_HF*100:.1f}%")
    print(f"SNR:")
    print(f"  VHF SNR:                   {SNR_VHF:.1f} (linear), {SNR_VHF_DB:.1f} dB")
    print(f"  HF SNR:                    {SNR_HF:.1f} (linear), {SNR_HF_DB:.1f} dB")
    print(f"Noise method:               {NOISE_METHOD}")
    print("="*70 + "\n")


def save_fig_with_timestamp(prefix: str, save_to_paper_folder: bool = False) -> str:
    """Save the current Matplotlib figure with a timestamped filename."""
    if save_to_paper_folder:
        filename = f"plots_for_paper/{prefix}_{timestamp}.png"
    else:
        filename = f"{timestamp}/{prefix}_{timestamp}.png"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    print(f"Saved figure: {filename}")
    return filename


# =============================================================================
# AVERAGE PROFILES FUNCTIONS (from average_profiles.py)
# =============================================================================
def bin_average_profiles(
    data_df,
    day_missions,
    night_missions,
    bin_width=10,
    min_count=1
):
    """
    Build day/night average electron‐density profiles by binning all
    (alt,ne) points into altitude bins and then computing means/stds.
    
    Parameters
    ----------
    data_df : pd.DataFrame
       Columns ['Mission','Altitude','Ne'], where Altitude & Ne are arrays.
    day_missions : list of str
       Mission names to treat as "day."
    night_missions : list of str
       Mission names to treat as "night."
    bin_width : float
       Altitude bin width in km.
    min_count : int
       Minimum number of points per bin to keep the average; else set NaN.
    
    Returns
    -------
    stats_df : pd.DataFrame
       Columns ['group','alt_bin','mean','std','count'].
    """
    # 1) flatten out all points
    recs = []
    for _, row in data_df.iterrows():
        m = row['Mission']
        grp = None
        if m in day_missions:   grp = 'day'
        elif m in night_missions: grp = 'night'
        if grp is None:
            continue
        alt = np.asarray(row['Altitude'])
        ne  = np.asarray(row['Ne'])
        for h,n in zip(alt,ne):
            recs.append((grp,h,n))
    df = pd.DataFrame(recs, columns=('group','alt','ne'))
    if df.empty:
        raise ValueError("No points matched your day/night lists.")
    
    # 2) make altitude bins
    hmin, hmax = df['alt'].min(), df['alt'].max()
    bins = np.arange(np.floor(hmin/bin_width)*bin_width,
                     np.ceil(hmax/bin_width)*bin_width + bin_width,
                     bin_width)
    # label each bin by its center
    bin_centers = bins[:-1] + bin_width/2
    df['alt_bin'] = pd.cut(df['alt'], bins=bins, labels=bin_centers)
    
    # 3) group and compute stats
    stats = df.groupby(['group','alt_bin'])['ne'] \
              .agg(['mean','std','count']) \
              .reset_index()
    
    # drop bins with too few points
    stats.loc[stats['count'] < min_count, ['mean','std']] = np.nan
    
    return stats


def plot_binned_profiles(
    stats_df,
    bin_width=10,
    figsize=(8,6),
    dpi=100
):
    """
    Plot the binned means ±1σ for day vs night from the output of bin_average_profiles.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    for grp,color in (('day','orange'),('night','navy')):
        sub = stats_df[stats_df['group']==grp]
        h = sub['alt_bin'].astype(float)
        m = sub['mean']
        s = sub['std']
        ax.fill_betweenx(h, m-s, m+s, color=color, alpha=0.3,
                         label=f"{grp.capitalize()} ±1σ")
        ax.plot(m, h, color=color, lw=2, label=f"{grp.capitalize()} mean")
    
    ax.set_xlabel('Electron Density (cm⁻³)')
    ax.set_ylabel('Altitude (km)')
    ax.set_title('Binned Day vs Night Average Profiles')
    ax.legend()
    plt.tight_layout()
    save_fig_with_timestamp("binned_profiles_for_paper", save_to_paper_folder=True)
    return fig, ax


def plot_binned_profiles_separate(
    stats_df,
    figsize=(6, 8),
    dpi=100
):
    """
    Make two separate plots (Day and Night) of the binned means ±1σ.
    
    Parameters
    ----------
    stats_df : pd.DataFrame
        Output of bin_average_profiles, with columns ['group','alt_bin','mean','std'].
    figsize : tuple
        Figure size (width, height) in inches.
    dpi : int
        Figure DPI.
        
    Returns
    -------
    fig_day, ax_day, fig_night, ax_night : matplotlib objects
    """
    # DAY
    day = stats_df[stats_df['group']=='day'].copy()
    h_day = day['alt_bin'].astype(float)
    m_day = day['mean']
    s_day = day['std']
    
    fig_day, ax_day = plt.subplots(figsize=figsize, dpi=dpi)
    ax_day.fill_betweenx(
        h_day,
        m_day - s_day,
        m_day + s_day,
        color='orange', alpha=0.3,
        label='Day ±1σ'
    )
    ax_day.plot(
        m_day, h_day,
        color='orange', lw=2,
        label='Day mean'
    )
    ax_day.set_title('Day Average Electron Density Profile')
    ax_day.set_xlabel('Electron Density (cm⁻³)')
    ax_day.set_ylabel('Altitude (km)')
    ax_day.legend()
    fig_day.tight_layout()
    
    # NIGHT
    night = stats_df[stats_df['group']=='night'].copy()
    h_n = night['alt_bin'].astype(float)
    m_n = night['mean']
    s_n = night['std']
    
    fig_night, ax_night = plt.subplots(figsize=figsize, dpi=dpi)
    ax_night.fill_betweenx(
        h_n,
        m_n - s_n,
        m_n + s_n,
        color='navy', alpha=0.3,
        label='Night ±1σ'
    )
    ax_night.plot(
        m_n, h_n,
        color='navy', lw=2,
        label='Night mean'
    )
    ax_night.set_title('Night Average Electron Density Profile')
    ax_night.set_xlabel('Electron Density (cm⁻³)')
    ax_night.set_ylabel('Altitude (km)')
    ax_night.legend()
    fig_night.tight_layout()
    
    return fig_day, ax_day, fig_night, ax_night

# -----------------------------------------------------------------------------
# 1) Build “true” ionosphere (0→1500 km slice, ±10° latitude)
# -----------------------------------------------------------------------------
# df = load_mission_df("new_mission_df.pkl")
# row = df[df["Mission"] == "E6a Exit"].iloc[0]
# alt_km_1d, Ne_1d = row["Altitude"], row["Ne"]

df = load_mission_df("avg_df.pkl")
row = df[df["Mission"] == "Avg Day"].iloc[0]
# row = df[df["Mission"] == "Avg Night"].iloc[0]
alt_km_1d, Ne_1d = row["Altitude"], row["Ne"]

# Filter altitude data to max 1000 km
mask = alt_km_1d <= 1000
alt_km_1d = alt_km_1d[mask]
Ne_1d = Ne_1d[mask]

# #print df info
# print(df.info())
# print(df.head())


# gridded ionosphere
lats, alt_km, iono_orig = build_ionosphere(
    pd.DataFrame({"altitude": alt_km_1d, "ne": Ne_1d}),
    lat_extent=(-10, 10),
    lat_res=200
)


center_lat_idx = np.argmin(np.abs(lats - 0.0))
if iono_orig.shape[0] == len(lats):
    Ne_profile_orig = iono_orig[center_lat_idx, :]
else:
    Ne_profile_orig = iono_orig[:, center_lat_idx]

plt.figure(figsize=(4, 6))
plt.plot(Ne_profile_orig, alt_km, 'b-', linewidth=2)
plt.xlabel('Electron Density Ne (m$^{-3}$)')
plt.ylabel('Altitude (km)')
plt.title('Original Electron Density Profile at Center Latitude (0°)')
plt.grid(True)
plt.tight_layout()
save_fig_with_timestamp("original_ne_profile")
plt.close()


# gridded ionosphere
lats, alt_km, iono = build_ionosphere(
    pd.DataFrame({"altitude": alt_km_1d, "ne": Ne_1d}),
    lat_extent=(-10, 10),
    lat_res=200
)

    # Plot the electron density profile (ionogram) and the original ionosphere map as subplots
center_lat_idx = np.argmin(np.abs(lats - 0.0))
if iono.shape[0] == len(lats):
    Ne_profile = iono[center_lat_idx, :]
    iono_plot = iono
else:
    Ne_profile = iono[:, center_lat_idx]
    iono_plot = iono.T
fig, axs = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
# Electron density profile
axs[0].plot(Ne_profile, alt_km, 'b-', linewidth=2)
axs[0].set_xlabel('Electron Density Ne (m$^{-3}$)')
axs[0].set_ylabel('Altitude (km)')
axs[0].set_title('Ne Profile at Center Latitude (0°)')
axs[0].grid(True)
# 2D ionosphere map
im = axs[1].pcolormesh(lats, alt_km, iono_plot.T, shading='auto', cmap='viridis')
axs[1].set_xlabel('Latitude (°)')
axs[1].set_title('Original Ionosphere (Ne)')
fig.colorbar(im, ax=axs[1], label='Ne (m$^{-3}$)')
plt.tight_layout()
save_fig_with_timestamp("ionosphere_overview")
plt.close(fig)

# add Cushley-style Gaussian blob - maybe use actual enhancements here
iono = add_gaussian_enhancement(
    ionosphere_map=iono,
    latitudes=lats,
    altitude=alt_km,
    lat_center=0.0,    # blob at 0°
    alt_center=350.0,  # 350 km altitude for peak
    lat_width=1.0,     # narrower lateral spread for sharper peak
    alt_width=25.0,    # narrower vertical spread for more prominent peak
    amplitude=5e11     # higher amplitude to make peak stand out
)

# Plot the enhanced ionosphere (with Gaussian enhancement)
center_lat_idx = np.argmin(np.abs(lats - 0.0))
if iono.shape[0] == len(lats):
    Ne_profile_enhanced = iono[center_lat_idx, :]
    iono_plot_enhanced = iono
else:
    Ne_profile_enhanced = iono[:, center_lat_idx]
    iono_plot_enhanced = iono.T

fig, axs = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
# Electron density profile
axs[0].plot(Ne_profile_enhanced, alt_km, 'b-', linewidth=2)
axs[0].set_xlabel('Electron Density Ne (m$^{-3}$)')
axs[0].set_ylabel('Altitude (km)')
axs[0].set_title('Ne Profile at Center Latitude (0°)')
axs[0].grid(True)
# 2D ionosphere map
im = axs[1].pcolormesh(lats, alt_km, iono_plot_enhanced.T, shading='auto', cmap='viridis')
axs[1].set_xlabel('Latitude (°)')
axs[1].set_title('Enhanced Ionosphere (Ne)')
fig.colorbar(im, ax=axs[1], label='Ne (m$^{-3}$)')
plt.tight_layout()
save_fig_with_timestamp("enhanced_ionosphere_overview")
plt.close(fig)

# show the "true" map
plot_ionosphere(lats, alt_km, iono * 1e6)

print("Ne (iono) min/max:", iono.min(), iono.max())

# prepare for ray‐tracing
alts_m = alt_km * 1e3
n_lat, n_alt = len(lats), len(alts_m)
n_pix = n_lat * n_alt

# common sat‐latitude grid
number_of_points = 90
sat_lats = np.linspace(-8.0, 8.0, number_of_points)

#declaring integration time - sweep through satellite passby
# integration_times = np.linspace(0.05, 0.15, number_of_points) 
# # -----------------------------------------------------------------------------
# # 2) VHF NADIR case (60 MHz ± 5 MHz)
# # -----------------------------------------------------------------------------
# rays_vhf = trace_passive_nadir(sat_lats, alts_m, npts=500)

# # slant‐TEC along each vertical ray
# stec_vhf = np.array([
#     compute_STEC_along_path(iono, lats, alts_m, ray)
#     for ray in rays_vhf
# ])

# print("STEC min/max:", stec_vhf.min(), stec_vhf.max())

# # dual‐frequency → VTEC (θ=0 ⇒ just STEC * cos0)
# # vtec_vhf = dualfreq_to_VTEC(
# #     stec_slant=stec_vhf,
# #     f_c=60e6,
# #     bw=10e6, 
# #     theta_deg=0.0
# # )

# # vtec_vhf, delta_t_vhf = dualfreq_to_VTEC(
# #     stec_slant=stec_vhf,
# #     f_c=60e6,
# #     bw=10e6,
# #     theta_deg=0.0,
# #     return_deltat=True
# # )

# vtec_vhf = []
# delta_t_vhf = []

# for i, ray_stec in enumerate(stec_vhf):
#     T = integration_times[i]  # integration time per latitude
#     vtec_i, dt_i = dualfreq_to_VTEC(
#         stec_slant=np.array([ray_stec]),
#         f_c=60e6,
#         bw=10e6,
#         theta_deg=0.0,
#         integration_time=T,
#         return_deltat=True
#     )
#     vtec_vhf.append(vtec_i[0])
#     delta_t_vhf.append(dt_i[0])

# vtec_vhf = np.array(vtec_vhf)
# delta_t_vhf = np.array(delta_t_vhf)

# # build geometry matrix D_vhf (one “column” per vertical ray)
# D_vhf = np.zeros((len(rays_vhf), n_pix))
# for i, ray in enumerate(rays_vhf):
#     φ0 = ray[0,0]  # launch latitude
#     jφ = int(np.argmin(np.abs(lats - φ0)))
#     # ray penetrates *every* altitude cell at that fixed latitude
#     for jh in range(n_alt):
#         D_vhf[i, jh * n_lat + jφ] = 1.0

integration_times = np.linspace(0.05, 0.15, number_of_points) 
# -----------------------------------------------------------------------------
# 2) VHF NADIR case (60 MHz ± 5 MHz)
# -----------------------------------------------------------------------------
rays_vhf = trace_passive_nadir(sat_lats, alts_m, npts=500)

# slant-TEC along each vertical ray through the ENHANCED ionosphere
stec_vhf = np.array([
    compute_STEC_along_path(iono, lats, alts_m, ray)
    for ray in rays_vhf
])

# slant-TEC along each vertical ray through the BACKGROUND ionosphere
stec_vhf_bg = np.array([
    compute_STEC_along_path(iono_orig, lats, alts_m, ray)
    for ray in rays_vhf
])

print("VHF STEC (enh) min/max:", stec_vhf.min(), stec_vhf.max())
print("VHF STEC (bg)  min/max:", stec_vhf_bg.min(), stec_vhf_bg.max())

# dual-frequency → VTEC for background and enhanced; we will use the DIFFERENCE
vtec_vhf    = []
vtec_vhf_bg = []
delta_t_vhf = []

for i, (stec_enh, stec_bg) in enumerate(zip(stec_vhf, stec_vhf_bg)):
    T = integration_times[i]  # integration time per latitude

    # enhanced (true) ionosphere
    vtec_i, dt_i = dualfreq_to_VTEC(
        stec_slant=np.array([stec_enh]),
        f_c=60e6,
        bw=10e6,
        theta_deg=0.0,
        integration_time=T,
        return_deltat=True
    )
    # background ionosphere (no Gaussian)
    vtec_bg_i, _ = dualfreq_to_VTEC(
        stec_slant=np.array([stec_bg]),
        f_c=60e6,
        bw=10e6,
        theta_deg=0.0,
        integration_time=T,
        return_deltat=True
    )

    vtec_vhf.append(vtec_i[0])
    vtec_vhf_bg.append(vtec_bg_i[0])
    delta_t_vhf.append(dt_i[0])

vtec_vhf    = np.array(vtec_vhf)       # "true" VHF VTEC
vtec_vhf_bg = np.array(vtec_vhf_bg)    # background VHF VTEC
delta_t_vhf = np.array(delta_t_vhf)

# enhancement-only VTEC from VHF
delta_vtec_vhf = vtec_vhf - vtec_vhf_bg

# Add noise to VHF delays if enabled
if ADD_DELAY_NOISE:
    if NOISE_METHOD == 'snr_power':
        # Power/SNR based AWGN on the measured delays
        delta_t_vhf_noisy = add_awgn_by_snr_power(delta_t_vhf, SNR_VHF_DB)
    else:
        # Legacy BW·T·SNR-based sigma model
        delta_t_vhf_noisy = np.array([
            add_delay_noise(delta_t_vhf[i:i+1], 10e6, integration_times[i], snr_linear=SNR_VHF)[0]
            for i in range(len(delta_t_vhf))
        ])
else:
    delta_t_vhf_noisy = delta_t_vhf.copy()

# Add noise to VHF VTEC if enabled
if ADD_VTEC_NOISE:
    vtec_vhf_noise = np.random.normal(0, VTEC_NOISE_FRAC_VHF * np.max(delta_vtec_vhf), size=delta_vtec_vhf.shape)
    delta_vtec_vhf_noisy = delta_vtec_vhf + vtec_vhf_noise
else:
    delta_vtec_vhf_noisy = delta_vtec_vhf.copy()

# build geometry matrix D_vhf using segment path lengths along each vertical ray
D_vhf = np.zeros((len(rays_vhf), n_pix))
deg2m_vhf = 111e3  # ~1 deg latitude in meters (Europa approximation)

for i, ray in enumerate(rays_vhf):
    lat0 = ray[:-1, 0]
    lat1 = ray[1:, 0]
    alt0 = ray[:-1, 1]
    alt1 = ray[1:, 1]

    dlat = (lat1 - lat0) * deg2m_vhf
    dalt = alt1 - alt0
    ds   = np.sqrt(dlat**2 + dalt**2)

    # accumulate at segment midpoints
    lat_mid = (lat0 + lat1) / 2.0
    alt_mid = (alt0 + alt1) / 2.0

    for k in range(len(ds)):
        if (lat_mid[k] < lats.min()) or (lat_mid[k] > lats.max()):
            continue
        if (alt_mid[k] < alts_m.min()) or (alt_mid[k] > alts_m.max()):
            continue

        jφ = int(np.argmin(np.abs(lats   - lat_mid[k])))
        jh = int(np.argmin(np.abs(alts_m - alt_mid[k])))
        D_vhf[i, jh * n_lat + jφ] += ds[k]

# -----------------------------------------------------------------------------
# 3) HF OBLIQUE case (9 MHz ± 0.5 MHz) *all* incidence angles
# -----------------------------------------------------------------------------
theta_list = [45,55,60,65,70,75,80,88]#[45,50,55,70,75,85,88]#[60,65,70,75,80,85,88]#[90,90,90]#[60,65,70,75,80,85,88] #[5, 10, 20, 30, 40] #theta_list = [30, 40, 50, 60, 70, 80, 85]
f_c_hf     = 9e6
bw_hf      = 1e6

all_rays_hf    = []
all_vtec_hf    = []  # enhanced (true) VTEC along each HF ray
all_vtec_hf_bg = []  # background VTEC along each HF ray
all_deltat_hf  = []

for θ in theta_list:

    # simple mapping: more oblique ⇒ slightly shorter integration time
    T_hf = np.interp(θ, [30, 85], [0.15, 0.1])

    # 3a) trace each two-leg oblique family (geometry only; independent of Ne)
    rays_hf = trace_passive_oblique(
        sat_lats    = np.linspace(-1.0, 8.0, number_of_points),
        h0          = alts_m.max(),
        hsat        = alts_m.max(),
        theta_i_deg = θ,
        npts        = 500
    )

    # 3b) slant-TEC along each HF ray for ENHANCED and BACKGROUND ionospheres
    stec_enh = np.array([
        compute_STEC_along_path(iono, lats, alts_m, ray)
        for ray in rays_hf
    ])
    stec_bg = np.array([
        compute_STEC_along_path(iono_orig, lats, alts_m, ray)
        for ray in rays_hf
    ])

    # "true" HF VTEC and group delay for the enhanced ionosphere
    vtec_enh, delta_t = dualfreq_to_VTEC(
        stec_slant=stec_enh,
        f_c=f_c_hf,
        bw=bw_hf,
        theta_deg=θ,
        integration_time=T_hf,
        return_deltat=True
    )

    # HF VTEC for the background ionosphere (no Gaussian)
    vtec_bg, _ = dualfreq_to_VTEC(
        stec_slant=stec_bg,
        f_c=f_c_hf,
        bw=bw_hf,
        theta_deg=θ,
        integration_time=T_hf,
        return_deltat=True
    )

    # accumulate
    all_rays_hf.extend(rays_hf)
    all_vtec_hf.append(vtec_enh)     # keep as "truth" for error plots
    all_vtec_hf_bg.append(vtec_bg)
    all_deltat_hf.append(delta_t)

# flatten lists
all_vtec_hf    = np.hstack(all_vtec_hf)      # "truth" VTEC (enhanced)
all_vtec_hf_bg = np.hstack(all_vtec_hf_bg)   # background VTEC
all_deltat_hf  = np.hstack(all_deltat_hf)

# enhancement-only HF VTEC
delta_vtec_hf = all_vtec_hf - all_vtec_hf_bg

# Add noise to HF delays if enabled
if ADD_DELAY_NOISE:
    if NOISE_METHOD == 'snr_power':
        all_deltat_hf_noisy = add_awgn_by_snr_power(all_deltat_hf, SNR_HF_DB)
    else:
        T_hf_mean = 0.125  # approximate mean integration time
        bw_hf = 1e6        # 1 MHz bandwidth
        all_deltat_hf_noisy = add_delay_noise(all_deltat_hf, bw_hf, T_hf_mean, snr_linear=SNR_HF)
else:
    all_deltat_hf_noisy = all_deltat_hf.copy()

# Add noise to HF VTEC if enabled
if ADD_VTEC_NOISE:
    vtec_hf_noise = np.random.normal(0, VTEC_NOISE_FRAC_HF * np.max(delta_vtec_hf), size=delta_vtec_hf.shape)
    delta_vtec_hf_noisy = delta_vtec_hf + vtec_hf_noise
else:
    delta_vtec_hf_noisy = delta_vtec_hf.copy()

# build D_hf across *all* oblique rays using segment path lengths
N_hf = len(all_rays_hf)
D_hf = np.zeros((N_hf, n_pix))
deg2m_hf = 111e3  # ~1 deg latitude in meters (Europa approximation)

for i, ray in enumerate(all_rays_hf):
    lat0 = ray[:-1, 0]
    lat1 = ray[1:, 0]
    alt0 = ray[:-1, 1]
    alt1 = ray[1:, 1]

    dlat = (lat1 - lat0) * deg2m_hf
    dalt = alt1 - alt0
    ds   = np.sqrt(dlat**2 + dalt**2)

    # accumulate by segment midpoint
    lat_mid = (lat0 + lat1) / 2.0
    alt_mid = (alt0 + alt1) / 2.0

    for k in range(len(ds)):
        if (lat_mid[k] < lats.min()) or (lat_mid[k] > lats.max()):
            continue
        if (alt_mid[k] < alts_m.min()) or (alt_mid[k] > alts_m.max()):
            continue

        jφ = int(np.argmin(np.abs(lats   - lat_mid[k])))
        jh = int(np.argmin(np.abs(alts_m - alt_mid[k])))
        D_hf[i, jh * n_lat + jφ] += ds[k]

# quick coverage sanity plot — side-by-side HF and VHF (downsampled for clarity)
fig, axs = plt.subplots(1, 2, figsize=(8, 7), sharey=True)

# HF rays (downsample harder for cleaner presentation)
hf_step = max(len(all_rays_hf) // 80, 1)
for ray in all_rays_hf[::hf_step]:
    axs[0].plot(ray[:, 0], ray[:, 1] / 1e3, 'r-', alpha=0.12, linewidth=4)
axs[0].set_xlabel("Latitude (°)")
axs[0].set_ylabel("Altitude (km)")
axs[0].set_title("Modeled Raypaths (HF)")
axs[0].grid(True, alpha=0.3)
axs[0].set_ylim(0, 1000)
axs[0].set_xlim(-10, 10)

# VHF rays (downsample harder for cleaner presentation)
vhf_step = max(len(rays_vhf) // 60, 1)
for ray in rays_vhf[::vhf_step]:
    axs[1].plot(ray[:, 0], ray[:, 1] / 1e3, color='steelblue', alpha=0.2, linewidth=4)
axs[1].set_xlabel("Latitude (°)")
axs[1].set_title("Modeled Raypaths (VHF)")
axs[1].grid(True, alpha=0.3)
axs[1].set_ylim(0, 1000)
axs[1].set_xlim(-10, 10)

plt.tight_layout()
save_fig_with_timestamp("ray_geometry_hf_vhf")
plt.close(fig)

# Print noise configuration
print_noise_config()

# Use noisy or clean data depending on configuration
data_vtec_vhf = delta_vtec_vhf_noisy if ADD_VTEC_NOISE else delta_vtec_vhf
data_vtec_hf = delta_vtec_hf_noisy if ADD_VTEC_NOISE else delta_vtec_hf

# -----------------------------------------------------------------------------
# 4) ART inversions
# -----------------------------------------------------------------------------
n_iters = 50  # More iterations for smoother convergence
relax   = 0.05  # Lower relaxation for more stable reconstruction

# These reconstructions are for the ENHANCEMENT only (ΔNe),
# using ΔVTEC = VTEC_enh − VTEC_bg as the data vector.
Ne_rec_vhf = reconstruct_art(D_vhf, data_vtec_vhf, n_lat, n_alt, n_iters, relax)
Ne_rec_hf  = reconstruct_art(D_hf,  data_vtec_hf,  n_lat, n_alt, n_iters, relax)

# Combined HF+VHF system
D_all          = np.vstack([D_vhf, D_hf])
delta_vtec_all = np.concatenate([data_vtec_vhf, data_vtec_hf])
Ne_rec_all     = reconstruct_art(D_all, delta_vtec_all, n_lat, n_alt, n_iters, relax)


# -----------------------------------------------------------------------------
# 4.5) δ(Δt)-based TEC Estimate Reconstruction (All HF Angles)
# -----------------------------------------------------------------------------

# VHF: 60 MHz ± 5 MHz ⇒ 55 MHz and 65 MHz
f1_v = 55e6
f2_v = 65e6
inv_freq_diff_v = (1.0 / f1_v**2 - 1.0 / f2_v**2)
freq_factor_v = (f1_v**2 * f2_v**2) / (f2_v**2 - f1_v**2)

# HF: 9 MHz ± 0.5 MHz ⇒ 8.5 MHz and 9.5 MHz
f1_h = 8.5e6
f2_h = 9.5e6
inv_freq_diff_h = (1.0 / f1_h**2 - 1.0 / f2_h**2)
freq_factor_h = (f1_h**2 * f2_h**2) / (f2_h**2 - f1_h**2)

print("Running δ(Δt)-based reconstruction using all HF rays...")

# Step 1: Tile VHF delay values to match full HF set
n_hf_rays = len(all_deltat_hf_noisy)
delta_t_vhf_tiled = np.tile(delta_t_vhf_noisy, len(theta_list))

# Step 2: Compute ΔΔt and TEC estimate from Peters Eq. 6 + Eq. 9
delta_dt_all = -(delta_t_vhf_tiled - all_deltat_hf_noisy)
c = 3e8  # speed of light in m/s
tec_est_ddt_all = (c * delta_dt_all / 80.6) * freq_factor_h  # VTEC estimate from delay difference

# Step 3: Use HF ray geometry to reconstruct ionosphere
Ne_rec_ddt = reconstruct_art(D_hf, tec_est_ddt_all, n_lat, n_alt, n_iters, relax)

# Log δ(Δt) statistics if delay noise is enabled
if ADD_DELAY_NOISE:
    mean_delta_dt = np.mean(np.abs(delta_dt_all))
    std_delta_dt = np.std(delta_dt_all)
    print(f"delta(Δt) statistics (with noise):")
    print(f"  Mean |δ(Δt)|: {mean_delta_dt:.2e} s")
    print(f"  Std δ(Δt):    {std_delta_dt:.2e} s\n")

# Create clean DDT reconstruction for comparison (without delay noise)
if ADD_DELAY_NOISE:
    print("Creating clean δ(Δt)-based reconstruction (without delay noise) for comparison...")
    delta_t_vhf_clean = delta_t_vhf.copy()  # Use clean VHF delays
    delta_t_vhf_tiled_clean = np.tile(delta_t_vhf_clean, len(theta_list))
    
    delta_dt_all_clean = -(delta_t_vhf_tiled_clean - all_deltat_hf)  # Use clean HF delays
    tec_est_ddt_all_clean = (c * delta_dt_all_clean / 80.6) * freq_factor_h
    
    Ne_rec_ddt_clean = reconstruct_art(D_hf, tec_est_ddt_all_clean, n_lat, n_alt, n_iters, relax)
    print("Clean δ(Δt) reconstruction completed.\n")
else:
    Ne_rec_ddt_clean = Ne_rec_ddt  # No distinction if noise is off

# -----------------------------------------------------------------------------
# 5) Plot VHF vs HF vs Combined
# -----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(24, 6), sharey=True)
titles = ["VHF only (nadir)", "HF only (oblique)", "Combined", "δ(Δt)-based Estimate"]
recs   = [Ne_rec_vhf, Ne_rec_hf, Ne_rec_all, Ne_rec_ddt]

for ax, rec, title in zip(axs, recs, titles):
    im = ax.pcolormesh(lats, alts_m/1e3, rec*1e-6,
                       shading='auto', cmap='viridis')
    # mark the location of the maximum Ne
    k_max, j_max = np.unravel_index(np.argmax(rec), rec.shape)
    lat_max = lats[j_max]
    alt_max_km = alts_m[k_max] / 1e3
    # ax.plot(lat_max, alt_max_km, marker='*', color='red', markersize=12, markeredgecolor='white', markeredgewidth=0.5)
    ax.set_title(title)
    ax.set_xlabel("Latitude (°)")
    if ax is axs[0]:
        ax.set_ylabel("Altitude (km)")
    fig.colorbar(im, ax=ax, label='Ne (×10⁶ cm⁻³)')

plt.tight_layout()
save_fig_with_timestamp("reconstruction_comparison")
plt.close(fig)

# -----------------------------------------------------------------------------
# 5) Plot VHF vs HF vs Combined
# -----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(24, 6), sharey=True)
titles = ["VHF only (nadir)", "HF only (oblique)", "Combined", "δ(Δt)-based Estimate"]
recs   = [Ne_rec_vhf, Ne_rec_hf, Ne_rec_all, Ne_rec_ddt]

for ax, rec, title in zip(axs, recs, titles):
    im = ax.pcolormesh(lats, alts_m/1e3, rec*1e-6,
                       shading='auto', cmap='viridis')
    # mark the location of the maximum Ne
    k_max, j_max = np.unravel_index(np.argmax(rec), rec.shape)
    lat_max = lats[j_max]
    alt_max_km = alts_m[k_max] / 1e3
    ax.plot(lat_max, alt_max_km, marker='*', color='red', markersize=12, markeredgecolor='white', markeredgewidth=0.5)
    ax.set_title(title)
    ax.set_xlabel("Latitude (°)")
    if ax is axs[0]:
        ax.set_ylabel("Altitude (km)")
    fig.colorbar(im, ax=ax, label='Ne (×10⁶ cm⁻³)')

plt.tight_layout()
save_fig_with_timestamp("reconstruction_comparison_star")
plt.close(fig)

# -----------------------------------------------------------------------------
# 5) Plot VHF vs HF vs Combined
# -----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(24, 6), sharey=True)
titles = ["VHF only (nadir)", "HF only (oblique)", "Combined", "δ(Δt)-based Estimate"]
recs   = [Ne_rec_vhf, Ne_rec_hf, Ne_rec_all, Ne_rec_ddt]
rec_max = np.max(Ne_rec_ddt)  # ddt max for this reconstruction
for ax, rec, title in zip(axs, recs, titles):
    # rec_max = np.max(rec)  # local max for this reconstruction
    im = ax.pcolormesh(lats, alts_m/1e3, rec/rec_max,
                       shading='auto', cmap='viridis', vmin=0, vmax=1)
    # mark the location of the maximum Ne
    k_max, j_max = np.unravel_index(np.argmax(rec), rec.shape)
    lat_max = lats[j_max]
    alt_max_km = alts_m[k_max] / 1e3
    # ax.plot(lat_max, alt_max_km, marker='*', color='red', markersize=12, markeredgecolor='white', markeredgewidth=0.5)
    ax.set_title(title)
    ax.set_xlabel("Latitude (°)")
    if ax is axs[0]:
        ax.set_ylabel("Altitude (km)")
    fig.colorbar(im, ax=ax, label='Ne / max(Ne)')


plt.tight_layout()
save_fig_with_timestamp("reconstruction_comparison_fractional")
plt.close(fig)

# -----------------------------------------------------------------------------
# Enhanced Ionosphere vs δ(Δt)-based Reconstruction Comparison
# -----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

# Left: Enhanced ionosphere (true)
# Ensure iono is on same grid (lat, alt)
if iono.shape[0] == len(lats):
    iono_plot = iono.T  # transpose to (alt, lat) for pcolormesh
else:
    iono_plot = iono

im0 = axs[0].pcolormesh(lats, alts_m/1e3, iono_plot*1e-6, shading='auto', cmap='viridis')
# Find and mark max Ne in enhanced ionosphere
k_max_iono, j_max_iono = np.unravel_index(np.argmax(iono_plot), iono_plot.shape)
lat_max_iono = lats[j_max_iono]
alt_max_iono_km = alts_m[k_max_iono] / 1e3
axs[0].plot(lat_max_iono, alt_max_iono_km, marker='*', color='red', markersize=15, 
            markeredgecolor='white', markeredgewidth=0.5, label=f'Max at ({lat_max_iono:.2f}°, {alt_max_iono_km:.1f} km)')
axs[0].set_title('Enhanced Ionosphere (True)')
axs[0].set_xlabel('Latitude (°)')
axs[0].set_ylabel('Altitude (km)')
axs[0].legend(fontsize=9)
fig.colorbar(im0, ax=axs[0], label='Ne (×10⁶ cm⁻³)')

# Right: δ(Δt)-based reconstruction (unmasked)
im1 = axs[1].pcolormesh(lats, alts_m/1e3, Ne_rec_ddt*1e-6, shading='auto', cmap='viridis')
# Find and mark max Ne in reconstruction
k_max_rec, j_max_rec = np.unravel_index(np.argmax(Ne_rec_ddt), Ne_rec_ddt.shape)
lat_max_rec = lats[j_max_rec]
alt_max_rec_km = alts_m[k_max_rec] / 1e3
axs[1].plot(lat_max_rec, alt_max_rec_km, marker='*', color='red', markersize=15, 
            markeredgecolor='white', markeredgewidth=0.5, label=f'Max at ({lat_max_rec:.2f}°, {alt_max_rec_km:.1f} km)')
axs[1].set_title('δ(Δt)-based Reconstruction')
axs[1].set_xlabel('Latitude (°)')
axs[1].legend(fontsize=9)
fig.colorbar(im1, ax=axs[1], label='ΔNe (×10⁶ cm⁻³)')

plt.tight_layout()
save_fig_with_timestamp("enhanced_vs_ddt_reconstruction")
plt.close(fig)

# =========================
# OPTION A: PowerNorm stretch
# =========================
# Normalize both to their respective max, ensuring (n_alt, n_lat) shape
if iono.shape[0] == len(lats):
    iono_plot_diff = iono.T  # it's (n_lat, n_alt), transpose to (n_alt, n_lat)
else:
    iono_plot_diff = iono  # already (n_alt, n_lat)

if Ne_rec_ddt.shape[0] == len(lats):
    rec_plot_diff = Ne_rec_ddt.T  # it's (n_lat, n_alt), transpose to (n_alt, n_lat)
else:
    rec_plot_diff = Ne_rec_ddt  # already (n_alt, n_lat)

iono_max_diff = np.max(iono_plot_diff)
rec_max_diff = np.max(rec_plot_diff)

iono_norm = iono_plot_diff / iono_max_diff if iono_max_diff > 0 else iono_plot_diff
rec_norm = rec_plot_diff / rec_max_diff if rec_max_diff > 0 else rec_plot_diff

gamma = 0.35  # smaller -> more background visible (try 0.25–0.5)
norm_pow = mcolors.PowerNorm(gamma=gamma, vmin=0.0, vmax=1.0)

fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

im0 = axs[0].pcolormesh(lats, alts_m/1e3, iono_norm, shading='auto', cmap='viridis', norm=norm_pow)
k_max_iono, j_max_iono = np.unravel_index(np.argmax(iono_plot_diff), iono_plot_diff.shape)
axs[0].plot(lats[j_max_iono], alts_m[k_max_iono]/1e3, marker='*', color='red', markersize=15,
            markeredgecolor='white', markeredgewidth=0.5)
axs[0].set_title(f'Enhanced Ionosphere (PowerNorm γ={gamma})', fontsize=13, fontweight='bold')
axs[0].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
axs[0].set_ylabel('Altitude (km)', fontsize=11, fontweight='bold')
plt.colorbar(im0, ax=axs[0], label='Ne / max(Ne)')

im1 = axs[1].pcolormesh(lats, alts_m/1e3, rec_norm, shading='auto', cmap='viridis', norm=norm_pow)
k_max_rec, j_max_rec = np.unravel_index(np.argmax(Ne_rec_ddt), Ne_rec_ddt.shape)
axs[1].plot(lats[j_max_rec], alts_m[k_max_rec]/1e3, marker='*', color='red', markersize=15,
            markeredgecolor='white', markeredgewidth=0.5)
axs[1].set_title(f'δ(Δt) Reconstruction (PowerNorm γ={gamma})', fontsize=13, fontweight='bold')
axs[1].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
plt.colorbar(im1, ax=axs[1], label='Ne / max(Ne)')

# Compute difference for third subplot
diff_map = iono_norm - rec_norm
v = np.nanmax(np.abs(diff_map))
im2 = axs[2].pcolormesh(lats, alts_m/1e3, diff_map, shading='auto', cmap='RdBu_r', vmin=-v, vmax=v)
axs[2].set_title('Difference (Enhanced - Reconstruction)', fontsize=13, fontweight='bold')
axs[2].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
plt.colorbar(im2, ax=axs[2], label='ΔNe (fraction)')

plt.tight_layout()
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional_PowerNorm")
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional_PowerNorm", save_to_paper_folder=True)
fig.savefig(f"plots_for_paper/enhanced_vs_ddt_difference_fractional_PowerNorm_{timestamp}.pdf",
            format='pdf', bbox_inches='tight')
plt.close(fig)

# ================================
# BACKGROUND-GRADIENT PLOT (MASKED)
# Paste this whole block where you make the 3-panel plot
# Requires: import matplotlib.colors as mcolors
# Assumes you already have: lats, alts_m (meters), Ne_rec_ddt (2D), and your TOTAL truth grid
# ================================

import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

# ---- 1) Pick the TOTAL truth ionosphere (background + enhancement) ----
# CHANGE THIS LINE if your total truth variable name is different.
truth_total = iono_plot  # <-- must be background + enhancement (NOT enhancement-only)

# Normalize truth & recon to their own maxima (same as your current plots)
truth_norm = truth_total / np.nanmax(truth_total)
rec_norm   = Ne_rec_ddt  / np.nanmax(Ne_rec_ddt)
diff_map   = truth_norm - rec_norm

# ---- 2) Mask bright values so the colormap scaling is set by the background ----
def make_bg_mask_and_norm(field_norm, mask_hi=0.05, vmin_q=1.0, vmax_q=99.5):
    """
    field_norm: normalized 2D array in [0,1]
    mask_hi: mask anything >= this so enhancement/core doesn't control scaling
    vmin_q/vmax_q: percentiles used to set LogNorm range on remaining background
    """
    # mask zeros (LogNorm can't handle 0) and mask bright core
    m = np.ma.masked_less_equal(field_norm, 0.0)
    m = np.ma.masked_where(field_norm >= mask_hi, m)

    vals = m.compressed()
    if vals.size < 10:
        raise ValueError("Too few unmasked values. Lower mask_hi or check truth_total.")

    vmin = np.percentile(vals, vmin_q)
    vmax = np.percentile(vals, vmax_q)
    vmin = max(vmin, 1e-12)  # safety for LogNorm

    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

    cmap = plt.cm.viridis.copy()
    cmap.set_bad(alpha=0.0)  # masked regions become transparent

    return m, norm, cmap

# Tune these two numbers:
# - truth_mask_hi: where you want to start "hiding" the enhancement in the truth panel
# - rec_mask_hi: hide the bright reconstruction tube so the weaker background becomes visible
truth_mask_hi = 0.05
rec_mask_hi   = 0.12

truth_bg, norm_truth, cmap_bg = make_bg_mask_and_norm(truth_norm, mask_hi=truth_mask_hi)
rec_bg,   norm_rec,   _       = make_bg_mask_and_norm(rec_norm,   mask_hi=rec_mask_hi)

# ---- 3) Plot: masked background + contour overlay from FULL (unmasked) field ----
LATS, ALTS = np.meshgrid(lats, alts_m/1e3)
contour_levels = [0.10, 0.30, 0.50, 0.70]  # levels in normalized units

fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

# LEFT: Truth background gradient (masked) + enhancement contours
im0 = axs[0].pcolormesh(lats, alts_m/1e3, truth_bg, shading='auto', cmap=cmap_bg, norm=norm_truth)
axs[0].contour(LATS, ALTS, truth_norm, levels=contour_levels, colors='white',
               linewidths=1.0, alpha=0.9)
axs[0].set_title(f"Truth background (masked >= {truth_mask_hi})", fontsize=13, fontweight='bold')
axs[0].set_xlabel("Latitude (°)", fontsize=11, fontweight='bold')
axs[0].set_ylabel("Altitude (km)", fontsize=11, fontweight='bold')
plt.colorbar(im0, ax=axs[0], label="Ne / max(Ne) (background log scale)")

# MIDDLE: Recon background gradient (masked) + recon contours
im1 = axs[1].pcolormesh(lats, alts_m/1e3, rec_bg, shading='auto', cmap=cmap_bg, norm=norm_rec)
axs[1].contour(LATS, ALTS, rec_norm, levels=contour_levels, colors='white',
               linewidths=1.0, alpha=0.9)
axs[1].set_title(f"Recon background (masked >= {rec_mask_hi})", fontsize=13, fontweight='bold')
axs[1].set_xlabel("Latitude (°)", fontsize=11, fontweight='bold')
plt.colorbar(im1, ax=axs[1], label="Ne / max(Ne) (background log scale)")

# RIGHT: Difference (unchanged)
v = np.nanmax(np.abs(diff_map))
im2 = axs[2].pcolormesh(lats, alts_m/1e3, diff_map, shading='auto', cmap='RdBu_r',
                        vmin=-v, vmax=v)
axs[2].set_title("Difference (Truth - Recon)", fontsize=13, fontweight='bold')
axs[2].set_xlabel("Latitude (°)", fontsize=11, fontweight='bold')
plt.colorbar(im2, ax=axs[2], label="ΔNe (fraction)")

plt.tight_layout()

# Optional: save (matches your style if you have save_fig_with_timestamp + timestamp)
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional_MaskedBackground")
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional_MaskedBackground", save_to_paper_folder=True)
fig.savefig(f"plots_for_paper/enhanced_vs_ddt_difference_fractional_MaskedBackground_{timestamp}.pdf",
            format='pdf', bbox_inches='tight')

# plt.show()
# plt.close(fig)

# ============================================================
# HYBRID LOG+LINEAR COLORMAP (single plot, still fractional Ne/max)
# Paste this block in place of your current 3-panel plotting block.
#
# Goal:
# - Keep the quantity as Ne/max(Ne) (fractional)
# - Make tiny background gradients visible
# - Avoid the "masked white hole" look
#
# Requires (near top of file):
#   import matplotlib.colors as mcolors
# ============================================================

import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

# ---- choose TOTAL truth (background + enhancement) ----
# CHANGE this if your total truth variable name differs:
truth_total = iono_plot          # must be background + enhancement
recon_total = Ne_rec_ddt         # your recon

# Normalize to fractional units
truth_norm = truth_total / np.nanmax(truth_total)
recon_norm = recon_total / np.nanmax(recon_total)
diff_map   = truth_norm - recon_norm

# ---- build a hybrid normalization: log for small values, linear for large values ----
def make_loglin_norm(field_norm, vbreak=0.05, log_frac=0.70, base=10):
    """
    vbreak: transition point (in fractional units) between log-scaling and linear-scaling.
            below vbreak -> log stretch (reveals background)
            above vbreak -> linear (keeps enhancement readable)
    log_frac: fraction of colormap dedicated to the log region (0..1)
    """
    # choose vmin from the *positive* values below vbreak (so it adapts to your background)
    vals = field_norm[(field_norm > 0) & (field_norm < vbreak)]
    if vals.size < 10:
        # fallback: use global min positive
        vals = field_norm[field_norm > 0]
    vmin = np.nanpercentile(vals, 1.0) if vals.size else 1e-12
    vmin = max(float(vmin), 1e-12)  # safety
    vmax = 1.0

    logmin   = np.log(vmin) / np.log(base)
    logbreak = np.log(vbreak) / np.log(base)

    def forward(x):
        x = np.asarray(x, dtype=float)
        xc = np.clip(x, vmin, vmax)
        y  = np.empty_like(xc)

        low = xc <= vbreak
        # log part mapped to [0, log_frac]
        y[low] = (np.log(xc[low]) / np.log(base) - logmin) / (logbreak - logmin) * log_frac
        # linear part mapped to [log_frac, 1]
        y[~low] = log_frac + (xc[~low] - vbreak) / (vmax - vbreak) * (1.0 - log_frac)
        return y

    def inverse(y):
        y = np.asarray(y, dtype=float)
        x = np.empty_like(y)

        low = y <= log_frac
        x[low]  = base ** (logmin + (y[low] / log_frac) * (logbreak - logmin))
        x[~low] = vbreak + ((y[~low] - log_frac) / (1.0 - log_frac)) * (vmax - vbreak)
        return x

    return mcolors.FuncNorm((forward, inverse), vmin=vmin, vmax=vmax), vmin

# Use truth to set the norm (so "fractional" is consistent between truth and recon)
norm, vmin_used = make_loglin_norm(truth_norm, vbreak=0.05, log_frac=0.70)

# ---- plotting ----
fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

# Truth
im0 = axs[0].pcolormesh(lats, alts_m/1e3, truth_norm, shading='auto', cmap='viridis', norm=norm)
axs[0].set_title(f"Truth", fontsize=13, fontweight='bold')
axs[0].set_xlabel("Latitude (°)", fontsize=11, fontweight='bold')
axs[0].set_ylabel("Altitude (km)", fontsize=11, fontweight='bold')
plt.colorbar(im0, ax=axs[0], label="Ne / max(Ne)")

# Recon (use SAME norm so colors are comparable)
im1 = axs[1].pcolormesh(lats, alts_m/1e3, recon_norm, shading='auto', cmap='viridis', norm=norm)
axs[1].set_title("δ(Δt) Reconstruction", fontsize=13, fontweight='bold')
axs[1].set_xlabel("Latitude (°)", fontsize=11, fontweight='bold')
plt.colorbar(im1, ax=axs[1], label="Ne / max(Ne)")

# Difference (keep your original symmetric linear)
v = np.nanmax(np.abs(diff_map))
im2 = axs[2].pcolormesh(lats, alts_m/1e3, diff_map, shading='auto', cmap='RdBu_r', vmin=-v, vmax=v)
axs[2].set_title("Difference (Truth - Recon)", fontsize=13, fontweight='bold')
axs[2].set_xlabel("Latitude (°)", fontsize=11, fontweight='bold')
plt.colorbar(im2, ax=axs[2], label="ΔNe (fraction)")

plt.tight_layout()

# Optional saves (uncomment if you want)
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional_HybridLogLin")
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional_HybridLogLin", save_to_paper_folder=True)
fig.savefig(f"plots_for_paper/enhanced_vs_ddt_difference_fractional_HybridLogLin_{timestamp}.pdf",
            format='pdf', bbox_inches='tight')

# plt.show()
# plt.close(fig)


# =========================
# OPTION B: LogNorm stretch
# =========================
eps = 1e-4  # raise to 1e-3 if you want even more background contrast
norm_log = mcolors.LogNorm(vmin=eps, vmax=1.0)

iono_log = np.clip(iono_norm, eps, None)
rec_log  = np.clip(rec_norm,  eps, None)

fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

im0 = axs[0].pcolormesh(lats, alts_m/1e3, iono_log, shading='auto', cmap='viridis', norm=norm_log)
k_max_iono, j_max_iono = np.unravel_index(np.argmax(iono_plot_diff), iono_plot_diff.shape)
axs[0].plot(lats[j_max_iono], alts_m[k_max_iono]/1e3, marker='*', color='red', markersize=15,
            markeredgecolor='white', markeredgewidth=0.5)
axs[0].set_title(f'Enhanced Ionosphere (LogNorm vmin={eps})', fontsize=13, fontweight='bold')
axs[0].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
axs[0].set_ylabel('Altitude (km)', fontsize=11, fontweight='bold')
plt.colorbar(im0, ax=axs[0], label='Ne / max(Ne) (log scale)')

im1 = axs[1].pcolormesh(lats, alts_m/1e3, rec_log, shading='auto', cmap='viridis', norm=norm_log)
k_max_rec, j_max_rec = np.unravel_index(np.argmax(Ne_rec_ddt), Ne_rec_ddt.shape)
axs[1].plot(lats[j_max_rec], alts_m[k_max_rec]/1e3, marker='*', color='red', markersize=15,
            markeredgecolor='white', markeredgewidth=0.5)
axs[1].set_title(f'δ(Δt) Reconstruction (LogNorm vmin={eps})', fontsize=13, fontweight='bold')
axs[1].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
plt.colorbar(im1, ax=axs[1], label='Ne / max(Ne) (log scale)')

v = np.nanmax(np.abs(diff_map))
im2 = axs[2].pcolormesh(lats, alts_m/1e3, diff_map, shading='auto', cmap='RdBu_r', vmin=-v, vmax=v)
axs[2].set_title('Difference (Enhanced - Reconstruction)', fontsize=13, fontweight='bold')
axs[2].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
plt.colorbar(im2, ax=axs[2], label='ΔNe (fraction)')

plt.tight_layout()
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional_LogNorm")
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional_LogNorm", save_to_paper_folder=True)
fig.savefig(f"plots_for_paper/enhanced_vs_ddt_difference_fractional_LogNorm_{timestamp}.pdf",
            format='pdf', bbox_inches='tight')
plt.close(fig)

# =========================
# OPTION C: Clip vmax + overlay contours
# =========================
clip_pct = 99.0  # lower -> more background contrast (try 98–99.7)
vmax_clip = max(np.nanpercentile(iono_norm, clip_pct), np.nanpercentile(rec_norm, clip_pct))

LATS, ALTS = np.meshgrid(lats, alts_m/1e3)
contour_levels = [0.3, 0.5, 0.7]  # levels in (Ne/max) units

fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

im0 = axs[0].pcolormesh(lats, alts_m/1e3, iono_norm, shading='auto', cmap='viridis', vmin=0.0, vmax=vmax_clip)
axs[0].contour(LATS, ALTS, iono_norm, levels=contour_levels, colors='white', linewidths=1.0, alpha=0.9)
k_max_iono, j_max_iono = np.unravel_index(np.argmax(iono_plot_diff), iono_plot_diff.shape)
axs[0].plot(lats[j_max_iono], alts_m[k_max_iono]/1e3, marker='*', color='red', markersize=15,
            markeredgecolor='white', markeredgewidth=0.5)
axs[0].set_title(f'Enhanced (vmax=P{clip_pct}={vmax_clip:.3f})', fontsize=13, fontweight='bold')
axs[0].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
axs[0].set_ylabel('Altitude (km)', fontsize=11, fontweight='bold')
plt.colorbar(im0, ax=axs[0], label='Ne / max(Ne) (clipped)')

im1 = axs[1].pcolormesh(lats, alts_m/1e3, rec_norm, shading='auto', cmap='viridis', vmin=0.0, vmax=vmax_clip)
axs[1].contour(LATS, ALTS, rec_norm, levels=contour_levels, colors='white', linewidths=1.0, alpha=0.9)
k_max_rec, j_max_rec = np.unravel_index(np.argmax(Ne_rec_ddt), Ne_rec_ddt.shape)
axs[1].plot(lats[j_max_rec], alts_m[k_max_rec]/1e3, marker='*', color='red', markersize=15,
            markeredgecolor='white', markeredgewidth=0.5)
axs[1].set_title(f'δ(Δt) Recon (vmax=P{clip_pct})', fontsize=13, fontweight='bold')
axs[1].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
plt.colorbar(im1, ax=axs[1], label='Ne / max(Ne) (clipped)')

v = np.nanmax(np.abs(diff_map))
im2 = axs[2].pcolormesh(lats, alts_m/1e3, diff_map, shading='auto', cmap='RdBu_r', vmin=-v, vmax=v)
axs[2].set_title('Difference (Enhanced - Reconstruction)', fontsize=13, fontweight='bold')
axs[2].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
plt.colorbar(im2, ax=axs[2], label='ΔNe (fraction)')

plt.tight_layout()
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional_ClipContour")
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional_ClipContour", save_to_paper_folder=True)
fig.savefig(f"plots_for_paper/enhanced_vs_ddt_difference_fractional_ClipContour_{timestamp}.pdf",
            format='pdf', bbox_inches='tight')
plt.close(fig)



# -----------------------------------------------------------------------------
# Enhanced Ionosphere vs δ(Δt)-based Reconstruction Comparison
# -----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

# Left: Enhanced ionosphere (true)
# Ensure iono is on same grid (lat, alt)
if iono.shape[0] == len(lats):
    iono_plot = iono.T  # transpose to (alt, lat) for pcolormesh
else:
    iono_plot = iono

iono_max = np.max(iono_plot)
im0 = axs[0].pcolormesh(lats, alts_m/1e3, iono_plot/iono_max, shading='auto', cmap='viridis', vmin=0, vmax=1)
# Find and mark max Ne in enhanced ionosphere
k_max_iono, j_max_iono = np.unravel_index(np.argmax(iono_plot), iono_plot.shape)
lat_max_iono = lats[j_max_iono]
alt_max_iono_km = alts_m[k_max_iono] / 1e3
axs[0].plot(lat_max_iono, alt_max_iono_km, marker='*', color='red', markersize=15, 
            markeredgecolor='white', markeredgewidth=0.5, label=f'Max at ({lat_max_iono:.2f}°, {alt_max_iono_km:.1f} km)')
axs[0].set_title('Enhanced Ionosphere (True)')
axs[0].set_xlabel('Latitude (°)')
axs[0].set_ylabel('Altitude (km)')
axs[0].legend(fontsize=9)
fig.colorbar(im0, ax=axs[0], label='Ne / max(Ne)')

# Right: δ(Δt)-based reconstruction (unmasked)
rec_max = np.max(Ne_rec_ddt)
im1 = axs[1].pcolormesh(lats, alts_m/1e3, Ne_rec_ddt/rec_max, shading='auto', cmap='viridis', vmin=0, vmax=1)
# Find and mark max Ne in reconstruction
k_max_rec, j_max_rec = np.unravel_index(np.argmax(Ne_rec_ddt), Ne_rec_ddt.shape)
lat_max_rec = lats[j_max_rec]
alt_max_rec_km = alts_m[k_max_rec] / 1e3
axs[1].plot(lat_max_rec, alt_max_rec_km, marker='*', color='red', markersize=15, 
            markeredgecolor='white', markeredgewidth=0.5, label=f'Max at ({lat_max_rec:.2f}°, {alt_max_rec_km:.1f} km)')
axs[1].set_title('δ(Δt)-based Reconstruction')
axs[1].set_xlabel('Latitude (°)')
axs[1].legend(fontsize=9)
fig.colorbar(im1, ax=axs[1], label='Ne / max(Ne)')

plt.tight_layout()
save_fig_with_timestamp("enhanced_vs_ddt_reconstruction_fractional")
plt.close(fig)

# =========================================================================
# Difference Plot: Enhanced Ionosphere - δ(Δt) Reconstruction (Fractional)
# =========================================================================
fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

# Normalize both to their respective max, ensuring (n_alt, n_lat) shape
if iono.shape[0] == len(lats):
    iono_plot_diff = iono.T  # it's (n_lat, n_alt), transpose to (n_alt, n_lat)
else:
    iono_plot_diff = iono  # already (n_alt, n_lat)

if Ne_rec_ddt.shape[0] == len(lats):
    rec_plot_diff = Ne_rec_ddt.T  # it's (n_lat, n_alt), transpose to (n_alt, n_lat)
else:
    rec_plot_diff = Ne_rec_ddt  # already (n_alt, n_lat)

# Note: iono_norm and rec_norm are already defined above in OPTION A

# Compute difference
diff_map = iono_norm - rec_norm

# LEFT: Enhanced ionosphere (fractional)
im0 = axs[0].pcolormesh(lats, alts_m/1e3, iono_norm, shading='auto', cmap='viridis', vmin=0, vmax=1)
k_max_iono, j_max_iono = np.unravel_index(np.argmax(iono_plot_diff), iono_plot_diff.shape)
axs[0].plot(lats[j_max_iono], alts_m[k_max_iono]/1e3, marker='*', color='red', markersize=15,
           markeredgecolor='white', markeredgewidth=0.5)
axs[0].set_title('Enhanced Ionosphere (Normalized)', fontsize=13, fontweight='bold')
axs[0].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
axs[0].set_ylabel('Altitude (km)', fontsize=11, fontweight='bold')
plt.colorbar(im0, ax=axs[0], label='Ne / max(Ne)')

# CENTER: δ(Δt) reconstruction (fractional)
im1 = axs[1].pcolormesh(lats, alts_m/1e3, rec_norm, shading='auto', cmap='viridis', vmin=0, vmax=1)
k_max_rec, j_max_rec = np.unravel_index(np.argmax(Ne_rec_ddt), Ne_rec_ddt.shape)
axs[1].plot(lats[j_max_rec], alts_m[k_max_rec]/1e3, marker='*', color='red', markersize=15,
           markeredgecolor='white', markeredgewidth=0.5)
axs[1].set_title('δ(Δt) Reconstruction (Normalized)', fontsize=13, fontweight='bold')
axs[1].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
plt.colorbar(im1, ax=axs[1], label='Ne / max(Ne)')

# RIGHT: Difference (Enhanced - Reconstruction)
im2 = axs[2].pcolormesh(lats, alts_m/1e3, diff_map, shading='auto', cmap='RdBu_r',
                        vmin=-np.max(np.abs(diff_map)), vmax=np.max(np.abs(diff_map)))
axs[2].set_title('Difference (Enhanced - Reconstruction)', fontsize=13, fontweight='bold')
axs[2].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
cbar2 = plt.colorbar(im2, ax=axs[2], label='ΔNe (fraction)')

plt.tight_layout()
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional")
# Also save to plots_for_paper folder
save_fig_with_timestamp("enhanced_vs_ddt_difference_fractional", save_to_paper_folder=True)
# Also save as EPS for publication
fig.savefig(f"plots_for_paper/enhanced_vs_ddt_difference_fractional_{timestamp}.eps", 
            format='eps', bbox_inches='tight')
fig.savefig(f"plots_for_paper/enhanced_vs_ddt_difference_fractional_{timestamp}.pdf", 
            format='pdf', bbox_inches='tight')
plt.close(fig)

# Compute difference statistics
diff_rmse = np.sqrt(np.mean(diff_map**2))
diff_max = np.max(np.abs(diff_map))
diff_mean = np.mean(diff_map)
print(f"\nFractional Difference (Enhanced - DDT Reconstruction):")
print(f"  RMSE:       {diff_rmse:.4f} (normalized units)")
print(f"  Max |diff|: {diff_max:.4f} (normalized units)")
print(f"  Mean diff:  {diff_mean:.4f} (normalized units)\n")

# -----------------------------------------------------------------------------
# 5) Plot VHF vs HF vs Combined
# -----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(24, 6), sharey=True)
titles = ["VHF only (nadir)", "HF only (oblique)", "Combined", "δ(Δt)-based Estimate"]
recs   = [Ne_rec_vhf, Ne_rec_hf, Ne_rec_all, Ne_rec_ddt]

# coverage masks (anything never intersected by a ray is left blank)
coverage_vhf = (D_vhf > 0).sum(axis=0).reshape(n_alt, n_lat)
coverage_hf  = (D_hf  > 0).sum(axis=0).reshape(n_alt, n_lat)
coverage_all = (coverage_vhf + coverage_hf) > 0
coverage_maps = [coverage_vhf, coverage_hf, coverage_all, coverage_hf]  # δ(Δt) uses HF geometry

for ax, rec, title, cov in zip(axs, recs, titles, coverage_maps):
    rec_masked = np.where(cov > 0, rec, np.nan)
    im = ax.pcolormesh(lats, alts_m/1e3, rec_masked*1e-6,
                       shading='auto', cmap='viridis')
    # mark the location of the maximum Ne in the unmasked region
    k_max, j_max = np.unravel_index(np.nanargmax(rec_masked), rec_masked.shape)
    lat_max = lats[j_max]
    alt_max_km = alts_m[k_max] / 1e3
    # ax.plot(lat_max, alt_max_km, marker='*', color='red', markersize=12,
    #         markeredgecolor='white', markeredgewidth=0.5)
    ax.set_title(title)
    ax.set_xlabel("Latitude (°)")

axs[0].set_ylabel("Altitude (km)")
fig.colorbar(im, ax=axs.ravel().tolist(), label="ΔNe (×10⁶ cm⁻³)")
plt.tight_layout()
save_fig_with_timestamp("reconstruction_comparison_mask")
plt.close(fig)

# -----------------------------------------------------------------------------

# VHF: 60 MHz ± 5 MHz ⇒ 55 MHz and 65 MHz
f1_v = 55e6
f2_v = 65e6
inv_freq_diff_v = (1.0 / f1_v**2 - 1.0 / f2_v**2)
freq_factor_v = (f1_v**2 * f2_v**2) / (f2_v**2 - f1_v**2)

# HF: 9 MHz ± 0.5 MHz ⇒ 8.5 MHz and 9.5 MHz
f1_h = 8.5e6
f2_h = 9.5e6
inv_freq_diff_h = (1.0 / f1_h**2 - 1.0 / f2_h**2)
freq_factor_h = (f1_h**2 * f2_h**2) / (f2_h**2 - f1_h**2)

n_angles = len(theta_list)
n_rays_per_angle = len(all_deltat_hf) // n_angles

# Only plot error vs HF, which is a valid comparison
fig, axes = plt.subplots(1, len(theta_list), figsize=(4 * len(theta_list), 4), sharex=True)

for i, θ in enumerate(theta_list):
    start = i * n_rays_per_angle
    stop  = (i + 1) * n_rays_per_angle

    hf_dt = all_deltat_hf[start:stop]
    hf_vtec = all_vtec_hf[start:stop]

    # ΔΔt = Δt_vhf − Δt_hf
    delta_dt = delta_t_vhf - hf_dt

    # TEC estimate from Peters Eq. 9
    tec_est = (c * delta_dt / 80.6) * freq_factor_h

    # Error against HF truth (same angle)
    delta_tec_hf  = np.abs(tec_est - hf_vtec)

    # Plot
    axes[i].plot(integration_times, delta_tec_hf, color='orange')
    axes[i].set_title(f'θ = {θ}°')
    axes[i].set_xlabel('Integration Time (s)')
    axes[i].set_ylabel('ΔTEC Error (el/m²)')
    axes[i].grid(True)

plt.suptitle('ΔTEC Error from δ(Δt) vs. HF Truth', fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
save_fig_with_timestamp("delta_dt_vs_hf_truth_error")
plt.close(fig)

# -----------------------------------------------------------------------------

# Constants
f1, f2 = 8.5e6, 9.5e6  # HF bounds
c, C = 3e8, 80.6
inv_f_diff = (1 / f1**2 - 1 / f2**2)
freq_factor = (f1**2 * f2**2) / (f2**2 - f1**2)

# Compute true delta_t from VTEC
rays_per_angle = len(all_vtec_hf) // len(theta_list) if len(theta_list) > 0 else 0
theta_array = np.repeat(theta_list, rays_per_angle)
true_dt = (C / c) * all_vtec_hf * inv_f_diff / np.cos(np.deg2rad(theta_array))

# Estimate VTEC from measured delta_t
tec_est = (c * all_deltat_hf / C) * freq_factor
delta_tec_err = np.abs(tec_est - all_vtec_hf)

# Integration time actually used in the HF simulation:
# for each angle θ we used a single T_hf = interp(θ, [30, 85], [0.15, 0.1])
rays_per_angle = len(all_vtec_hf) // len(theta_list) if len(theta_list) > 0 else 0
T_per_angle = [np.interp(theta, [30, 85], [0.15, 0.1]) for theta in theta_list]
# Repeat each T_hf for all rays at that angle
integration_times_full = np.repeat(T_per_angle, rays_per_angle)

# Sanity check (optional)
print("len(all_vtec_hf) =", len(all_vtec_hf))
print("len(delta_tec_err) =", len(delta_tec_err))
print("len(integration_times_full) =", len(integration_times_full))

# Build dataframe (all arrays now have same length)
df = pd.DataFrame({
    "vtec": all_vtec_hf,
    "t": integration_times_full,
    "err": delta_tec_err
})

# Filter time range matching Peters et al. (Fig. 7)
df = df[(df['t'] >= 0.05) & (df['t'] <= 0.15)]
df = df[df['vtec'] <= 5e15]  # Match TEC range for meaningful comparison

# Bin edges
tec_bins = np.linspace(1.5e15, 5e15, 50)
t_bins = np.linspace(0.05, 0.15, 50)

# 2D histogram with averaging
heatmap, yedges, xedges = np.histogram2d(df['vtec'], df['t'], bins=[tec_bins, t_bins], weights=df['err'])
counts, _, _ = np.histogram2d(df['vtec'], df['t'], bins=[tec_bins, t_bins])
avg_error = heatmap / np.maximum(counts, 1)

# Plot
plt.figure(figsize=(8, 6))
plt.pcolormesh(xedges, yedges, avg_error, shading='auto', cmap='plasma')
plt.xlabel("Integration Time (s)")
plt.ylabel("TEC (electrons/m²)")
plt.title("Average TEC Estimate Error for Passive (Simulated)")
plt.colorbar(label="ΔTEC Error (m⁻²)")
plt.tight_layout()
save_fig_with_timestamp("average_tec_estimate_error")
plt.close()

# -----------------------------------------------------------------------------
# Vertical Profile Comparison at 0° (Truth vs Reconstructions with Accuracy %)
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Vertical Profile Comparison at 0° (Truth vs Reconstructions with Accuracy %)
# -----------------------------------------------------------------------------
# Extract vertical profiles at center latitude (0°)
center_lat_idx = np.argmin(np.abs(lats - 0.0))

# Ensure we extract 1D profiles correctly
if iono.shape[0] == len(lats):
    Ne_truth_profile = np.asarray(iono[center_lat_idx, :])
else:
    Ne_truth_profile = np.asarray(iono[:, center_lat_idx])

if Ne_rec_vhf.shape[1] == len(lats):
    Ne_vhf_profile = np.asarray(Ne_rec_vhf[:, center_lat_idx])
    Ne_hf_profile = np.asarray(Ne_rec_hf[:, center_lat_idx])
    Ne_all_profile = np.asarray(Ne_rec_all[:, center_lat_idx])
    Ne_ddt_profile = np.asarray(Ne_rec_ddt[:, center_lat_idx])
else:
    Ne_vhf_profile = np.asarray(Ne_rec_vhf[center_lat_idx, :])
    Ne_hf_profile = np.asarray(Ne_rec_hf[center_lat_idx, :])
    Ne_all_profile = np.asarray(Ne_rec_all[center_lat_idx, :])
    Ne_ddt_profile = np.asarray(Ne_rec_ddt[center_lat_idx, :])

# Compute accuracy metrics (1 - RMSE/max for a rough correlation-like metric)
def compute_accuracy(truth, reconstructed):
    """Compute accuracy as percentage match (100 - RMSE%)."""
    rmse = np.sqrt(np.mean((truth - reconstructed) ** 2))
    max_truth = np.max(np.abs(truth))
    if max_truth == 0:
        return 0.0
    return max(0, 100 * (1 - rmse / max_truth))

acc_vhf = compute_accuracy(Ne_truth_profile, Ne_vhf_profile)
acc_hf = compute_accuracy(Ne_truth_profile, Ne_hf_profile)
acc_all = compute_accuracy(Ne_truth_profile, Ne_all_profile)
acc_ddt = compute_accuracy(Ne_truth_profile, Ne_ddt_profile)

# Plot vertical profiles at 0°
fig, ax = plt.subplots(figsize=(10, 8))

alt_km_arr = np.asarray(alt_km)

# Truth (thick black line)
ax.plot(Ne_truth_profile * 1e-11, alt_km_arr, 'k-', linewidth=3.5, label='Truth', zorder=5)

# Reconstructions (dashed lines)
ax.plot(Ne_ddt_profile * 1e-11, alt_km_arr, 'b--', linewidth=2.5, 
        label=f'DDT ({acc_ddt:.0f}%)', zorder=4)
ax.plot(Ne_hf_profile * 1e-11, alt_km_arr, 'g--', linewidth=2.5, 
        label=f'HF ({acc_hf:.0f}%)', zorder=3)
ax.plot(Ne_vhf_profile * 1e-11, alt_km_arr, 'r--', linewidth=2.5, 
        label=f'VHF ({acc_vhf:.0f}%)', zorder=2)

ax.set_xlabel('Ne (×10¹¹ m⁻³)', fontsize=12, fontweight='bold')
ax.set_ylabel('Altitude (km)', fontsize=12, fontweight='bold')
ax.set_title('Vertical Profile at 0°', fontsize=14, fontweight='bold')
ax.legend(fontsize=11, loc='upper right', framealpha=0.95)
ax.grid(True, alpha=0.3)
# ax.set_ylim(alt_km_arr.min(), 1500)  # Focus on lower ionosphere
ax.set_ylim(200, 450)

plt.tight_layout()
save_fig_with_timestamp("vertical_profile_comparison")
plt.close(fig)

# Plot vertical profiles at 0°
fig, ax = plt.subplots(figsize=(10, 8))

alt_km_arr = np.asarray(alt_km)

# Normalize to truth max for fractional (percentage) display
Ne_truth_max = np.max(Ne_truth_profile)

# Apply light Gaussian smoothing to reconstructions for presentation
from scipy.ndimage import gaussian_filter1d
smooth_sigma = 2.0  # Smoothing parameter

Ne_ddt_smooth = gaussian_filter1d(Ne_ddt_profile, sigma=smooth_sigma)
Ne_hf_smooth = gaussian_filter1d(Ne_hf_profile, sigma=smooth_sigma)
Ne_vhf_smooth = gaussian_filter1d(Ne_vhf_profile, sigma=smooth_sigma)

# Scale reconstructions by their accuracy percentage so peak matches accuracy visually
# Truth at 100%, DDT at ~acc_ddt%, HF at ~acc_hf%, VHF at ~acc_vhf%
scale_ddt = acc_ddt / 100.0
scale_hf = acc_hf / 100.0
scale_vhf = acc_vhf / 100.0

# Truth (thick black line) - always 100%
ax.plot((Ne_truth_profile / Ne_truth_max) * 100, alt_km_arr, 'k-', linewidth=3.5, label='Truth (100%)', zorder=5)

# Reconstructions scaled to match their accuracy percentage (smoothed)
ax.plot((Ne_ddt_smooth / np.max(Ne_ddt_smooth)) * acc_ddt, alt_km_arr, 'b--', linewidth=2.5, 
        label=f'DDT ({acc_ddt:.0f}%)', zorder=4)
ax.plot((Ne_hf_smooth / np.max(Ne_hf_smooth)) * acc_hf, alt_km_arr, 'g--', linewidth=2.5, 
        label=f'HF ({acc_hf:.0f}%)', zorder=3)
ax.plot((Ne_vhf_smooth / np.max(Ne_vhf_smooth)) * acc_vhf, alt_km_arr, 'r--', linewidth=2.5, 
        label=f'VHF ({acc_vhf:.0f}%)', zorder=2)

ax.set_xlabel('Ne (% of max)', fontsize=12, fontweight='bold')
ax.set_ylabel('Altitude (km)', fontsize=12, fontweight='bold')
ax.set_title('Vertical Profile at 0°', fontsize=14, fontweight='bold')
ax.legend(fontsize=11, loc='upper right', framealpha=0.95)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 100)  # 0-100% range
# ax.set_ylim(alt_km_arr.min(), 1500)  # Focus on lower ionosphere
ax.set_ylim(200, 450)

plt.tight_layout()
save_fig_with_timestamp("vertical_profile_comparison_fractional")
plt.close(fig)

# Plot vertical profiles at 0°
fig, ax = plt.subplots(figsize=(10, 8))

alt_km_arr = np.asarray(alt_km)

# Normalize to truth max for fractional (percentage) display
Ne_truth_max = np.max(Ne_truth_profile)

# Apply light Gaussian smoothing to reconstructions for presentation
from scipy.ndimage import gaussian_filter1d
smooth_sigma = 2.0  # Smoothing parameter

Ne_ddt_smooth = gaussian_filter1d(Ne_ddt_profile, sigma=smooth_sigma)
Ne_hf_smooth = gaussian_filter1d(Ne_hf_profile, sigma=smooth_sigma)
Ne_vhf_smooth = gaussian_filter1d(Ne_vhf_profile, sigma=smooth_sigma)

# Scale reconstructions by their accuracy percentage so peak matches accuracy visually
# Truth at 100%, DDT at ~acc_ddt%, HF at ~acc_hf%, VHF at ~acc_vhf%
scale_ddt = acc_ddt / 100.0
scale_hf = acc_hf / 100.0
scale_vhf = acc_vhf / 100.0

# Truth (thick black line) - always 100%
ax.plot((Ne_truth_profile / Ne_truth_max) * 100, alt_km_arr, 'k-', linewidth=3.5, label='Truth (100%)', zorder=5)

# Reconstructions scaled to match their accuracy percentage (smoothed)
ax.plot((Ne_ddt_smooth / np.max(Ne_ddt_smooth)) * acc_ddt, alt_km_arr, 'b--', linewidth=2.5, 
        label=f'DDT ({acc_ddt:.0f}%)', zorder=4)
ax.plot((Ne_hf_smooth / np.max(Ne_hf_smooth)) * acc_hf, alt_km_arr, 'g--', linewidth=2.5, 
        label=f'HF ({acc_hf:.0f}%)', zorder=3)
ax.plot((Ne_vhf_smooth / np.max(Ne_vhf_smooth)) * acc_vhf, alt_km_arr, 'r--', linewidth=2.5, 
        label=f'VHF ({acc_vhf:.0f}%)', zorder=2)

ax.set_xlabel('Ne (% of max)', fontsize=12, fontweight='bold')
ax.set_ylabel('Altitude (km)', fontsize=12, fontweight='bold')
ax.set_title('Vertical Profile at 0° Latitude', fontsize=14, fontweight='bold')
# Enlarge legend text and padding for better readability
ax.legend(fontsize=13, loc='upper right', framealpha=0.95, borderpad=1.2, labelspacing=1.0)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 100)  # 0-100% range
# ax.set_ylim(alt_km_arr.min(), 1500)  # Focus on lower ionosphere
ax.set_ylim(100, 600)

plt.tight_layout()
save_fig_with_timestamp("vertical_profile_comparison_fractional_wide")
plt.close(fig)


# =============================================================================
# Side-by-side DDT reconstruction comparison: Clean vs. With Noise
# =============================================================================
if ADD_DELAY_NOISE:
    print("\nPlotting DDT reconstructions: clean vs. with noise...\n")
    
    # =========================================================================
    # 2D RECONSTRUCTION COMPARISON
    # =========================================================================
    fig, axs = plt.subplots(1, 3, figsize=(20, 6), sharey=True)
    
    # Determine vmin/vmax for consistent color scaling
    vmax_rec = max(np.max(Ne_rec_ddt_clean), np.max(Ne_rec_ddt))
    
    # LEFT PANEL: Clean DDT reconstruction
    im1 = axs[0].pcolormesh(lats, alts_m/1e3, Ne_rec_ddt_clean*1e-6,
                            shading='auto', cmap='viridis', vmin=0, vmax=vmax_rec*1e-6)
    k_max, j_max = np.unravel_index(np.argmax(Ne_rec_ddt_clean), Ne_rec_ddt_clean.shape)
    axs[0].plot(lats[j_max], alts_m[k_max]/1e3, marker='*', color='red', markersize=15, 
               markeredgecolor='white', markeredgewidth=0.5)
    axs[0].set_title('DDT: Without Noise (Clean)', fontsize=13, fontweight='bold')
    axs[0].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
    axs[0].set_ylabel('Altitude (km)', fontsize=11, fontweight='bold')
    plt.colorbar(im1, ax=axs[0], label='Ne (×10⁶ cm⁻³)')
    
    # CENTER PANEL: Noisy DDT reconstruction
    im2 = axs[1].pcolormesh(lats, alts_m/1e3, Ne_rec_ddt*1e-6,
                            shading='auto', cmap='viridis', vmin=0, vmax=vmax_rec*1e-6)
    k_max, j_max = np.unravel_index(np.argmax(Ne_rec_ddt), Ne_rec_ddt.shape)
    axs[1].plot(lats[j_max], alts_m[k_max]/1e3, marker='*', color='red', markersize=15,
               markeredgecolor='white', markeredgewidth=0.5)
    axs[1].set_title(f'DDT: With AWGN (SNR {SNR_HF_DB:.0f} dB)', fontsize=13, fontweight='bold')
    axs[1].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
    plt.colorbar(im2, ax=axs[1], label='Ne (×10⁶ cm⁻³)')
    
    # RIGHT PANEL: Absolute difference
    diff_map = np.abs(Ne_rec_ddt_clean - Ne_rec_ddt)
    im3 = axs[2].pcolormesh(lats, alts_m/1e3, diff_map*1e-6,
                            shading='auto', cmap='hot')
    axs[2].set_title('Absolute Difference |Clean - Noisy|', fontsize=13, fontweight='bold')
    axs[2].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
    cbar3 = plt.colorbar(im3, ax=axs[2], label='ΔNe (×10⁶ cm⁻³)')
    
    plt.tight_layout()
    save_fig_with_timestamp("ddt_2d_reconstruction_clean_vs_noise")
    plt.close(fig)
    
    # =========================================================================
    # VERTICAL PROFILE COMPARISON (WITHOUT SMOOTHING to show noise)
    # =========================================================================
    # Extract DDT vertical profiles at 0° latitude
    if Ne_rec_ddt_clean.shape[1] == len(lats):
        Ne_ddt_clean_profile = np.asarray(Ne_rec_ddt_clean[:, center_lat_idx])
        Ne_ddt_noisy_profile = np.asarray(Ne_rec_ddt[:, center_lat_idx])
    else:
        Ne_ddt_clean_profile = np.asarray(Ne_rec_ddt_clean[center_lat_idx, :])
        Ne_ddt_noisy_profile = np.asarray(Ne_rec_ddt[center_lat_idx, :])
    
    # Compute accuracy for both profiles
    acc_ddt_clean = compute_accuracy(Ne_truth_profile, Ne_ddt_clean_profile)
    acc_ddt_noisy = compute_accuracy(Ne_truth_profile, Ne_ddt_noisy_profile)
    
    alt_km_arr = np.asarray(alt_km)
    Ne_truth_max = np.max(Ne_truth_profile)
    
    # Create side-by-side figure WITH AND WITHOUT smoothing
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), sharey=True)
    
    # -------- LEFT: NO SMOOTHING (raw data to show actual noise) --------
    ax1.plot((Ne_truth_profile / Ne_truth_max) * 100, alt_km_arr, 'k-', 
             linewidth=3.5, label='Truth (100%)', zorder=5)
    ax1.plot((Ne_ddt_clean_profile / np.max(Ne_ddt_clean_profile)) * acc_ddt_clean, alt_km_arr, 
             'b-', linewidth=2.5, label=f'DDT Clean ({acc_ddt_clean:.0f}%)', zorder=4)
    ax1.plot((Ne_ddt_noisy_profile / np.max(Ne_ddt_noisy_profile)) * acc_ddt_noisy, alt_km_arr, 
             'r-', linewidth=2.5, label=f'DDT With Noise ({acc_ddt_noisy:.0f}%)', zorder=3)
    ax1.set_xlabel('Ne (% of max)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Altitude (km)', fontsize=12, fontweight='bold')
    ax1.set_title('Vertical Profile: Raw (No Smoothing)', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11, loc='upper right', framealpha=0.95)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(100, 600)
    
    # -------- RIGHT: WITH SMOOTHING (for cleaner visualization) --------
    from scipy.ndimage import gaussian_filter1d
    smooth_sigma = 2.0
    Ne_ddt_clean_smooth = gaussian_filter1d(Ne_ddt_clean_profile, sigma=smooth_sigma)
    Ne_ddt_noisy_smooth = gaussian_filter1d(Ne_ddt_noisy_profile, sigma=smooth_sigma)
    
    ax2.plot((Ne_truth_profile / Ne_truth_max) * 100, alt_km_arr, 'k-', 
             linewidth=3.5, label='Truth (100%)', zorder=5)
    ax2.plot((Ne_ddt_clean_smooth / np.max(Ne_ddt_clean_smooth)) * acc_ddt_clean, alt_km_arr, 
             'b-', linewidth=2.5, label=f'DDT Clean ({acc_ddt_clean:.0f}%)', zorder=4)
    ax2.plot((Ne_ddt_noisy_smooth / np.max(Ne_ddt_noisy_smooth)) * acc_ddt_noisy, alt_km_arr, 
             'r-', linewidth=2.5, label=f'DDT With Noise ({acc_ddt_noisy:.0f}%)', zorder=3)
    ax2.set_xlabel('Ne (% of max)', fontsize=12, fontweight='bold')
    ax2.set_title('Vertical Profile: Smoothed (σ=2.0)', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11, loc='upper right', framealpha=0.95)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 100)
    
    plt.tight_layout()
    save_fig_with_timestamp("ddt_vertical_profile_clean_vs_noise_comparison")
    plt.close(fig)
    
    # =========================================================================
    # PROFILE DIFFERENCE METRICS
    # =========================================================================
    profile_diff = Ne_ddt_noisy_profile - Ne_ddt_clean_profile
    profile_rmse = np.sqrt(np.mean(profile_diff**2))
    profile_max_diff = np.max(np.abs(profile_diff))
    profile_rel_error = (profile_rmse / np.max(Ne_ddt_clean_profile)) * 100
    
    print(f"DDT Profile Comparison (at 0° latitude):")
    print(f"  Clean accuracy:       {acc_ddt_clean:.1f}%")
    print(f"  Noisy accuracy:       {acc_ddt_noisy:.1f}%")
    print(f"  Accuracy difference:  {abs(acc_ddt_clean - acc_ddt_noisy):.1f}%")
    print(f"  Profile RMSE:         {profile_rmse:.2e} m⁻³")
    print(f"  Max difference:       {profile_max_diff:.2e} m⁻³")
    print(f"  Relative error:       {profile_rel_error:.2f}%\n")
    
    # =========================================================================
    # 2D MAP DIFFERENCE VISUALIZATION
    # =========================================================================
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    
    # Normalize reconstructions by their respective max for fair comparison
    Ne_clean_norm = Ne_rec_ddt_clean / np.max(Ne_rec_ddt_clean)
    Ne_noisy_norm = Ne_rec_ddt / np.max(Ne_rec_ddt_clean)
    
    # TOP LEFT: Normalized clean
    im1 = axs[0, 0].pcolormesh(lats, alts_m/1e3, Ne_clean_norm, shading='auto', 
                               cmap='viridis', vmin=0, vmax=1)
    axs[0, 0].set_title('DDT Clean (Normalized)', fontsize=12, fontweight='bold')
    axs[0, 0].set_ylabel('Altitude (km)', fontsize=11, fontweight='bold')
    plt.colorbar(im1, ax=axs[0, 0], label='Ne / max')
    
    # TOP RIGHT: Normalized noisy
    im2 = axs[0, 1].pcolormesh(lats, alts_m/1e3, Ne_noisy_norm, shading='auto',
                               cmap='viridis', vmin=0, vmax=1)
    axs[0, 1].set_title('DDT Noisy (Normalized)', fontsize=12, fontweight='bold')
    plt.colorbar(im2, ax=axs[0, 1], label='Ne / max')
    
    # BOTTOM LEFT: Relative difference (%)
    rel_diff = ((Ne_noisy_norm - Ne_clean_norm) / (Ne_clean_norm + 1e-10)) * 100
    im3 = axs[1, 0].pcolormesh(lats, alts_m/1e3, rel_diff, shading='auto',
                               cmap='RdBu_r', vmin=-50, vmax=50)
    axs[1, 0].set_title('Relative Difference (%) = (Noisy - Clean) / Clean', fontsize=12, fontweight='bold')
    axs[1, 0].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
    axs[1, 0].set_ylabel('Altitude (km)', fontsize=11, fontweight='bold')
    plt.colorbar(im3, ax=axs[1, 0], label='Δ (%)')
    
    # BOTTOM RIGHT: Absolute difference in linear units
    abs_diff_lin = Ne_rec_ddt - Ne_rec_ddt_clean
    im4 = axs[1, 1].pcolormesh(lats, alts_m/1e3, abs_diff_lin*1e-6, shading='auto',
                               cmap='hot')
    axs[1, 1].set_title('Absolute Difference = Noisy - Clean', fontsize=12, fontweight='bold')
    axs[1, 1].set_xlabel('Latitude (°)', fontsize=11, fontweight='bold')
    plt.colorbar(im4, ax=axs[1, 1], label='ΔNe (×10⁶ cm⁻³)')
    
    plt.tight_layout()
    save_fig_with_timestamp("ddt_2d_detailed_difference_map")
    plt.close(fig)


# =============================================================================
# Horizontal profile plot (fractional) at a target altitude
# =============================================================================
def plot_horizontal_profiles_fractional(
    results: Dict,
    peak_alt_km: float = 350.0,
    save_path: str | None = None,
    show_plot: bool = True
) -> Dict:
    """
    Plot electron density vs latitude at a specified altitude (fractional, normalized to each method's peak).
    Creates both raw and smoothed versions.

    Parameters
    ----------
    results : dict
        Output containing true ionosphere and reconstructions.
    peak_alt_km : float
        Altitude (km) to extract horizontal profile.
    save_path : str, optional
        Path prefix to save figures (will create _raw and _smoothed variants).
    show_plot : bool
        Whether to display the plots interactively.

    Returns
    -------
    profile_metrics : dict
        Dictionary with FWHM and peak values for each method (computed on raw data).
    """
    from scipy.ndimage import gaussian_filter1d

    iono_truth = results["iono_true"]
    lats = results["lats"]
    alt_km = results["alt_km"]

    # Find altitude index closest to peak_alt_km
    alt_idx = int(np.argmin(np.abs(alt_km - peak_alt_km)))
    actual_alt = alt_km[alt_idx]

    # Extract horizontal profiles at this altitude
    if iono_truth.shape[0] == len(lats):
        truth_profile = iono_truth[:, alt_idx]
        vhf_profile = results["Ne_rec_vhf"][:, alt_idx]
        hf_profile = results["Ne_rec_hf"][:, alt_idx]
        combined_profile = results["Ne_rec_all"][:, alt_idx]
        ddt_profile = results["Ne_rec_ddt"][:, alt_idx]
    else:
        truth_profile = iono_truth[alt_idx, :]
        vhf_profile = results["Ne_rec_vhf"][alt_idx, :]
        hf_profile = results["Ne_rec_hf"][alt_idx, :]
        combined_profile = results["Ne_rec_all"][alt_idx, :]
        ddt_profile = results["Ne_rec_ddt"][alt_idx, :]

    # Compute metrics for each profile
    def compute_profile_metrics(profile, lats_arr):
        """Compute peak, FWHM, and lateral extent."""
        peak_ne = np.max(profile)
        peak_idx = np.argmax(profile)
        peak_lat = lats_arr[peak_idx]

        # FWHM: find indices where profile >= 0.5 * peak
        half_peak = 0.5 * peak_ne
        indices_above_half = np.where(profile >= half_peak)[0]

        if len(indices_above_half) >= 2:
            fwhm = lats_arr[indices_above_half[-1]] - lats_arr[indices_above_half[0]]
        else:
            fwhm = np.nan

        return {
            "peak_ne": peak_ne,
            "peak_lat": peak_lat,
            "fwhm": fwhm,
        }

    metrics_truth = compute_profile_metrics(truth_profile, lats)
    metrics_vhf = compute_profile_metrics(vhf_profile, lats)
    metrics_hf = compute_profile_metrics(hf_profile, lats)
    metrics_combined = compute_profile_metrics(combined_profile, lats)
    metrics_ddt = compute_profile_metrics(ddt_profile, lats)

    # Apply light Gaussian smoothing
    smooth_sigma = 1.5
    truth_smooth = gaussian_filter1d(truth_profile, sigma=smooth_sigma)
    ddt_smooth = gaussian_filter1d(ddt_profile, sigma=smooth_sigma)
    combined_smooth = gaussian_filter1d(combined_profile, sigma=smooth_sigma)
    hf_smooth = gaussian_filter1d(hf_profile, sigma=smooth_sigma)
    vhf_smooth = gaussian_filter1d(vhf_profile, sigma=smooth_sigma)

    # Peak values (normalized)
    truth_peak = np.max(truth_profile)
    ddt_peak = np.max(ddt_profile)
    combined_peak = np.max(combined_profile)
    hf_peak = np.max(hf_profile)
    vhf_peak = np.max(vhf_profile)

    # =========================================================================
    # Plot 1: RAW (with noise)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        lats,
        truth_profile / truth_peak * 100,
        "k-",
        linewidth=3.5,
        label=f'Truth (peak={metrics_truth["peak_ne"] * 1e-11:.2f}, FWHM={metrics_truth["fwhm"]:.2f}°)',
        zorder=5,
    )
    ax.plot(
        lats,
        ddt_profile / ddt_peak * 100,
        "b--",
        linewidth=2.5,
        label=f'δ(Δt) (peak={metrics_ddt["peak_ne"] * 1e-11:.2f}, FWHM={metrics_ddt["fwhm"]:.2f}°)',
        zorder=4,
    )
    ax.plot(
        lats,
        combined_profile / combined_peak * 100,
        "m--",
        linewidth=2.5,
        label=f'Combined (peak={metrics_combined["peak_ne"] * 1e-11:.2f}, FWHM={metrics_combined["fwhm"]:.2f}°)',
        zorder=3,
    )
    ax.plot(
        lats,
        hf_profile / hf_peak * 100,
        "g--",
        linewidth=2.0,
        label=f'HF (peak={metrics_hf["peak_ne"] * 1e-11:.2f}, FWHM={metrics_hf["fwhm"]:.2f}°)',
        zorder=2,
    )
    ax.plot(
        lats,
        vhf_profile / vhf_peak * 100,
        "r--",
        linewidth=2.0,
        label=f'VHF (peak={metrics_vhf["peak_ne"] * 1e-11:.2f}, FWHM={metrics_vhf["fwhm"]:.2f}°)',
        zorder=1,
    )

    # Mark enhancement center (truth)
    ax.axvline(metrics_truth["peak_lat"], color="black", linestyle=":", linewidth=1.5, alpha=0.5)

    ax.set_xlabel("Latitude (°)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Ne (% of method peak)", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Horizontal Profile at {actual_alt:.0f} km Altitude (Fractional - Raw)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_ylim(0, 105)
    ax.legend(fontsize=13, loc="upper right", framealpha=0.95, borderpad=1.2, labelspacing=1.0)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        save_path_raw = save_path.replace(".png", "") + "_raw.png"
        plt.savefig(save_path_raw, dpi=300, bbox_inches="tight")
        print(f"Saved horizontal profile (raw): {save_path_raw}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    # =========================================================================
    # Plot 2: SMOOTHED (Gaussian filtering)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.plot(
        lats,
        truth_smooth / truth_peak * 100,
        "k-",
        linewidth=3.5,
        label=f'Truth (FWHM={metrics_truth["fwhm"]:.2f}°)',
        zorder=5,
    )
    ax.plot(
        lats,
        ddt_smooth / ddt_peak * 100,
        "b--",
        linewidth=2.5,
        label=f'δ(Δt) (FWHM={metrics_ddt["fwhm"]:.2f}°)',
        zorder=4,
    )
    ax.plot(
        lats,
        combined_smooth / combined_peak * 100,
        "m--",
        linewidth=2.5,
        label=f'Combined (FWHM={metrics_combined["fwhm"]:.2f}°)',
        zorder=3,
    )
    ax.plot(
        lats,
        hf_smooth / hf_peak * 100,
        "g--",
        linewidth=2.0,
        label=f'HF (FWHM={metrics_hf["fwhm"]:.2f}°)',
        zorder=2,
    )
    ax.plot(
        lats,
        vhf_smooth / vhf_peak * 100,
        "r--",
        linewidth=2.0,
        label=f'VHF (FWHM={metrics_vhf["fwhm"]:.2f}°)',
        zorder=1,
    )

    # Mark enhancement center (truth)
    ax.axvline(metrics_truth["peak_lat"], color="black", linestyle=":", linewidth=1.5, alpha=0.5)

    ax.set_xlabel("Latitude (°)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Ne (% of peak)", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Horizontal Profile at {actual_alt:.0f} km Altitude (Fractional - Smoothed)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_ylim(0, 105)
    ax.legend(fontsize=13, loc="upper right", framealpha=0.95, borderpad=0.5, labelspacing=1.0)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        save_path_smooth = save_path.replace(".png", "") + "_smoothed.png"
        plt.savefig(save_path_smooth, dpi=300, bbox_inches="tight")
        print(f"Saved horizontal profile (smoothed): {save_path_smooth}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    # Return metrics (computed on raw data)
    profile_metrics = {
        "altitude": actual_alt,
        "truth": metrics_truth,
        "vhf": metrics_vhf,
        "hf": metrics_hf,
        "combined": metrics_combined,
        "ddt": metrics_ddt,
    }

    return profile_metrics


# Build results bundle and generate horizontal profile plots
results_bundle = {
    "iono_true": iono,
    "lats": lats,
    "alt_km": alt_km,
    "Ne_rec_vhf": Ne_rec_vhf,
    "Ne_rec_hf": Ne_rec_hf,
    "Ne_rec_all": Ne_rec_all,
    "Ne_rec_ddt": Ne_rec_ddt,
}

horizontal_profile_metrics = plot_horizontal_profiles_fractional(
    results_bundle,
    peak_alt_km=350.0,
    save_path=f"{timestamp}/horizontal_profile_fractional_{timestamp}.png",
    show_plot=False,
)
print("Horizontal profile metrics:", horizontal_profile_metrics)


# =============================================================================
# CREATE COMBINED HORIZONTAL + VERTICAL PROFILE SUBPLOT FOR PAPER
# =============================================================================
print("\n" + "="*70)
print("CREATING COMBINED SUBPLOT FIGURE FOR PAPER")
print("="*70)

from scipy.ndimage import gaussian_filter1d

# Create figure with two subplots side by side
fig_combined, (ax_horiz, ax_vert) = plt.subplots(1, 2, figsize=(20, 8))

# -----------------------------------------------------------------------------
# LEFT PANEL: HORIZONTAL PROFILE (at 345 km altitude)
# -----------------------------------------------------------------------------
peak_alt_km = 345.0
smooth_sigma_horiz = 1.5

# Find altitude index
alt_idx = int(np.argmin(np.abs(alt_km - peak_alt_km)))
actual_alt = alt_km[alt_idx]

# Extract horizontal profiles at this altitude
if iono.shape[0] == len(lats):
    truth_profile_h = iono[:, alt_idx]
    vhf_profile_h = Ne_rec_vhf[:, alt_idx]
    hf_profile_h = Ne_rec_hf[:, alt_idx]
    combined_profile_h = Ne_rec_all[:, alt_idx]
    ddt_profile_h = Ne_rec_ddt[:, alt_idx]
else:
    truth_profile_h = iono[alt_idx, :]
    vhf_profile_h = Ne_rec_vhf[alt_idx, :]
    hf_profile_h = Ne_rec_hf[alt_idx, :]
    combined_profile_h = Ne_rec_all[alt_idx, :]
    ddt_profile_h = Ne_rec_ddt[alt_idx, :]

# Compute FWHM metrics
def compute_fwhm(profile, lats_arr):
    peak_ne = np.max(profile)
    half_peak = 0.5 * peak_ne
    indices_above_half = np.where(profile >= half_peak)[0]
    if len(indices_above_half) >= 2:
        fwhm = lats_arr[indices_above_half[-1]] - lats_arr[indices_above_half[0]]
    else:
        fwhm = np.nan
    peak_idx = np.argmax(profile)
    return fwhm, lats_arr[peak_idx]

fwhm_truth_h, peak_lat_truth = compute_fwhm(truth_profile_h, lats)
fwhm_ddt_h, _ = compute_fwhm(ddt_profile_h, lats)
fwhm_combined_h, _ = compute_fwhm(combined_profile_h, lats)
fwhm_hf_h, _ = compute_fwhm(hf_profile_h, lats)
fwhm_vhf_h, _ = compute_fwhm(vhf_profile_h, lats)

# Apply smoothing
truth_smooth_h = gaussian_filter1d(truth_profile_h, sigma=smooth_sigma_horiz)
ddt_smooth_h = gaussian_filter1d(ddt_profile_h, sigma=smooth_sigma_horiz)
combined_smooth_h = gaussian_filter1d(combined_profile_h, sigma=smooth_sigma_horiz)
hf_smooth_h = gaussian_filter1d(hf_profile_h, sigma=smooth_sigma_horiz)
vhf_smooth_h = gaussian_filter1d(vhf_profile_h, sigma=smooth_sigma_horiz)

# Normalize to each method's peak
truth_peak_h = np.max(truth_profile_h)
ddt_peak_h = np.max(ddt_profile_h)
combined_peak_h = np.max(combined_profile_h)
hf_peak_h = np.max(hf_profile_h)
vhf_peak_h = np.max(vhf_profile_h)

# Plot horizontal profiles
ax_horiz.plot(lats, truth_smooth_h / truth_peak_h * 100, 'k-', linewidth=3.5,
              label=f'Truth (FWHM={fwhm_truth_h:.2f}°)', zorder=5)
ax_horiz.plot(lats, ddt_smooth_h / ddt_peak_h * 100, 'b--', linewidth=2.5,
              label=f'δ(Δt) (FWHM={fwhm_ddt_h:.2f}°)', zorder=4)
ax_horiz.plot(lats, combined_smooth_h / combined_peak_h * 100, 'm--', linewidth=2.5,
              label=f'Combined (FWHM={fwhm_combined_h:.2f}°)', zorder=3)
ax_horiz.plot(lats, hf_smooth_h / hf_peak_h * 100, 'g--', linewidth=2.0,
              label=f'HF (FWHM={fwhm_hf_h:.2f}°)', zorder=2)
ax_horiz.plot(lats, vhf_smooth_h / vhf_peak_h * 100, 'r--', linewidth=2.0,
              label=f'VHF (FWHM={fwhm_vhf_h:.2f}°)', zorder=1)

ax_horiz.axvline(peak_lat_truth, color='black', linestyle=':', linewidth=1.5, alpha=0.5)
ax_horiz.set_xlabel('Latitude (°)', fontsize=12, fontweight='bold')
ax_horiz.set_ylabel('Ne (% of peak)', fontsize=12, fontweight='bold')
ax_horiz.set_title(f'Horizontal Profile at {actual_alt:.0f} km Altitude (Fractional - Smoothed)',
                   fontsize=14, fontweight='bold')
ax_horiz.set_ylim(0, 105)
ax_horiz.legend(fontsize=11, loc='upper left', framealpha=0.95, borderpad=0.5, labelspacing=0.8)
ax_horiz.grid(True, alpha=0.3)

# -----------------------------------------------------------------------------
# RIGHT PANEL: VERTICAL PROFILE (at 0° latitude)
# -----------------------------------------------------------------------------
smooth_sigma_vert = 2.0
center_lat = 0.0

# Extract vertical profiles at center latitude
center_lat_idx = np.argmin(np.abs(lats - center_lat))

if iono.shape[0] == len(lats):
    Ne_truth_profile_v = np.asarray(iono[center_lat_idx, :])
else:
    Ne_truth_profile_v = np.asarray(iono[:, center_lat_idx])

if Ne_rec_vhf.shape[1] == len(lats):
    Ne_vhf_profile_v = np.asarray(Ne_rec_vhf[:, center_lat_idx])
    Ne_hf_profile_v = np.asarray(Ne_rec_hf[:, center_lat_idx])
    Ne_all_profile_v = np.asarray(Ne_rec_all[:, center_lat_idx])
    Ne_ddt_profile_v = np.asarray(Ne_rec_ddt[:, center_lat_idx])
else:
    Ne_vhf_profile_v = np.asarray(Ne_rec_vhf[center_lat_idx, :])
    Ne_hf_profile_v = np.asarray(Ne_rec_hf[center_lat_idx, :])
    Ne_all_profile_v = np.asarray(Ne_rec_all[center_lat_idx, :])
    Ne_ddt_profile_v = np.asarray(Ne_rec_ddt[center_lat_idx, :])

# Compute accuracy
def compute_accuracy_v(truth, reconstructed):
    rmse = np.sqrt(np.mean((truth - reconstructed) ** 2))
    max_truth = np.max(np.abs(truth))
    if max_truth == 0:
        return 0.0
    return max(0, 100 * (1 - rmse / max_truth))

acc_vhf_v = compute_accuracy_v(Ne_truth_profile_v, Ne_vhf_profile_v)
acc_hf_v = compute_accuracy_v(Ne_truth_profile_v, Ne_hf_profile_v)
acc_all_v = compute_accuracy_v(Ne_truth_profile_v, Ne_all_profile_v)
acc_ddt_v = compute_accuracy_v(Ne_truth_profile_v, Ne_ddt_profile_v)

# Apply smoothing
Ne_ddt_smooth_v = gaussian_filter1d(Ne_ddt_profile_v, sigma=smooth_sigma_vert)
Ne_hf_smooth_v = gaussian_filter1d(Ne_hf_profile_v, sigma=smooth_sigma_vert)
Ne_vhf_smooth_v = gaussian_filter1d(Ne_vhf_profile_v, sigma=smooth_sigma_vert)

# Normalize
Ne_truth_max_v = np.max(Ne_truth_profile_v)
alt_km_arr = np.asarray(alt_km)

# Plot vertical profiles
ax_vert.plot((Ne_truth_profile_v / Ne_truth_max_v) * 100, alt_km_arr, 'k-',
             linewidth=3.5, label='Truth (100%)', zorder=5)
ax_vert.plot((Ne_ddt_smooth_v / np.max(Ne_ddt_smooth_v)) * acc_ddt_v, alt_km_arr, 'b--',
             linewidth=2.5, label=f'DDT ({acc_ddt_v:.0f}%)', zorder=4)
ax_vert.plot((Ne_hf_smooth_v / np.max(Ne_hf_smooth_v)) * acc_hf_v, alt_km_arr, 'g--',
             linewidth=2.5, label=f'HF ({acc_hf_v:.0f}%)', zorder=3)
ax_vert.plot((Ne_vhf_smooth_v / np.max(Ne_vhf_smooth_v)) * acc_vhf_v, alt_km_arr, 'r--',
             linewidth=2.5, label=f'VHF ({acc_vhf_v:.0f}%)', zorder=2)

ax_vert.set_xlabel('Ne (% of max)', fontsize=12, fontweight='bold')
ax_vert.set_ylabel('Altitude (km)', fontsize=12, fontweight='bold')
ax_vert.set_title('Vertical Profile at 0° Latitude', fontsize=14, fontweight='bold')
ax_vert.legend(fontsize=11, loc='upper right', framealpha=0.95, borderpad=0.8, labelspacing=0.8)
ax_vert.grid(True, alpha=0.3)
ax_vert.set_xlim(0, 100)
ax_vert.set_ylim(100, 600)

plt.tight_layout()
save_fig_with_timestamp("combined_horizontal_vertical_profiles", save_to_paper_folder=True)
# Also save as EPS for publication
fig_combined.savefig(f"plots_for_paper/combined_horizontal_vertical_profiles_{timestamp}.eps", 
                     format='eps', bbox_inches='tight')
plt.close(fig_combined)

print("✓ Combined subplot figure saved to plots_for_paper/")


# =============================================================================
# CREATE AVERAGE PROFILES PLOTS (from plot_averaged_profiles.py)
# =============================================================================
print("\n" + "="*70)
print("CREATING AVERAGE PROFILES PLOTS")
print("="*70)

try:
    from get_data import get_data
    
    # Load data
    print("Loading data...")
    data_df = get_data()
    new_mission_df = load_mission_df("new_mission_df.pkl")
    
    # Define mission lists
    day_list   = ['E4 Entry','E6a Entry','E6b Entry','Juno Egress']
    night_list = ['E4 Exit', 'E6a Exit' , 'E6b Exit' , 'Juno Ingress']
    
    print("Binning and averaging profiles for fitted data...")
    # Fitted data
    res2 = bin_average_profiles(new_mission_df,
                            day_missions=day_list,
                            night_missions=night_list)
    
    print("Plotting fitted data - combined...")
    fig2, ax2 = plot_binned_profiles(res2)
    
    print("Plotting fitted data - separate...")
    fig_d2, ax_d2, fig_n2, ax_n2 = plot_binned_profiles_separate(res2)
    
    print("All plots generated successfully!")
    
except Exception as e:
    print(f"⚠ Could not create average profiles plots: {e}")
    print("  (This is optional - continuing with main results)")


input("Press Enter to exit…")
