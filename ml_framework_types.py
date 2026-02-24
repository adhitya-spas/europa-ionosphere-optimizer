from dataclasses import dataclass
from typing import Optional, Tuple, List


@dataclass
class ScenarioConfig:
    background_mode: str = 'day'
    enhancement_lat0_deg: float = 0.0
    enhancement_h0_km: float = 350.0
    enhancement_sigma_lat_deg: float = 1.0
    enhancement_sigma_h_km: float = 25.0
    enhancement_amplitude: float = 5e11
    lat_extent: Tuple[float, float] = (-10.0, 10.0)
    lat_res: int = 200
    alt_max_km: float = 1000.0
    avg_df_path: str = "avg_df.pkl"
    
    def __post_init__(self):
        if self.background_mode not in ('day', 'night'):
            raise ValueError(f"background_mode must be 'day' or 'night'")


@dataclass
class DesignConfig:
    N_pass: int = 90
    number_of_points: int = 90
    vhf_lat_range: Tuple[float, float] = (-8.0, 8.0)
    vhf_npts: int = 500
    vhf_f_center_hz: float = 60e6
    vhf_bw_hz: float = 10e6
    vhf_integration_time_mode: str = 'linspace'
    vhf_integration_time: float = 0.1
    theta_list: List[float] = None
    hf_lat_range: Tuple[float, float] = (-1.0, 8.0)
    hf_npts: int = 500
    hf_f_center_hz: float = 9e6
    hf_bw_hz: float = 1e6
    hf_integration_time_theta_min: float = 30.0
    hf_integration_time_theta_max: float = 85.0
    hf_integration_time_t_max: float = 0.15
    hf_integration_time_t_min: float = 0.1
    ADD_DELAY_NOISE: bool = False
    ADD_VTEC_NOISE: bool = False
    NOISE_METHOD: str = 'snr_power'
    SNR_VHF_DB: float = 30.0
    SNR_HF_DB: float = 30.0
    BASE_NOISE_SCALE_DT: float = 2e-7
    VTEC_NOISE_FRAC_VHF: float = 0.02
    VTEC_NOISE_FRAC_HF: float = 0.05
    
    def __post_init__(self):
        if self.theta_list is None:
            self.theta_list = [45, 55, 60, 65, 70, 75, 80, 88]
        if self.NOISE_METHOD not in ('snr_power', 'bw_time'):
            raise ValueError(f"NOISE_METHOD must be 'snr_power' or 'bw_time'")


@dataclass
class Metrics:
    rmse_map: float = 0.0
    peak_lat_err_deg: float = 0.0
    peak_alt_err_km: float = 0.0
    fwhm_lat_err_deg: Optional[float] = None
    
    def __repr__(self) -> str:
        s = f"Metrics(rmse={self.rmse_map:.3e}, peak_lat_err={self.peak_lat_err_deg:.4f}°, peak_alt_err={self.peak_alt_err_km:.2f} km"
        if self.fwhm_lat_err_deg is not None:
            s += f", fwhm_lat_err={self.fwhm_lat_err_deg:.4f}°"
        s += ")"
        return s
