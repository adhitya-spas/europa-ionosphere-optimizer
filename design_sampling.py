"""Design sampling for ML optimization."""
import numpy as np
from ml_framework_types import DesignConfig


def sample_design(rng, base_design=None):
    """Sample a random design within constraints."""
    if base_design is None:
        base_design = DesignConfig()
    
    design = DesignConfig(
        N_pass=rng.choice([40, 60, 90, 120]),
        number_of_points=rng.choice([40, 60, 90, 120]),
        theta_list=sorted(list(set(
            rng.choice([45, 55, 60, 65, 70, 75, 80, 88], size=rng.integers(3, 9), replace=False)
        ))),
        SNR_HF_DB=rng.choice([10, 20, 30]),
        SNR_VHF_DB=rng.choice([20, 30, 40]),
        ADD_DELAY_NOISE=rng.choice([False, True], p=[0.8, 0.2]),
        ADD_VTEC_NOISE=rng.choice([False, True], p=[0.8, 0.2]),
    )
    return design


def design_to_features(design):
    """Extract feature vector from design."""
    thetas = np.array(design.theta_list)
    num_angles = len(thetas)
    
    # Angle histogram: [45-60), [60-75), [75-90]
    hist_low, _ = np.histogram(thetas, bins=[45, 60, 75, 90])
    
    # HF integration time mean (same logic as simulator_core)
    mean_T_hf = np.mean([
        np.interp(
            t,
            [design.hf_integration_time_theta_min, design.hf_integration_time_theta_max],
            [design.hf_integration_time_t_max, design.hf_integration_time_t_min]
        )
        for t in thetas
    ]) if thetas.size > 0 else 0.125
    
    mean_T_vhf = 0.10  # mean of linspace(0.05, 0.15)
    total_rays = design.N_pass + design.N_pass * num_angles
    total_meas_time = design.N_pass * mean_T_vhf + design.N_pass * num_angles * mean_T_hf
    
    return {
        'N_pass': float(design.N_pass),
        'num_angles': float(num_angles),
        'min_theta': float(thetas.min()) if thetas.size > 0 else 0.0,
        'max_theta': float(thetas.max()) if thetas.size > 0 else 0.0,
        'mean_theta': float(thetas.mean()) if thetas.size > 0 else 0.0,
        'hist_45_60': float(hist_low[0]),
        'hist_60_75': float(hist_low[1]),
        'hist_75_90': float(hist_low[2]),
        'SNR_HF_DB': float(design.SNR_HF_DB),
        'SNR_VHF_DB': float(design.SNR_VHF_DB),
        'ADD_DELAY_NOISE': float(design.ADD_DELAY_NOISE),
        'ADD_VTEC_NOISE': float(design.ADD_VTEC_NOISE),
        'mean_T_hf': mean_T_hf,
        'mean_T_vhf': mean_T_vhf,
        'total_rays': float(total_rays),
        'total_meas_time': total_meas_time,
    }
