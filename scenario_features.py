"""Scenario feature extraction."""
import numpy as np
from ml_framework_types import ScenarioConfig


def scenario_to_features(s):
    """Extract feature vector from scenario."""
    return {
        'background_mode': float(s.background_mode == 'night'),  # 0=day, 1=night
        'lat0': s.enhancement_lat0_deg,
        'h0': s.enhancement_h0_km,
        'sigma_lat': s.enhancement_sigma_lat_deg,
        'sigma_h': s.enhancement_sigma_h_km,
        'amplitude': s.enhancement_amplitude,
        'log10_amplitude': float(np.log10(s.enhancement_amplitude)),
    }
