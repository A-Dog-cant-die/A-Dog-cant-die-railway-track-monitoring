"""
Configuration parameters for railway vibration analysis.

Dataset: DR-Train (CMU, Pittsburgh light rail)
- LRV4306: 5 acceleration channels
  - Group 1 (bogie/转向架): 3-axis accelerometer on wheel truck
  - Group 2 (car body/车体): 2 uni-axial accelerometers inside train
"""

import os
from pathlib import Path

# --- Paths ---
ROOT_DIR = Path(r"d:\RAILWAY")
DATA_DIR = ROOT_DIR / "railwaydata" / "data_files"
LRV4306_ACCEL_DIR = DATA_DIR / "LRV4306" / "accelerometer_data"
LRV4306_GPS_DIR = DATA_DIR / "LRV4306" / "gps_data"
LRV4306_OBJ_DICT = DATA_DIR / "LRV4306" / "obj_dict.mat"
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth_rail_layout_GPS"
MAINTENANCE_LOGS = DATA_DIR / "track_maintenance_logs" / "track_logs.csv"
REGIONS_FIG = ROOT_DIR / "railwaydata" / "regions.fig"

OUTPUT_DIR = ROOT_DIR / "workspace" / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"

for d in [OUTPUT_DIR, FIGURE_DIR, REPORT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- Sensor Configuration for LRV4306 ---
# Group 1: bogie (转向架) tri-axial accelerometer on wheel truck
# Group 2: car body (车体) uni-axial accelerometers inside train
SENSOR_CONFIG = {
    1: {"group": "bogie", "location": "转向架-轮对", "axis": "X", "description": "Bogie triaxial - lateral"},
    2: {"group": "bogie", "location": "转向架-轮对", "axis": "Y", "description": "Bogie triaxial - longitudinal"},
    3: {"group": "bogie", "location": "转向架-轮对", "axis": "Z", "description": "Bogie triaxial - vertical"},
    4: {"group": "car_body", "location": "车体-内部", "axis": "vertical", "description": "Car body uniaxial #1 - vertical"},
    5: {"group": "car_body", "location": "车体-内部", "axis": "vertical", "description": "Car body uniaxial #2 - vertical"},
}

# --- Sampling & Signal Parameters ---
# From the dataset description: accelerometer sampling rate
# (Will be refined by checking obj_dict metadata)
DEFAULT_FS = 6400  # Hz (typical for this type of monitoring)

# --- Analysis Parameters ---
# Time domain
TIME_DOMAIN_FEATURES = [
    "mean", "std", "rms", "peak", "peak_to_peak",
    "crest_factor", "skewness", "kurtosis", "shape_factor",
    "impulse_factor", "clearance_factor", "margin_factor",
    "zero_crossing_rate",
]

# Frequency domain
FREQ_DOMAIN_FEATURES = [
    "spectral_centroid", "spectral_bandwidth", "spectral_rolloff",
    "spectral_flatness", "dominant_freq", "spectral_energy",
    "band_energy_ratio",
]

# Frequency bands for track fault analysis (Hz)
FREQ_BANDS = {
    "low": (0, 100),        # Track geometry, rail corrugation
    "mid": (100, 500),      # Rail surface defects, welds
    "high": (500, 2000),    # Impact faults, squats, rail breaks
    "ultra_high": (2000, 3200),  # High-frequency impacts
}

# --- Track Fault Types ---
FAULT_TYPES = [
    "rail_corrugation",      # 钢轨波磨 - periodic surface irregularities
    "rail_weld_defect",      # 焊缝缺陷 - irregular weld joints
    "rail_squat",            # 钢轨 squat 缺陷 - rolling contact fatigue
    "rail_break",            # 钢轨断裂 - rail fracture
    "track_geometry_defect", # 轨道几何不平顺 - alignment, gauge, etc.
    "turnout_defect",        # 道岔故障 - switch/crossing defects
    "joint_defect",          # 接头缺陷 - insulated joint issues
]
