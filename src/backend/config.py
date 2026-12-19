"""Configuration for the vein-anemia-ai backend."""
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_VEIN_DIR = DATA_DIR / "raw_vein"
PROCESSED_VEIN_DIR = DATA_DIR / "processed_vein"
SAMPLE_VEIN_DIR = DATA_DIR / "sample_vein"
ANEMIA_DIR = DATA_DIR / "anemia"

# Results directory
RESULTS_DIR = PROJECT_ROOT / "results"

# Model directory
MODELS_DIR = PROJECT_ROOT / "models"

# Image contract
IMAGE_SIZE = (256, 256)

# API settings
API_HOST = "0.0.0.0"
API_PORT = 8000

# Default thresholds
QUALITY_REJECT_THRESHOLD = 40.0
QUALITY_WARN_THRESHOLD = 70.0

# U-Net defaults
UNET_INPUT_CHANNELS = 3
UNET_OUTPUT_CHANNELS = 1
UNET_BASE_FILTERS = 32