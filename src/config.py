"""
Configuration for Urban Resilience Analysis
============================================

This file contains all configurable parameters for the analysis.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
REAL_DATA_PATH = DATA_DIR / "china_city_real_data.csv"
MC_DATA_PATH = DATA_DIR / "china_city_monte_carlo_data.csv"

# Output paths
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

# Analysis configuration
ANALYSIS_CONFIG = {
    "n_clusters": 4,
    "random_state": 42,
    "test_size": 0.2,
    "cv_folds": 5,
}

# Feature columns
FEATURE_COLUMNS = {
    "real": ["Real_GDP", "Real_Population", "Real_Hospital_Beds"],
    "monte_carlo": ["MC_GDP", "MC_Population", "MC_Hospital_Beds"],
}

# Visualization settings
VIZ_CONFIG = {
    "figure_dpi": 150,
    "save_dpi": 300,
    "font_family": "sans-serif",
    "font_size": 12,
    "title_size": 14,
    "color_palette": "Set1",
}

# Statistical test parameters
STAT_CONFIG = {
    "significance_level": 0.05,
    "confidence_level": 0.95,
    "n_bootstrap": 1000,
}
