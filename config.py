"""
Simplified Configuration Module
================================

Instead of editing ml_gui.py directly, you can modify this file to customize:
- Feature parameters
- ML model type and hyperparameters
- Target column name
- GUI theme colors

Usage:
    1. Modify the settings below
    2. Import in ml_gui.py:
       from config import FEATURE_PARAMETERS, MODEL_CONFIG, TARGET_NAME, THEME
    3. Run: python ml_gui.py

"""

from dataclasses import dataclass
from typing import List, Dict, Any

# ============================================================================
# FEATURE CONFIGURATION
# ============================================================================

@dataclass
class FeatureConfig:
    """Configuration for a single input feature."""
    name: str          # Must match CSV column name exactly
    unit: str          # Unit display (e.g., "mm", "%", "kg/m³")
    min_val: float     # Minimum value for input range
    max_val: float     # Maximum value for input range


# Configuration for Recycled Aggregate Bricks Compressive Strength
FEATURE_PARAMETERS: List[FeatureConfig] = [
    FeatureConfig("CA", "%", 0, 100),
    FeatureConfig("RA", "%", 0, 100),
    FeatureConfig("Density", "kg/m³", 2230, 2420),
    FeatureConfig("Curing", "days", 7, 21),
    FeatureConfig("Absorption", "%", 5.15, 13.65),
]


# ============================================================================
# TARGET VARIABLE
# ============================================================================

TARGET_NAME = "CS"  # Must match CSV column name exactly


# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

MODEL_CONFIG: Dict[str, Any] = {
    "type": "GradientBoostingRegressor",  # Options: GradientBoostingRegressor, RandomForestRegressor, SVR
    
    "test_split": 0.2,  # Fraction of data to use for testing (0.2 = 20%)
    
    "hyperparameters": {
        "n_estimators": 100,      # Number of trees (for tree-based models)
        "learning_rate": 0.1,      # Learning rate (for boosting models)
        "max_depth": 5,            # Maximum tree depth
        "min_samples_split": 5,    # Minimum samples to split a node
        "min_samples_leaf": 2,     # Minimum samples in a leaf node
        "random_state": 42,        # Random seed for reproducibility
        "subsample": 0.8,          # Fraction of samples for training each tree
    }
}


# ============================================================================
# GUI THEMING
# ============================================================================

THEME: Dict[str, str] = {
    "bg": "#f0f0f0",           # Main background
    "fg": "#2c3e50",           # Main text color
    "accent": "#3498db",       # Accent color (buttons, highlights)
    "success": "#27ae60",      # Success color (green)
    "error": "#e74c3c",        # Error color (red)
    "warning": "#f39c12",      # Warning color (orange)
    "light_bg": "#ecf0f1",     # Light background for panels
    "font_family": "Segoe UI", # Font family
    "font_size": 10,           # Base font size
}


# ============================================================================
# FLASK WEB SERVER (Optional)
# ============================================================================

FLASK_ENABLED = True   # Set to False to disable web dashboard
FLASK_PORT = 5000      # Port for web server
FLASK_HOST = "127.0.0.1"  # Host for web server