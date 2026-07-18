"""
utils.py
--------
Shared constants, paths, and emotion label mapping for the
Emotion Recognition from Speech project.
"""

import os

# --- Project paths (resolved relative to this file's location) ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data", "ravdess")
MODELS_DIR   = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR  = os.path.join(PROJECT_ROOT, "reports")

MODEL_PATH   = os.path.join(MODELS_DIR, "emotion_cnn.keras")
SCALER_PATH  = os.path.join(MODELS_DIR, "scaler.pkl")

# --- Audio config ---
SAMPLE_RATE   = 22050   # Hz
DURATION      = 2.5     # seconds — clips padded/trimmed to this
N_MFCC        = 40      # MFCC coefficients
HOP_LENGTH    = 512
N_MELS        = 128

# --- RAVDESS emotion code → label (3rd segment of filename) ---
EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

EMOTIONS     = list(EMOTION_MAP.values())   # ordered list
NUM_CLASSES  = len(EMOTIONS)

RANDOM_STATE = 42
TEST_SIZE    = 0.20


def ensure_dirs():
    """Create output directories if they don't exist."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
