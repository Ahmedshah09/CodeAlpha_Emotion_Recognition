"""
preprocessing.py
----------------
Audio loading, MFCC / Chroma / Mel-Spectrogram feature extraction,
and train/test split for the Emotion Recognition model.
"""

import os
import numpy as np
import librosa
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import (
    DATA_DIR, EMOTION_MAP, EMOTIONS,
    SAMPLE_RATE, DURATION, N_MFCC, HOP_LENGTH, N_MELS,
    RANDOM_STATE, TEST_SIZE, SCALER_PATH
)

CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "features_cache.npz")


def extract_features(file_path: str) -> np.ndarray:
    """
    Load a .wav file and extract a combined feature vector:
      - 40 MFCCs (mean over time)
      - 12 Chroma features (mean over time)
      - 128 Mel-Spectrogram features (mean over time)
    Returns a 1-D numpy array of length 180.
    """
    max_samples = int(SAMPLE_RATE * DURATION)

    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)

    # Pad or trim to fixed length
    if len(y) < max_samples:
        y = np.pad(y, (0, max_samples - len(y)))
    else:
        y = y[:max_samples]

    # MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    mfccs_mean = np.mean(mfccs, axis=1)

    # Chroma
    stft = np.abs(librosa.stft(y, hop_length=HOP_LENGTH))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr, hop_length=HOP_LENGTH)
    chroma_mean = np.mean(chroma, axis=1)

    # Mel Spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH)
    mel_mean = np.mean(mel, axis=1)

    return np.concatenate([mfccs_mean, chroma_mean, mel_mean])  # shape: (180,)


def parse_emotion_from_filename(filename: str) -> str:
    """
    RAVDESS filename format: 03-01-06-01-02-01-12.wav
    Segment index 2 (0-based) = emotion code.
    Returns emotion string e.g. 'happy'.
    """
    code = filename.split("-")[2]
    return EMOTION_MAP.get(code, None)


def build_dataset(data_dir: str = DATA_DIR, use_cache: bool = True):
    """
    Walk the RAVDESS directory tree, extract features for every .wav file,
    and return (X, y) arrays. Caches results to a .npz file for fast reruns.

    X : np.ndarray of shape (n_samples, 180)
    y : np.ndarray of shape (n_samples,) — integer class labels
    """
    if use_cache and os.path.exists(CACHE_PATH):
        print(f"Loading cached features from {CACHE_PATH}")
        data = np.load(CACHE_PATH)
        return data["X"], data["y"]

    X, y = [], []
    total = 0
    skipped = 0

    print(f"Scanning: {data_dir}")
    for root, _, files in os.walk(data_dir):
        for fname in sorted(files):
            if not fname.endswith(".wav"):
                continue
            emotion = parse_emotion_from_filename(fname)
            if emotion is None:
                skipped += 1
                continue

            fpath = os.path.join(root, fname)
            try:
                features = extract_features(fpath)
                X.append(features)
                y.append(EMOTIONS.index(emotion))
                total += 1
                if total % 100 == 0:
                    print(f"  Processed {total} files...")
            except Exception as e:
                print(f"  Warning: skipping {fname} — {e}")
                skipped += 1

    print(f"\nDone. Loaded {total} files, skipped {skipped}.")
    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.int32)

    # Save cache
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    np.savez_compressed(CACHE_PATH, X=X_arr, y=y_arr)
    print(f"Features cached to {CACHE_PATH}")

    return X_arr, y_arr


def split_and_scale(X: np.ndarray, y: np.ndarray, save_scaler: bool = True):
    """
    Train/test split then StandardScale the features.
    Optionally saves the fitted scaler to models/.
    Returns X_train, X_test, y_train, y_test, scaler.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    if save_scaler:
        os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
        with open(SCALER_PATH, "wb") as f:
            pickle.dump(scaler, f)
        print(f"Scaler saved to {SCALER_PATH}")

    return X_train, X_test, y_train, y_test, scaler


def prepare_data(data_dir: str = DATA_DIR):
    """Convenience: build_dataset → split_and_scale in one call."""
    X, y = build_dataset(data_dir)
    return split_and_scale(X, y)
