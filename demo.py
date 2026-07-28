"""
demo.py
-------
Interactive web demo for Emotion Recognition from Speech using Gradio.
Allows users to upload an audio file or record from their microphone.
"""

import gradio as gr
import numpy as np
import librosa
import pickle
from tensorflow.keras.models import load_model
import os
import sys

# Add src to path so we can import utils
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from utils import EMOTIONS, SAMPLE_RATE, DURATION, N_MFCC, HOP_LENGTH, N_MELS, MODEL_PATH, SCALER_PATH

# Load model and scaler globally
print("Loading model and scaler...")
try:
    model = load_model(MODEL_PATH)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please make sure you have run 'python src/train.py' first.")
    sys.exit(1)

def extract_features(file_path):
    """Same feature extraction logic as in preprocessing.py"""
    max_samples = int(SAMPLE_RATE * DURATION)
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)
    
    # Pad or trim
    if len(y) < max_samples:
        y = np.pad(y, (0, max_samples - len(y)))
    else:
        y = y[:max_samples]

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    mfccs_mean = np.mean(mfccs, axis=1)

    stft = np.abs(librosa.stft(y, hop_length=HOP_LENGTH))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr, hop_length=HOP_LENGTH)
    chroma_mean = np.mean(chroma, axis=1)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH)
    mel_mean = np.mean(mel, axis=1)

    return np.concatenate([mfccs_mean, chroma_mean, mel_mean])

def predict_emotion(audio_path):
    if audio_path is None:
        return "Please provide an audio input."
    
    try:
        # Extract features
        features = extract_features(audio_path)
        
        # Scale features
        features_scaled = scaler.transform(features.reshape(1, -1))
        
        # Predict
        probabilities = model.predict(features_scaled, verbose=0)[0]
        
        # Format output as a dictionary for Gradio's Label component
        result = {EMOTIONS[i].capitalize(): float(probabilities[i]) for i in range(len(EMOTIONS))}
        return result
    except Exception as e:
        return f"Error processing audio: {str(e)}"

# Define Gradio interface
demo = gr.Interface(
    fn=predict_emotion,
    inputs=gr.Audio(type="filepath", label="Upload Audio or Record from Microphone"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Emotion"),
    title="🎙️ Emotion Recognition from Speech",
    description="Upload a .wav file or record your voice to detect the emotion using our trained 1D-CNN deep learning model.",
    theme="default"
)

if __name__ == "__main__":
    demo.launch(share=False)
