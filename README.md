# Emotion Recognition from Speech

Classifies human emotions from speech audio using MFCC feature extraction and a 1D-CNN deep learning model, trained on the RAVDESS dataset.

## Objective

Given a speech audio clip, predict the speaker's emotion (neutral, calm, happy, sad, angry, fearful, disgust, or surprised) using signal processing and deep learning.

## Project Structure

```
emotion-recognition-project/
├── data/
│   └── ravdess/              # RAVDESS audio dataset (Actor_01/ … Actor_24/)
├── models/
│   ├── emotion_cnn.keras     # Saved trained CNN model
│   └── scaler.pkl            # Fitted StandardScaler
├── notebooks/
│   └── Emotion_Recognition.ipynb   # End-to-end walkthrough
├── reports/
│   ├── model_evaluation.png        # 4-panel evaluation chart
│   └── emotion_metrics.csv         # Per-class metrics table
├── src/
│   ├── utils.py              # Paths, constants, emotion label map
│   ├── preprocessing.py      # Feature extraction + dataset builder
│   ├── train.py              # CNN model definition + training
│   └── evaluate.py           # Metrics + evaluation charts
├── demo.py                   # Gradio web interface for testing
├── requirements.txt
└── README.md
```

## Dataset: RAVDESS

- **Ryerson Audio-Visual Database of Emotional Speech and Song**
- 1,440 speech audio files from 24 professional actors
- 8 emotions: Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised
- 2 intensity levels (normal, strong)

## Feature Extraction

Each audio clip is processed into a **180-dimensional feature vector**:

| Feature | Dimensions | Description |
|---|---|---|
| MFCCs | 40 | Mel-Frequency Cepstral Coefficients — timbral texture |
| Chroma | 12 | Pitch class energy distribution |
| Mel Spectrogram | 128 | Perceptual frequency representation |

- All clips padded/trimmed to **2.5 seconds** at 22,050 Hz sample rate
- Features averaged over time axis → fixed-length vector

## Model Architecture: 1D-CNN

```
Input(180) → Dense(256) → Reshape(32, 8)
           → Conv1D(64)  + BN + MaxPool
           → Conv1D(128) + BN + MaxPool
           → Conv1D(256) + BN + GlobalAvgPool
           → Dense(128, ReLU) → Dropout(0.3)
           → Dense(8, Softmax)
```

- **Optimizer:** Adam (lr=1e-3) with ReduceLROnPlateau
- **Loss:** Sparse Categorical Crossentropy
- **Callbacks:** EarlyStopping (patience=10), ReduceLROnPlateau

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**Option A — Run the web demo (Interactive):**

Run the Gradio web interface to test the model using your microphone or by uploading a `.wav` file:

```bash
python demo.py
```
Then open the local URL provided (e.g., `http://127.0.0.1:7860`) in your browser.

**Option B — Run the notebook:**

Open `notebooks/Emotion_Recognition.ipynb` and run all cells.

**Option C — Run as scripts:**

```bash
cd src
python train.py      # extracts features, trains CNN, saves model
python evaluate.py   # trains + evaluates, saves charts and CSV
```

## Evaluation Metrics

- **Per-class:** Precision, Recall, F1-Score
- **Overall:** Accuracy, Confusion Matrix
- **Training curves:** Accuracy and Loss over epochs

## Results

See `reports/model_evaluation.png` for the full 4-panel evaluation chart and `reports/emotion_metrics.csv` for per-class metrics.
