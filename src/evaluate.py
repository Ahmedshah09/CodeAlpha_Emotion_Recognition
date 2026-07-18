"""
evaluate.py
-----------
Loads a trained emotion CNN model and produces:
  - Classification report (Precision, Recall, F1 per class)
  - 4-panel evaluation figure:
      (a) Per-class F1-Score bar chart
      (b) Training/validation accuracy curves
      (c) Training/validation loss curves
      (d) Confusion matrix heatmap
  - Saves CSV and PNG to reports/

Run directly after train.py.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_recall_fscore_support
)

from utils import (
    MODEL_PATH, SCALER_PATH, REPORTS_DIR, EMOTIONS, NUM_CLASSES, ensure_dirs
)
from preprocessing import prepare_data
from train import build_model, train as train_model, save_model

sns.set_style("whitegrid")


def evaluate_model(model, X_test, y_test):
    """
    Compute predictions and full metrics dict.
    Returns y_pred, results_df.
    """
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)

    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=EMOTIONS))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
    )

    results_df = pd.DataFrame({
        "Emotion":   EMOTIONS,
        "Precision": precision.round(4),
        "Recall":    recall.round(4),
        "F1-Score":  f1.round(4),
        "Support":   support,
    })

    overall_acc = accuracy_score(y_test, y_pred)
    print(f"Overall Accuracy: {overall_acc:.4f}")
    return y_pred, results_df, overall_acc


def plot_evaluation(results_df, history, y_test, y_pred, out_path):
    """
    4-panel evaluation figure:
      (a) Per-class F1-Score
      (b) Accuracy curves
      (c) Loss curves
      (d) Confusion matrix
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Emotion Recognition from Speech — Model Evaluation",
                 fontsize=15, fontweight="bold", y=1.01)

    # (a) Per-class F1-Score
    ax = axes[0, 0]
    colors = sns.color_palette("viridis", NUM_CLASSES)
    bars = ax.barh(results_df["Emotion"], results_df["F1-Score"], color=colors)
    ax.set_xlabel("F1-Score")
    ax.set_title("Per-Class F1-Score", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1)
    for bar, val in zip(bars, results_df["F1-Score"]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    # (b) Accuracy curves
    ax = axes[0, 1]
    if history is not None:
        ax.plot(history.history["accuracy"],     label="Train Accuracy", linewidth=2)
        ax.plot(history.history["val_accuracy"], label="Val Accuracy",   linewidth=2, linestyle="--")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Training vs Validation Accuracy", fontsize=13, fontweight="bold")
        ax.legend()
        ax.set_ylim(0, 1)
    else:
        ax.text(0.5, 0.5, "History not available\n(model loaded from disk)",
                ha="center", va="center", fontsize=11)
        ax.set_title("Training Accuracy Curves", fontsize=13, fontweight="bold")

    # (c) Loss curves
    ax = axes[1, 0]
    if history is not None:
        ax.plot(history.history["loss"],     label="Train Loss", linewidth=2, color="coral")
        ax.plot(history.history["val_loss"], label="Val Loss",   linewidth=2, color="steelblue", linestyle="--")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training vs Validation Loss", fontsize=13, fontweight="bold")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "History not available", ha="center", va="center", fontsize=11)
        ax.set_title("Training Loss Curves", fontsize=13, fontweight="bold")

    # (d) Confusion matrix
    ax = axes[1, 1]
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=EMOTIONS, yticklabels=EMOTIONS,
                annot_kws={"size": 8})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Evaluation chart saved to {out_path}")
    return fig


if __name__ == "__main__":
    ensure_dirs()

    print("=== Preparing data ===")
    X_train, X_test, y_train, y_test, _ = prepare_data()

    print("\n=== Training model ===")
    model = build_model(input_dim=X_train.shape[1])
    history = train_model(model, X_train, y_train, X_test, y_test)

    # Save the trained model
    save_model(model)

    print("\n=== Evaluating ===")
    y_pred, results_df, acc = evaluate_model(model, X_test, y_test)

    chart_path = os.path.join(REPORTS_DIR, "model_evaluation.png")
    plot_evaluation(results_df, history, y_test, y_pred, chart_path)

    csv_path = os.path.join(REPORTS_DIR, "emotion_metrics.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Metrics CSV saved to {csv_path}")

    print("\n=== FINAL RESULTS ===")
    print(results_df.to_string(index=False))
    print(f"\nOverall Accuracy: {acc:.4f}")
