"""
src/threshold_tuning.py - Utility to find and evaluate optimal classification thresholds.
"""

import numpy as np
from sklearn.metrics import f1_score, classification_report, precision_recall_curve
import matplotlib.pyplot as plt


def find_optimal_threshold(y_true, y_prob, start=0.1, end=0.9, step=0.01, pos_label=1):
    """
    Tests multiple decision thresholds to find the one that maximizes 
    the F1-score for the target class (default: class 1).
    """
    thresholds = np.arange(start, end, step)
    best_threshold = 0.5
    best_f1 = 0.0

    for th in thresholds:
        preds_th = (y_prob >= th).astype(int)
        score = f1_score(y_true, preds_th, pos_label=pos_label, zero_division=0)
        
        if score > best_f1:
            best_f1 = score
            best_threshold = th

    print(f"\n[Threshold Tuning] Optimal Threshold: {best_threshold:.2f} | Max F1-score (Class {pos_label}): {best_f1:.4f}")
    return best_threshold


def evaluate_with_threshold(y_true, y_prob, threshold):
    """
    Evaluates predictions using a custom threshold and prints a full classification report.
    """
    preds = (y_prob >= threshold).astype(int)
    print(f"\n--- Evaluation Report with Threshold = {threshold:.2f} ---")
    print(classification_report(y_true, preds, zero_division=0))
    return preds