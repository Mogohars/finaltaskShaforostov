from __future__ import annotations
import numpy as np
from sklearn.metrics import f1_score, classification_report, confusion_matrix

def f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_pred.ndim == 2:
        y_pred = y_pred.argmax(axis=1)
    return float(f1_score(y_true, y_pred, average='macro'))

def make_report(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    if y_pred.ndim == 2:
        y_pred = y_pred.argmax(axis=1)
    return classification_report(y_true, y_pred)

def make_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    if y_pred.ndim == 2:
        y_pred = y_pred.argmax(axis=1)
    return confusion_matrix(y_true, y_pred)
