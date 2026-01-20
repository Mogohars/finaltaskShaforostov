from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, List
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf

@dataclass
class DatasetParts:
    x_train: List[str]
    x_val: List[str]
    x_test: List[str]
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    label_to_id: dict
    id_to_label: dict

def load_and_split_csv(path: str, test_size: float=0.15, val_size: float=0.15, random_state: int=42) -> DatasetParts:
    df = pd.read_csv(path)
    assert 'text' in df.columns and 'label' in df.columns, 'CSV должен иметь колонки text и label'
    labels = sorted(df['label'].unique().tolist())
    label_to_id = {l: i for i, l in enumerate(labels)}
    id_to_label = {i: l for l, i in label_to_id.items()}
    y = df['label'].map(label_to_id).values.astype('int32')
    x = df['text'].astype(str).tolist()
    x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=test_size + val_size, random_state=random_state, stratify=y)
    rel_test = test_size / (test_size + val_size)
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=rel_test, random_state=random_state, stratify=y_temp)
    return DatasetParts(x_train=x_train, x_val=x_val, x_test=x_test, y_train=y_train, y_val=y_val, y_test=y_test, label_to_id=label_to_id, id_to_label=id_to_label)

def make_vectorizer(texts, max_tokens: int=20000, sequence_length: int=128) -> tf.keras.layers.TextVectorization:
    vectorizer = tf.keras.layers.TextVectorization(max_tokens=max_tokens, output_mode='int', output_sequence_length=sequence_length)
    vectorizer.adapt(texts)
    return vectorizer
