from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
import tensorflow as tf
from text_preprocess import load_and_split_csv, make_vectorizer
from transformer_model import build_text_classifier
from classification_metrics import f1_macro, make_confusion_matrix, make_report
from pg_client import end_run, log_metrics, start_run

class PostgresLogger(tf.keras.callbacks.Callback):

    def __init__(self, run_id: str):
        super().__init__()
        self.run_id = run_id

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if 'loss' in logs and 'accuracy' in logs:
            log_metrics(self.run_id, split='train', epoch=int(epoch) + 1, loss=float(logs['loss']), accuracy=float(logs['accuracy']))
        if 'val_loss' in logs and 'val_accuracy' in logs:
            log_metrics(self.run_id, split='val', epoch=int(epoch) + 1, loss=float(logs['val_loss']), accuracy=float(logs['val_accuracy']))

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Path to CSV with columns text,label')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--sequence_length', type=int, default=128)
    parser.add_argument('--max_tokens', type=int, default=20000)
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--ff_dim', type=int, default=256)
    parser.add_argument('--num_blocks', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    args = parser.parse_args()
    parts = load_and_split_csv(args.data)
    vectorizer = make_vectorizer(parts.x_train, max_tokens=args.max_tokens, sequence_length=args.sequence_length)
    vocab_size = vectorizer.vocabulary_size()

    def to_dataset(x_texts, y):
        x_vec = vectorizer(tf.constant(x_texts))
        return tf.data.Dataset.from_tensor_slices((x_vec, y)).shuffle(1024).batch(32).prefetch(tf.data.AUTOTUNE)
    ds_train = to_dataset(parts.x_train, parts.y_train)
    ds_val = to_dataset(parts.x_val, parts.y_val)
    model = build_text_classifier(vocab_size=vocab_size, sequence_length=args.sequence_length, num_classes=len(parts.label_to_id), embed_dim=args.embed_dim, num_heads=args.num_heads, ff_dim=args.ff_dim, num_blocks=args.num_blocks, dropout=args.dropout)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    params = vars(args)
    params.update({'vocab_size': vocab_size, 'num_classes': len(parts.label_to_id), 'labels': parts.label_to_id})
    run_id = start_run(model_name='custom_transformer_text_classifier', params=params, data_source=str(args.data), notes='Demo run: custom Transformer encoder')
    try:
        model.fit(ds_train, validation_data=ds_val, epochs=args.epochs, callbacks=[PostgresLogger(run_id)], verbose=2)
        x_test_vec = vectorizer(tf.constant(parts.x_test))
        y_pred_proba = model.predict(x_test_vec, verbose=0)
        test_loss, test_acc = model.evaluate(x_test_vec, parts.y_test, verbose=0)
        test_f1 = f1_macro(parts.y_test, y_pred_proba)
        log_metrics(run_id, split='test', epoch=None, loss=float(test_loss), accuracy=float(test_acc), f1_macro=float(test_f1))
        out_dir = Path('docs/out')
        out_dir.mkdir(parents=True, exist_ok=True)
        report_text = make_report(parts.y_test, y_pred_proba)
        (out_dir / 'classification_report.txt').write_text(report_text, encoding='utf-8')
        cm = make_confusion_matrix(parts.y_test, y_pred_proba)
        np.savetxt(out_dir / 'confusion_matrix.csv', cm, delimiter=',')
        end_run(run_id, status='success')
    except Exception:
        end_run(run_id, status='failed')
        raise
if __name__ == '__main__':
    main()
