from __future__ import annotations
import tensorflow as tf

class PositionalEmbedding(tf.keras.layers.Layer):

    def __init__(self, sequence_length: int, vocab_size: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.token_emb = tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_emb = tf.keras.layers.Embedding(input_dim=sequence_length, output_dim=embed_dim)
        self.sequence_length = sequence_length

    def call(self, inputs):
        length = tf.shape(inputs)[-1]
        positions = tf.range(start=0, limit=length, delta=1)
        embedded_tokens = self.token_emb(inputs)
        embedded_positions = self.pos_emb(positions)
        return embedded_tokens + embedded_positions

class MultiHeadSelfAttention(tf.keras.layers.Layer):

    def __init__(self, embed_dim: int, num_heads: int, dropout: float=0.1, **kwargs):
        super().__init__(**kwargs)
        if embed_dim % num_heads != 0:
            raise ValueError('embed_dim должен делиться на num_heads')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.proj_dim = embed_dim // num_heads
        self.q_dense = tf.keras.layers.Dense(embed_dim)
        self.k_dense = tf.keras.layers.Dense(embed_dim)
        self.v_dense = tf.keras.layers.Dense(embed_dim)
        self.out_dense = tf.keras.layers.Dense(embed_dim)
        self.dropout = tf.keras.layers.Dropout(dropout)

    def _split_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.proj_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, inputs, training=False):
        batch_size = tf.shape(inputs)[0]
        q = self.q_dense(inputs)
        k = self.k_dense(inputs)
        v = self.v_dense(inputs)
        q = self._split_heads(q, batch_size)
        k = self._split_heads(k, batch_size)
        v = self._split_heads(v, batch_size)
        score = tf.matmul(q, k, transpose_b=True)
        scale = tf.cast(tf.shape(k)[-1], tf.float32)
        score = score / tf.math.sqrt(scale)
        weights = tf.nn.softmax(score, axis=-1)
        weights = self.dropout(weights, training=training)
        attention = tf.matmul(weights, v)
        attention = tf.transpose(attention, perm=[0, 2, 1, 3])
        concat = tf.reshape(attention, (batch_size, -1, self.embed_dim))
        return self.out_dense(concat)

class TransformerEncoderBlock(tf.keras.layers.Layer):

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att = MultiHeadSelfAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        self.ffn = tf.keras.Sequential([tf.keras.layers.Dense(ff_dim, activation='relu'), tf.keras.layers.Dense(embed_dim)])
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-06)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-06)
        self.dropout1 = tf.keras.layers.Dropout(dropout)
        self.dropout2 = tf.keras.layers.Dropout(dropout)

    def call(self, inputs, training=False):
        att_out = self.att(inputs, training=training)
        att_out = self.dropout1(att_out, training=training)
        out1 = self.layernorm1(inputs + att_out)
        ffn_out = self.ffn(out1)
        ffn_out = self.dropout2(ffn_out, training=training)
        return self.layernorm2(out1 + ffn_out)

def build_text_classifier(vocab_size: int, sequence_length: int, num_classes: int, embed_dim: int=128, num_heads: int=4, ff_dim: int=256, num_blocks: int=2, dropout: float=0.1) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(sequence_length,), dtype=tf.int32)
    x = PositionalEmbedding(sequence_length, vocab_size, embed_dim)(inputs)
    for _ in range(num_blocks):
        x = TransformerEncoderBlock(embed_dim, num_heads, ff_dim, dropout)(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs, name='custom_transformer_text_classifier')
