from __future__ import annotations

import tensorflow as tf
from keras.layers import Layer


def _swap_last_two_axes(x):
    rank = len(x.shape)
    perm = list(range(rank))
    perm[-1], perm[-2] = perm[-2], perm[-1]
    return tf.transpose(x, perm=perm)


class KMatMul(Layer):
    """
    Minimal 2D matmul layer used as an experimental compatibility bridge to hls4ml.

    This layer is not used by the ViT node-wise quantization path. It exists only to
    support explicit module-level matmul experiments.
    """

    def __init__(self, transpose_a=False, transpose_b=False, **kwargs):
        super().__init__(**kwargs)
        self.transpose_a = transpose_a
        self.transpose_b = transpose_b

    def call(self, inputs):
        if not isinstance(inputs, (list, tuple)) or len(inputs) != 2:
            raise ValueError('KMatMul expects exactly two input tensors.')

        a, b = inputs
        if self.transpose_a:
            a = _swap_last_two_axes(a)
        if self.transpose_b:
            b = _swap_last_two_axes(b)
        return tf.linalg.matmul(a, b)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                'transpose_a': self.transpose_a,
                'transpose_b': self.transpose_b,
            }
        )
        return config
