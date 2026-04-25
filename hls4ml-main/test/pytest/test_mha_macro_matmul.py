from pathlib import Path

import keras
import pytest
import tensorflow as tf

from hls4ml.converters import convert_from_keras_model

if keras.__version__ < '3.0.0':
    pytest.skip('This test requires keras 3.0.0 or higher', allow_module_level=True)

hgq = pytest.importorskip('hgq')

from hgq.config import QuantizerConfigScope
from hgq.layers import QMultiHeadAttention


def _swap_last_two_axes(x):
    rank = len(x.shape)
    perm = list(range(rank))
    perm[-1], perm[-2] = perm[-2], perm[-1]
    return tf.transpose(x, perm=perm)


class KMatMul(keras.layers.Layer):
    def __init__(self, transpose_a=False, transpose_b=False, **kwargs):
        super().__init__(**kwargs)
        self.transpose_a = transpose_a
        self.transpose_b = transpose_b

    def call(self, inputs):
        a, b = inputs
        if self.transpose_a:
            a = _swap_last_two_axes(a)
        if self.transpose_b:
            b = _swap_last_two_axes(b)
        return tf.linalg.matmul(a, b)

    def get_config(self):
        return {
            **super().get_config(),
            'transpose_a': self.transpose_a,
            'transpose_b': self.transpose_b,
        }


def test_hgq2_mha_macro_write(tmp_path: Path):
    with QuantizerConfigScope(f0=3, i0=2):
        q = keras.layers.Input((5, 6), name='q')
        k = keras.layers.Input((7, 6), name='k')
        v = keras.layers.Input((7, 6), name='v')
        out = QMultiHeadAttention(2, 4, name='mha', fuse='none')(q, k, v)
        model = keras.Model([q, k, v], out)

    output_dir = tmp_path / 'mha_macro'
    hls_model = convert_from_keras_model(
        model,
        output_dir=str(output_dir),
        backend='Vivado',
        io_type='io_parallel',
        hls_config={'Model': {'Precision': 'ap_fixed<1,0>', 'ReuseFactor': 1, 'Strategy': 'Latency'}},
    )

    assert any(layer.class_name == 'HGQMultiHeadAttention' for layer in hls_model.get_layers())

    hls_model.write()

    params_text = (output_dir / 'firmware' / 'parameters.h').read_text()
    cpp_text = (output_dir / 'firmware' / 'myproject.cpp').read_text()

    assert 'nnet_multi_head_attention.h' in params_text
    assert 'nnet::multi_head_attention<' in cpp_text


def test_kmatmul_transpose_b_vitis_write(tmp_path: Path):
    a = keras.Input((3, 4), name='a')
    b = keras.Input((5, 4), name='b')
    out = KMatMul(transpose_b=True, name='matmul')([a, b])
    model = keras.Model([a, b], out)

    output_dir = tmp_path / 'matmul_vitis'
    hls_model = convert_from_keras_model(
        model,
        output_dir=str(output_dir),
        backend='Vitis',
        io_type='io_parallel',
        hls_config={'Model': {'Precision': 'ap_fixed<16,6>', 'ReuseFactor': 1, 'Strategy': 'Latency'}},
    )

    matmul = next(layer for layer in hls_model.get_layers() if layer.class_name == 'MatMul')
    assert matmul.get_attr('m') == 3
    assert matmul.get_attr('k') == 4
    assert matmul.get_attr('n') == 5
    assert matmul.get_attr('transpose_a') is False
    assert matmul.get_attr('transpose_b') is True
    assert list(matmul.get_output_variable().shape) == [3, 5]

    hls_model.write()

    params_text = (output_dir / 'firmware' / 'parameters.h').read_text()
    cpp_text = (output_dir / 'firmware' / 'myproject.cpp').read_text()

    assert 'static const bool transpose_b = true;' in params_text
    assert 'nnet::matmul<' in cpp_text
