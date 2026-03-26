from typing import Any, Sequence

from keras import KerasTensor

from hls4ml.converters.keras_v3._base import KerasV3LayerHandler, register


@register
class KMatMulHandler(KerasV3LayerHandler):
    handles = ('KMatMul',)

    def handle(
        self,
        layer: Any,
        in_tensors: Sequence[KerasTensor],
        out_tensors: Sequence[KerasTensor],
    ):
        if len(in_tensors) != 2:
            raise ValueError(f'KMatMul expects exactly two inputs, got {len(in_tensors)}')
        if len(out_tensors) != 1:
            raise ValueError(f'KMatMul expects exactly one output, got {len(out_tensors)}')

        return {
            'class_name': 'MatMul',
            'transpose_a': bool(getattr(layer, 'transpose_a', False)),
            'transpose_b': bool(getattr(layer, 'transpose_b', False)),
        }
