from __future__ import annotations

import hls4ml


def parse_kmatmul_layer(keras_layer, input_names, input_shapes, data_reader):
    a_shape = list(input_shapes[0])
    b_shape = list(input_shapes[1])
    if len(a_shape) != 2 or len(b_shape) != 2:
        raise ValueError('KMatMul extension currently supports 2D tensors only.')
    if a_shape[-1] != b_shape[-2]:
        raise ValueError(f'KMatMul dimension mismatch: {a_shape} x {b_shape}')

    layer = {
        'class_name': 'HMatMul',
        'name': keras_layer['config']['name'],
        'transpose_a': bool(keras_layer['config'].get('transpose_a', False)),
        'transpose_b': bool(keras_layer['config'].get('transpose_b', False)),
    }
    if input_names is not None:
        layer['inputs'] = input_names

    return layer, [a_shape[0], b_shape[1]]


class _KMatMulV3Handler(hls4ml.converters.keras_v3._base.KerasV3LayerHandler):
    handles = ('KMatMul',)

    def handle(self, layer, in_tensors, out_tensors):
        if len(in_tensors) != 2:
            raise ValueError(f'KMatMul expects two inputs, got {len(in_tensors)}')
        if len(out_tensors) != 1:
            raise ValueError(f'KMatMul expects one output, got {len(out_tensors)}')

        a_shape = list(in_tensors[0].shape[1:])
        b_shape = list(in_tensors[1].shape[1:])
        if len(a_shape) != 2 or len(b_shape) != 2:
            raise ValueError('KMatMul extension currently supports 2D tensors only.')
        if a_shape[-1] != b_shape[-2]:
            raise ValueError(f'KMatMul dimension mismatch: {a_shape} x {b_shape}')

        return {
            'class_name': 'HMatMul',
            'transpose_a': bool(getattr(layer, 'transpose_a', False)),
            'transpose_b': bool(getattr(layer, 'transpose_b', False)),
        }


def register_keras_handlers():
    try:
        hls4ml.converters.register_keras_v2_layer_handler('KMatMul', parse_kmatmul_layer)
    except Exception:
        pass

    registry = hls4ml.converters.keras_v3._base.registry
    if 'KMatMul' not in registry:
        registry['KMatMul'] = _KMatMulV3Handler()
