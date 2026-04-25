from __future__ import annotations

import hls4ml


def _apply_transpose(shape, transpose):
    if not transpose:
        return list(shape)
    if len(shape) != 2:
        raise ValueError('KMatMul transpose is only supported for 2D tensors.')
    return [shape[1], shape[0]]


def parse_kmatmul_layer(keras_layer, input_names, input_shapes, data_reader):
    a_shape = list(input_shapes[0])
    b_shape = list(input_shapes[1])
    transpose_a = bool(keras_layer['config'].get('transpose_a', False))
    transpose_b = bool(keras_layer['config'].get('transpose_b', False))
    if len(a_shape) != 2 or len(b_shape) != 2:
        raise ValueError('KMatMul extension currently supports 2D tensors only.')
    a_eff = _apply_transpose(a_shape, transpose_a)
    b_eff = _apply_transpose(b_shape, transpose_b)
    if a_eff[-1] != b_eff[-2]:
        raise ValueError(f'KMatMul dimension mismatch: {a_eff} x {b_eff}')

    layer = {
        'class_name': 'HMatMul',
        'name': keras_layer['config']['name'],
        'transpose_a': transpose_a,
        'transpose_b': transpose_b,
    }
    if input_names is not None:
        layer['inputs'] = input_names

    return layer, [a_eff[0], b_eff[1]]


class _KMatMulV3Handler(hls4ml.converters.keras_v3._base.KerasV3LayerHandler):
    handles = ('KMatMul',)

    def handle(self, layer, in_tensors, out_tensors):
        if len(in_tensors) != 2:
            raise ValueError(f'KMatMul expects two inputs, got {len(in_tensors)}')
        if len(out_tensors) != 1:
            raise ValueError(f'KMatMul expects one output, got {len(out_tensors)}')

        a_shape = list(in_tensors[0].shape[1:])
        b_shape = list(in_tensors[1].shape[1:])
        transpose_a = bool(getattr(layer, 'transpose_a', False))
        transpose_b = bool(getattr(layer, 'transpose_b', False))
        if len(a_shape) != 2 or len(b_shape) != 2:
            raise ValueError('KMatMul extension currently supports 2D tensors only.')
        a_eff = _apply_transpose(a_shape, transpose_a)
        b_eff = _apply_transpose(b_shape, transpose_b)
        if a_eff[-1] != b_eff[-2]:
            raise ValueError(f'KMatMul dimension mismatch: {a_eff} x {b_eff}')

        return {
            'class_name': 'HMatMul',
            'transpose_a': transpose_a,
            'transpose_b': transpose_b,
        }


def register_keras_handlers():
    try:
        hls4ml.converters.register_keras_v2_layer_handler('KMatMul', parse_kmatmul_layer)
    except Exception:
        from hls4ml.converters.keras_v2_to_hls import layer_handlers

        layer_handlers['KMatMul'] = parse_kmatmul_layer

    registry = hls4ml.converters.keras_v3._base.registry
    registry['KMatMul'] = _KMatMulV3Handler()
