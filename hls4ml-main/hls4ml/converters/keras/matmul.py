import hls4ml


def _apply_transpose(shape, transpose):
    shape = list(shape)
    if transpose and len(shape) < 2:
        raise ValueError(f'KMatMul transpose requires rank >= 2, got shape {shape}')
    if transpose:
        shape[-1], shape[-2] = shape[-2], shape[-1]
    return shape


def parse_kmatmul_layer(keras_layer, input_names, input_shapes, data_reader):
    transpose_a = bool(keras_layer['config'].get('transpose_a', False))
    transpose_b = bool(keras_layer['config'].get('transpose_b', False))
    layer = {
        'class_name': 'MatMul',
        'name': keras_layer['config']['name'],
        'transpose_a': transpose_a,
        'transpose_b': transpose_b,
    }

    if input_names is not None:
        layer['inputs'] = input_names

    a_shape = _apply_transpose(input_shapes[0], transpose_a)
    b_shape = _apply_transpose(input_shapes[1], transpose_b)
    if len(b_shape) == 1:
        if a_shape[-1] != b_shape[0]:
            raise ValueError(f'KMatMul dimension mismatch: {a_shape} x {b_shape}')
        out_shape = list(a_shape[:-1]) or [1]
    else:
        if a_shape[-1] != b_shape[-2]:
            raise ValueError(f'KMatMul dimension mismatch: {a_shape} x {b_shape}')
        out_shape = a_shape[:-1] + [b_shape[-1]]

    return layer, out_shape


try:
    hls4ml.converters.register_keras_v2_layer_handler('KMatMul', parse_kmatmul_layer)
except Exception:
    pass
