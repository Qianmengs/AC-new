import hls4ml


def parse_kmatmul_layer(keras_layer, input_names, input_shapes, data_reader):
    layer = {
        'class_name': 'MatMul',
        'name': keras_layer['config']['name'],
        'transpose_a': bool(keras_layer['config'].get('transpose_a', False)),
        'transpose_b': bool(keras_layer['config'].get('transpose_b', False)),
    }

    if input_names is not None:
        layer['inputs'] = input_names

    a_shape = list(input_shapes[0])
    b_shape = list(input_shapes[1])
    if a_shape[-1] != b_shape[-2]:
        raise ValueError(f'KMatMul dimension mismatch: {a_shape} x {b_shape}')

    out_shape = a_shape[:-1] + [b_shape[-1]]
    return layer, out_shape


try:
    hls4ml.converters.register_keras_v2_layer_handler('KMatMul', parse_kmatmul_layer)
except Exception:
    pass
