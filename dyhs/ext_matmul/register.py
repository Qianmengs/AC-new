from pathlib import Path

import hls4ml

from .handlers import register_keras_handlers
from .hls_layers import HMatMul
from .templates import HMatMulConfigTemplate, HMatMulFunctionTemplate


def register_matmul():
    register_keras_handlers()
    hls4ml.model.layers.register_layer('HMatMul', HMatMul)

    header_path = (Path(__file__).resolve().parent / 'nnet_utils' / 'nnet_matmul.h').as_posix()

    for backend_name in ('Vivado', 'Vitis', 'Quartus'):
        try:
            backend = hls4ml.backends.get_backend(backend_name)
        except Exception:
            continue

        backend.register_template(HMatMulConfigTemplate)
        backend.register_template(HMatMulFunctionTemplate)
        backend.register_source(header_path)
