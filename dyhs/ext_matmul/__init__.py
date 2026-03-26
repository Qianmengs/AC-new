from .keras_layers import KMatMul


def register_matmul():
    from .register import register_matmul as _register_matmul

    return _register_matmul()


__all__ = ['KMatMul', 'register_matmul']
