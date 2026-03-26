from __future__ import annotations

from hls4ml.model.attributes import Attribute, TypeAttribute
from hls4ml.model.layers import Layer


class HMatMul(Layer):
    _expected_attributes = [
        Attribute('m'),
        Attribute('k'),
        Attribute('n'),
        Attribute('transpose_a', value_type=bool, default=False),
        Attribute('transpose_b', value_type=bool, default=False),
        Attribute('reuse_factor', default=1),
        TypeAttribute('accum', default=None),
    ]

    def initialize(self):
        assert len(self.inputs) == 2

        a = self.get_input_variable(self.inputs[0])
        b = self.get_input_variable(self.inputs[1])
        if len(a.shape) != 2 or len(b.shape) != 2:
            raise ValueError('HMatMul currently supports 2D tensors only.')
        if a.shape[1] != b.shape[0]:
            raise ValueError(f'HMatMul dimension mismatch: {a.shape} x {b.shape}')

        self.set_attr('m', int(a.shape[0]))
        self.set_attr('k', int(a.shape[1]))
        self.set_attr('n', int(b.shape[1]))
        self.add_output_variable([int(a.shape[0]), int(b.shape[1])])
