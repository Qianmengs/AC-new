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

        transpose_a = bool(self.get_attr('transpose_a', False))
        transpose_b = bool(self.get_attr('transpose_b', False))

        a_shape = [int(dim) for dim in a.shape]
        b_shape = [int(dim) for dim in b.shape]
        a_eff = [a_shape[1], a_shape[0]] if transpose_a else a_shape
        b_eff = [b_shape[1], b_shape[0]] if transpose_b else b_shape

        if a_eff[1] != b_eff[0]:
            raise ValueError(f'HMatMul dimension mismatch: {a_eff} x {b_eff}')

        self.set_attr('m', int(a_eff[0]))
        self.set_attr('k', int(a_eff[1]))
        self.set_attr('n', int(b_eff[1]))
        self.add_output_variable([int(a_eff[0]), int(b_eff[1])])
