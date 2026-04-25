from __future__ import annotations

from hls4ml.backends.template import FunctionCallTemplate, LayerConfigTemplate

from .hls_layers import HMatMul

HMATMUL_INCLUDES = ['nnet_utils/nnet_matmul.h']

HMATMUL_CONFIG_TEMPLATE = """struct config{index} : nnet::matmul_config {{
    static const unsigned M = {m};
    static const unsigned N = {n};
    static const unsigned K = {k};
    static const unsigned reuse_factor = {reuse};
    static const bool transpose_a = {transpose_a};
    static const bool transpose_b = {transpose_b};
    typedef {accum_t.name} accum_t;
}};\n"""

HMATMUL_FUNCTION_TEMPLATE = (
    'nnet::matmul<{input_t}, {input2_t}, {output_t}, {config}>'
    '({input}, {input2}, {output});'
)


class HMatMulConfigTemplate(LayerConfigTemplate):
    def __init__(self):
        super().__init__(HMatMul)
        self.template = HMATMUL_CONFIG_TEMPLATE

    def format(self, node):
        params = self._default_config_params(node)
        params['m'] = node.get_attr('m')
        params['n'] = node.get_attr('n')
        params['k'] = node.get_attr('k')
        reuse = node.get_attr('reuse_factor', None)
        if reuse is None:
            reuse = node.model.config.get_reuse_factor(node)
        params['reuse'] = int(reuse)
        params['transpose_a'] = 'true' if node.get_attr('transpose_a', False) else 'false'
        params['transpose_b'] = 'true' if node.get_attr('transpose_b', False) else 'false'
        return self.template.format(**params)


class HMatMulFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(HMatMul, include_header=HMATMUL_INCLUDES)
        self.template = HMATMUL_FUNCTION_TEMPLATE

    def format(self, node):
        params = self._default_function_params(node)
        input2 = node.get_input_variable(node.inputs[1])
        params['input2'] = input2.name
        params['input2_t'] = input2.type.name
        return self.template.format(**params)
