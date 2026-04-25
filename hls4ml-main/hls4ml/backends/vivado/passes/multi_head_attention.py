from pathlib import Path

from hls4ml.backends.backend import get_backend
from hls4ml.backends.template import FunctionCallTemplate, LayerConfigTemplate
from hls4ml.model.attention_layers import HGQMultiHeadAttention
from hls4ml.model.layers import register_layer

mha_dense_config_template = """struct config{index}_{tag}_dense : nnet::dense_config {{
    static const unsigned n_in = {n_in};
    static const unsigned n_out = {n_out};
    static const unsigned io_type = nnet::io_parallel;
    static const unsigned strategy = nnet::latency;
    static const unsigned reuse_factor = {reuse};
    static const unsigned n_zeros = {nzeros};
    static const unsigned multiplier_limit = DIV_ROUNDUP(n_in * n_out, reuse_factor) - n_zeros / reuse_factor;
    static const bool store_weights_in_bram = false;
    typedef {accum_t.name} accum_t;
    typedef {bias_t.name} bias_t;
    typedef {weight_t.name} weight_t;
    template<class data_T, class res_T, class CONFIG_T>
    using kernel = nnet::DenseLatency<data_T, res_T, CONFIG_T>;
    template<class x_T, class y_T>
    using product = nnet::product::{product_type}<x_T, y_T>;
}};\n"""

mha_softmax_config_template = """struct config{index}_softmax : nnet::activ_config {{
    static const unsigned n_in = {softmax_n_in};
    static const unsigned n_slice = {softmax_n_slice};
    static const unsigned n_outer = {softmax_n_outer};
    static const unsigned n_inner = {softmax_n_inner};
    static const unsigned parallelization_factor = {softmax_parallelization_factor};
    static const unsigned exp_table_size = {softmax_exp_table_size};
    static const unsigned inv_table_size = {softmax_inv_table_size};
    static const unsigned io_type = nnet::io_parallel;
    static const unsigned reuse_factor = {reuse};
    static const unsigned axis = -1;
    static const nnet::softmax_implementation implementation = nnet::softmax_implementation::{softmax_implementation};
    static constexpr float exp_scale = {softmax_exp_scale};
    typedef {softmax_exp_table_t.name} exp_table_t;
    typedef {softmax_inv_table_t.name} inv_table_t;
    typedef {accum_t.name} accum_t;
    typedef {softmax_inv_inp_t.name} inv_inp_t;
    typedef {softmax_inp_norm_t.name} inp_norm_t;
}};\n"""

mha_config_template = """struct config{index} {{
    static const unsigned query_length = {query_length};
    static const unsigned key_length = {key_length};
    static const unsigned input_dim = {input_dim};
    static const unsigned output_dim = {output_dim};
    static const unsigned num_heads = {num_heads};
    static const unsigned key_dim = {key_dim};
    static const unsigned value_dim = {value_dim};
    static const unsigned query_proj_size = {query_proj_size};
    static const unsigned value_proj_size = {value_proj_size};
    static const unsigned score_size = {score_size};
    static constexpr float inverse_sqrt_key_dim = {inverse_sqrt_key_dim};

    typedef {query_t.name} query_t;
    typedef {key_t.name} key_t;
    typedef {value_t.name} value_t;
    typedef {score_t.name} score_t;
    typedef {attention_t.name} attention_t;
    typedef {context_t.name} context_t;
    typedef {accum_t.name} score_accum_t;
    typedef {accum_t.name} context_accum_t;

    typedef config{index}_query_dense query_dense_config;
    typedef config{index}_key_dense key_dense_config;
    typedef config{index}_value_dense value_dense_config;
    typedef config{index}_output_dense output_dense_config;
    typedef config{index}_softmax softmax_config;

    typedef {query_weight_t.name} query_weight_t;
    typedef {query_bias_t.name} query_bias_t;
    typedef {key_weight_t.name} key_weight_t;
    typedef {key_bias_t.name} key_bias_t;
    typedef {value_weight_t.name} value_weight_t;
    typedef {value_bias_t.name} value_bias_t;
    typedef {output_weight_t.name} output_weight_t;
    typedef {output_bias_t.name} output_bias_t;
}};\n"""

mha_function_template = (
    'nnet::multi_head_attention<{query_input_t}, {key_input_t}, {value_input_t}, {output_t}, {config}>'
    '({query_input}, {key_input}, {value_input}, {output}, {query_weight}, {query_bias}, {key_weight}, {key_bias}, '
    '{value_weight}, {value_bias}, {output_weight}, {output_bias});'
)


class HGQMultiHeadAttentionConfigTemplate(LayerConfigTemplate):
    def __init__(self):
        super().__init__(HGQMultiHeadAttention)
        self.template = mha_config_template

    def _dense_config(self, node, tag, n_in, n_out, weight_name, bias_name, input_type):
        reuse = node.get_attr('reuse_factor')
        if node.get_attr('strategy', 'latency').lower() != 'latency':
            raise NotImplementedError('HGQMultiHeadAttention currently supports only Latency strategy.')

        weight = node.get_weights(weight_name)
        bias = node.get_weights(bias_name)
        params = {
            'index': node.index,
            'tag': tag,
            'n_in': n_in,
            'n_out': n_out,
            'reuse': reuse,
            'nzeros': weight.nzeros,
            'accum_t': node.get_attr('accum_t'),
            'bias_t': bias.type,
            'weight_t': weight.type,
            'product_type': get_backend('vivado').product_type(input_type.precision, weight.type.precision),
        }
        return mha_dense_config_template.format(**params)

    def format(self, node):
        params = self._default_config_params(node)
        query_input = node.get_input_variable(node.inputs[0]).type
        key_input = node.get_input_variable(node.inputs[1]).type
        value_input = node.get_input_variable(node.inputs[2]).type
        context_type = node.get_attr('context_t')

        dense_blocks = [
            self._dense_config(
                node,
                'query',
                node.get_attr('input_dim'),
                node.get_attr('query_proj_size'),
                'query_weight',
                'query_bias',
                query_input,
            ),
            self._dense_config(
                node,
                'key',
                node.get_attr('input_dim'),
                node.get_attr('query_proj_size'),
                'key_weight',
                'key_bias',
                key_input,
            ),
            self._dense_config(
                node,
                'value',
                node.get_attr('input_dim'),
                node.get_attr('value_proj_size'),
                'value_weight',
                'value_bias',
                value_input,
            ),
            self._dense_config(
                node,
                'output',
                node.get_attr('value_proj_size'),
                node.get_attr('output_dim'),
                'output_weight',
                'output_bias',
                context_type,
            ),
        ]

        softmax_block = mha_softmax_config_template.format(**params)
        mha_block = self.template.format(**params)
        return '\n\n'.join((*dense_blocks, softmax_block, mha_block))


class HGQMultiHeadAttentionFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(HGQMultiHeadAttention, include_header=['nnet_utils/nnet_multi_head_attention.h'])
        self.template = mha_function_template

    def format(self, node):
        params = {
            'config': f'config{node.index}',
            'query_input_t': node.get_input_variable(node.inputs[0]).type.name,
            'key_input_t': node.get_input_variable(node.inputs[1]).type.name,
            'value_input_t': node.get_input_variable(node.inputs[2]).type.name,
            'output_t': node.get_output_variable().type.name,
            'query_input': node.get_input_variable(node.inputs[0]).name,
            'key_input': node.get_input_variable(node.inputs[1]).name,
            'value_input': node.get_input_variable(node.inputs[2]).name,
            'output': node.get_output_variable().name,
            'query_weight': node.get_weights('query_weight').name,
            'query_bias': node.get_weights('query_bias').name,
            'key_weight': node.get_weights('key_weight').name,
            'key_bias': node.get_weights('key_bias').name,
            'value_weight': node.get_weights('value_weight').name,
            'value_bias': node.get_weights('value_bias').name,
            'output_weight': node.get_weights('output_weight').name,
            'output_bias': node.get_weights('output_bias').name,
        }
        return self.template.format(**params)


def register_multi_head_attention(backend):
    register_layer('HGQMultiHeadAttention', HGQMultiHeadAttention)
    backend.register_template(HGQMultiHeadAttentionConfigTemplate)
    backend.register_template(HGQMultiHeadAttentionFunctionTemplate)

    header_path = Path(__file__).resolve().parents[3] / 'templates' / 'vivado' / 'nnet_utils' / 'nnet_multi_head_attention.h'
    backend.register_source(header_path)
