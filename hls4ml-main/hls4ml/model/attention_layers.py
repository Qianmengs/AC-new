from hls4ml.model.attributes import Attribute, ConfigurableAttribute, TypeAttribute, WeightAttribute
from hls4ml.model.layers import Layer


class HGQMultiHeadAttention(Layer):
    _expected_attributes = [
        Attribute('query_length'),
        Attribute('key_length'),
        Attribute('input_dim'),
        Attribute('output_dim'),
        Attribute('num_heads'),
        Attribute('key_dim'),
        Attribute('value_dim'),
        Attribute('inverse_sqrt_key_dim', value_type=float),
        WeightAttribute('query_weight'),
        WeightAttribute('query_bias'),
        WeightAttribute('key_weight'),
        WeightAttribute('key_bias'),
        WeightAttribute('value_weight'),
        WeightAttribute('value_bias'),
        WeightAttribute('output_weight'),
        WeightAttribute('output_bias'),
        TypeAttribute('accum', default=None),
        ConfigurableAttribute('reuse_factor', default=1),
        Attribute('strategy', value_type=str, default='latency'),
    ]

    def initialize(self):
        if len(self.inputs) != 3:
            raise ValueError(f'HGQMultiHeadAttention expects three inputs, got {len(self.inputs)}')

        query = self.get_input_variable(self.inputs[0])
        key = self.get_input_variable(self.inputs[1])
        value = self.get_input_variable(self.inputs[2])

        for tensor_name, tensor in (('query', query), ('key', key), ('value', value)):
            if len(tensor.shape) != 2:
                raise ValueError(
                    f'HGQMultiHeadAttention currently supports rank-2 tensors after batch stripping. '
                    f'Got {tensor_name} shape {tensor.shape}.'
                )

        query_length, input_dim = map(int, query.shape)
        key_length, key_input_dim = map(int, key.shape)
        value_length, value_input_dim = map(int, value.shape)

        if input_dim != key_input_dim or input_dim != value_input_dim:
            raise ValueError(
                f'Input feature dimensions must match for query/key/value, got '
                f'{query.shape}, {key.shape}, {value.shape}.'
            )
        if key_length != value_length:
            raise ValueError(f'Key/value sequence lengths must match, got {key.shape} and {value.shape}.')

        if self.get_attr('query_length') != query_length:
            raise ValueError(f'Configured query_length {self.get_attr("query_length")} != actual {query_length}')
        if self.get_attr('key_length') != key_length:
            raise ValueError(f'Configured key_length {self.get_attr("key_length")} != actual {key_length}')
        if self.get_attr('input_dim') != input_dim:
            raise ValueError(f'Configured input_dim {self.get_attr("input_dim")} != actual {input_dim}')

        num_heads = int(self.get_attr('num_heads'))
        key_dim = int(self.get_attr('key_dim'))
        value_dim = int(self.get_attr('value_dim'))
        output_dim = int(self.get_attr('output_dim'))

        self.set_attr('query_proj_size', num_heads * key_dim)
        self.set_attr('value_proj_size', num_heads * value_dim)
        self.set_attr('score_size', num_heads * query_length * key_length)

        self.add_output_variable([query_length, output_dim])

        for attr_name in (
            'query_t',
            'key_t',
            'value_t',
            'score_t',
            'attention_t',
            'context_t',
            'softmax_exp_table_t',
            'softmax_inv_table_t',
            'softmax_inv_inp_t',
            'softmax_inp_norm_t',
        ):
            precision = self.get_attr(f'{attr_name}_precision')
            if precision is not None:
                self.set_attr(attr_name, self._wrap_precision_to_type(f'{self.name}_{attr_name}', precision))

        self.add_weights_variable(
            name='query_weight',
            var_name='wq{index}',
            precision=self.get_attr('query_weight_precision'),
        )
        self.add_weights_variable(
            name='query_bias',
            var_name='bq{index}',
            precision=self.get_attr('query_bias_precision'),
        )
        self.add_weights_variable(
            name='key_weight',
            var_name='wk{index}',
            precision=self.get_attr('key_weight_precision'),
        )
        self.add_weights_variable(
            name='key_bias',
            var_name='bk{index}',
            precision=self.get_attr('key_bias_precision'),
        )
        self.add_weights_variable(
            name='value_weight',
            var_name='wv{index}',
            precision=self.get_attr('value_weight_precision'),
        )
        self.add_weights_variable(
            name='value_bias',
            var_name='bv{index}',
            precision=self.get_attr('value_bias_precision'),
        )
        self.add_weights_variable(
            name='output_weight',
            var_name='wo{index}',
            precision=self.get_attr('output_weight_precision'),
        )
        self.add_weights_variable(
            name='output_bias',
            var_name='bo{index}',
            precision=self.get_attr('output_bias_precision'),
        )

        if self.get_attr('softmax_parallelization_factor', None) is None:
            self.set_attr('softmax_parallelization_factor', int(num_heads * query_length))

        if self.get_attr('softmax_exp_table_size', None) is None:
            self.set_attr('softmax_exp_table_size', int(key_length))

        if self.get_attr('softmax_inv_table_size', None) is None:
            self.set_attr('softmax_inv_table_size', int(2 ** self.get_attr('softmax_inv_inp_t').precision.width))

        if self.get_attr('softmax_exp_scale', None) is None:
            self.set_attr('softmax_exp_scale', 1.0)

        if self.get_attr('strategy', None) is None:
            self.set_attr('strategy', 'latency')

        self.set_attr('softmax_n_in', int(num_heads * query_length * key_length))
        self.set_attr('softmax_n_outer', int(num_heads * query_length))
        self.set_attr('softmax_n_inner', 1)
        self.set_attr('softmax_n_slice', int(key_length))
