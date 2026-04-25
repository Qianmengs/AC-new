import os
import typing
from collections.abc import Sequence
from inspect import Signature

import numpy as np

from ._base import QEinsumDenseHandler, QLayerHandler, register
from .einsum import QEinsumHandler
from .softmax import QSoftmaxHandler, fixed_quantizer_to_hls4ml_t

if typing.TYPE_CHECKING:
    import hgq
    from keras import KerasTensor


@register
class QMultiHeadAttentionHandler(QLayerHandler):
    handles = (
        'hgq.layers.multi_head_attention.QMultiHeadAttention',
        'hgq.layers.attn.mha.QMultiHeadAttention',
    )

    def handle(
        self,
        layer: 'hgq.layers.QMultiHeadAttention',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        # fmt: off
        assert len(in_tensors) in (2, 3, 4,), (
            'MultiHead layer must have 2 (Q, V), 3 (Q, V, K) or 4 (Q, V, K, M) input tensors'
        )
        # fmt: on
        assert len(out_tensors) == 1, 'Attention score output is not supported yet'
        assert len(in_tensors) <= 3, 'Mask tensor is not supported yet'
        tensor_q, *_ = in_tensors
        tensor_O, *tensor_attn = out_tensors

        node_index: int = tensor_q._keras_history.node_index  # type: ignore
        assert all([node_index == inp._keras_history.node_index for inp in layer.input[1:]]), (
            f'Critical error handling layer {layer.name}'
        )
        node = layer._inbound_nodes[node_index]

        args = node.arguments.args
        kwargs = node.arguments.kwargs
        sig: Signature = layer._call_signature

        # map everything to kwargs
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()

        tensor_q = bound.arguments['query']
        tensor_k = bound.arguments['key']
        tensor_v = bound.arguments['value']
        if tensor_k is None:
            tensor_k = tensor_v
        tensor_q_mask = bound.arguments['query_mask']
        tensor_k_mask = bound.arguments['key_mask']
        tensor_v_mask = bound.arguments['value_mask']
        tensor_attn_mask = bound.arguments['attention_mask']
        return_scores = bound.arguments['return_attention_scores']  # noqa: F841

        n_mask_def = np.sum(
            [
                tensor_q_mask is not None,
                tensor_k_mask is not None,
                tensor_v_mask is not None,
                tensor_attn_mask is not None,
            ]
        )
        assert n_mask_def <= 1, f'Layer {layer.name} has {n_mask_def} masks defined, expected at most 1'

        macro_config = self._handle_macro(layer, tensor_q, tensor_k, tensor_v, tensor_O, n_mask_def)
        if macro_config is not None:
            return macro_config

        return self._handle_decomposed(layer, tensor_q, tensor_O, node_index, tensor_k, tensor_v)

    def _handle_decomposed(self, layer, tensor_q, tensor_O, node_index, tensor_k, tensor_v):
        from hgq.layers import QEinsum
        from keras import KerasTensor

        unique_name = f'{layer.name}_{node_index}'
        to_Q = layer.query_dense
        to_K = layer.key_dense
        to_V = layer.value_dense
        to_O = layer.output_dense
        softmax = layer._softmax

        Q_batch_shape = to_Q.full_output_shape
        K_batch_shape = to_K.full_output_shape
        V_batch_shape = to_V.full_output_shape
        # O_batch_shape = to_O.full_output_shape
        n_head = layer.num_heads
        score_batch_shape = (None, n_head, *Q_batch_shape[1:-2], *K_batch_shape[1:-2])

        einsum_QK = QEinsum(layer._dot_product_equation, name=f'{layer.name}_QK', enable_iq=False, enable_oq=False)
        einsum_sV = QEinsum(layer._combine_equation, name=f'{layer.name}_aV', enable_iq=False, enable_oq=False)

        tensor_Q = KerasTensor(name=f'{unique_name}_Q', shape=Q_batch_shape)
        tensor_K = KerasTensor(name=f'{unique_name}_K', shape=K_batch_shape)
        tensor_V = KerasTensor(name=f'{unique_name}_V', shape=V_batch_shape)

        pre_O_shape = (None, *tensor_q.shape[1:-1], layer.num_heads, layer.value_dim)
        tensor_pre_O = KerasTensor(name=f'{unique_name}_pre_O', shape=pre_O_shape)
        # tensor_O = KerasTensor(name=f'{name}_QK', shape=O_batch_shape)
        tensor_pre_score = KerasTensor(name=f'{unique_name}_pre_score', shape=score_batch_shape)
        tensor_score = KerasTensor(name=f'{unique_name}_score', shape=score_batch_shape)

        einsum_handler = QEinsumHandler()
        einsum_dense_handler = QEinsumDenseHandler()
        softmax_handler = QSoftmaxHandler()

        config_to_Q = einsum_dense_handler(to_Q, [tensor_q], [tensor_Q])
        config_to_K = einsum_dense_handler(to_K, [tensor_k], [tensor_K])
        config_to_V = einsum_dense_handler(to_V, [tensor_v], [tensor_V])
        config_einsum_KQ = einsum_handler(einsum_QK, [tensor_K, tensor_Q], [tensor_pre_score])
        config_softmax = softmax_handler(softmax, [tensor_pre_score], [tensor_score])
        config_einsum_sV = einsum_handler(einsum_sV, [tensor_score, tensor_V], [tensor_pre_O])
        config_to_O = einsum_dense_handler(to_O, [tensor_pre_O], [tensor_O])

        configs = (
            *config_to_Q,
            *config_to_K,
            *config_to_V,
            *config_einsum_KQ,
            *config_softmax,
            *config_einsum_sV,
            *config_to_O,
        )
        for conf in configs:
            conf['name'] = f'{layer.name}_{conf["name"]}'
        return configs

    @staticmethod
    def _fixed_precision(quantizer_wrapper):
        if quantizer_wrapper is None:
            return None
        return fixed_quantizer_to_hls4ml_t(quantizer_wrapper.quantizer, take_max=True)

    def _handle_macro(self, layer, tensor_q, tensor_k, tensor_v, tensor_O, n_mask_def):
        from keras import ops

        if os.environ.get('HLS4ML_HGQ_MHA_MACRO', '1').lower() in ('0', 'false', 'off', 'no'):
            return None
        if n_mask_def != 0:
            return None
        if getattr(layer, 'dropout', 0.0):
            return None
        if getattr(layer, '_fuse', 'none').lower() != 'none':
            return None

        query_shape: tuple[int, ...] = tensor_q.shape[1:]  # type: ignore
        key_shape: tuple[int, ...] = tensor_k.shape[1:]  # type: ignore
        value_shape: tuple[int, ...] = tensor_v.shape[1:]  # type: ignore
        output_shape: tuple[int, ...] = tensor_O.shape[1:]  # type: ignore

        if not all(all(dim is not None for dim in shape) for shape in (query_shape, key_shape, value_shape, output_shape)):
            return None
        if len(query_shape) != 2 or len(key_shape) != 2 or len(value_shape) != 2 or len(output_shape) != 2:
            return None

        if layer.query_dense.equation != 'abc,cde->abde':
            return None
        if layer.key_dense.equation != 'abc,cde->abde':
            return None
        if layer.value_dense.equation != 'abc,cde->abde':
            return None
        if layer.output_dense.equation != 'abcd,cde->abe':
            return None
        if layer._dot_product_equation != 'aecd,abcd->acbe':
            return None
        if layer._combine_equation != 'acbe,aecd->abcd':
            return None
        if not layer._softmax.stable:
            return None

        query_length, input_dim = map(int, query_shape)
        key_length, key_input_dim = map(int, key_shape)
        value_length, value_input_dim = map(int, value_shape)
        if input_dim != key_input_dim or input_dim != value_input_dim or key_length != value_length:
            return None

        query_weight = self.load_weight(layer.query_dense, 'kernel').reshape(input_dim, layer.num_heads * layer.key_dim)
        key_weight = self.load_weight(layer.key_dense, 'kernel').reshape(input_dim, layer.num_heads * layer.key_dim)
        value_weight = self.load_weight(layer.value_dense, 'kernel').reshape(input_dim, layer.num_heads * layer.value_dim)
        output_weight = self.load_weight(layer.output_dense, 'kernel').reshape(layer.num_heads * layer.value_dim, -1)

        query_bias = self.load_weight(layer.query_dense, 'bias').reshape(-1) if layer.query_dense.bias is not None else None
        key_bias = self.load_weight(layer.key_dense, 'bias').reshape(-1) if layer.key_dense.bias is not None else None
        value_bias = self.load_weight(layer.value_dense, 'bias').reshape(-1) if layer.value_dense.bias is not None else None
        output_bias = self.load_weight(layer.output_dense, 'bias').reshape(-1) if layer.output_dense.bias is not None else None

        query_proj_size = layer.num_heads * layer.key_dim
        value_proj_size = layer.num_heads * layer.value_dim
        output_dim = int(output_shape[-1])

        if query_bias is None:
            query_bias = np.zeros((query_proj_size,), dtype=query_weight.dtype)
        if key_bias is None:
            key_bias = np.zeros((query_proj_size,), dtype=key_weight.dtype)
        if value_bias is None:
            value_bias = np.zeros((value_proj_size,), dtype=value_weight.dtype)
        if output_bias is None:
            output_bias = np.zeros((output_dim,), dtype=output_weight.dtype)

        softmax = layer._softmax
        exp_table_t = fixed_quantizer_to_hls4ml_t(softmax.exp_table.oq.quantizer)
        inv_table_t = fixed_quantizer_to_hls4ml_t(softmax.inv_table.oq.quantizer)
        inv_inp_t = fixed_quantizer_to_hls4ml_t(softmax.inv_table.iq.quantizer)
        inp_norm_t = fixed_quantizer_to_hls4ml_t(softmax.exp_table.iq.quantizer)
        exp_table_size = 2 ** int(ops.convert_to_numpy(ops.max(softmax.exp_table.iq.quantizer.bits)))
        inv_table_size = 2**inv_inp_t.width
        parallelization_factor = softmax.parallelization_factor
        if parallelization_factor < 0:
            parallelization_factor = layer.num_heads * query_length

        config = {
            'name': layer.name,
            'class_name': 'HGQMultiHeadAttention',
            'input_keras_tensor_names': [tensor_q.name, tensor_k.name, tensor_v.name],
            'output_keras_tensor_names': [tensor_O.name],
            'input_shape': [list(query_shape), list(key_shape), list(value_shape)],
            'query_length': query_length,
            'key_length': key_length,
            'input_dim': input_dim,
            'output_dim': output_dim,
            'num_heads': int(layer.num_heads),
            'key_dim': int(layer.key_dim),
            'value_dim': int(layer.value_dim),
            'inverse_sqrt_key_dim': float(layer._inverse_sqrt_key_dim),
            'query_weight_data': query_weight,
            'query_weight_precision': self._fixed_precision(layer.query_dense.kq),
            'query_bias_data': query_bias,
            'query_bias_precision': self._fixed_precision(layer.query_dense.bq) or self._fixed_precision(layer.query_dense.oq),
            'key_weight_data': key_weight,
            'key_weight_precision': self._fixed_precision(layer.key_dense.kq),
            'key_bias_data': key_bias,
            'key_bias_precision': self._fixed_precision(layer.key_dense.bq) or self._fixed_precision(layer.key_dense.oq),
            'value_weight_data': value_weight,
            'value_weight_precision': self._fixed_precision(layer.value_dense.kq),
            'value_bias_data': value_bias,
            'value_bias_precision': self._fixed_precision(layer.value_dense.bq) or self._fixed_precision(layer.value_dense.oq),
            'output_weight_data': output_weight,
            'output_weight_precision': self._fixed_precision(layer.output_dense.kq),
            'output_bias_data': output_bias,
            'output_bias_precision': self._fixed_precision(layer.output_dense.bq) or self._fixed_precision(layer.output_dense.iq),
            'query_t_precision': self._fixed_precision(layer.query_dense.oq),
            'key_t_precision': self._fixed_precision(layer.key_dense.oq),
            'value_t_precision': self._fixed_precision(layer.value_dense.oq),
            'score_t_precision': inp_norm_t,
            'attention_t_precision': self._fixed_precision(softmax.oq),
            'context_t_precision': self._fixed_precision(layer.output_dense.iq),
            'softmax_exp_table_t_precision': exp_table_t,
            'softmax_inv_table_t_precision': inv_table_t,
            'softmax_inv_inp_t_precision': inv_inp_t,
            'softmax_inp_norm_t_precision': inp_norm_t,
            'softmax_implementation': 'stable',
            'softmax_exp_scale': float(softmax.input_scaler),
            'softmax_exp_table_size': int(exp_table_size),
            'softmax_inv_table_size': int(inv_table_size),
            'softmax_parallelization_factor': int(parallelization_factor),
        }
        return (config,)


@register
class QLinformerAttentionHandler(QMultiHeadAttentionHandler):
    handles = (
        'hgq.layers.linformer_attention.QLinformerAttention',
        'hgq.layers.attn.linformer.QLinformerAttention',
    )

    def handle(
        self,
        layer: 'hgq.layers.linformer_attention.QLinformerAttention',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        from keras import KerasTensor

        # fmt: off
        assert len(in_tensors) in (2, 3, 4,), (
            'MultiHead layer must have 2 (Q, V), 3 (Q, V, K) or 4 (Q, V, K, M) input tensors'
        )
        # fmt: on
        assert len(out_tensors) == 1, 'Attention score output is not supported yet'
        assert len(in_tensors) <= 3, 'Mask tensor is not supported yet'
        tensor_q, *_ = in_tensors
        tensor_O, *tensor_attn = out_tensors
        unique_name: str = layer.name

        node_index: int = tensor_q._keras_history.node_index  # type: ignore
        assert all([node_index == inp._keras_history.node_index for inp in layer.input[1:]]), (
            f'Critical error handling layer {layer.name}'
        )
        node = layer._inbound_nodes[node_index]

        args = node.arguments.args
        kwargs = node.arguments.kwargs
        sig: Signature = layer._call_signature

        # map everything to kwargs
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()

        tensor_q = bound.arguments['query']
        tensor_k = bound.arguments['key']
        tensor_v = bound.arguments['value']
        if tensor_k is None:
            tensor_k = tensor_v
        tensor_q_mask = bound.arguments['query_mask']
        tensor_k_mask = bound.arguments['key_mask']
        tensor_v_mask = bound.arguments['value_mask']
        tensor_attn_mask = bound.arguments['attention_mask']
        return_scores = bound.arguments['return_attention_scores']  # noqa: F841

        n_mask_def = np.sum(
            [
                tensor_q_mask is not None,
                tensor_k_mask is not None,
                tensor_v_mask is not None,
                tensor_attn_mask is not None,
            ]
        )
        assert n_mask_def <= 1, f'Layer {layer.name} has {n_mask_def} masks defined, expected at most 1'

        tensor_k_proj = KerasTensor(layer._key_shape_proj, name=f'{unique_name}_k_proj')
        tensor_v_proj = KerasTensor(layer._value_shape_proj, name=f'{unique_name}_v_proj')
        einsum_dense_handler = QEinsumDenseHandler()

        k_proj = einsum_dense_handler(layer._lin_k_proj, [tensor_k], [tensor_k_proj])
        v_proj = einsum_dense_handler(layer._lin_v_proj, [tensor_v], [tensor_v_proj])

        layers = self._handle_decomposed(layer, tensor_q, tensor_O, node_index, tensor_k_proj, tensor_v_proj)
        return *k_proj, *v_proj, *layers
