from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers

_HGQ_IMPORT_ERROR = None
try:
    from hgq.config import QuantizerConfigScope
    from hgq.layers import QConv2D, QDense, QMultiHeadAttention
except ImportError as exc:  # pragma: no cover - depends on local environment
    QuantizerConfigScope = None
    QConv2D = None
    QDense = None
    QMultiHeadAttention = None
    _HGQ_IMPORT_ERROR = exc


def _ensure_local_hls4ml_repo():
    repo_root = Path(__file__).resolve().parents[2] / 'hls4ml-main'
    repo_root_str = str(repo_root)
    if repo_root.exists() and repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)


def _require_hgq():
    if _HGQ_IMPORT_ERROR is not None:
        raise ImportError(
            'HGQ2 is required to build the quantized ViT model. '
            'Install hgq/hgq2 first, then rerun this script.'
        ) from _HGQ_IMPORT_ERROR


@dataclass
class ViTTinyConfig:
    image_size: int = 32
    patch_size: int = 4
    in_channels: int = 3
    embed_dim: int = 192
    depth: int = 12
    num_heads: int = 3
    mlp_ratio: int = 4
    num_classes: int = 10
    quant_int_bits: int = 3
    quant_frac_bits: int = 6
    use_bias: bool = True
    layer_norm_eps: float = 1e-6
    use_positional_embedding: bool = True
    use_cls_token: bool = True
    classifier: str = 'cls'

    @property
    def num_patches(self) -> int:
        patches_per_axis = self.image_size // self.patch_size
        return patches_per_axis * patches_per_axis

    @property
    def mlp_dim(self) -> int:
        return self.embed_dim * self.mlp_ratio

    @property
    def head_dim(self) -> int:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError('embed_dim must be divisible by num_heads')
        return self.embed_dim // self.num_heads

    @property
    def sequence_length(self) -> int:
        return self.num_patches + int(self.use_cls_token)


def zcu102_recommended_config() -> ViTTinyConfig:
    # Conservative ZCU102 baseline:
    # - patch_size=8 reduces the token sequence from 65 to 17 on CIFAR-10 inputs
    # - embed_dim/depth are reduced so Vitis front-end elaboration stays tractable
    return ViTTinyConfig(
        image_size=32,
        patch_size=8,
        embed_dim=64,
        depth=2,
        num_heads=4,
        mlp_ratio=4,
        num_classes=10,
        quant_int_bits=3,
        quant_frac_bits=6,
        use_positional_embedding=True,
        use_cls_token=True,
        classifier='cls',
    )


def zcu102_fallback_config() -> ViTTinyConfig:
    # Current-VM fallback:
    # - patch_size=16 reduces the token sequence from 17 to 5 on CIFAR-10 inputs
    # - embed_dim/depth/heads are reduced to prioritize front-end synthesizability
    return ViTTinyConfig(
        image_size=32,
        patch_size=16,
        embed_dim=32,
        depth=1,
        num_heads=2,
        mlp_ratio=2,
        num_classes=10,
        quant_int_bits=3,
        quant_frac_bits=6,
        use_positional_embedding=True,
        use_cls_token=True,
        classifier='cls',
    )


def patch_embedding(x, cfg: ViTTinyConfig):
    x = QConv2D(
        cfg.embed_dim,
        kernel_size=cfg.patch_size,
        strides=cfg.patch_size,
        padding='valid',
        use_bias=cfg.use_bias,
        name='patch_embed',
    )(x)
    x = layers.Reshape((cfg.num_patches, cfg.embed_dim), name='patch_reshape')(x)
    return x


def mlp_block(x, cfg: ViTTinyConfig, block_index: int):
    x = QDense(cfg.mlp_dim, activation='gelu', use_bias=cfg.use_bias, name='mlp_fc1_%02d' % block_index)(x)
    x = QDense(cfg.embed_dim, use_bias=cfg.use_bias, name='mlp_fc2_%02d' % block_index)(x)
    return x


def add_cls_and_position_tokens(x, cfg: ViTTinyConfig, position_ids, cls_token_id):
    if cfg.use_cls_token:
        cls_token = layers.Embedding(
            input_dim=1,
            output_dim=cfg.embed_dim,
            name='cls_token',
        )(cls_token_id)
        x = layers.Concatenate(axis=1, name='token_concat')([cls_token, x])

    if cfg.use_positional_embedding:
        x = layers.Add(name='token_plus_pos')(
            [
                x,
                layers.Embedding(
                    input_dim=cfg.sequence_length,
                    output_dim=cfg.embed_dim,
                    name='pos_embed',
                )(position_ids),
            ]
        )
    return x


def transformer_block(x, cfg: ViTTinyConfig, block_index: int):
    attn_input = layers.LayerNormalization(
        epsilon=cfg.layer_norm_eps,
        axis=2,
        name='ln_attn_%02d' % block_index,
    )(x)
    attn_output = QMultiHeadAttention(
        num_heads=cfg.num_heads,
        key_dim=cfg.head_dim,
        use_bias=cfg.use_bias,
        fuse='none',
        name='mha_%02d' % block_index,
    )(query=attn_input, value=attn_input, key=attn_input)
    x = layers.Add(name='attn_residual_%02d' % block_index)([x, attn_output])

    mlp_input = layers.LayerNormalization(
        epsilon=cfg.layer_norm_eps,
        axis=2,
        name='ln_mlp_%02d' % block_index,
    )(x)
    mlp_output = mlp_block(mlp_input, cfg, block_index)
    x = layers.Add(name='mlp_residual_%02d' % block_index)([x, mlp_output])
    return x


def build_vit_tiny(cfg: Optional[ViTTinyConfig] = None):
    _require_hgq()
    cfg = cfg or ViTTinyConfig()

    with QuantizerConfigScope(f0=cfg.quant_frac_bits, i0=cfg.quant_int_bits):
        image = keras.Input(
            shape=(cfg.image_size, cfg.image_size, cfg.in_channels),
            name='image',
        )
        model_inputs = [image]

        position_ids = None
        cls_token_id = None
        if cfg.use_positional_embedding:
            position_ids = keras.Input(
                shape=(cfg.sequence_length,),
                dtype='int32',
                name='position_ids',
            )
            model_inputs.append(position_ids)
        if cfg.use_cls_token:
            cls_token_id = keras.Input(
                shape=(1,),
                dtype='int32',
                name='cls_token_id',
            )
            model_inputs.append(cls_token_id)

        x = patch_embedding(image, cfg)
        x = add_cls_and_position_tokens(x, cfg, position_ids, cls_token_id)
        for block_index in range(cfg.depth):
            x = transformer_block(x, cfg, block_index)
        x = layers.LayerNormalization(
            epsilon=cfg.layer_norm_eps,
            axis=2,
            name='ln_head',
        )(x)

        if cfg.classifier == 'cls':
            if not cfg.use_cls_token:
                raise ValueError('classifier="cls" requires use_cls_token=True')
            x = layers.Cropping1D(cropping=(0, cfg.sequence_length - 1), name='cls_crop')(x)
            x = layers.Reshape((cfg.embed_dim,), name='cls_flatten')(x)
        elif cfg.classifier == 'gap':
            x = layers.GlobalAveragePooling1D(name='token_average')(x)
        else:
            raise ValueError(f'Unsupported classifier mode: {cfg.classifier}')

        x = QDense(
            cfg.num_classes,
            use_bias=True,
            name='classifier',
        )(x)
        outputs = layers.Softmax(name='classifier_softmax')(x)

    return keras.Model(inputs=model_inputs, outputs=outputs, name='vit_tiny_hgq2')


def make_vit_auxiliary_inputs(batch_size: int, cfg: ViTTinyConfig):
    inputs = {}
    if cfg.use_positional_embedding:
        position_ids = np.arange(cfg.sequence_length, dtype=np.int32)
        inputs['position_ids'] = np.broadcast_to(position_ids, (batch_size, cfg.sequence_length)).copy()
    if cfg.use_cls_token:
        inputs['cls_token_id'] = np.zeros((batch_size, 1), dtype=np.int32)
    return inputs


def pack_vit_inputs(images, cfg: ViTTinyConfig):
    if isinstance(images, tf.Tensor):
        batch_size = tf.shape(images)[0]
        packed = {'image': images}
        if cfg.use_positional_embedding:
            pos = tf.range(cfg.sequence_length, dtype=tf.int32)[tf.newaxis, :]
            packed['position_ids'] = tf.tile(pos, [batch_size, 1])
        if cfg.use_cls_token:
            packed['cls_token_id'] = tf.zeros((batch_size, 1), dtype=tf.int32)
        return packed

    batch_size = int(images.shape[0])
    packed = {'image': images}
    packed.update(make_vit_auxiliary_inputs(batch_size, cfg))
    return packed


def create_hls_config(
    model,
    backend: str = 'Vitis',
    default_precision: str = 'ap_fixed<18,8>',
    granularity: str = 'name',
    reuse_factor: int = 1,
    strategy: str = 'Latency',
    pipeline_style: str = 'auto',
    pipeline_ii: Optional[int] = None,
):
    _ensure_local_hls4ml_repo()
    import hls4ml

    hls_config = hls4ml.utils.config_from_keras_model(
        model,
        granularity=granularity,
        backend=backend,
        default_precision=default_precision,
        default_reuse_factor=reuse_factor,
    )
    hls_config['Model']['ReuseFactor'] = reuse_factor
    hls_config['Model']['Strategy'] = strategy
    hls_config['Model']['PipelineStyle'] = pipeline_style
    if pipeline_ii is not None:
        hls_config['Model']['PipelineInterval'] = pipeline_ii
    return hls_config


def convert_to_hls(
    model,
    output_dir: str = 'hls_vit_tiny',
    project_name: str = 'vit_tiny_hls',
    backend: str = 'Vitis',
    io_type: str = 'io_parallel',
    default_precision: str = 'ap_fixed<18,8>',
    granularity: str = 'name',
    reuse_factor: int = 1,
    strategy: str = 'Latency',
    pipeline_style: str = 'auto',
    pipeline_ii: Optional[int] = None,
    part: Optional[str] = None,
    clock_period: Optional[int] = None,
    bit_exact: bool = True,
):
    _ensure_local_hls4ml_repo()
    import hls4ml

    hls_config = create_hls_config(
        model=model,
        backend=backend,
        default_precision=default_precision,
        granularity=granularity,
        reuse_factor=reuse_factor,
        strategy=strategy,
        pipeline_style=pipeline_style,
        pipeline_ii=pipeline_ii,
    )

    convert_kwargs = {
        'output_dir': output_dir,
        'project_name': project_name,
        'backend': backend,
        'io_type': io_type,
        'hls_config': hls_config,
        'bit_exact': bit_exact,
    }
    if part is not None:
        convert_kwargs['part'] = part
    if clock_period is not None:
        convert_kwargs['clock_period'] = clock_period

    return hls4ml.converters.convert_from_keras_model(model, **convert_kwargs)


if __name__ == '__main__':
    model = build_vit_tiny()
    model.summary()
