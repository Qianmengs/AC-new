from __future__ import annotations

from tensorflow import keras
from keras import layers

from vit_tiny import _require_hgq, convert_to_hls


def build_smoke_model():
    _require_hgq()

    from hgq.config import QuantizerConfigScope
    from hgq.layers import QConv2D, QDense

    with QuantizerConfigScope(f0=4, i0=2):
        inputs = keras.Input(shape=(32, 32, 3), name='image')
        x = QConv2D(16, 3, padding='same', activation='relu', name='conv')(inputs)
        x = layers.Flatten(name='flatten')(x)
        x = QDense(10, name='classifier')(x)
        outputs = layers.Softmax(name='classifier_softmax')(x)
    return keras.Model(inputs=inputs, outputs=outputs, name='hgq2_smoke')


if __name__ == '__main__':
    model = build_smoke_model()
    model.summary()

    hls_model = convert_to_hls(
        model,
        output_dir='hls_smoke_model',
        project_name='hgq2_smoke',
        backend='Vitis',
        default_precision='ap_fixed<16,6>',
    )
    hls_model.write()
    print('Wrote HLS project: hls_smoke_model')
