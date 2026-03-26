from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from keras import layers

from vit_tiny import build_vit_tiny, convert_to_hls, pack_vit_inputs, zcu102_recommended_config

BATCH_SIZE = 128
EPOCHS = 1
LEARNING_RATE = 1e-3
MODEL_DIR = Path('saved_models')
MODEL_DIR.mkdir(exist_ok=True)

BEST_WEIGHTS_PATH = MODEL_DIR / 'vit_tiny_cifar10_best.weights.h5'
FINAL_WEIGHTS_PATH = MODEL_DIR / 'vit_tiny_cifar10_final.weights.h5'
DO_HLS_CONVERT = True


def make_datasets():
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    y_train = y_train.astype('int32').squeeze(-1)
    y_test = y_test.astype('int32').squeeze(-1)

    augmentation = keras.Sequential(
        [
            layers.RandomFlip('horizontal'),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
        ],
        name='augment',
    )

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.shuffle(10000)
    train_ds = train_ds.batch(BATCH_SIZE)
    train_ds = train_ds.map(
        lambda x, y: (augmentation(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    cfg = zcu102_recommended_config()
    train_ds = train_ds.map(
        lambda x, y: (pack_vit_inputs(x, cfg), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
    test_ds = test_ds.batch(BATCH_SIZE)
    test_ds = test_ds.map(
        lambda x, y: (pack_vit_inputs(x, cfg), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
    return train_ds, test_ds


def main():
    train_ds, test_ds = make_datasets()

    model_cfg = zcu102_recommended_config()
    model = build_vit_tiny(model_cfg)
    model.summary()

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.5,
            patience=5,
            min_lr=1e-5,
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_WEIGHTS_PATH),
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
    ]

    model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=test_ds,
        callbacks=callbacks,
        verbose=2,
    )

    model.load_weights(str(BEST_WEIGHTS_PATH))
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print('TensorFlow accuracy: %.2f%%' % (100.0 * test_acc))

    model.save_weights(str(FINAL_WEIGHTS_PATH))
    print('Saved final weights to %s' % FINAL_WEIGHTS_PATH)

    if DO_HLS_CONVERT:
        hls_model = convert_to_hls(
            model,
            output_dir='hls_vit_tiny_cifar10',
            project_name='vit_tiny_cifar10',
            backend='Vitis',
            default_precision='ap_fixed<18,8>',
            part='xc7z020clg400-1',
        )
        hls_model.write()
        print('Wrote HLS project: hls_vit_tiny_cifar10')


if __name__ == '__main__':
    main()
