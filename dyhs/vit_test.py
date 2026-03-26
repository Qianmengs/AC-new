from keras_hgq2.vit_tiny import ViTTinyConfig, build_vit_tiny, convert_to_hls


if __name__ == '__main__':
    config = ViTTinyConfig(image_size=32, patch_size=4, num_classes=10)
    model = build_vit_tiny(config)
    model.summary()

    hls_model = convert_to_hls(
        model,
        output_dir='hls_vit_tiny_demo',
        project_name='vit_tiny_demo',
        backend='Vitis',
        default_precision='ap_fixed<18,8>',
    )
    hls_model.write()
    print('Wrote HLS project: hls_vit_tiny_demo')
