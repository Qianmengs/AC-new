from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from vit_tiny import (
        ViTTinyConfig,
        build_vit_tiny,
        convert_to_hls,
        pack_vit_inputs,
        zcu102_fallback_config,
        zcu102_recommended_config,
    )
else:  # pragma: no cover
    from .vit_tiny import (
        ViTTinyConfig,
        build_vit_tiny,
        convert_to_hls,
        pack_vit_inputs,
        zcu102_fallback_config,
        zcu102_recommended_config,
    )


COMMON_BASH = (
    Path(r'D:\my32forc\usr\bin\bash.exe'),
    Path(r'C:\msys64\usr\bin\bash.exe'),
)
COMMON_MINGW_BIN = (
    Path(r'D:\my32forc\ucrt64\bin'),
    Path(r'C:\msys64\ucrt64\bin'),
    Path(r'C:\msys64\mingw64\bin'),
)
COMMON_VIVADO_SETTINGS = (
    Path(r'E:\Xilinx\Vitis\2025.2\settings64.bat'),
    Path(r'E:\Xilinx\Vitis\2025.1\settings64.bat'),
    Path(r'E:\Xilinx\Vitis\2024.2\settings64.bat'),
    Path(r'E:\Xilinx\Vitis\2024.1\settings64.bat'),
    Path(r'E:\Xilinx\Vitis\2023.2\settings64.bat'),
    Path(r'D:\Xilinx\Vitis\2025.2\settings64.bat'),
    Path(r'D:\Xilinx\Vitis\2025.1\settings64.bat'),
    Path(r'D:\Xilinx\Vitis\2024.2\settings64.bat'),
    Path(r'D:\Xilinx\Vitis\2024.1\settings64.bat'),
    Path(r'D:\Xilinx\Vitis\2023.2\settings64.bat'),
    Path(r'D:\Xilinx\Vivado\2019.1\settings64.bat'),
    Path(r'E:\Xilinx\Vivado\2019.1\settings64.bat'),
    Path(r'C:\Xilinx\Vivado\2019.1\settings64.bat'),
)


def _pick_existing(candidates: tuple[Path, ...]) -> Optional[Path]:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _to_msys_path(path: Path) -> str:
    path = path.resolve()
    drive = path.drive.rstrip(':').lower()
    tail = path.as_posix().split(':', 1)[1]
    return f'/{drive}{tail}'


def _build_model(cfg: ViTTinyConfig):
    tf.keras.utils.set_random_seed(1234)
    return build_vit_tiny(cfg)


def _load_saved_model(output_dir: Path):
    model_path = output_dir / 'keras_model.keras'
    if model_path.exists():
        from tensorflow import keras

        return keras.models.load_model(model_path, compile=False)
    return None


def _convert_model(args, cfg: ViTTinyConfig):
    output_dir = Path(args.output_dir)
    model = _load_saved_model(output_dir)
    if model is None:
        model = _build_model(cfg)
    hls_model = convert_to_hls(
        model,
        output_dir=str(output_dir),
        project_name=args.project_name,
        backend=args.backend,
        io_type=args.io_type,
        default_precision=args.default_precision,
        reuse_factor=args.reuse_factor,
        strategy=args.strategy,
        pipeline_style=args.pipeline_style,
        pipeline_ii=args.pipeline_ii,
        part=args.part,
        clock_period=args.clock_period,
    )
    return model, hls_model


def write_project(args, cfg: ViTTinyConfig):
    output_dir = Path(args.output_dir)
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)

    _, hls_model = _convert_model(args, cfg)
    hls_model.write()
    print(f'WRITE_OK {output_dir}')


def compile_shared_lib(args):
    bash = Path(args.bash)
    mingw_bin = Path(args.mingw_bin)
    output_dir = Path(args.output_dir).resolve()
    project = args.project_name
    if not bash.exists():
        raise FileNotFoundError(f'bash not found: {bash}')
    if not mingw_bin.exists():
        raise FileNotFoundError(f'MinGW bin not found: {mingw_bin}')

    out_posix = _to_msys_path(output_dir)
    mingw_posix = _to_msys_path(mingw_bin)
    weights_posix = f'{out_posix}/firmware/weights'
    script = f"""
set -e
export PATH=/usr/bin:{mingw_posix}:$PATH
cd {out_posix}
rm -f {project}.o {project}_bridge.o firmware/{project}-local.so
g++ -O{args.compile_opt} -fPIC -std=c++11 -Ifirmware/ap_types/ -DWEIGHTS_DIR='"{weights_posix}"' -c firmware/{project}.cpp -o {project}.o
g++ -O{args.compile_opt} -fPIC -std=c++11 -Ifirmware/ap_types/ -DWEIGHTS_DIR='"{weights_posix}"' -c {project}_bridge.cpp -o {project}_bridge.o
g++ -O{args.compile_opt} -fPIC -std=c++11 -Ifirmware/ap_types/ -shared {project}.o {project}_bridge.o -o firmware/{project}-local.so
ls -l firmware/{project}-local.so
"""
    subprocess.run([str(bash), '-lc', script], check=True)
    print(f'COMPILE_OK {output_dir / "firmware" / f"{project}-local.so"}')


def _load_shared_lib(lib_path: Path, mingw_bin: Path):
    os.add_dll_directory(str(mingw_bin))
    return ctypes.cdll.LoadLibrary(str(lib_path))


def predict_compare(args, cfg: ViTTinyConfig):
    lib_path = Path(args.output_dir) / 'firmware' / f'{args.project_name}-local.so'
    if not lib_path.exists():
        raise FileNotFoundError(f'shared library not found: {lib_path}')

    model, hls_model = _convert_model(args, cfg)
    hls_model._top_function_lib = _load_shared_lib(lib_path, Path(args.mingw_bin))

    rng = np.random.default_rng(args.seed)
    image = rng.random((1, cfg.image_size, cfg.image_size, cfg.in_channels), dtype=np.float32)
    x = pack_vit_inputs(image, cfg)
    if isinstance(x, dict):
        dtypes = {name: value.dtype for name, value in x.items()}
        non_float_inputs = {name: dtype for name, dtype in dtypes.items() if dtype not in (np.float32, np.float64)}
        if non_float_inputs:
            raise RuntimeError(
                'windows_hls_verify.py predict mode currently requires all inputs to be float32/float64. '
                f'Non-floating inputs detected: {non_float_inputs}. '
                'This affects local ctypes-based predict only; HLS project write/compile are unaffected.'
            )
    keras_y = model(x, training=False).numpy().reshape(-1)

    result: dict[str, object] = {}
    threading.stack_size(args.stack_mb * 1024 * 1024)

    def _run_predict():
        try:
            predict_input = [x_tensor for x_tensor in x.values()] if isinstance(x, dict) else x
            result['y'] = np.asarray(hls_model.predict(predict_input)).reshape(-1)
        except BaseException as exc:  # pragma: no cover - runtime dependent
            result['exc'] = exc

    thread = threading.Thread(target=_run_predict)
    thread.start()
    thread.join()

    if 'exc' in result:
        raise RuntimeError(f'hls_model.predict failed: {result["exc"]!r}')

    hls_y = result['y']
    metrics = {
        'keras_shape': list(keras_y.shape),
        'hls_shape': list(hls_y.shape),  # type: ignore[arg-type]
        'keras_argmax': int(np.argmax(keras_y)),
        'hls_argmax': int(np.argmax(hls_y)),  # type: ignore[arg-type]
        'max_abs_diff': float(np.max(np.abs(keras_y - hls_y))),  # type: ignore[operator]
        'mean_abs_diff': float(np.mean(np.abs(keras_y - hls_y))),  # type: ignore[operator]
        'keras_sum': float(np.sum(keras_y)),
        'hls_sum': float(np.sum(hls_y)),  # type: ignore[arg-type]
    }
    print(json.dumps(metrics, indent=2))


def build_hls(args):
    backend_name = args.backend.lower()
    if backend_name not in ('vivado', 'vitis'):
        raise ValueError('build-hls currently supports only --backend Vivado or --backend Vitis')

    settings_arg = args.tool_settings or args.vivado_settings
    settings = Path(settings_arg)
    if not settings.exists():
        raise FileNotFoundError(f'Tool settings file not found: {settings}')

    output_dir = Path(args.output_dir).resolve()
    hls_exe = 'vitis_hls' if backend_name == 'vitis' else 'vivado_hls'
    build_cmd = (
        f'call "{settings}" && '
        f'cd /d "{output_dir}" && '
        f'{hls_exe} -f build_prj.tcl '
        f'"reset={int(args.reset)} '
        f'csim={int(args.csim)} '
        f'synth={int(args.synth)} '
        f'cosim={int(args.cosim)} '
        f'validation={int(args.validation)} '
        f'export={int(args.export_ip)} '
        f'vsynth={int(args.vsynth)} '
        f'fifo_opt={int(args.fifo_opt)}"'
    )
    result = subprocess.run(build_cmd, check=False, shell=True, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout, end='')
    if result.stderr:
        print(result.stderr, end='', file=sys.stderr)

    combined = (result.stdout or '') + (result.stderr or '')
    failure_markers = (
        'ERROR:',
        '@E ',
        'CSim failed',
        'Failed to open file',
        'Synthesis failed',
        'Abnormal program termination',
        'EXCEPTION_ACCESS_VIOLATION',
        'Please check ',
    )
    if result.returncode != 0 or any(marker in combined for marker in failure_markers):
        raise RuntimeError('Vivado HLS build reported errors')
    print(f'BUILD_OK {output_dir}')


def make_parser():
    parser = argparse.ArgumentParser(description='Windows verification helper for HGQ2 ViT -> hls4ml flows.')
    parser.add_argument('--output-dir', default=r'D:\hls-tests\vit_tiny_full')
    parser.add_argument('--project-name', default='vit_tiny_hls')
    parser.add_argument('--backend', default='Vivado', choices=['Vivado', 'Vitis'])
    parser.add_argument('--io-type', default='io_parallel')
    parser.add_argument('--default-precision', default='ap_fixed<18,8>')
    parser.add_argument('--reuse-factor', type=int, default=1)
    parser.add_argument('--strategy', default='Latency')
    parser.add_argument('--pipeline-style', default='auto', choices=['auto', 'pipeline', 'dataflow'])
    parser.add_argument('--pipeline-ii', type=int, default=None)
    parser.add_argument('--profile', default='zcu102', choices=['zcu102', 'zcu102_min', 'vit_tiny'])
    parser.add_argument('--patch-size', type=int, default=None)
    parser.add_argument('--depth', type=int, default=12)
    parser.add_argument('--embed-dim', type=int, default=None)
    parser.add_argument('--num-heads', type=int, default=None)
    parser.add_argument('--mlp-ratio', type=int, default=None)
    parser.add_argument('--part', default='xczu9eg-ffvb1156-2-e')
    parser.add_argument('--clock-period', type=int, default=5)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--stack-mb', type=int, default=128)
    parser.add_argument('--compile-opt', type=int, default=0)
    parser.add_argument('--clean', action='store_true')
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--compile-lib', action='store_true')
    parser.add_argument('--predict', action='store_true')
    parser.add_argument('--build-hls', action='store_true')
    parser.add_argument('--csim', action='store_true')
    parser.add_argument('--synth', action='store_true')
    parser.add_argument('--cosim', action='store_true')
    parser.add_argument('--validation', action='store_true')
    parser.add_argument('--export-ip', action='store_true')
    parser.add_argument('--vsynth', action='store_true')
    parser.add_argument('--fifo-opt', action='store_true')
    parser.add_argument('--reset', action='store_true')

    default_bash = _pick_existing(COMMON_BASH)
    default_mingw = _pick_existing(COMMON_MINGW_BIN)
    default_vivado = _pick_existing(COMMON_VIVADO_SETTINGS)
    parser.add_argument('--bash', default=str(default_bash) if default_bash else '')
    parser.add_argument('--mingw-bin', default=str(default_mingw) if default_mingw else '')
    parser.add_argument('--vivado-settings', default=str(default_vivado) if default_vivado else '')
    parser.add_argument('--tool-settings', default=str(default_vivado) if default_vivado else '')
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()

    if not any((args.write, args.compile_lib, args.predict, args.build_hls)):
        args.write = True
        args.compile_lib = True
        args.predict = True

    if args.profile == 'zcu102':
        cfg = zcu102_recommended_config()
        if args.reuse_factor == parser.get_default('reuse_factor'):
            args.reuse_factor = 48
        if args.clock_period == parser.get_default('clock_period'):
            args.clock_period = 10
        if args.pipeline_style == parser.get_default('pipeline_style'):
            args.pipeline_style = 'pipeline'
        if args.depth != parser.get_default('depth'):
            cfg.depth = args.depth
    elif args.profile == 'zcu102_min':
        cfg = zcu102_fallback_config()
        if args.reuse_factor == parser.get_default('reuse_factor'):
            args.reuse_factor = 48
        if args.clock_period == parser.get_default('clock_period'):
            args.clock_period = 10
        if args.pipeline_style == parser.get_default('pipeline_style'):
            args.pipeline_style = 'pipeline'
        if args.depth != parser.get_default('depth'):
            cfg.depth = args.depth
    else:
        cfg = ViTTinyConfig(depth=args.depth)

    if args.patch_size is not None:
        cfg.patch_size = args.patch_size
    if args.embed_dim is not None:
        cfg.embed_dim = args.embed_dim
    if args.num_heads is not None:
        cfg.num_heads = args.num_heads
    if args.mlp_ratio is not None:
        cfg.mlp_ratio = args.mlp_ratio

    if args.write:
        write_project(args, cfg)
    if args.compile_lib:
        compile_shared_lib(args)
    if args.predict:
        predict_compare(args, cfg)
    if args.build_hls:
        build_hls(args)


if __name__ == '__main__':
    main()
