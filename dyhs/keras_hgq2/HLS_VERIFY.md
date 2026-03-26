# Windows HLS Verification Flow

This directory contains a reusable verification script for the HGQ2 ViT to hls4ml flow:

- Script: `windows_hls_verify.py`
- Default FPGA part: `xczu9eg-ffvb1156-2-e` (ZCU102)
- Default backend: `Vivado`
- Future-ready HLS launchers:
  - `Vivado` backend -> `vivado_hls`
  - `Vitis` backend -> `vitis_hls`

## Environment

- Portable Python used in this workspace:
  - `D:\portable-python\python310\python.exe`
- Default MSYS2 bash discovery order:
  - `D:\my32forc\usr\bin\bash.exe`
  - `C:\msys64\usr\bin\bash.exe`
- Default MinGW DLL/bin discovery order:
  - `D:\my32forc\ucrt64\bin`
  - `C:\msys64\ucrt64\bin`
  - `C:\msys64\mingw64\bin`
- Default Vivado settings discovery order:
  - `E:\Xilinx\Vitis\2025.2\settings64.bat`
  - `E:\Xilinx\Vitis\2025.1\settings64.bat`
  - `E:\Xilinx\Vitis\2024.2\settings64.bat`
  - `E:\Xilinx\Vitis\2024.1\settings64.bat`
  - `E:\Xilinx\Vitis\2023.2\settings64.bat`
  - `D:\Xilinx\Vitis\2025.2\settings64.bat`
  - `D:\Xilinx\Vitis\2025.1\settings64.bat`
  - `D:\Xilinx\Vitis\2024.2\settings64.bat`
  - `D:\Xilinx\Vitis\2024.1\settings64.bat`
  - `D:\Xilinx\Vitis\2023.2\settings64.bat`
  - `D:\Xilinx\Vivado\2019.1\settings64.bat`
  - `E:\Xilinx\Vivado\2019.1\settings64.bat`
  - `C:\Xilinx\Vivado\2019.1\settings64.bat`

## Common commands

Depth=1 write only:

```powershell
& D:\portable-python\python310\python.exe C:\Users\36250\Desktop\code\dyhs\keras_hgq2\windows_hls_verify.py `
  --write --clean --backend Vivado --depth 1 `
  --output-dir D:\hls-tests\vit_depth1_zcu102 `
  --part xczu9eg-ffvb1156-2-e
```

Depth=1 local shared library compile:

```powershell
& D:\portable-python\python310\python.exe C:\Users\36250\Desktop\code\dyhs\keras_hgq2\windows_hls_verify.py `
  --compile-lib --backend Vivado --depth 1 `
  --output-dir D:\hls-tests\vit_depth1_zcu102
```

Depth=1 Keras vs HLS predict compare:

```powershell
& D:\portable-python\python310\python.exe C:\Users\36250\Desktop\code\dyhs\keras_hgq2\windows_hls_verify.py `
  --predict --backend Vivado --depth 1 `
  --output-dir D:\hls-tests\vit_depth1_zcu102 `
  --stack-mb 128
```

Depth=1 Vivado HLS synth only:

```powershell
& D:\portable-python\python310\python.exe C:\Users\36250\Desktop\code\dyhs\keras_hgq2\windows_hls_verify.py `
  --build-hls --backend Vivado --depth 1 `
  --output-dir D:\hls-tests\vit_depth1_zcu102 `
  --part xczu9eg-ffvb1156-2-e `
  --tool-settings D:\Xilinx\Vivado\2019.1\settings64.bat `
  --reset --synth
```

Depth=1 Vitis HLS synth only after installing a newer toolchain:

```powershell
& D:\portable-python\python310\python.exe C:\Users\36250\Desktop\code\dyhs\keras_hgq2\windows_hls_verify.py `
  --build-hls --backend Vitis --depth 1 `
  --output-dir D:\hls-tests\vit_depth1_zcu102 `
  --part xczu9eg-ffvb1156-2-e `
  --tool-settings E:\Xilinx\Vitis\2024.1\settings64.bat `
  --reset --synth
```

Full `vit-tiny` depth=12 write:

```powershell
& D:\portable-python\python310\python.exe C:\Users\36250\Desktop\code\dyhs\keras_hgq2\windows_hls_verify.py `
  --write --clean --backend Vivado --depth 12 `
  --output-dir D:\hls-tests\vit_tiny_full_vivado `
  --part xczu9eg-ffvb1156-2-e
```

Full `vit-tiny` depth=12 local shared library compile:

```powershell
& D:\portable-python\python310\python.exe C:\Users\36250\Desktop\code\dyhs\keras_hgq2\windows_hls_verify.py `
  --compile-lib --backend Vivado --depth 12 `
  --output-dir D:\hls-tests\vit_tiny_full_vivado `
  --compile-opt 0
```

## Current known issues

- Depth=12 HLS project write succeeds, but local GCC shared library build may run out of host memory on a 16 GB Windows machine.
- On this machine, Vivado HLS 2019.1 on Windows crashes during `csynth` with `EXCEPTION_ACCESS_VIOLATION` after design analysis.
- The script now treats `Abnormal program termination` and `EXCEPTION_ACCESS_VIOLATION` as hard failures during HLS build.
- For local `.so` prediction on Windows, `hls_model.predict()` needs a larger thread stack. Use `--stack-mb 128` or higher.
- Multi-input ViT variants with integer `Embedding` indices such as `position_ids` and `cls_token_id` cannot be numerically compared through the current ctypes bridge; `--predict` now fails fast with an explicit message instead of surfacing a low-level dtype mismatch.
- The verification script now prefers reloading `keras_model.keras` from the generated project directory during prediction, so Keras and HLS compare against the same weights.
- The final classifier softmax is explicit `Dense + Softmax`, which converts correctly, but the frontend still warns that this softmax is not bit-exact.
