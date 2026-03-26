# ZCU102 ViT Design Report Summary

This file summarizes the Vitis HLS `csynth_design_size` reports collected during the ZCU102 bring-up runs.

## Common Context

- Backend: `Vitis HLS 2024.1`
- Target part: `xczu9eg-ffvb1156-2-e`
- HLS settings in these runs:
  - `IOType: io_parallel`
  - `Strategy: Latency`
  - `ReuseFactor: 48`
  - `ClockPeriod: 10 ns`
- Report type:
  - `csynth_design_size.rpt`
  - All runs below stopped before full `csynth.rpt` generation
  - All runs below remained in the front-end `Compile/Link -> reflow` stage

## Key Results

| Run | Model shape | Params | Seq len | Compile/Link instructions | Largest repeated hotspot | Report |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `vit_zcu102_rf48_latency` | `patch=4, embed=96, depth=6, heads=3` | 4,289,964 | 65 | 17,794,605 | `mha_00_query_iq / key_iq / value_iq`: `936,001` each | [csynth_design_size_vm.rpt](D:/hls-tests/vit_zcu102_rf48_latency/csynth_design_size_vm.rpt) |
| `vit_zcu102_compact_d2e64h4_rf48` | `patch=4, embed=64, depth=2, heads=4` | 827,754 | 65 | 4,114,685 | `mha_00_query_iq / key_iq / value_iq`: `624,001` each | [csynth_design_size_vm.rpt](D:/hls-tests/vit_zcu102_compact_d2e64h4_rf48/csynth_design_size_vm.rpt) |
| `vit_zcu102_compact_d1e64h4_rf48` | `patch=4, embed=64, depth=1, heads=4` | 428,333 | 65 | 2,098,586 | `mha_00_query_iq / key_iq / value_iq`: `624,001` each | [csynth_design_size_vm.rpt](D:/hls-tests/vit_zcu102_compact_d1e64h4_rf48/csynth_design_size_vm.rpt) |
| `vit_zcu102_profile_v2` | `patch=8, embed=64, depth=2, heads=4` | 545,898 | 17 | 1,324,305 | `mha_00_query_iq / key_iq / value_iq`: `163,201` each | [csynth_design_size_vm.rpt](D:/hls-tests/vit_zcu102_profile_v2/csynth_design_size_vm.rpt) |
| `vit_zcu102_profile_v3_e48d1` | `patch=8, embed=48, depth=1, heads=3` | 193,690 | 17 | 581,011 | `mha_00_query_iq / key_iq / value_iq`: `122,401` each | [csynth_design_size_vm.rpt](D:/hls-tests/vit_zcu102_profile_v3_e48d1/csynth_design_size_vm.rpt) |
| `vit_zcu102_profile_v4_min` | `patch=16, embed=32, depth=1, heads=2, mlp=2` | 147,991 | 5 | 282,528 | `conv_2d_cl`: `15,998`, `mha_00_query_iq / key_iq / value_iq`: `24,001` each | [csynth_design_size_vm.rpt](D:/hls-tests/vit_zcu102_profile_v4_min/csynth_design_size_vm.rpt) |

## Shared Observations

- All three reports contain:
  - `* C-Synthesis has not completed!`
  - `Unroll/Inline: pending`
- The design pressure is dominated by attention front-end expansion:
  - Q/K/V projection codegen
  - `einsum`
  - `softmax_multidim`
  - `LayerNorm`
- Reducing token length from `65` to `17` has the largest single effect so far, cutting front-end IR from `4.1M` to `1.3M` even while keeping `depth=2`.
- Further reducing width/depth to `embed=48, depth=1` cuts `Compile/Link` again to `581k`, which is the lowest front-end size reached so far.
- Reducing token length again from `17` to `5` with `patch=16` cuts `Compile/Link` to `282k`, the smallest front-end size reached in this codebase.
- The `v4_min` run is the first one that moved beyond `Compile/Link` and into `Unroll/Inline`; after about 8 hours it reached:
  - `Compile/Link = 282,528`
  - `Unroll/Inline (unroll) = 8,303,152`
  - `Unroll/Inline (simplification) = 2,243,784`
  - `Array/Struct = pending`
- Even after removing the top-level `DATAFLOW` issue and reducing token length, the `patch=8, embed=64, depth=2` case still does not finish `csynth` on the current VM.

## Interpretation

- The main bottleneck is front-end elaboration cost, not missing dependencies.
- The original `patch=4` ZCU102 profile leaves the token length at `65`, which keeps the attention graph too large for this VM/toolchain combination.
- A more realistic ZCU102 deployment baseline should reduce token count first, then reduce width/depth.
- On this VM, `patch=8, embed=64, depth=2` is improved but still too heavy for timely front-end completion.
- `patch=8, embed=48, depth=1` is currently the best ZCU102-oriented synthesis candidate in this repository, but even this profile still needs longer wall-clock time on the current 2 vCPU / 3.8 GiB VM.
- `patch=16, embed=32, depth=1, heads=2, mlp=2` is the current fallback synthesis profile for this VM. It is not yet a full completed synthesis, but it is the first profile that demonstrably advances past the initial front-end link stage.

## Follow-up

The current codebase now switches the default `zcu102` profile to a more conservative baseline:

- `patch_size=8`
- `embed_dim=64`
- `depth=2`
- `num_heads=4`
- `PipelineStyle=pipeline`

That new profile is intended to avoid the previous top-level `DATAFLOW` form issue and reduce front-end elaboration pressure.
