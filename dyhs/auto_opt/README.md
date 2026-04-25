# Hardware-aware HGQ2 ViT automation

This package implements the first-stage automation loop from `road.md`:

1. Generate candidate mixed-precision and template configs.
2. Convert candidates to hls4ml projects.
3. Optionally run HLS `csim` or `csynth`.
4. Parse HLS reports into stable JSON metrics.
5. Store records and compute a hardware-aware objective score.

Example smoke flow from `C:\Users\36250\Desktop\code-vir`:

```powershell
& D:\portable-python\python310\python.exe dyhs\auto_opt\gen_configs.py `
  --output runs\candidates.jsonl --max-candidates 4

& D:\portable-python\python310\python.exe dyhs\auto_opt\run_convert.py `
  --candidates runs\candidates.jsonl --output-root runs\projects `
  --results runs\convert_results.jsonl --limit 1 --write

& D:\portable-python\python310\python.exe dyhs\auto_opt\parse_reports.py `
  runs\projects\<candidate_id> --output runs\report_results.jsonl

& D:\portable-python\python310\python.exe dyhs\auto_opt\store_result.py `
  --candidates runs\candidates.jsonl --conversions runs\convert_results.jsonl `
  --reports runs\report_results.jsonl --score --output runs\results.jsonl
```

The `template.attention_core` field controls the current graph-level attention implementation choice:

- `auto`: use the converter default.
- `macro`: require the fused `HGQMultiHeadAttention` macro operator.
- `decomposed`: force the original decomposed QEinsum/QSoftmax path.
