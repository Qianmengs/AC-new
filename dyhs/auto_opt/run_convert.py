from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from io_utils import read_records, utc_now, write_jsonl
    from schema import CandidateConfig
else:
    from .io_utils import read_records, utc_now, write_jsonl
    from .schema import CandidateConfig


def _add_workspace_paths() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    hls4ml_root = repo_root / 'hls4ml-main'
    vit_root = repo_root / 'dyhs' / 'keras_hgq2'
    for path in (hls4ml_root, vit_root):
        path_str = str(path)
        if path.exists() and path_str not in sys.path:
            sys.path.insert(0, path_str)
    return repo_root


@contextmanager
def _mha_macro_mode(attention_core: str) -> Iterator[None]:
    old_value = os.environ.get('HLS4ML_HGQ_MHA_MACRO')
    attention_core = attention_core.lower()
    if attention_core == 'decomposed':
        os.environ['HLS4ML_HGQ_MHA_MACRO'] = '0'
    elif attention_core in ('auto', 'macro'):
        os.environ['HLS4ML_HGQ_MHA_MACRO'] = '1'
    else:
        raise ValueError(f'Unsupported attention_core template: {attention_core}')
    try:
        yield
    finally:
        if old_value is None:
            os.environ.pop('HLS4ML_HGQ_MHA_MACRO', None)
        else:
            os.environ['HLS4ML_HGQ_MHA_MACRO'] = old_value


def _build_cfg(candidate: CandidateConfig):
    from vit_tiny import ViTTinyConfig, zcu102_fallback_config, zcu102_recommended_config

    if candidate.profile == 'zcu102':
        cfg = zcu102_recommended_config()
    elif candidate.profile == 'zcu102_min':
        cfg = zcu102_fallback_config()
    elif candidate.profile == 'vit_tiny':
        cfg = ViTTinyConfig()
    else:
        raise ValueError(f'Unsupported profile: {candidate.profile}')

    for attr in ('patch_size', 'depth', 'embed_dim', 'num_heads', 'mlp_ratio'):
        value = getattr(candidate, attr)
        if value is not None:
            setattr(cfg, attr, value)
    return cfg


def convert_candidate(candidate: CandidateConfig, output_root: Path, write_project: bool, clean: bool) -> dict:
    if candidate.model != 'vit_tiny':
        raise ValueError(f'Unsupported model: {candidate.model}')

    _add_workspace_paths()
    from vit_tiny import build_vit_tiny, convert_to_hls

    output_dir = output_root / candidate.candidate_id
    if clean and output_dir.exists():
        shutil.rmtree(output_dir)

    cfg = _build_cfg(candidate)
    project_name = f'vit_tiny_hls_{candidate.candidate_id}'
    attention_core = candidate.template.get('attention_core', 'auto')
    started = time.perf_counter()

    with _mha_macro_mode(attention_core):
        model = build_vit_tiny(cfg)
        hls_model = convert_to_hls(
            model,
            output_dir=str(output_dir),
            project_name=project_name,
            backend=candidate.backend,
            io_type=candidate.io_type,
            default_precision=candidate.default_precision,
            reuse_factor=candidate.reuse_factor,
            strategy=candidate.strategy,
            pipeline_style=candidate.pipeline_style,
            pipeline_ii=candidate.pipeline_ii,
            part=candidate.part,
            clock_period=candidate.clock_period,
            bit_exact=candidate.bit_exact,
        )
        converted_sec = time.perf_counter() - started
        layer_classes = [layer.class_name for layer in hls_model.get_layers()]
        if attention_core == 'macro' and 'HGQMultiHeadAttention' not in layer_classes:
            raise RuntimeError('attention_core=macro was requested, but the converter did not emit HGQMultiHeadAttention')

        write_sec = None
        if write_project:
            write_started = time.perf_counter()
            hls_model.write()
            write_sec = time.perf_counter() - write_started

    return {
        'candidate_id': candidate.candidate_id,
        'candidate': candidate.to_record(),
        'stage': 'convert',
        'status': 'ok',
        'created_at': utc_now(),
        'output_dir': str(output_dir),
        'project_name': project_name,
        'metrics': {
            'model_params': int(model.count_params()),
            'convert_sec': converted_sec,
            'write_sec': write_sec,
            'num_layers': len(layer_classes),
            'has_mha_macro': 'HGQMultiHeadAttention' in layer_classes,
        },
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Convert generated candidates to hls4ml projects.')
    parser.add_argument('--candidates', required=True)
    parser.add_argument('--output-root', default='runs/projects')
    parser.add_argument('--results', default='runs/convert_results.jsonl')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--clean', action='store_true')
    parser.add_argument('--stop-on-error', action='store_true')
    return parser


def main() -> None:
    args = make_parser().parse_args()
    output_root = Path(args.output_root)
    records = read_records(args.candidates)
    if args.limit:
        records = records[: args.limit]

    results = []
    for record in records:
        candidate = CandidateConfig.from_record(record)
        try:
            results.append(convert_candidate(candidate, output_root, args.write, args.clean))
        except Exception as exc:
            error_record = {
                'candidate_id': candidate.candidate_id,
                'candidate': candidate.to_record(),
                'stage': 'convert',
                'status': 'error',
                'created_at': utc_now(),
                'error': repr(exc),
            }
            results.append(error_record)
            if args.stop_on_error:
                break

    write_jsonl(args.results, results)
    print(f'WROTE {len(results)} conversion results to {args.results}')


if __name__ == '__main__':
    main()
