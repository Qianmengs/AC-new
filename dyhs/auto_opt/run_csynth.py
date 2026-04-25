from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from io_utils import utc_now, write_jsonl
    from run_hls import HLSRunOptions, run_hls
else:
    from .io_utils import utc_now, write_jsonl
    from .run_hls import HLSRunOptions, run_hls


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run HLS C synthesis for one generated project.')
    parser.add_argument('--project-dir', required=True)
    parser.add_argument('--backend', default='Vivado')
    parser.add_argument('--tool-settings', required=True)
    parser.add_argument('--results', default='runs/csynth_results.jsonl')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--reset', action='store_true')
    return parser


def main() -> None:
    args = make_parser().parse_args()
    options = HLSRunOptions(
        backend=args.backend,
        tool_settings=args.tool_settings,
        reset=args.reset,
        csim=False,
        synth=True,
    )
    result = run_hls(args.project_dir, options, dry_run=args.dry_run)
    result.update({'stage': 'csynth', 'created_at': utc_now(), 'project_dir': args.project_dir})
    write_jsonl(args.results, [result], append=True)
    print(f'CSYNTH {result["status"]} {args.project_dir}')


if __name__ == '__main__':
    main()
