from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from io_utils import write_json, write_jsonl
    from report_parser import parse_hls_project
else:
    from .io_utils import write_json, write_jsonl
    from .report_parser import parse_hls_project


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Parse Vivado/Vitis HLS reports into machine-readable metrics.')
    parser.add_argument('project_dirs', nargs='+')
    parser.add_argument('--output', default='runs/report_results.jsonl')
    parser.add_argument('--json', action='store_true', help='Write a JSON array instead of JSONL.')
    return parser


def main() -> None:
    args = make_parser().parse_args()
    records = []
    for project_dir in args.project_dirs:
        parsed = parse_hls_project(project_dir)
        parsed['project_dir'] = str(Path(project_dir))
        records.append(parsed)

    if args.json:
        write_json(args.output, records)
    else:
        write_jsonl(args.output, records)
    print(f'WROTE {len(records)} parsed report records to {args.output}')


if __name__ == '__main__':
    main()
