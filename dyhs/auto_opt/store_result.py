from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from io_utils import read_records, utc_now, write_jsonl
    from objective import ObjectiveWeights, score_record
else:
    from .io_utils import read_records, utc_now, write_jsonl
    from .objective import ObjectiveWeights, score_record


def _index_by_candidate(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed = {}
    for record in records:
        candidate_id = record.get('candidate_id') or record.get('candidate', {}).get('candidate_id')
        if candidate_id:
            indexed[candidate_id] = record
    return indexed


def _index_reports(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed = {}
    for record in records:
        candidate_id = record.get('candidate_id')
        if not candidate_id:
            project_dir = Path(str(record.get('project_dir') or record.get('project', {}).get('project_dir', ''))).name
            candidate_id = project_dir if project_dir else None
        if candidate_id:
            indexed[candidate_id] = record
    return indexed


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Merge candidate, conversion, and report records into an experiment store.')
    parser.add_argument('--candidates', required=True)
    parser.add_argument('--conversions', default='')
    parser.add_argument('--reports', default='')
    parser.add_argument('--output', default='runs/results.jsonl')
    parser.add_argument('--append', action='store_true')
    parser.add_argument('--accuracy-loss', type=float, default=None)
    parser.add_argument('--score', action='store_true')
    return parser


def main() -> None:
    args = make_parser().parse_args()
    candidates = read_records(args.candidates)
    conversions = _index_by_candidate(read_records(args.conversions)) if args.conversions else {}
    reports = _index_reports(read_records(args.reports)) if args.reports else {}

    merged = []
    for candidate in candidates:
        candidate_id = candidate.get('candidate_id')
        record = {
            'candidate_id': candidate_id,
            'candidate': candidate,
            'created_at': utc_now(),
            'status': 'stored',
            'metrics': {},
            'reports': {},
        }
        if candidate_id in conversions:
            conversion = conversions[candidate_id]
            record['conversion'] = conversion
            record['status'] = conversion.get('status', record['status'])
            record['metrics'].update(conversion.get('metrics', {}))
            record['output_dir'] = conversion.get('output_dir')
        if candidate_id in reports:
            report = reports[candidate_id]
            record['reports'].update(report.get('reports', {}))
            record['metrics'].update(report.get('metrics', {}))
        if args.accuracy_loss is not None:
            record['accuracy_loss'] = args.accuracy_loss
        if args.score:
            record['score'] = score_record(record, ObjectiveWeights())
        merged.append(record)

    write_jsonl(args.output, merged, append=args.append)
    print(f'WROTE {len(merged)} experiment records to {args.output}')


if __name__ == '__main__':
    main()
