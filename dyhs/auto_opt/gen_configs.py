from __future__ import annotations

import argparse
import sys
from itertools import product
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from io_utils import utc_now, write_jsonl
    from schema import CandidateConfig
else:
    from .io_utils import utc_now, write_jsonl
    from .schema import CandidateConfig


def _int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(',') if item.strip()]


def _split_top_level(value: str) -> list[str]:
    items: list[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(value):
        if char == '<':
            depth += 1
        elif char == '>':
            depth = max(0, depth - 1)
        elif char == ',' and depth == 0:
            items.append(value[start:index].strip())
            start = index + 1
    items.append(value[start:].strip())
    return [item for item in items if item]


def _str_list(value: str) -> list[str]:
    return _split_top_level(value)


def generate_candidates(args: argparse.Namespace) -> list[CandidateConfig]:
    candidates: list[CandidateConfig] = []
    for patch_size, depth, embed_dim, heads, mlp_ratio, reuse, precision, backend, attention_core in product(
        _int_list(args.patch_sizes),
        _int_list(args.depths),
        _int_list(args.embed_dims),
        _int_list(args.num_heads),
        _int_list(args.mlp_ratios),
        _int_list(args.reuse_factors),
        _str_list(args.precisions),
        _str_list(args.backends),
        _str_list(args.attention_cores),
    ):
        if embed_dim % heads != 0:
            continue
        candidate = CandidateConfig(
            profile=args.profile,
            backend=backend,
            default_precision=precision,
            reuse_factor=reuse,
            strategy=args.strategy,
            pipeline_style=args.pipeline_style,
            part=args.part,
            clock_period=args.clock_period,
            bit_exact=not args.no_bit_exact,
            patch_size=patch_size,
            depth=depth,
            embed_dim=embed_dim,
            num_heads=heads,
            mlp_ratio=mlp_ratio,
            template={
                'patch_embedding': args.patch_embedding,
                'qkv_projection': args.qkv_projection,
                'attention_core': attention_core,
                'layernorm': args.layernorm,
                'mlp': args.mlp,
                'residual': args.residual,
            },
            metadata={'generated_at': utc_now(), 'generator': 'dyhs.auto_opt.gen_configs'},
        )
        candidates.append(candidate)
        if args.max_candidates and len(candidates) >= args.max_candidates:
            break
    return candidates


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Generate hardware-aware HGQ2 ViT candidate configs.')
    parser.add_argument('--output', default='runs/candidates.jsonl')
    parser.add_argument('--profile', default='zcu102_min')
    parser.add_argument('--backends', default='Vivado')
    parser.add_argument('--patch-sizes', default='16,8')
    parser.add_argument('--depths', default='1,2')
    parser.add_argument('--embed-dims', default='32,48,64')
    parser.add_argument('--num-heads', default='2,3,4')
    parser.add_argument('--mlp-ratios', default='2,4')
    parser.add_argument('--reuse-factors', default='24,48')
    parser.add_argument('--precisions', default='ap_fixed<18,8>')
    parser.add_argument('--strategy', default='Latency')
    parser.add_argument('--pipeline-style', default='pipeline')
    parser.add_argument('--part', default='xczu9eg-ffvb1156-2-e')
    parser.add_argument('--clock-period', type=int, default=10)
    parser.add_argument('--attention-cores', default='auto,macro,decomposed')
    parser.add_argument('--patch-embedding', default='default')
    parser.add_argument('--qkv-projection', default='separate')
    parser.add_argument('--layernorm', default='default')
    parser.add_argument('--mlp', default='default')
    parser.add_argument('--residual', default='default')
    parser.add_argument('--max-candidates', type=int, default=0)
    parser.add_argument('--no-bit-exact', action='store_true')
    return parser


def main() -> None:
    args = make_parser().parse_args()
    candidates = generate_candidates(args)
    write_jsonl(Path(args.output), [candidate.to_record() for candidate in candidates])
    print(f'WROTE {len(candidates)} candidates to {args.output}')


if __name__ == '__main__':
    main()
