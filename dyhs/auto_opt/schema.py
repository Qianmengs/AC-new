from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


DEFAULT_PART = 'xczu9eg-ffvb1156-2-e'


@dataclass
class CandidateConfig:
    model: str = 'vit_tiny'
    profile: str = 'zcu102_min'
    backend: str = 'Vivado'
    io_type: str = 'io_parallel'
    default_precision: str = 'ap_fixed<18,8>'
    reuse_factor: int = 48
    strategy: str = 'Latency'
    pipeline_style: str = 'pipeline'
    pipeline_ii: int | None = None
    part: str = DEFAULT_PART
    clock_period: int = 10
    bit_exact: bool = True
    patch_size: int | None = None
    depth: int | None = None
    embed_dim: int | None = None
    num_heads: int | None = None
    mlp_ratio: int | None = None
    template: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def candidate_id(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(',', ':'))
        return hashlib.sha1(payload.encode('utf-8')).hexdigest()[:12]

    def canonical_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop('metadata', None)
        return data

    def to_record(self) -> dict[str, Any]:
        data = asdict(self)
        data['candidate_id'] = self.candidate_id
        return data

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> 'CandidateConfig':
        data = dict(record)
        data.pop('candidate_id', None)
        known = {field.name for field in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{key: value for key, value in data.items() if key in known})


@dataclass
class RunRecord:
    candidate_id: str
    status: str
    stage: str
    output_dir: str | None = None
    project_name: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    reports: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_record(self) -> dict[str, Any]:
        return asdict(self)
