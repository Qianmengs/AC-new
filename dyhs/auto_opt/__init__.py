"""Automation helpers for hardware-aware HGQ2 ViT optimization experiments."""

from .objective import ObjectiveWeights, score_record
from .report_parser import parse_hls_project
from .schema import CandidateConfig

__all__ = ['CandidateConfig', 'ObjectiveWeights', 'parse_hls_project', 'score_record']
