from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def _to_number(value: str | None) -> int | float | str | None:
    if value is None:
        return None
    value = value.strip().replace(',', '')
    if value in ('', 'N/A'):
        return value or None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _read_text(path: Path) -> str:
    return path.read_text(encoding='utf-8', errors='ignore')


def parse_project_tcl(project_dir: str | Path) -> dict[str, Any]:
    project_dir = Path(project_dir)
    script = project_dir / 'project.tcl'
    data: dict[str, Any] = {'project_dir': str(project_dir)}
    if not script.exists():
        return data

    text = _read_text(script)
    for key, pattern in {
        'project_name': r'set\s+project_name\s+"([^"]+)"',
        'backend': r'set\s+backend\s+"([^"]+)"',
        'part': r'set_part\s+([^\s]+)',
    }.items():
        match = re.search(pattern, text)
        if match:
            data[key] = match.group(1)
    if 'project_name' in data:
        data['top_function'] = data['project_name']
        if 'accelerator' in str(data.get('backend', '')).lower():
            data['top_function'] += '_axi'
    return data


def _find_csynth_xml(project_dir: Path, project_name: str | None, top_function: str | None) -> Path | None:
    if project_name and top_function:
        direct = sorted(project_dir.glob(f'{project_name}_prj/*/syn/report/{top_function}_csynth.xml'))
        if direct:
            return direct[0]
    found = sorted(project_dir.glob('*_prj/*/syn/report/*_csynth.xml'))
    return found[0] if found else None


def parse_csynth_xml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    root = ET.parse(path).getroot()
    metrics: dict[str, Any] = {}

    assignments = root.find('./UserAssignments')
    if assignments is not None:
        target_clock = assignments.findtext('./TargetClockPeriod')
        if target_clock is not None:
            metrics['target_clock'] = _to_number(target_clock)

    perf = root.find('./PerformanceEstimates')
    if perf is not None:
        timing = perf.find('./SummaryOfTimingAnalysis')
        latency = perf.find('./SummaryOfOverallLatency')
        if timing is not None:
            metrics['estimated_clock'] = _to_number(timing.findtext('./EstimatedClockPeriod'))
        if latency is not None:
            metrics['latency_best'] = _to_number(latency.findtext('./Best-caseLatency'))
            metrics['latency_worst'] = _to_number(latency.findtext('./Worst-caseLatency'))
            metrics['interval_min'] = _to_number(latency.findtext('./Interval-min'))
            metrics['interval_max'] = _to_number(latency.findtext('./Interval-max'))

    area = root.find('./AreaEstimates')
    if area is not None:
        resources = area.find('./Resources')
        available = area.find('./AvailableResources')
        if resources is not None:
            for child in resources:
                key = 'dsp' if child.tag == 'DSP48E' else child.tag.lower()
                metrics[key] = _to_number(child.text)
        if available is not None:
            for child in available:
                key = 'available_dsp' if child.tag == 'DSP48E' else f'available_{child.tag.lower()}'
                metrics[key] = _to_number(child.text)

    return {'path': str(path), 'metrics': metrics}


def _first_int(text: str) -> int | None:
    match = re.search(r'(\d[\d,]*)', text)
    if not match:
        return None
    return int(match.group(1).replace(',', ''))


def parse_design_size_report(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    metrics: dict[str, Any] = {}
    hotspots: list[dict[str, Any]] = []
    text = _read_text(path)

    metrics['c_synthesis_completed'] = '* C-Synthesis has not completed!' not in text
    for line in text.splitlines():
        normalized = line.strip()
        value = _first_int(normalized)
        if value is None:
            continue

        lower = normalized.lower()
        if 'compile/link' in lower:
            metrics['compile_link_instructions'] = value
        elif 'unroll/inline' in lower and 'simplification' in lower:
            metrics['unroll_inline_simplification_instructions'] = value
        elif 'unroll/inline' in lower:
            metrics['unroll_inline_instructions'] = value
        elif 'array/struct' in lower:
            metrics['array_struct_instructions'] = value
        elif ':' in normalized and len(hotspots) < 20:
            name, _, _ = normalized.partition(':')
            if name.strip():
                hotspots.append({'name': name.strip(), 'instructions': value})

    return {'path': str(path), 'metrics': metrics, 'hotspots': hotspots}


def parse_hls_project(project_dir: str | Path) -> dict[str, Any]:
    project_dir = Path(project_dir)
    project = parse_project_tcl(project_dir)
    reports: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    csynth_xml = _find_csynth_xml(project_dir, project.get('project_name'), project.get('top_function'))
    if csynth_xml is not None:
        reports['csynth_xml'] = parse_csynth_xml(csynth_xml)
        metrics.update(reports['csynth_xml']['metrics'])

    design_reports = sorted(project_dir.glob('**/csynth_design_size*.rpt'))
    if design_reports:
        reports['design_size'] = [parse_design_size_report(path) for path in design_reports]
        for key, value in reports['design_size'][0]['metrics'].items():
            metrics.setdefault(key, value)

    return {
        'project': project,
        'metrics': metrics,
        'reports': reports,
    }
