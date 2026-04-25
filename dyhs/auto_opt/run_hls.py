from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class HLSRunOptions:
    backend: str = 'Vivado'
    tool_settings: str = ''
    reset: bool = False
    csim: bool = False
    synth: bool = False
    cosim: bool = False
    validation: bool = False
    export_ip: bool = False
    vsynth: bool = False
    fifo_opt: bool = False


def build_hls_command(project_dir: str | Path, options: HLSRunOptions) -> str:
    project_dir = Path(project_dir).resolve()
    backend = options.backend.lower()
    if backend not in ('vivado', 'vitis'):
        raise ValueError('Only Vivado and Vitis HLS command generation is supported.')
    if not options.tool_settings:
        raise ValueError('tool_settings is required.')

    hls_exe = 'vitis_hls' if backend == 'vitis' else 'vivado_hls'
    flags = (
        f'reset={int(options.reset)} '
        f'csim={int(options.csim)} '
        f'synth={int(options.synth)} '
        f'cosim={int(options.cosim)} '
        f'validation={int(options.validation)} '
        f'export={int(options.export_ip)} '
        f'vsynth={int(options.vsynth)} '
        f'fifo_opt={int(options.fifo_opt)}'
    )
    return f'call "{options.tool_settings}" && cd /d "{project_dir}" && {hls_exe} -f build_prj.tcl "{flags}"'


def run_hls(project_dir: str | Path, options: HLSRunOptions, dry_run: bool = False) -> dict[str, Any]:
    command = build_hls_command(project_dir, options)
    if dry_run:
        return {'status': 'dry_run', 'command': command, 'returncode': None}

    result = subprocess.run(command, check=False, shell=True, text=True, capture_output=True)
    combined = (result.stdout or '') + (result.stderr or '')
    failure_markers = (
        'ERROR:',
        '@E ',
        'CSim failed',
        'Synthesis failed',
        'Abnormal program termination',
        'EXCEPTION_ACCESS_VIOLATION',
    )
    status = 'ok'
    if result.returncode != 0 or any(marker in combined for marker in failure_markers):
        status = 'error'
    return {
        'status': status,
        'command': command,
        'returncode': result.returncode,
        'stdout_tail': (result.stdout or '')[-8000:],
        'stderr_tail': (result.stderr or '')[-8000:],
    }
