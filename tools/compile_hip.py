#!/usr/bin/env python3
"""Compile one repository HIP gate or profiling tool using the shared Linux policy."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Path relative to the repository root')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--define', action='append', default=[], help='Optional NAME or NAME=VALUE')
    args = parser.parse_args()
    if not sys.platform.startswith('linux'):
        parser.error('ALU Attention supports Linux only')
    source = (ROOT / args.source).resolve(strict=True)
    if source.suffix != '.hip' or not any(source.is_relative_to(ROOT / d) for d in ('kernels', 'lab')):
        parser.error('source must be a .hip file in kernels/ or lab/')
    policy = runpy.run_path(str(ROOT / 'package/alu_build_policy.py'))
    policy['validate_environment']()
    hipcc = shutil.which('hipcc')
    if not hipcc:
        parser.error('hipcc was not found in the active ROCm environment')
    arch = os.environ.get('PYTORCH_ROCM_ARCH', 'gfx1030')
    if arch != 'gfx1030':
        parser.error('this source tree targets gfx1030')
    output = ROOT / 'build/hip' / source.stem
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [hipcc, str(source), '-o', str(output), '--offload-arch=' + arch,
               *policy['PRECISE_FLAGS'], '-Werror',
               '-include', str(ROOT / 'package/csrc/alu_compiler_policy.h')]
    if source.parent.name == 'kernels' and source.stem in ('fa_forward', 'backward', 'fa_decode'):
        command.append('-DFA_STANDALONE')
    for definition in args.define:
        if not definition or any(c.isspace() for c in definition) or definition.startswith('-'):
            parser.error('--define must be one NAME or NAME=VALUE token')
        command.append('-D' + definition)
    subprocess.run(command, check=True)
    print('Built:', output)
    if args.run:
        subprocess.run([str(output)], check=True)

if __name__ == '__main__':
    main()
