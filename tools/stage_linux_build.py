#!/usr/bin/env python3
"""Create a clean build snapshot; never hipify or clean the working checkout in place."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil

DIRECTORIES = ('package', 'kernels', 'compat', 'tools', 'lab', 'tests', 'integrations', 'docs')
FILES = ('README.md', 'LICENSE', 'NOTICE', 'PLAN.md')
IGNORED = {'.git', '__pycache__', '.pytest_cache', '.venv', 'venv', 'build', 'dist', 'qualification'}
NATIVE = {'.o', '.a', '.so', '.hsaco', '.elf', '.pyc', '.pyo'}


def stage(source: Path, destination: Path) -> dict:
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists():
        raise RuntimeError('Build snapshot destination must not exist: ' + str(destination))
    if not (source / 'package/setup.py').is_file():
        raise RuntimeError('Not an ALU Attention source checkout')
    # The qualification snapshot may live inside the checkout, but never inside copied source dirs.
    for name in DIRECTORIES:
        if destination.is_relative_to(source / name):
            raise RuntimeError('Destination is inside a copied source directory')
    def ignore(directory, names):
        excluded = []
        for name in names:
            p = Path(directory) / name
            if name in IGNORED or name.endswith('.egg-info') or p.suffix in NATIVE:
                excluded.append(name)
                continue
            if p == source / 'package/csrc/stream.hip':
                excluded.append(name)
                continue
            if p.is_symlink():
                raise RuntimeError('Symlinked build inputs are not supported: ' + str(p))
        return excluded
    destination.mkdir(parents=True)
    try:
        for name in FILES:
            p = source / name
            if p.is_symlink():
                raise RuntimeError('Symlinked build input: ' + str(p))
            if p.is_file():
                shutil.copy2(p, destination / name)
        for name in DIRECTORIES:
            p = source / name
            if p.is_symlink():
                raise RuntimeError('Symlinked source directory: ' + str(p))
            if p.is_dir():
                shutil.copytree(p, destination / name, ignore=ignore)
    except BaseException:
        shutil.rmtree(destination)
        raise
    hashes = {p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(destination.rglob('*')) if p.is_file()}
    return {'source': str(source), 'destination': str(destination), 'files_sha256': hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    record = stage(args.source, args.destination)
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(record, indent=2) + '\n')
    print(f"ALU_CLEAN_BUILD_SNAPSHOT: {len(record['files_sha256'])} source files")

if __name__ == '__main__':
    main()
