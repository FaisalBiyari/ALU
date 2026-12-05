#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compile an engine wheel from a fresh source-only staging directory."""
import argparse
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alu_wheel_contract import verify_wheel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    manifest = runpy.run_path(str(ROOT / "alu_build_manifest.py"))
    with tempfile.TemporaryDirectory(prefix="alu-engine-") as temporary:
        stage = Path(temporary) / "source"
        wheels = Path(temporary) / "wheels"
        wheels.mkdir()
        manifest["stage_engine"](ROOT, stage)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-build-isolation",
                        "--no-deps", "--no-index", "--no-cache-dir", "--wheel-dir", str(wheels), "."],
                       cwd=stage, check=True)
        built = list(wheels.glob("*.whl"))
        if len(built) != 1:
            raise RuntimeError("Expected exactly one engine wheel")
        result = verify_wheel(built[0], ROOT, "engine")
        output.mkdir(parents=True, exist_ok=True)
        target = output / built[0].name
        # Exclusive creation prevents replacing a wheel of the same version.
        with built[0].open("rb") as source, target.open("xb") as destination:
            try:
                shutil.copyfileobj(source, destination)
            except BaseException:
                destination.close()
                target.unlink()
                raise
        print(f"Built {target}; verified {result}")


if __name__ == "__main__":
    main()
