#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compile an engine wheel from a fresh source-only staging directory."""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alu_wheel_contract import verify_wheel
from alu_native_contract import verify_native_archive, sha256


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
        digests, identity = manifest["stage_engine"](ROOT, stage)
        env = dict(os.environ, ALU_EXPECTED_BUILD_ID=identity)
        print(f"Native source identity: {identity}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-build-isolation",
                        "--no-deps", "--no-index", "--no-cache-dir", "--wheel-dir", str(wheels), "."],
                       cwd=stage, env=env, check=True)
        built = list(wheels.glob("*.whl"))
        if len(built) != 1:
            raise RuntimeError("Expected exactly one engine wheel")
        result = verify_wheel(built[0], ROOT, "engine")
        native = verify_native_archive(built[0])
        output.mkdir(parents=True, exist_ok=True)
        target = output / built[0].name
        report = target.with_suffix(".build.json")
        if report.exists():
            raise FileExistsError(report)
        # Exclusive creation prevents replacing a wheel of the same version.
        with built[0].open("rb") as source, target.open("xb") as destination:
            try:
                shutil.copyfileobj(source, destination)
            except BaseException:
                destination.close()
                target.unlink()
                raise
        try:
            with report.open("x", encoding="utf-8") as stream:
                json.dump({"schema": 1, "native_source_identity": identity,
                           "source_sha256": digests, "wheel": target.name,
                           "wheel_sha256": sha256(target), "native_members": native},
                          stream, indent=2, sort_keys=True)
                stream.write("\n")
        except BaseException:
            target.unlink()
            raise
        print(f"Built {target}; verified {result}; build report {report.name}")


if __name__ == "__main__":
    main()
