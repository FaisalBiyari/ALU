#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build the pure-Python add-on in a fresh source-only directory."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alu_wheel_contract import package_info, verify_wheel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    _, source, sources, _, _ = package_info(ROOT, "addon")
    inputs = list(sources.values()) + [source / p for p in ("pyproject.toml", "README.md", "LICENSE")]
    with tempfile.TemporaryDirectory(prefix="alu-addon-") as temporary:
        stage = Path(temporary) / "source"
        wheels = Path(temporary) / "wheels"
        stage.mkdir()
        wheels.mkdir()
        for path in inputs:
            if not path.is_file() or path.is_symlink():
                raise RuntimeError(f"Invalid add-on input: {path}")
            shutil.copyfile(path, stage / path.name)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-build-isolation",
                        "--no-deps", "--no-index", "--no-cache-dir", "--wheel-dir", str(wheels), "."],
                       cwd=stage, check=True)
        built = list(wheels.glob("*.whl"))
        if len(built) != 1:
            raise RuntimeError("Expected exactly one add-on wheel")
        result = verify_wheel(built[0], ROOT, "addon")
        output.mkdir(parents=True, exist_ok=True)
        target = output / built[0].name
        with built[0].open("rb") as src, target.open("xb") as dst:
            try:
                shutil.copyfileobj(src, dst)
            except BaseException:
                dst.close()
                target.unlink()
                raise
        print(f"Built {target}; verified {result}")


if __name__ == "__main__":
    main()
