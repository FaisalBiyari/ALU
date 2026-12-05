#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Discover installed ALU entry points without running the general plugins."""
import argparse
from importlib import metadata
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alu_wheel_contract import ENTRY_POINTS, package_info, version_at


def check(root, engine_only=False):
    loaded = {}
    for kind in ("engine",) if engine_only else ("engine", "addon"):
        package, source, _, _, _ = package_info(root, kind)
        dist = metadata.distribution(package)
        if dist.version != version_at(source):
            raise RuntimeError(f"Wrong installed version of {package}: {dist.version}")
        expected = {(group, name): value for group, entries in ENTRY_POINTS[kind].items()
                    for name, value in entries.items()}
        actual = {(ep.group, ep.name): ep.value for ep in dist.entry_points}
        if actual != expected or len(dist.entry_points) != len(expected):
            raise RuntimeError(f"Wrong installed entry points for {package}")
        for ep in dist.entry_points:
            found = list(metadata.entry_points(group=ep.group, name=ep.name))
            if len(found) != 1 or found[0].value != ep.value:
                raise RuntimeError(f"Missing or ambiguous entry point: {ep.group}/{ep.name}")
            before = set(sys.modules)
            function = ep.load()
            premature = sorted(name for name in set(sys.modules) - before
                               if name.split('.')[0] in {"torch", "vllm"} or name == "alu_attn._C")
            if premature:
                raise RuntimeError(f"Premature runtime imports: {premature}")
            if not callable(function):
                raise RuntimeError(f"Non-callable entry point: {ep.value}")
            module = sys.modules[function.__module__]
            expected_path = Path(dist.locate_file(ep.module.replace('.', '/') + '.py')).resolve()
            if Path(module.__file__).resolve() != expected_path:
                raise RuntimeError(f"Entry point imported from outside the installed wheel: {ep.value}")
            loaded[(ep.group, ep.name)] = function
            print(f"PASS {package} {dist.version}: {ep.group}/{ep.name} -> {ep.value}")
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-only", action="store_true")
    parser.add_argument("--expect-platform", choices=("active", "inactive"),
                        help="also run the platform factory; may initialize GPU detection")
    args = parser.parse_args()
    loaded = check(ROOT, args.engine_only)
    if args.expect_platform:
        value = loaded[("vllm.platform_plugins", "alu_attn")]()
        expected = "alu_attn.alu_platform.ALUPlatform" if args.expect_platform == "active" else None
        if value != expected:
            raise RuntimeError(f"Unexpected platform factory result: {value!r}")
        print(f"PASS platform factory: {args.expect_platform}")
    print("General plugin registration and kernel execution were not invoked.")


if __name__ == "__main__":
    main()
