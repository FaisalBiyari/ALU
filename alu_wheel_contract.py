# SPDX-License-Identifier: GPL-3.0-only
"""Check ALU wheel contents and metadata against a source checkout, without importing them."""
import argparse
import ast
import base64
import configparser
import csv
from email.parser import BytesParser
import hashlib
import io
from pathlib import Path
import stat
import sys
import zipfile

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
# Isolated Python deliberately excludes the script directory. Only restore
# this trusted source directory for direct CLI execution, never cwd.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from alu_build_manifest import expected_native_members, verify_native_members

ROOT = Path(__file__).resolve().parent
PYTHON = ">=3.12,<3.13"
ENGINE_SUFFIX = ".cpython-312-x86_64-linux-gnu.so"
ENTRY_POINTS = {
    "engine": {
        "vllm.platform_plugins": {"alu_attn": "alu_attn.platform:platform_qualname"},
        "vllm.general_plugins": {"alu_attn": "alu_attn.plugin:register_alu_plugins"},
    },
    "addon": {
        "vllm.general_plugins": {"alu_qwen3827": "alu_qwen3827.plugin:register_addon_plugins"},
    },
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def package_info(root, kind):
    root = Path(root)
    if kind == "engine":
        package, source = "alu_attn", root / "wheel/alu_attn"
        files = source.rglob("*.py")
        licenses = {p: root / p for p in ("LICENSE", "NOTICE", "LICENSES/Apache-2.0.txt", "LICENSES/vLLM-Apache-2.0.txt", "LICENSES/flash-linear-attention-MIT.txt")}
        tag = "cp312-cp312-linux_x86_64"
    elif kind == "addon":
        package, source = "alu_qwen3827", root / "addons/alu_qwen3827"
        files = source.glob("*.py")
        licenses = {"LICENSE": source / "LICENSE"}
        tag = "py3-none-any"
    else:
        raise ValueError("Unknown wheel kind")
    sources = {f"{package}/{p.relative_to(source).as_posix()}": p for p in files}
    require(all(p.is_file() and not p.is_symlink() for p in sources.values()), "Invalid source file")
    require(f"{package}/__init__.py" in sources, "Missing package source")
    return package, source, sources, licenses, tag


def version_at(source):
    module = ast.parse((source / "_version.py").read_text(encoding="utf-8"))
    values = [ast.literal_eval(node.value) for node in module.body if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)]
    require(len(values) == 1 and isinstance(values[0], str), "Missing literal package version")
    return values[0]


def check_record(archive, names, record):
    rows = {}
    for row in csv.reader(io.StringIO(archive.read(record).decode("utf-8"), newline="")):
        require(len(row) == 3 and row[0] not in rows, "Malformed or duplicate RECORD row")
        rows[row[0]] = row[1:]
    require(set(rows) == names, "RECORD does not cover exactly the wheel files")
    require(rows[record] == ["", ""], "RECORD must not hash itself")
    for name in sorted(names - {record}):
        digest = hashlib.sha256()
        size = 0
        with archive.open(name) as member:
            for chunk in iter(lambda: member.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
        encoded = "sha256=" + base64.urlsafe_b64encode(digest.digest()).decode().rstrip("=")
        require(rows[name] == [encoded, str(size)], f"RECORD mismatch: {name}")


def verify_wheel(path, root, kind):
    """Strict contract for ALU's own source builds, not arbitrary third-party wheels."""
    path = Path(path)
    package, source, sources, licenses, tag = package_info(root, kind)
    version = version_at(source)
    prefix = f"{package}-{version}.dist-info/"
    require(path.name == f"{package}-{version}-{tag}.whl", "Unexpected wheel filename/tag/version")
    native = expected_native_members(ENGINE_SUFFIX) if kind == "engine" else set()
    mandatory = {prefix + p for p in ("METADATA", "WHEEL", "RECORD", "entry_points.txt")}
    license_members = {prefix + "licenses/" + p: f for p, f in licenses.items()}
    expected = set(sources) | native | mandatory | set(license_members)
    optional = {prefix + p for p in ("top_level.txt", "zip-safe", "not-zip-safe")}
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        names = {i.filename for i in entries}
        require(len(names) == len(entries), "Duplicate ZIP members")
        for info in entries:
            name = info.filename
            require(not name.startswith("/") and "\\" not in name and
                    all(part not in ("", ".", "..") for part in name.rstrip("/").split("/")) and
                    not stat.S_ISLNK(info.external_attr >> 16), "Unsafe ZIP path or symlink")
            require(not info.is_dir() or any(n.startswith(name) and n != name for n in expected),
                    "Unexpected directory member")
        names = {i.filename for i in entries if not i.is_dir()}
        require(expected <= names and names <= expected | optional,
                f"Wheel inventory mismatch: missing={sorted(expected - names)}, unexpected={sorted(names - expected - optional)}")
        check_record(archive, names, prefix + "RECORD")
        for name, file in {**sources, **license_members}.items():
            require(archive.read(name) == file.read_bytes(), f"Source/license drift: {name}")
        metadata = BytesParser().parsebytes(archive.read(prefix + "METADATA"))
        require(canonicalize_name(metadata.get("Name", "")) == canonicalize_name(package), "Wrong distribution name")
        require(metadata.get_all("Version") == [version], "Wrong distribution version")
        require(SpecifierSet(metadata.get("Requires-Python", "")) == SpecifierSet(PYTHON), "Wrong Python requirement")
        require((metadata.get("License-Expression") or metadata.get("License")) == "GPL-3.0-only", "Wrong license metadata")
        require(set(metadata.get_all("License-File", [])) == set(licenses), "Wrong License-File metadata")
        requirements = list(map(Requirement, metadata.get_all("Requires-Dist", [])))
        wanted = [Requirement("torch")]
        if kind == "addon":
            wanted.append(Requirement("alu-attn==" + version_at(Path(root) / "wheel/alu_attn")))
        require(len(requirements) == len(wanted) and set(requirements) == set(wanted), "Wrong dependency metadata")
        wheel = BytesParser().parsebytes(archive.read(prefix + "WHEEL"))
        require(wheel.get_all("Tag") == [tag], "Wrong WHEEL tag")
        require(wheel.get_all("Root-Is-Purelib") == ["false" if kind == "engine" else "true"], "Wrong wheel purity")
        config = configparser.ConfigParser(interpolation=None, strict=True)
        config.optionxform = str
        config.read_string(archive.read(prefix + "entry_points.txt").decode("utf-8"))
        require(not config.defaults() and {s: dict(config[s]) for s in config.sections()} == ENTRY_POINTS[kind], "Wrong entry points")
        for group in ENTRY_POINTS[kind].values():
            for target in group.values():
                mod, function = target.split(":")
                module = ast.parse(archive.read(mod.replace(".", "/") + ".py"))
                require(any(isinstance(n, ast.FunctionDef) and n.name == function for n in module.body),
                        f"Missing entry-point function: {target}")
        if prefix + "top_level.txt" in names:
            require(archive.read(prefix + "top_level.txt").decode().split() == [package], "Wrong top-level package")
    if kind == "engine":
        verify_native_members(path, ENGINE_SUFFIX)
    return {"python_files": len(sources), "native_libraries": len(native), "entry_points": sum(map(len, ENTRY_POINTS[kind].values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("engine", "addon"))
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = verify_wheel(args.wheel, args.root, args.kind)
    print("PASS wheel contract:", result)


if __name__ == "__main__":
    main()
