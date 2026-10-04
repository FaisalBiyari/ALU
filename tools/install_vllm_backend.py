#!/usr/bin/env python3
"""Install the ALU adapter into an explicitly selected vLLM 0.30 source tree.

Never imports vLLM or changes the venv. Checks the source-level API, backs up files,
and adds only the ALU backend registry entry. Native ALU compilation is separate.
The old custom backend/payload is not removed automatically.
"""
import argparse
import ast
import datetime
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = args.vllm_root.resolve()
    source = Path(__file__).resolve().parents[1] / "integrations/vllm/alu_attn.py"
    directory = root / "vllm/v1/attention/backends"
    registry = directory / "registry.py"
    triton = directory / "triton_attn.py"
    if not registry.is_file() or not triton.is_file():
        raise SystemExit("ERROR: target is not a supported vLLM source tree")
    tree = ast.parse(triton.read_text())
    impl = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TritonAttentionImpl"), None)
    if impl is None:
        raise SystemExit("ERROR: TritonAttentionImpl was not found")
    methods = {n.name: n for n in impl.body if isinstance(n, ast.FunctionDef)}
    expected = ["self", "layer", "query", "key", "value", "kv_cache", "attn_metadata",
                "output", "output_scale", "output_block_scale"]
    if "forward" not in methods or [a.arg for a in methods["forward"].args.args] != expected:
        raise SystemExit("ERROR: Triton forward contract differs from vLLM 0.30")
    if "do_kv_cache_update" not in methods:
        raise SystemExit("ERROR: separate Triton KV-cache update contract is required")
    text = registry.read_text()
    anchor = '    TRITON_ATTN = "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend"'
    entry = '    ALU = "vllm.v1.attention.backends.alu_attn.AluAttentionBackend"'
    if entry not in text:
        registry_ast = ast.parse(text)
        for node in ast.walk(registry_ast):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == "ALU":
                raise SystemExit("ERROR: registry contains a conflicting ALU entry")
        if text.count(anchor) != 1:
            raise SystemExit("ERROR: expected exactly one Triton registry anchor")
        text = text.replace(anchor, anchor + "\n" + entry)
    ast.parse(text)
    ast.parse(source.read_text())
    print("Source contract checks passed (not an import or HIP execution test).")
    if args.check_only:
        return
    target = directory / "alu_attn.py"
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    for file in (registry, target):
        if file.exists():
            shutil.copy2(file, file.with_name(file.name + f".before-alu-{stamp}"))
    shutil.copy2(source, target)
    registry.write_text(text)
    print(f"Installed: {target}")
    print("Select --attention-backend ALU. Validate before production use.")


if __name__ == "__main__":
    main()
