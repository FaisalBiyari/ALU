# Version and package metadata contract

ALU consists of two distributions. Their versions are independent, and the
development add-on declares the exact engine version it is built against.

| Distribution | Current development | Previous published release |
| --- | --- | --- |
| alu-attn | 0.14.0a1 | 0.13.3 |
| alu-qwen3827 | 0.10.0a1 | 0.9.16 |

The alpha versions identify the ongoing remediation and are not a statement
of runtime qualification. Both packages declare Python >=3.12,<3.13, the
target of the existing CPython 3.12 engine wheel. The supported host is
Linux x86_64 with the matching ROCm PyTorch stack and vLLM 0.34.0.
The compiled device target remains gfx1030. Runtime eligibility honors explicit
HSA overrides and ALU force controls; see [hardware compatibility](HARDWARE.md).
PyTorch is a dependency but its ROCm build must be provisioned in advance;
vLLM is not an automatically installed dependency. Other Python, GPU and
host versions have not been qualified by this metadata change.

## Sources of truth

- Engine: `wheel/alu_attn/_version.py`; setup reads it without importing
  the GPU package.
- Add-on: `addons/alu_qwen3827/_version.py`; setuptools reads its literal
  version via dynamic metadata without importing the plugin.
- Compatibility pair: the exact `alu-attn==...` requirement in the add-on
  pyproject. Update it when the engine version changes.

The compatibility alias `flash_attn.__version__` advertises the FA-2 API
feature-gate version with an ALU local suffix. It is not the ALU distribution
version, an upstream release, or proof of complete API compatibility.
`alu_attn.__version__` must continue matching the engine metadata before
and after installing the alias. The alias installer now returns the separate
compatibility module, not the engine module, and reuses that alias on repeat
calls. The existing exported functions and named submodule mappings are
preserved. Runtime behavior still requires target-stack testing.

Native component revision strings are not distribution versions. Historical
comments, previous versioned scripts and release filenames retain their
original identifiers. Versioned installers under scripts/ refer to their named release or development
version. Historical release launchers are archived and active historical names
refuse execution. See [deployment](DEPLOYMENT.md) for the matching development pair.

## Updating versions

Update the two version modules, the add-on's exact engine dependency and
the version-status tables in the README files and build documentation.
Run the metadata tests and build both wheels in the matching environment.
The source-build wrappers validate their distribution metadata, Python
constraints, dependency pair, entry points, source inventory, licenses and
RECORD hashes. Recheck with `alu_wheel_contract.py` and verify installed
entry-point discovery with `scripts/check_installed_plugins.py`.

Never reuse a published version or retag an existing release for changed
source or binaries. Keep qualification builds separate. The existing
0.13.3 tag and assets are unchanged by development version bumps.
