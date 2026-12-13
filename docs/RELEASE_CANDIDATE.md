# Release-candidate freeze and signed integrity review (Correction 20)

This is an offline acceptance preparation, not authorization to publish.
Do not create release tags, upload binaries, change visibility or promote
an experimental route solely because a tool returns success.

## Freeze one candidate and independently review evidence

Use a complete clean checkout of the exact intended ALU commit and tree,
the reviewed upstream vLLM commit, exact dependency plan and acquired
wheelhouse, and the final development engine/add-on versions. Rebuild
after any relevant source/metadata/ABI change, including a version bump.
Keep historical 0.13.3 and 0.9.16 assets immutable. Store all private build,
runtime, numerical, security, privacy and benchmark evidence outside the
source checkout. Record a reproducible independent build recipe, actual
compiler/SDK/Cargo/CMake inputs, clean venv installation and rollback.

Review every required gate against that same exact artifact and configuration
scope. A signature cannot make fabricated or incomplete evidence true.
Current physical numerical failures must be resolved before a reviewed-pass
disposition. No BF16 production or experimental PCIe promotion is included
in this initial FP16 candidate contract. A wider scope requires a separately
reviewed schema/qualification extension.

Prepare a private JSON envelope with schema 1, purpose
"candidate-evidence-review", source_commit, source_tree, host_commit,
engine_version, addon_version, and scope (gpu_arch "gfx1030", dtype
"float16", experimental_pcie false, host_variants sorted unique including
"stock", optionally "guard" and "lds-fp16", and matrix_sha256 identifying
the actual scope plan). Include gates, mapping each mandatory gate in
verify_release_candidate.GATES to "reviewed-pass" only after independent
review. The files object maps every role in ROLES and the selected HOST_ROLES
and HOST_RECEIPT_ROLES to an object with path (safe relative file path),
size and sha256. Every selected host wheel has its own original build
receipt; do not combine the stock, guard and LDS receipts into an
unstructured report. The scope-plan file hash must equal matrix_sha256.

Keep the actual engine/add-on and selected separate host wheels, native
build JSON, host build receipts, approved dependency plan and inventory,
closure, generated lock, wheelhouse and installed/runtime SBOMs, and all
gate evidence in an exact private bundle directory. The required roles
are defined in the verifier, not inferred from filenames. Do not publish
this private evidence envelope: a public release needs a separate sanitized
artifact-only signed manifest, source/build instructions and limitations.

## Sign and verify

Use an owner-controlled Ed25519 signing key in a separate trusted environment,
never in the repository, public CI or GPU worker. Distribute the trusted
public-key file and its SHA-256 fingerprint through an independently
authenticated channel. Record and approve the exact manifest SHA-256.
The following commands assume an existing reviewed key and complete manifest.
Do not generate or commit a production private key during CI.

```bash
openssl pkeyutl -sign -rawin -inkey "$OWNER_PRIVATE_KEY" \
  -in "$MANIFEST" -out "$NEW_SIGNATURE"

python -I scripts/verify_release_candidate.py \
  --manifest "$MANIFEST" --manifest-sha256 "$APPROVED_MANIFEST_SHA" \
  --public-key "$TRUSTED_PUBLIC_KEY" --public-key-sha256 "$APPROVED_KEY_SHA" \
  --signature "$SIGNATURE" --bundle "$PRIVATE_BUNDLE" \
  --source "$SEALED_ALU_CHECKOUT" --upstream-source "$PINNED_VLLM_SOURCE" \
  --wheelhouse "$APPROVED_WHEELHOUSE"
```

The verifier checks a real Ed25519 signature over the same bytes parsed,
exact role/path/size/hash inventory, current source commit/tree and actual
tracked file bytes, absence of extra staged source, engine/add-on wheel
contracts, native archive and build receipt, pinned host preimages and full
host wheel RECORD/metadata, each exact original host build receipt
(including builder hash, source tree, preimages, actual lock SHA-256,
Torch/Triton and ROCm 10.0.0 identity and version policy), and re-verifies actual wheelhouse bytes,
dependency closure, candidate lock and wheelhouse SBOM. It rejects missing
or pending gate dispositions, mixed/reused wheel identities, unsafe paths,
unapproved scope and changed evidence.

It does not authenticate the originating physical worker, infer native
correctness or independently adjudicate the content of every signed report.
Keep the bundle immutable, trust the review/signing environment and review
the actual physical, license, native SBOM, provenance and security reports.
The signed status is integrity/consistency verification only. There is
no tag, upload, visibility or release API call.

## Repository administration (owner review)

Before the final public release, verify actual GitHub settings, not just
workflow YAML: owner-controlled write/administration access, reviewed
main/tag rules against force updates/deletions, required verified CPU check
where supported, full-SHA action allow policy, least-privilege workflow
tokens, no private self-hosted runners, secret scanning/push protection,
private vulnerability reporting and applicable security alerts. Restrict
release signing/publishing to an explicit owner-controlled process;
never make a key or release token available to untrusted PR workflows.
The existing public historical audit is not a comprehensive privacy sign-off.

The signed candidate must use newly generated structured receipts, not the earlier unsealed or no-lock host-build records. The canonical lock passed to the builder must be identical to the signed dependency lock. A stock build uses upstream SCM, never the patched-wheel override. The initial LDS scope accepts only the FP16 requested build receipt. The historical diagnostic evidence remains useful within its original scope but is not silently promoted into a signed release.
