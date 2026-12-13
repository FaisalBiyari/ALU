# Public-release privacy gate

Run this check before making a private repository public or distributing a new
release. A clean working tree alone does not clear deleted files, old commits,
tags, compiled libraries or downloadable archives.

## Prepare a complete local audit

Use an authenticated Git client and a fresh mirror of the repository, outside
the working checkout. Fetch all branches, tags and relevant pull-request refs
that the server exposes. Do not use a shallow or filtered clone. Download the
assets for each release separately into a private directory. Verify the asset
count against the release inventory.

From a checkout that contains the scanner, run:

```bash
python3 scripts/check_public_release_privacy.py --repo /path/to/mirror.git --history-only
python3 scripts/check_public_release_privacy.py --repo /path/to/mirror.git \
    --assets /path/to/release-assets --expected-assets NUMBER_OF_ASSETS \
    --asset-manifest /path/to/independently-approved-asset-manifest.json
```

Replace the example paths and count. Repeat the asset check for each release.
Obtain the asset inventory independently from authenticated release metadata
or a trusted signed release manifest, before downloading the payloads.
Use the exact JSON schema below, with one entry for every downloadable
asset (the example digest is a placeholder, not approved evidence):

```json
{"schema":1,"assets":[{"name":"example.whl","size":123,"sha256":"0000000000000000000000000000000000000000000000000000000000000000"}]}
```

Do not manufacture the approved hashes by hashing the same untrusted local
downloads. If the release metadata does not supply a digest, establish
trusted provenance separately; a count-only scan is incomplete (exit 2).
The scanner compares exact names, sizes and SHA-256 values, detects duplicate
or unsafe names in the manifest, and still screens all accessible files
for review findings. Keep the manifest private until approved for release.
The audit must use the exact repository root, not a subdirectory. Inherited
Git repository/object-store overrides are removed; shallow, promisor,
grafted or alternate-object-store history is marked incomplete. A changed
ref inventory during the scan also invalidates the result.
Optionally pass `--private-terms /path/to/private-terms.txt` to check exact
internal hostnames, paths, usernames or other private literals. Keep this file
outside the repository. Each nonblank, non-comment line must contain at least four
bytes; shorter terms mark the scan incomplete. Matching is case-sensitive. Audit reports must also stay private.

## Interpret the results

The standard-library scanner reads reachable Git object bytes (including commit
and tag metadata), ref names, tree filenames, supplied assets and ZIP members, including
nested wheels. It does not execute artifacts or extract files onto disk.
It prints object IDs, asset hashes, ref/member/entry ordinals, rule names and
counts, never matched values or filenames. For a Git blob finding, use
`git log --all --find-object=OBJECT_ID` locally to identify its history.
An asset SHA-256 can be matched with a local checksum; archive member ordinals
are one-based and follow archive order.

- Exit 0: no selected rules matched within the requested scope.
- Exit 1: one or more review findings; review them locally.
- Exit 2: incomplete coverage, including missing objects, size limits,
  shallow clones, unsupported archive formats, corrupt ZIPs, Git LFS
  pointers or submodules. Resolve every gap before release.

The default object/member size limit is 128 MiB (`--max-mib` can raise it).
ZIP depth, cumulative nested member count and uncompressed-size budgets
prevent uncontrolled expansion. Raw binary matching detects recognizable byte strings; it does
not disassemble code, recover obfuscated/encoded secrets or clear all
compressed binary sections. Regular expressions can have false positives and
false negatives. This scanner supplements, not replaces, a maintained
secret-scanning tool and manual inspection.

## Test the scanner

Run the standard-library integration tests using synthetic Git repositories and
archives (no GPU, external package, or real credential is needed):

```bash
python3 -m unittest discover -s tests -p 'test_public_release_privacy.py' -v
```

The tests cover clean history, deleted historical files, private ref names,
nested ZIP/wheel archives, incomplete asset inventories, shallow clones,
short private terms, and redacted output.

## Release decisions

- Review personal commit/tag email metadata and old infrastructure references.
  Confirm what the owner intentionally wants to publish.
- Revoke or rotate any actual exposed credential immediately, even if a later
  commit removed it. Removing a file does not invalidate a credential.
- Audit all downloadable assets, releases, issue/PR discussions, workflow
  logs, LFS objects and any submodules separately. Unreachable objects,
  cached server copies and undisclosed remote refs are outside a local
  reachable-object scan.
- If history must be sanitized, obtain explicit approval and retain a private
  backup first. Coordinate all refs, tags, releases and cached PR copies.
  A clean public repository from a verified snapshot is an alternative,
  provided applicable upstream licensing and attribution are preserved.
- Never change visibility solely because a regex scan returned zero findings.

For future changes, use GitHub's noreply commit address where appropriate,
avoid hardcoded site-specific values, and keep credentials and private audit
reports untracked. Enable the applicable repository secret-scanning and
push-protection settings where available. Inspect rebuilt binaries and wheels
before publishing them.
