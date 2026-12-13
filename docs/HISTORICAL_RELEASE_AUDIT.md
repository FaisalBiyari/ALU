# Public history and historical release inventory

The archived 0.13.3 release inventory in
`ci/historical-release-inventory.json` was observed via authenticated
GitHub release/ref metadata before the audit. It binds the release ID,
tag commit, each asset ID, filename, size and SHA-256. It is a recorded
observation, not an owner signature, binary provenance or release approval.

The separate **Public history and historical assets** hosted workflow is
read-only, uses no personal credentials, and runs only from main changes
to its own audit inputs or manual dispatch. It clones the public repository
as a mirror, compares every server-advertised ref with the mirror, checks
Git object integrity, independently downloads and hashes the seven assets,
runs the redacted privacy scanner and inspects wheel RECORD, metadata,
license-file presence, complete-package wheel copies and archived script
identity. It rechecks refs and release metadata before reporting.

Only aggregate counts are printed. No raw findings, file contents, private
terms, downloaded assets or reports are uploaded to Actions. Nothing
from the historical repository or archives is executed. A nonzero result
indicates findings or incomplete coverage, not authorization to rewrite
history or delete assets. Inspect details privately using the existing
[privacy gate](PRIVACY_AUDIT.md) and independently reviewed evidence.
The hosted scan is limited to public advertised refs, selected regexes and
supported archive formats. Hidden/unreachable objects, private term checks,
issues, PR discussions, old workflow logs, signatures, binary authorship
and corresponding-source compliance are separate gates. Merely having a
license file does not establish its completeness or legal compliance.

This workflow does not publish a release or change visibility. It does not
attach a self-hosted runner or exercise GPU hardware. For a private repo,
use a separately authorized private mirror instead; do not add a personal
token to the public audit workflow.

## Review classification

The aggregate report separates rule matches by selected rule and by current
main tree, history/other refs, ref names and historical asset payloads. The
current tree classification includes all reachable tree/blob objects in the
approved main snapshot, including shared historical blobs. Each record is
one scanner location/rule combination, not a count of unique secrets.
A credential-like rule match can be a synthetic fixture, public documentation,
or an actual credential; no match is automatically dismissed. Resolve actual
credential exposure urgently by revocation/rotation; assess owner-approved
public identity and infrastructure information separately. Never paste raw
findings in public logs or automatically rewrite historical refs.
