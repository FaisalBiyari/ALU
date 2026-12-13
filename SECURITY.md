# Security policy

ALU is development software. No current release is certified for all
workloads or environments; consult [release readiness](docs/RELEASE_READINESS.md).
Historical 0.13.3 assets are not covered by the new deployment hardening.
Do not assume the absence of reported vulnerabilities means a version is safe.

## Reporting a suspected vulnerability

Use GitHub private vulnerability reporting for this repository if it is
enabled and available, or arrange a private channel with the repository
owner. Do not post credentials, exploitable details, private hostnames,
model contents, internal network addresses, full environment dumps or raw
qualification logs in a public issue or pull request.

Supply a minimal sanitized description, exact source revision and affected
package versions, expected/observed behavior, impact and a safe reproduction
using synthetic inputs. For a sensitive reproduction, agree on private
transfer before sharing it. Do not run tests against systems or GPU groups
you do not own or have explicit permission to use. No response-time promise,
bounty or support guarantee is made here.

## Deployment boundaries

Use only reviewed local source/wheels and independently approved digests.
Use a fresh non-root venv, SafeTensors and a local authenticated loopback
server by default. Network access requires explicit authorization and
additional controls. Offline package-manager flags are not an OS sandbox.
Never attach a persistent private GPU runner or production credentials to
public repository workflows. Treat force/HSA override as a compatibility
request, not a security or correctness bypass.

Follow [deployment](docs/DEPLOYMENT.md), [hardware](docs/HARDWARE.md),
[CI](docs/CI.md) and [privacy audit](docs/PRIVACY_AUDIT.md). Stop an unsafe or
numerically failing candidate rather than weaken its checks.
