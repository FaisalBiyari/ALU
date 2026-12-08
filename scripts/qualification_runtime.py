# SPDX-License-Identifier: GPL-3.0-only
"""Private qualification lifecycle helpers; never terminate unrelated processes."""
from contextlib import contextmanager
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import tempfile
import time


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def private_caches(env, directory):
    local = dict(env)
    for key, leaf in (("TMPDIR", "tmp"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("TRITON_CACHE_DIR", "triton"), ("VLLM_CACHE_ROOT", "vllm"),
                      ("HF_HOME", "hf"), ("XDG_CACHE_HOME", "xdg")):
        path = Path(directory) / leaf
        path.mkdir(mode=0o700)
        local[key] = str(path)
    return local


@contextmanager
def short_ipc(env, directory, *, outcome=None):
    """Use a real short, private Linux IPC root, independent of evidence depth.

    vLLM 0.34's VLLM_RPC_BASE_PATH appends a UUID; other rendezvous use
    tempfile.gettempdir(). Never depend on an inherited TMPDIR or symlink.
    Callers must finish their owned process group and verify KFD idleness
    before a normal exit. Preserve nonempty or failed scratch directories
    for inspection, rather than recursively deleting potential live files.
    """
    directory = Path(directory)
    record = directory / "ipc.json"
    if record.exists():
        raise FileExistsError(record)
    root = Path(tempfile.mkdtemp(prefix="alu-ipc-", dir="/tmp")).resolve(strict=True)
    info = {"path": str(root), "status": "allocated; cleanup not verified"}
    try:
        mode = root.stat()
        if (mode.st_uid != os.geteuid() or stat.S_IMODE(mode.st_mode) != 0o700
                or len(os.fsencode(root)) > 48):
            raise RuntimeError("short owner-only IPC directory unavailable")
        save_json(record, info)
        local = dict(env, TMPDIR=str(root), VLLM_RPC_BASE_PATH=str(root))
        yield local
    except BaseException:
        info["status"] = "retained-on-failure; inspect after verified worker reset"
        raise
    else:
        # A worker may report nonzero normally so its caller can classify the
        # original exit code. Retain its scratch exactly as for exceptions.
        if outcome is not None and (outcome.get("worker_exit_code") or outcome.get("qualification_failed")):
            info["status"] = "retained-on-failure; inspect after verified worker reset"
            return
        try:
            root.rmdir()
        except FileNotFoundError:
            info["status"] = "already-removed"
        except OSError as exc:
            # No recursive cleanup, no signals, and no reuse of old paths.
            info["status"] = "retained; scratch not empty or unavailable"
            info["cleanup_errno"] = exc.errno
        else:
            info["status"] = "removed-empty-after-clean-exit"
    finally:
        if outcome is not None:
            info.update(outcome)
        save_json(record, info)


def port_available(port, *, timeout=5):
    """Probe loopback availability without treating TIME_WAIT as a listener.

    SO_REUSEADDR permits reuse after a compatible listener's TIME_WAIT.
    A bounded EADDRINUSE retry covers non-reusable prior sockets. Never use
    SO_REUSEPORT, connect to an unknown server, or kill port owners.
    This is a probe, not a reservation across exec; isolated host required.
    """
    if not 1 <= port <= 65535 or not 0 <= timeout <= 150:
        raise ValueError("invalid port probe bounds")
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
                sock.listen(1)
            return
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"loopback port {port} remains unavailable; inspect listener/TIME_WAIT "
                    "and reset the isolated worker if necessary") from exc
            time.sleep(min(.25, remaining))


def log_evidence(path, *, sealed):
    """Inventory a retained log. Hash only after owned workers have stopped."""
    path = Path(path)
    result = {"path": path.name, "status": "not-created"}
    if path.is_file():
        result.update(status="retained" if sealed else "retained-unsealed",
                      bytes=path.stat().st_size)
        if sealed:
            with path.open("rb") as stream:
                result["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def group_exists(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True  # Permission errors deliberately propagate.


def wait_group(proc, timeout):
    deadline = time.monotonic() + timeout
    while True:
        proc.poll()  # reap the direct child, if exited
        if not group_exists(proc.pid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(.1)


def stop_group(proc, grace=15):
    """Signal ONLY the session/group we created; require verified disappearance."""
    for sig, delay in ((signal.SIGTERM, grace), (signal.SIGKILL, 10)):
        if group_exists(proc.pid):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        if wait_group(proc, delay):
            proc.wait(timeout=1)
            return
    raise RuntimeError("qualification process group still exists; reset worker")


def run_logged(argv, *, env, log, timeout):
    """Return exit status only if the entire process group has exited."""
    with Path(log).open("x", encoding="utf-8") as stream:
        proc = subprocess.Popen(argv, cwd="/", env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = proc.wait(timeout=timeout)
            if not wait_group(proc, 3):
                raise RuntimeError("worker exited with surviving group members")
            return status
        except BaseException:
            stop_group(proc)
            raise


def require_idle(*, timeout=30, root=Path("/sys/class/kfd/kfd/proc")):
    """Conservative whole-host KFD client check, not proof of GPU/IPC health.

    Requires the isolated host/VM to expose readable KFD process sysfs.
    Never interprets unavailable telemetry as an idle GPU; never kills clients.
    """
    deadline = time.monotonic() + timeout
    while True:
        if not root.is_dir():
            raise RuntimeError("KFD process inventory unavailable; cannot establish idle host")
        clients = [p.name for p in root.iterdir() if p.name.isdecimal()]
        if not clients:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("GPU clients remain; stop and reset isolated worker")
        time.sleep(.25)


def run_qualified_worker(argv, *, env, directory, log, timeout):
    """Short IPC, exclusive GPU worker and retained logs, even on failure."""
    require_idle()
    outcome = {"worker_exit_code": None, "idle_after": "not-checked"}
    with short_ipc(env, directory, outcome=outcome) as local:
        try:
            status = run_logged(argv, env=local, log=log, timeout=timeout)
            outcome["worker_exit_code"] = status
        except BaseException as exc:
            outcome["worker_error"] = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            # Preserve both failure axes even if post-run idleness also fails.
            try:
                require_idle()
                outcome["idle_after"] = "passed"
            except BaseException as exc:
                outcome["idle_after"] = "failed"
                outcome["idle_error"] = type(exc).__name__ + ": " + str(exc)
                raise
            finally:
                outcome["log"] = log_evidence(log,
                    sealed=outcome["worker_exit_code"] is not None
                    and outcome["idle_after"] == "passed")
        return status


def recoverable_numerical_failure(path, case, device, status):
    """Only a finite tolerance miss from the intended worker permits continuation."""
    if status != 1:
        return False
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        if (report.get("schema") != 1 or report.get("case") != case
                or type(report.get("device")) is not int or report["device"] != device
                or report.get("seed") != 160034 or report.get("status") != "failed"
                or not str(report.get("error", "")).startswith("AssertionError:")):
            return False
        comparisons, checks = report["comparisons"], report["checks"]
        if not isinstance(comparisons, list) or not comparisons or not isinstance(checks, list):
            return False
        labels = [c["label"] for c in comparisons + checks]
        if (not all(isinstance(label, str) and label for label in labels)
                or len(labels) != len(set(labels))):
            return False
        # The worker stops at its first failed comparison. Require the same
        # finite, dtype/shape-correct evidence as a successful comparison,
        # except for exactly one final tolerance failure.
        for i, c in enumerate(comparisons):
            final = i == len(comparisons) - 1
            if (c.get("passed") is not (not final)
                    or not isinstance(c.get("dtype"), str)
                    or c["dtype"] != c.get("expected_dtype")
                    or not isinstance(c.get("shape"), list) or not c["shape"]
                    or not all(type(n) is int and n > 0 for n in c["shape"])
                    or not all(type(c.get(k)) in (int, float) and math.isfinite(c[k]) and c[k] >= 0
                               for k in ("atol", "rtol", "max_abs", "max_rel_floor_1e-12"))
                    or not all(type(c.get(k)) is int and c[k] == 0
                               for k in ("actual_nonfinite", "reference_nonfinite"))
                    or type(c.get("outside_tolerance")) is not int
                    or (not 0 < c["outside_tolerance"] <= math.prod(c["shape"]) if final
                        else c["outside_tolerance"] != 0)):
                return False
        return all(c.get("passed") is True for c in checks)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
