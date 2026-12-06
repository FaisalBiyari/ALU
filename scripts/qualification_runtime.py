# SPDX-License-Identifier: GPL-3.0-only
"""Private qualification lifecycle helpers; never terminate unrelated processes."""
import json
import os
from pathlib import Path
import signal
import subprocess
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
        comparisons = report["comparisons"]
        failed = [c for c in comparisons if c.get("passed") is not True]
        return (bool(failed) and all(c.get("passed") is False
                    and type(c.get("outside_tolerance")) is int and c["outside_tolerance"] > 0
                    and all(type(c.get(k)) is int and c[k] == 0 for k in
                            ("actual_nonfinite", "reference_nonfinite"))
                    for c in failed)
                and all(c.get("passed") is True for c in report["checks"]))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
