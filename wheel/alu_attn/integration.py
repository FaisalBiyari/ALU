# SPDX-License-Identifier: GPL-3.0-only
"""Host integration policy; importing this module needs neither torch nor vLLM."""
from functools import wraps
from importlib import metadata
from inspect import signature
import re
from threading import RLock

SUPPORTED_VLLM = "0.34.0"


def host_version():
    try:
        return metadata.version("vllm")
    except metadata.PackageNotFoundError:
        return ""


def host_supported(version):
    # Only the source-targeted release, optionally with a local build label.
    # A version match is necessary, never proof of an identical host ABI.
    return isinstance(version, str) and re.fullmatch(
        r"0\.34\.0(?:\+[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*)?", version
    ) is not None


def startup_once(fn):
    """One attempt per process/module; repeat calls never replay registration.

    A failure after registry mutation is sticky and propagates on later calls.
    Recursive invocation fails rather than observing a partly installed plugin.
    """
    lock = RLock()
    state = "new"
    result = None
    failure = None

    @wraps(fn)
    def wrapped(*args, **kwargs):
        nonlocal state, result, failure
        with lock:
            if state == "done":
                return result
            if state == "failed":
                raise RuntimeError(f"{fn.__name__} previously failed; restart process") from failure
            if state == "running":
                raise RuntimeError(f"recursive {fn.__name__} registration")
            state = "running"
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                failure = exc
                state = "failed"
                raise
            state = "done"
            return result

    return wrapped


def install_oot(registry, name, implementation):
    """Never replace an existing host or third-party owner."""
    return registry.setdefault(name, implementation) is implementation


def method_compatible(cls, name, args):
    """Private host method must accept our complete positional call."""
    try:
        signature(getattr(cls, name)).bind(*([None] * args))
        return True
    except (AttributeError, TypeError, ValueError):
        return False


def call_eligible(eligible, native, host):
    """Only pre-dispatch gate misses may delegate. No execution retry."""
    return native() if eligible else host()


def register_tensor_op(namespace, schema, impl, fake=None, dispatch_key="CUDA"):
    """Own only a fresh operator in a private fragment, including its fake.

    Return the Library, which the caller must retain. Failure before
    publication to any OOT registry must remove our own partial definitions.
    """
    import torch

    name = schema.split("(", 1)[0]
    if hasattr(getattr(torch.ops, namespace), name):
        raise RuntimeError(f"refusing to replace existing {namespace}::{name}")
    lib = torch.library.Library(namespace, "FRAGMENT")
    try:
        lib.define(schema)
        lib.impl(name, impl, dispatch_key)
        if fake is not None:
            torch.library.register_fake(f"{namespace}::{name}", fake, lib=lib)
    except Exception:
        # PyTorch exposes no public transactional registration API. This
        # isolated rollback only destroys the fragment we created.
        lib._destroy()
        raise
    return lib
