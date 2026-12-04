# SPDX-License-Identifier: GPL-3.0-or-later
# alu_attn.triton_winners — rev-C: wheel-first static Triton winners for the
# gfx1030 GDN chunked-prefill kernels.
#
# WHY the wheel supplies this: stock vLLM's VLLM_TRITON_FORCE_FIRST_CONFIG
# installs a first-VALID-config Autotuner.run with NO winner table. The reference
# tree adds a 6-kernel static-winner table inside that same host file. The
# wheel achieves the same outcome wheel-first: it installs its OWN
# Autotuner.run at the SAME sanctioned control point vLLM itself uses
# (triton.runtime.autotuner.Autotuner.run — stock's install() replaces exactly
# this), from the general_plugins EP (after `import vllm`), so the wheel's
# install is the final word (WHEEL ALWAYS PRECEDES the host tree).
#
# SEMANTICS — a strict superset of stock force-first, not a change to it:
#   * first-VALID config per (autotuner, key_vals): identical determinism to
#     VLLM_TRITON_FORCE_FIRST_CONFIG=1 (which the wheel already sets).
#   * EXCEPT: if the kernel name is in the static-winner table AND exactly one
#     config in the list signature-matches (kwargs + num_warps + num_stages),
#     that config is tried FIRST. Mismatch (0 or >1 matches) -> loud WARNING
#     + stock first-valid order preserved. Never a wrong config, never silent.
#   * The 6 winner entries are reference-stack MEASURED tuning data (their
#     gfx1030 GDN prefill campaign) — data, not code. The mechanism below is
#     original and strictly simpler (no cross-process cache, no pre_hook
#     divergence path beyond stock's own).
#
# TRACING: a module-attribute patch (Autotuner.run), the exact same
# side-effect class as stock's own install() which runs at `import vllm`.
# The replacement only executes at Triton kernel-launch/autotune time — never
# inside a traced torch path -> mode:3-safe (same discipline as the norm op:
# nothing here runs during tracing).
from __future__ import annotations

import logging
import os

_logger = logging.getLogger("alu_attn.triton_winners")

_installed = False

# BEGIN gfx1030 GDN static winners — reference-stack MEASURED values (vLLM 0.30
# Module 04). Matched by CONFIG IDENTITY (kwargs+warps+stages), never by list
# index: vLLM 0.31 may carry multiple same-name kernels with differently sized
# config lists.
_GFX1030_GDN_STATIC_WINNERS: dict[str, dict[str, object]] = {
    "chunk_local_cumsum_scalar_kernel": {
        "kwargs": {}, "num_warps": 1, "num_stages": 3,
    },
    "chunk_scaled_dot_kkt_fwd_kernel": {
        "kwargs": {"BK": 32}, "num_warps": 4, "num_stages": 4,
    },
    "merge_16x16_to_64x64_inverse_kernel": {
        "kwargs": {}, "num_warps": 2, "num_stages": 4,
    },
    "recompute_w_u_fwd_kernel": {
        "kwargs": {}, "num_warps": 8, "num_stages": 2,
    },
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64": {
        "kwargs": {"BV": 32}, "num_warps": 4, "num_stages": 2,
    },
    "chunk_fwd_kernel_o": {
        "kwargs": {"BK": 32, "BV": 64}, "num_warps": 8, "num_stages": 2,
    },
}


def _winner_idx(kernel_name: str, configs):
    """Return (preferred_index_or_None, n_matches) by config identity."""
    spec = _GFX1030_GDN_STATIC_WINNERS.get(kernel_name)
    if spec is None:
        return None, 0
    exp_kw, exp_w, exp_s = spec["kwargs"], spec["num_warps"], spec["num_stages"]
    matches = [
        i for i, c in enumerate(configs)
        if dict(getattr(c, "kwargs", {})) == exp_kw
        and getattr(c, "num_warps", None) == exp_w
        and getattr(c, "num_stages", None) == exp_s
    ]
    if len(matches) == 1:
        return matches[0], len(matches)
    return None, len(matches)


def install_winners() -> bool:
    """Install the wheel's Autotuner.run (first-valid + static winners).

    Idempotent. Loud on every outcome. Returns True iff the wheel's run is
    now the active Autotuner.run.
    """
    global _installed
    if _installed:
        return True
    try:
        from alu_attn.platform import resolve_capability
        if not resolve_capability().get("TRITON_PIN", {}).get("enabled"):
            print("[alu-attn] TRITON_PIN part OFF (ALU_DISABLE%s) -> stock "
                  "Triton autotune behavior." % (
                      "/ALU_DISABLE_TRITON_PIN"
                      if os.environ.get("ALU_DISABLE_TRITON_PIN")
                      else ""), flush=True)
            return False
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] TRITON_PIN winners: capability check failed (%r) "
              "-> stock Triton behavior." % (e,), flush=True)
        return False
    try:
        import importlib
        autotuner_mod = importlib.import_module("triton.runtime.autotuner")
        Autotuner = autotuner_mod.Autotuner
        from triton.compiler.errors import CompileTimeAssertionFailure
        from triton.runtime.errors import OutOfResources, PTXASError
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] TRITON_PIN winners: triton autotuner unavailable "
              "(%r) -> stock Triton behavior." % (e,), flush=True)
        return False

    _invalid = (OutOfResources, CompileTimeAssertionFailure, PTXASError)
    picked: dict = {}
    seen_winners: set = set()
    # Engagement logging uses print (the wheel's established loud pattern):
    # this code runs at first real GDN prefill (runtime, never traced —
    # prefill is outside FULL_DECODE_ONLY capture), so a plain print is safe.
    # (Logger names outside the vllm.* namespace are invisible under
    # vllm.serve; a vllm.-namespaced logger would work but print is simpler.)

    def _run(self, *args, **kwargs):
        if not self.configs:
            return self.fn(*args, **kwargs)
        key_vals = tuple(kwargs[n] for n in self.keys if n in kwargs)
        cache_key = (id(self), key_vals)
        kernel_name = getattr(self.base_fn, "__name__", repr(self.fn))
        if cache_key in picked:
            candidates = [picked[cache_key]]
        else:
            candidates = list(range(len(self.configs)))
            widx, nmatch = _winner_idx(kernel_name, self.configs)
            if widx is not None:
                candidates = [widx] + [i for i in candidates if i != widx]
                if kernel_name not in seen_winners:
                    seen_winners.add(kernel_name)
                    print("[alu-attn] TRITON winner (wheel) kernel=%s idx=%d %s"
                          % (kernel_name, widx, self.configs[widx]),
                          flush=True)
            elif kernel_name in _GFX1030_GDN_STATIC_WINNERS:
                if kernel_name not in seen_winners:
                    seen_winners.add(kernel_name)
                    print("[alu-attn] TRITON WARNING: winner table MISMATCH "
                          "kernel=%s (signature matches=%d) -> stock "
                          "first-valid order (no wrong config)."
                          % (kernel_name, nmatch), flush=True)
        last: Exception | None = None
        for idx in candidates:
            cfg = self.configs[idx]
            if cfg.pre_hook is not None:
                full_nargs = {
                    **dict(zip(self.arg_names, args)),
                    **kwargs,
                    **cfg.all_kwargs(),
                }
                cfg.pre_hook(full_nargs)
            launch = getattr(self.fn, "run", self.fn)
            try:
                result = launch(*args, **kwargs, **cfg.all_kwargs())
            except _invalid as e:  # noqa: PERF203
                last = e
                continue
            if cache_key not in picked:
                picked[cache_key] = idx
                self.best_config = cfg
            return result
        raise RuntimeError(
            "No valid config for kernel %s key=%s" % (kernel_name, key_vals)
        ) from last

    Autotuner.run = _run
    _installed = True
    print("[alu-attn] TRITON_PIN winners installed [source: wheel] — "
          "first-valid + %d static GDN prefill winners "
          "(reference-stack-measured, config-identity matched)."
          % len(_GFX1030_GDN_STATIC_WINNERS), flush=True)
    return True
