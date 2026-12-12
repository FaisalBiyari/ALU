# SPDX-License-Identifier: GPL-3.0-only
"""Bounded, unambiguous private JSON evidence; no GPU or package imports."""
import hashlib
import json
import math
import os
import re
import stat

from model_numerics import require

MAX_CONTROL_BYTES = 4 * 1024**2
SHA256 = re.compile(r"[0-9a-f]{64}")
NAME = re.compile(r"[a-zA-Z0-9_-]+")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON object key")
        result[key] = value
    return result


def finite_float(value):
    number = float(value)
    require(math.isfinite(number), "nonfinite JSON number")
    return number


def reject_constant(value):
    raise ValueError("nonfinite JSON constant")


def read_evidence_json(path, limit, *, sha256=None, label="capture"):
    """Read one regular file, hash and parse exactly those same bounded bytes.

    O_NOFOLLOW rejects a final-component symlink; O_NONBLOCK avoids waiting
    on a FIFO before fstat. The operator must still use a private evidence
    directory and independently approve the digest. No authentication of
    the originating GPU worker is implied by a hash alone.
    """
    require(type(limit) is int and limit > 0, "invalid evidence size bound")
    if sha256 is not None:
        require(isinstance(sha256, str) and SHA256.fullmatch(sha256),
                label + " SHA-256 mismatch")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError("missing or redirected " + label + " file") from exc
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode), "nonregular " + label + " file")
        require(info.st_size <= limit, label + " file exceeds diagnostic bound")
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, label + " file exceeds diagnostic bound")
    if sha256 is not None:
        require(hashlib.sha256(raw).hexdigest() == sha256,
                label + " SHA-256 mismatch")
    return json.loads(raw, object_pairs_hook=unique_object, parse_float=finite_float,
                      parse_constant=reject_constant)


def validate_target_metadata(prompts, targets, source, arms, *, vocab=None):
    """Validate the historical targeted-prefix schema without changing gates."""
    require(isinstance(targets, dict), "invalid targeted prefix metadata")
    if source is None:
        require(not targets, "targeted prefixes require source provenance")
        return
    required = {"commit","matrix_sha256","plan_sha256","cell","reference_arm",
                "active_arm","reference_sha256","active_sha256","self_concurrent"}
    require(isinstance(source, dict) and set(source) == required
            and isinstance(source["commit"], str)
            and re.fullmatch(r"[0-9a-f]{40}", source["commit"])
            and all(isinstance(source[k], str) and SHA256.fullmatch(source[k])
                    for k in ("matrix_sha256","plan_sha256","reference_sha256","active_sha256"))
            and isinstance(source["cell"], str) and NAME.fullmatch(source["cell"])
            and all(isinstance(source[k], str) and source[k] in arms
                    for k in ("reference_arm","active_arm"))
            and type(source["self_concurrent"]) is bool
            and (source["reference_arm"] == source["active_arm"]) == source["self_concurrent"]
            and (not source["self_concurrent"] or
                 source["reference_sha256"] == source["active_sha256"]),
            "invalid targeted prefix source provenance")
    require(isinstance(prompts, dict) and bool(prompts) and set(targets) == set(prompts),
            "missing targeted prefix provenance")
    fields = {"source_request","candidate_request","position","token_id",
              "reference_logprob","candidate_logprob","abs_delta_nats"}
    for name, target in targets.items():
        require(isinstance(target, dict) and set(target) == fields
                and type(target["token_id"]) is int and target["token_id"] >= 0
                and (vocab is None or target["token_id"] < vocab)
                and type(target["position"]) is int and target["position"] == len(prompts[name])
                and isinstance(target["source_request"], str) and NAME.fullmatch(target["source_request"])
                and isinstance(target["candidate_request"], str)
                and all(type(target[k]) in (int,float) and math.isfinite(target[k])
                        for k in ("reference_logprob","candidate_logprob","abs_delta_nats"))
                and target["reference_logprob"] <= 0 and target["candidate_logprob"] <= 0
                and target["abs_delta_nats"] == abs(target["reference_logprob"]-target["candidate_logprob"]),
                "invalid targeted prefix metadata")
        expected = target["source_request"]
        if source["self_concurrent"]:
            require(expected in ("short","math","code"), "invalid self-concurrent target request")
            expected = "concurrent-" + expected
        require(target["candidate_request"] == expected, "target request provenance differs")
