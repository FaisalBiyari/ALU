# SPDX-License-Identifier: GPL-3.0-only
"""Predeclared model-level numerical acceptance and diagnostic metrics.

These are conservative release-candidate gates, not claims about expected
hardware error. Do not adjust them after observing qualification results.
"""
import math

POLICY = {
    "id": "c16.4-v1",
    "prompt_mean_abs_nats": .01,
    "prompt_max_abs_nats": .5,
    "prompt_fraction_above_0_1": .01,
    "generated_mean_abs_nats": .01,
    "generated_max_abs_nats": .5,
    "generated_fraction_above_0_1": .01,
    "raw_logit_mean_abs": .05,
    "raw_logit_max_abs": .5,
    "logprob_mean_abs": .05,
    "logprob_max_abs": .5,
    "top10_min_overlap": .8,
    "strict_batch_invariance": "exact",
    "recurrent_atol": .00005,
    "recurrent_rtol": .003,
    "convolution_atol": .002,
    "convolution_rtol": .01,
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def finite_vector(values):
    require(isinstance(values, list) and bool(values)
            and all(type(x) in (int, float) and math.isfinite(x) for x in values),
            "empty, malformed or nonfinite numerical vector")
    return values


def delta_metrics(a, b):
    finite_vector(a)
    finite_vector(b)
    require(len(a) == len(b), "misaligned numeric vectors")
    diff = [abs(x-y) for x,y in zip(a,b,strict=True)]
    ordered = sorted(diff)
    return {"count": len(diff), "mean_abs": math.fsum(diff)/len(diff),
            "max_abs": max(diff), "p99_abs": ordered[math.ceil(.99*len(diff))-1],
            "p99_9_abs": ordered[math.ceil(.999*len(diff))-1],
            "above_1": sum(x > 1. for x in diff), "above_2": sum(x > 2. for x in diff),
            "above_4": sum(x > 4. for x in diff),
            "signed_zero_mismatches": sum(x==y==0 and math.copysign(1.,x)!=math.copysign(1.,y)
                                          for x,y in zip(a,b,strict=True)),
            "above_0_1": sum(x > .1 for x in diff),
            "above_0_5": sum(x > .5 for x in diff),
            "fraction_above_0_1": sum(x > .1 for x in diff)/len(diff)}


def logprob_gate(prompt, generated, divergences, *, strict=False):
    reasons = []
    if divergences:
        reasons.append("token/finish divergence")
    for name, summary in (("prompt", prompt), ("generated", generated)):
        if not summary["count"]:
            reasons.append("no aligned " + name + " evidence")
            continue
        if strict and summary.get("signed_zero_mismatches",0):
            reasons.append(name + "/signed-zero mismatch")
        for metric in ("mean_abs", "max_abs", "fraction_above_0_1"):
            value = summary[metric]
            key = f"{name}_{metric}" + ("_nats" if metric != "fraction_above_0_1" else "")
            limit = 0 if strict else POLICY[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value > limit:
                reasons.append(f"{name}/{metric}: {value} exceeds {limit}")
    return {"policy": POLICY["id"], "status": "failed" if reasons else "passed",
            "reasons": reasons, "strict": strict}


def log_softmax(row):
    finite_vector(row)
    m = max(row)
    logz = math.log(math.fsum(math.exp(x-m) for x in row))
    return [(x-m)-logz for x in row]


def top_indices(row, k):
    # Deterministic tie break by lower token ID. Preserve the actual chosen
    # token separately; never substitute top-k overlap for argmax equality.
    return sorted(range(len(row)), key=lambda i: (-row[i], i))[:k]


def full_logit_metrics(reference, active, *, strict=False):
    raw = delta_metrics(reference, active)
    rp, ap = log_softmax(reference), log_softmax(active)
    probabilities = delta_metrics(rp, ap)
    k = min(10, len(reference))
    ranked_r, ranked_a = top_indices(reference,len(reference)), top_indices(active,len(active))
    rt, at = ranked_r[:k], ranked_a[:k]
    rank_r, rank_a = [0]*len(reference), [0]*len(active)
    for i,(r,a) in enumerate(zip(ranked_r,ranked_a,strict=True),1):
        rank_r[r],rank_a[a]=i,i
    worst = sorted(range(len(reference)),key=lambda i:(-abs(rp[i]-ap[i]),i))[:min(10,len(reference))]
    tails = [{"token_id":i,"reference_logprob":rp[i],"active_logprob":ap[i],
              "abs_delta_nats":abs(rp[i]-ap[i]),"raw_delta":active[i]-reference[i],
              "reference_rank":rank_r[i],"active_rank":rank_a[i]} for i in worst]
    overlap = len(set(rt) & set(at))/k
    reasons = []
    for name, metrics in (("raw_logit", raw), ("logprob", probabilities)):
        for metric in ("mean_abs", "max_abs"):
            limit = 0 if strict else POLICY[f"{name}_{metric}"]
            if metrics[metric] > limit:
                reasons.append(f"{name}/{metric} exceeds {limit}")
    if strict and raw["signed_zero_mismatches"]:
        reasons.append("raw_logit/signed-zero mismatch")
    if rt[0] != at[0]:
        reasons.append("argmax divergence")
    if overlap < (1 if strict else POLICY["top10_min_overlap"]):
        reasons.append("top-k overlap below limit")
    return {"policy": POLICY["id"], "status": "failed" if reasons else "passed",
            "reasons": reasons, "strict": strict, "raw_logits": raw,
            "normalized_logprobs": probabilities, "top_k": k, "top_k_overlap": overlap,
            "argmax_reference": rt[0], "argmax_active": at[0],
            "top_gap_reference": reference[rt[0]]-reference[rt[1]] if k>1 else None,
            "top_gap_active": active[at[0]]-active[at[1]] if k>1 else None,
            "worst_normalized_token_deltas":tails}


def ranked_tail(reference, active, prompt_ids, name, *, limit=20):
    """Preserve position/token identities of worst teacher-forced deltas."""
    require(len(reference) == len(active) == len(prompt_ids)-1, "misaligned prompt tail")
    finite_vector(reference)
    finite_vector(active)
    rows = [{"request": name, "position": i, "token_id": token,
             "reference": a, "active": b, "abs_delta_nats": abs(a-b)}
            for i,(token,a,b) in enumerate(zip(prompt_ids[1:],reference,active,strict=True),1)]
    return sorted(rows, key=lambda x: (-x["abs_delta_nats"],x["position"]))[:limit]
