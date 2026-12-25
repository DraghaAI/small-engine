#!/usr/bin/env python3
"""Sprint 35.0 quality A/B client: teacher-forced logprob delta vs a named baseline.

Standard library only. No GPU, no model loading: this is a pure HTTP client
for two (or more) already-running OpenAI-compatible servers.

What it does
------------
* TEXT cases: sends the *same fixed held-out text* to baseline and candidate
  via ``POST /v1/completions`` with ``{"prompt": <str>, "prompt_logprobs":
  true, "max_tokens": 1, "stream": false}`` (plus ``model`` only if the user
  supplied one for that endpoint). The prompt text is scored teacher-forced:
  the reported logprob of prompt token ``i`` (for ``i >= 1``) is the model's
  logprob for that exact token given all previous prompt tokens. Nothing is
  self-generated; the single generated completion token is ignored.
  Server contract (opt-in prompt_logprobs): ``choices[0].prompt_token_ids``
  is a list of ints and ``choices[0].prompt_logprobs`` has the same length,
  its first element is ``null`` (no predecessor), and the rest are finite
  logprobs (<= 0) aligned position-for-position with ``prompt_token_ids``.
  Scores may be flat numbers, token-id maps, or lists of candidates with
  explicit ids. Reject missing or ambiguous scores for the actual token.

  Token-weighted perplexity = ``exp(total_NLL / total_scored_tokens)`` pooled
  over all text cases (not a mean of per-case perplexities).
  ``delta_mean_nll`` = candidate mean NLL - baseline mean NLL (positive =
  candidate worse). Paired per-token deltas are over scored positions only:
  ``delta_logprob = candidate_logprob - baseline_logprob`` per token. If any
  text case is missing on one side or its prompt_token_ids differ, the
  comparison is invalid (``valid`` false): pooled ``delta_mean_nll`` /
  ``perplexity_ratio`` / ``perplexity_delta_pct`` are null (endpoint totals
  cover different token sets) and explicit delta/PPL gates fail; paired
  stats then cover matched cases/tokens only.

  Strict validation: prompt_token_ids must be *identical* between endpoints
  for a case, lengths must match prompt_logprobs, the first logprob must be
  null and all others present, finite and <= 0. Any violation, missing field,
  or request error is a hard error (visible, exit 2), never silently skipped.

* NEEDLE cases: ``POST /v1/chat/completions`` (messages = single user prompt,
  temperature 0). Pass = response content stripped of surrounding whitespace
  exactly equals ``expected`` stripped (case-sensitive otherwise).

* TOOL cases: ``POST /v1/chat/completions`` with the case's ``messages`` and
  ``tools`` (standard OpenAI tool schema) plus a named
  ``tool_choice={"type": "function", "function": {"name": <expected>}}``,
  which DraghaEngine's ``render_tools_block`` turns into a MUST-call prompt for
  that function. Chat requests also send ``reasoning_effort`` (default
  ``"off"``; see ``--reasoning-effort``) so a server default of thinking-on
  cannot make baseline/candidate runs differ by configuration.
  Sub-checks per endpoint: exactly one tool call, function name matches the
  single expected function, ``function.arguments`` is valid JSON parsing to
  an object, argument *shape* matches the expected arguments (same top-level
  keys and value type categories, when expected arguments are given), and
  exact argument equality (reported, not part of pass). Pass = name match +
  JSON-valid object + shape-valid. Per-endpoint rates are reported for pass,
  JSON validity, name match, shape, and exact-args.

Cases file (JSONL, default ``scripts/quality_ab_cases.jsonl`` alongside this
script; override with ``--cases``). One object per line:
  {"id": ..., "kind": "text",   "text": "..."}
  {"id": ..., "kind": "needle", "prompt": "...", "expected": "..."}
  {"id": ..., "kind": "tool",   "messages": [...], "tools": [...],
   "expected_tool": {"name": "<fn>", "arguments": {...}}}
``expected_tool.arguments`` is optional; if present it must be a JSON object.
Exactly one expected function is enforced: ``expected_tool`` must name one function that
exists in ``tools``. Longer needle prompts are supplied the same way, via
extra lines in the suite file (``--cases``).


Gates / exit codes
------------------
Quality is REPORT-ONLY unless the user supplies explicit thresholds; then
each supplied threshold is a hard gate. Candidate (or, in
baseline-vs-baseline mode, the repeat pass) is gated; the baseline itself is
always reported but not gated.
  --max-delta-nll X          candidate delta_mean_nll <= X (each comparison)
  --max-ppl-ratio X          candidate/baseline perplexity ratio <= X
  --min-needle-rate X        candidate needle pass rate >= X   (0..1)
  --min-tool-rate X          candidate tool pass rate >= X     (0..1)
  --min-tool-json-rate X     candidate tool JSON-valid rate >= X (0..1)
Exit 0: pass, or report-only with no hard errors.
Exit 1: a supplied gate failed.
Exit 2: hard error (bad suite, bad arguments, request error, malformed or
        non-finite/misaligned logprob payload, token-id mismatch).

Baseline-vs-baseline repeats: ``--baseline-repeats N`` re-runs the baseline
endpoint N extra times and reports each repeat-vs-first-baseline delta as a
noise floor (gated by the same thresholds when supplied). If
``--candidate-url`` is omitted, at least one repeat is required and the first
repeat is the comparison of record (labelled as such in the report).

Examples
--------
  python scripts/quality_ab.py \
    --baseline-name bf16    --baseline-url http://127.0.0.1:8000 --baseline-model Qwen4-35B-A3B-FP8 \
    --candidate-name fp8kv  --candidate-url http://127.0.0.1:8001 --candidate-model Qwen4-35B-A3B-FP8 \
    --max-delta-nll 0.01 --min-needle-rate 1.0 --min-tool-json-rate 1.0 \
    --out quality_ab_report.json

  python scripts/quality_ab.py --baseline-url http://127.0.0.1:8000 --baseline-repeats 1  # noise floor
  python scripts/quality_ab.py --list-cases   # validate the suite, no HTTP
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SCHEMA_VERSION = 1
DEFAULT_CASES = Path(__file__).resolve().parent / "quality_ab_cases.jsonl"
KINDS = ("text", "needle", "tool")
EXIT_OK, EXIT_GATE, EXIT_HARD = 0, 1, 2


class QualityABError(Exception):
    """Hard error: visible, exit 2."""


class RequestError(QualityABError):
    pass


@dataclass
class Endpoint:
    name: str
    url: str
    model: str | None
    role: str  # "baseline" | "candidate" | "baseline-repeat"

    def label(self) -> str:
        return f"{self.role}:{self.name} ({self.url})"


@dataclass
class Case:
    id: str
    kind: str
    text: str | None = None
    prompt: str | None = None
    expected: str | None = None
    messages: list | None = None
    tools: list | None = None
    expected_tool: dict | None = None  # normalized {"name": str, "arguments": dict|None}


# --------------------------------------------------------------------------
# Suite loading / validation
# --------------------------------------------------------------------------

def _require_str(obj: dict, key: str, ctx: str, *, nonempty: bool = True) -> str:
    v = obj.get(key)
    if not isinstance(v, str) or (nonempty and not v.strip()):
        raise QualityABError(f"{ctx}: field {key!r} must be a non-empty string")
    return v


def _normalize_expected_tool(raw: Any, tools: list, ctx: str) -> dict:
    if isinstance(raw, str):  # plain expected name (external fixtures)
        raw = {"name": raw}
    if not isinstance(raw, dict):
        raise QualityABError(f"{ctx}: expected_tool must be {{\"name\": ..., \"arguments\": {{...}}}} naming exactly one function")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise QualityABError(f"{ctx}: expected_tool.name must be a non-empty string (exactly one expected function)")
    known = {t["function"]["name"] for t in tools}
    if name not in known:
        raise QualityABError(f"{ctx}: expected_tool.name {name!r} is not among tools {sorted(known)}")
    arguments = raw.get("arguments")
    if arguments is not None and not isinstance(arguments, dict):
        raise QualityABError(f"{ctx}: expected_tool.arguments must be a JSON object")
    return {"name": name, "arguments": arguments}

def _validate_tools(raw: Any, ctx: str) -> list:
    if not isinstance(raw, list) or not raw:
        raise QualityABError(f"{ctx}: tools must be a non-empty list")
    names: set[str] = set()
    for i, t in enumerate(raw):
        tctx = f"{ctx} tools[{i}]"
        if not isinstance(t, dict):
            raise QualityABError(f"{tctx}: must be an object")
        if t.get("type", "function") != "function":
            raise QualityABError(f"{tctx}: type must be 'function'")
        fn = t.get("function")
        if not isinstance(fn, dict):
            raise QualityABError(f"{tctx}: function must be an object with name/parameters")
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            raise QualityABError(f"{tctx}: function.name must be a non-empty string")
        if name in names:
            raise QualityABError(f"{tctx}: duplicate function name {name!r}")
        names.add(name)
        params = fn.get("parameters")
        if params is not None:
            if not isinstance(params, dict):
                raise QualityABError(f"{tctx}: function.parameters must be a JSON-schema object")
            if "type" in params and params["type"] != "object":
                raise QualityABError(f"{tctx}: function.parameters.type must be 'object' if present")
    return raw


def _validate_messages(raw: Any, ctx: str) -> list:
    if not isinstance(raw, list) or not raw:
        raise QualityABError(f"{ctx}: messages must be a non-empty list")
    for i, m in enumerate(raw):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str) or not m["role"].strip():
            raise QualityABError(f"{ctx} messages[{i}]: must be an object with a non-empty string role")
        c = m.get("content")
        if c is not None and not isinstance(c, (str, list)):
            raise QualityABError(f"{ctx} messages[{i}]: content must be a string, list, or null")
    return raw


def parse_case(obj: Any, ctx: str) -> Case:
    if not isinstance(obj, dict):
        raise QualityABError(f"{ctx}: case must be a JSON object")
    cid = _require_str(obj, "id", ctx)
    kind = obj.get("kind")
    if kind not in KINDS:
        raise QualityABError(f"{ctx} (id={cid!r}): kind must be one of {KINDS}, got {kind!r}")
    if kind == "text":
        return Case(id=cid, kind=kind, text=_require_str(obj, "text", ctx))
    if kind == "needle":
        return Case(id=cid, kind=kind,
                    prompt=_require_str(obj, "prompt", ctx),
                    expected=_require_str(obj, "expected", ctx))
    tools = _validate_tools(obj.get("tools"), ctx)
    return Case(id=cid, kind=kind,
                messages=_validate_messages(obj.get("messages"), ctx),
                tools=tools,
                expected_tool=_normalize_expected_tool(obj.get("expected_tool"), tools, ctx))


def load_cases(path: Path) -> list[Case]:
    if not path.is_file():
        raise QualityABError(
            f"cases file not found: {path} (pass --cases PATH, or provide the default "
            f"scripts/quality_ab_cases.jsonl suite)")
    cases: list[Case] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        ctx = f"{path}:{lineno}"
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as e:
            raise QualityABError(f"{ctx}: invalid JSON: {e}") from e
        case = parse_case(obj, ctx)
        if case.id in seen:
            raise QualityABError(f"{ctx}: duplicate case id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    return cases


# --------------------------------------------------------------------------
# HTTP (stdlib only)
# --------------------------------------------------------------------------

def validate_base_url(url: str, flag: str) -> str:
    u = (url or "").strip().rstrip("/")
    p = urlparse(u)
    if p.scheme not in ("http", "https") or not p.netloc:
        raise QualityABError(f"{flag}: invalid base URL {url!r} (need http(s)://host[:port])")
    return u


def post_json(ep: Endpoint, path: str, payload: dict, timeout: float, case_id: str) -> dict:
    url = ep.url + path
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:2000]
        except Exception:
            pass
        raise RequestError(f"{ep.label()} case {case_id!r} POST {path} -> HTTP {e.code} {e.reason}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RequestError(f"{ep.label()} case {case_id!r} POST {path} failed: {e}") from e
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as e:
        raise RequestError(f"{ep.label()} case {case_id!r} POST {path} returned non-JSON body: {e}: {body[:500]!r}") from e
    if not isinstance(parsed, dict):
        raise RequestError(f"{ep.label()} case {case_id!r} POST {path} returned JSON {type(parsed).__name__}, expected object")
    return parsed


def model_field(ep: Endpoint, payload: dict) -> dict:
    if ep.model:
        payload["model"] = ep.model
    return payload


# --------------------------------------------------------------------------
# Text scoring: strict parsing of the prompt_logprobs contract
# --------------------------------------------------------------------------

def _select_token_logprob(v: Any, tid: int) -> float | None:
    """Read the score for the prompt token, independent of candidate rank."""
    if type(v) in (int, float):  # QI's position-aligned score
        return float(v)
    # vLLM maps id -> score / {logprob, ...}. Other servers may send a
    # list of maps or explicitly tagged {token_id, logprob} records.
    matches = []
    for item in v if isinstance(v, list) else [v]:
        if not isinstance(item, dict):
            return None
        if "token_id" in item:
            token = item["token_id"]
            if type(token) not in (str, int) or str(token) != str(tid):
                continue
            score = item.get("logprob")
        elif str(tid) in item or tid in item:
            score = item.get(str(tid), item.get(tid))
            if isinstance(score, dict):
                if "token_id" in score and str(score["token_id"]) != str(tid):
                    return None
                score = score.get("logprob")
        else:
            continue
        if type(score) not in (int, float):
            return None
        matches.append(float(score))
    return matches[0] if len(matches) == 1 else None


def parse_text_response(resp: dict, ep: Endpoint, case_id: str) -> tuple[list[int], list[float | None]]:
    ctx = f"{ep.label()} case {case_id!r}"
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise QualityABError(f"{ctx}: response missing choices[0] object (prompt_logprobs opt-in may be off)")
    ch = choices[0]
    token_ids = ch.get("prompt_token_ids")
    if not isinstance(token_ids, list) or len(token_ids) < 2:
        raise QualityABError(f"{ctx}: choices[0].prompt_token_ids must be a list of >=2 ints (need >=1 scored token), got {token_ids!r:.200}")
    for i, t in enumerate(token_ids):
        if type(t) is not int or t < 0:
            raise QualityABError(f"{ctx}: prompt_token_ids[{i}] must be a non-negative int, got {t!r}")
    logprobs = ch.get("prompt_logprobs")
    if not isinstance(logprobs, list):
        raise QualityABError(f"{ctx}: choices[0].prompt_logprobs must be a list aligned with prompt_token_ids (prompt_logprobs:true not honored?)")
    if len(logprobs) != len(token_ids):
        raise QualityABError(f"{ctx}: alignment error: len(prompt_logprobs)={len(logprobs)} != len(prompt_token_ids)={len(token_ids)}")
    if logprobs[0] is not None:
        raise QualityABError(f"{ctx}: prompt_logprobs[0] must be null (first token has no predecessor), got {logprobs[0]!r}")
    parsed: list[float | None] = [None]
    for pos in range(1, len(token_ids)):
        v = logprobs[pos]
        if v is None:
            raise QualityABError(f"{ctx}: prompt_logprobs[{pos}] is null but only index 0 may be null")
        flat = _select_token_logprob(v, token_ids[pos])
        if flat is None:
            raise QualityABError(f"{ctx}: prompt_logprobs[{pos}] has no logprob for actual token {token_ids[pos]} (entry type {type(v).__name__})")
        v = flat
        if not math.isfinite(v):
            raise QualityABError(f"{ctx}: prompt_logprobs[{pos}] is non-finite: {v!r}")
        if v > 0.0:
            raise QualityABError(f"{ctx}: prompt_logprobs[{pos}] > 0 ({v!r})")
        parsed.append(v)
    return token_ids, parsed


def _ensure_prompt_token_ids(resp: dict, ep: Endpoint, text: str, timeout: float) -> None:
    choices = resp.get('choices')
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return
    if isinstance(choices[0].get('prompt_token_ids'), list):
        return
    tok = post_json(ep, '/tokenize', model_field(ep, {'prompt': text}), timeout, 'tokenize')
    ids = tok.get('token_ids') or tok.get('ids') or tok.get('tokens')
    if isinstance(ids, list):
        choices[0]['prompt_token_ids'] = ids


def score_text_case(ep: Endpoint, case: Case, timeout: float, prompt_logprobs_topk: int = 0) -> dict:
    payload = model_field(ep, {"prompt": case.text, "prompt_logprobs": prompt_logprobs_topk if prompt_logprobs_topk > 0 else True,
                               "max_tokens": 1, "stream": False})
    resp = post_json(ep, "/v1/completions", payload, timeout, case.id)
    _ensure_prompt_token_ids(resp, ep, case.text, timeout)
    token_ids, logps = parse_text_response(resp, ep, case.id)
    scored = logps[1:]
    return {"case_id": case.id, "prompt_token_ids": token_ids, "scored_logprobs": scored,
            "token_count": len(token_ids), "scored_count": len(scored),
            "sum_nll": math.fsum(-x for x in scored)}


# --------------------------------------------------------------------------
# Chat: needle + tool
# --------------------------------------------------------------------------

def chat_completion(ep: Endpoint, case: Case, payload: dict, timeout: float) -> dict:
    resp = post_json(ep, "/v1/chat/completions", model_field(ep, payload), timeout, case.id)
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise QualityABError(f"{ep.label()} case {case.id!r}: chat response missing choices[0]")
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        raise QualityABError(f"{ep.label()} case {case.id!r}: chat response missing choices[0].message")
    return msg


def _content_text(msg: dict) -> str | None:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = [p.get("text", "") for p in c if isinstance(p, dict) and isinstance(p.get("text"), str)]
        return "".join(parts) if parts else None
    return None


def eval_needle(ep: Endpoint, case: Case, args: argparse.Namespace, timeout: float) -> dict:
    payload = {"messages": [{"role": "user", "content": case.prompt}],
               "temperature": args.temperature, "max_tokens": args.needle_max_tokens,
               "reasoning_effort": args.reasoning_effort, "stream": False}
    msg = chat_completion(ep, case, payload, timeout)
    got_raw = _content_text(msg)
    if got_raw is None:
        raise QualityABError(f"{ep.label()} case {case.id!r}: needle response content missing/not text")
    passed = got_raw.strip() == (case.expected or "").strip()
    return {"id": case.id, "pass": passed, "expected": case.expected,
            "got": got_raw.strip()}


def _typecat(v: Any) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    if v is None:
        return "null"
    return type(v).__name__


def _shape_matches(parsed: Any, expected_args: dict | None) -> bool:
    if not isinstance(parsed, dict):
        return False
    if expected_args is None:
        return True
    if set(parsed.keys()) != set(expected_args.keys()):
        return False
    return all(_typecat(parsed[k]) == _typecat(expected_args[k]) for k in expected_args)


def eval_tool(ep: Endpoint, case: Case, args: argparse.Namespace, timeout: float) -> dict:
    payload = {"messages": case.messages, "tools": case.tools,
               "tool_choice": {"type": "function",
                               "function": {"name": (case.expected_tool or {}).get("name")}},
               "temperature": args.temperature, "max_tokens": args.tool_max_tokens,
               "reasoning_effort": args.reasoning_effort, "stream": False}
    msg = chat_completion(ep, case, payload, timeout)
    calls = msg.get("tool_calls")
    if not isinstance(calls, list):
        calls = []
    exp = case.expected_tool or {}
    result = {"id": case.id, "pass": False, "name_match": False, "json_valid": False,
              "shape_valid": False, "args_exact": False, "tool_call_count": len(calls),
              "expected_name": exp.get("name"), "got_name": None, "got_arguments_raw": None}
    if not isinstance(calls, list) or len(calls) != 1:
        result["error"] = f"expected exactly 1 tool call, got {result['tool_call_count']}"
        return result
    call = calls[0]
    fn = call.get("function") if isinstance(call, dict) else None
    if not isinstance(fn, dict):
        fn = {}
    name = fn.get("name")
    raw_args = fn.get("arguments")
    result["got_name"] = name if isinstance(name, str) else None
    result["got_arguments_raw"] = raw_args if isinstance(raw_args, (str, dict, list)) else None
    result["name_match"] = (name == exp.get("name"))
    parsed_args: Any = None
    if isinstance(raw_args, dict):
        parsed_args, result["json_valid"] = raw_args, True
    elif isinstance(raw_args, str):
        try:
            parsed_args = json.loads(raw_args)
            result["json_valid"] = isinstance(parsed_args, dict)
            if not result["json_valid"]:
                result["error"] = "arguments JSON is valid but not an object"
        except json.JSONDecodeError as e:
            result["error"] = f"arguments is not valid JSON: {e}"
    else:
        result["error"] = "arguments missing or not a string/object"
    if result["json_valid"]:
        result["shape_valid"] = _shape_matches(parsed_args, exp.get("arguments"))
        result["args_exact"] = bool(exp.get("arguments") is not None and parsed_args == exp["arguments"])
    result["pass"] = bool(result["name_match"] and result["json_valid"] and result["shape_valid"])
    return result


# --------------------------------------------------------------------------
# Stats
# --------------------------------------------------------------------------

def _safe_exp(x: float) -> float | None:
    return math.exp(x) if x <= 700 else None


def _finite(x: float | None) -> float | None:
    return x if (x is not None and math.isfinite(x)) else None


def percentile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = q * (len(sorted_vals) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    if lo == hi:
        return sorted_vals[int(rank)]
    return sorted_vals[lo] * (hi - rank) + sorted_vals[hi] * (rank - lo)


def endpoint_text_metrics(scored: dict[str, dict]) -> dict:
    total_tokens = sum(v["scored_count"] for v in scored.values())
    total_nll = math.fsum(v["sum_nll"] for v in scored.values())
    mean_nll = (total_nll / total_tokens) if total_tokens else None
    per_case = {}
    for cid, v in scored.items():
        m = v["sum_nll"] / v["scored_count"] if v["scored_count"] else None
        per_case[cid] = {"scored_tokens": v["scored_count"], "sum_nll": v["sum_nll"],
                         "mean_nll": _finite(m), "perplexity": _finite(_safe_exp(m)) if m is not None else None}
    return {"scored_tokens": total_tokens, "sum_nll": total_nll,
            "mean_nll": _finite(mean_nll),
            "perplexity": _finite(_safe_exp(mean_nll)) if mean_nll is not None else None,
            "per_case": per_case}


def paired_comparison(base_scored: dict[str, dict], other_scored: dict[str, dict],
                      base_metrics: dict, other_metrics: dict,
                      ep_label: str, errors: list[str]) -> dict:
    deltas_lp: list[float] = []
    per_case = []
    mismatches = []
    for cid in sorted(set(base_scored) | set(other_scored)):
        if cid not in base_scored or cid not in other_scored:
            mismatches.append({"case_id": cid, "reason": "missing scored result on one side"})
            continue
        b, o = base_scored[cid], other_scored[cid]
        if b["prompt_token_ids"] != o["prompt_token_ids"]:
            bt, ot = b["prompt_token_ids"], o["prompt_token_ids"]
            diff_at = next((i for i in range(min(len(bt), len(ot))) if bt[i] != ot[i]), min(len(bt), len(ot)))
            mismatches.append({"case_id": cid,
                               "reason": f"prompt_token_ids differ (len base={len(bt)} other={len(ot)}, first diff at {diff_at}: "
                                         f"base={bt[diff_at] if diff_at < len(bt) else None} other={ot[diff_at] if diff_at < len(ot) else None})"})
            continue
        case_deltas = [oc - bc for bc, oc in zip(b["scored_logprobs"], o["scored_logprobs"])]
        deltas_lp.extend(case_deltas)
        bm = base_metrics["per_case"][cid]["mean_nll"]
        om = other_metrics["per_case"][cid]["mean_nll"]
        per_case.append({"case_id": cid, "scored_tokens": b["scored_count"],
                         "baseline_mean_nll": bm, "other_mean_nll": om,
                         "delta_mean_nll": _finite(om - bm) if (bm is not None and om is not None) else None,
                         "mean_delta_logprob": _finite(math.fsum(case_deltas) / len(case_deltas)) if case_deltas else None})
    for m in mismatches:
        errors.append(f"{ep_label} case {m['case_id']!r}: {m['reason']}")
    n = len(deltas_lp)
    sorted_d = sorted(deltas_lp)
    # Pooled endpoint totals are comparable only when every case matched
    # (same case ids and token ids on both sides) and >=1 token was scored.
    # With any mismatch they cover different token sets, so report no pooled
    # delta/ratio (pct derives from ppl_ratio, so it is None too); the paired
    # per-token stats above remain over matched tokens only.
    delta_mean_nll = None
    if not mismatches and n > 0 and base_metrics["mean_nll"] is not None and other_metrics["mean_nll"] is not None:
        delta_mean_nll = other_metrics["mean_nll"] - base_metrics["mean_nll"]
    ppl_ratio = None
    if not mismatches and n > 0 and base_metrics["perplexity"] and other_metrics["perplexity"] is not None:
        ppl_ratio = other_metrics["perplexity"] / base_metrics["perplexity"]
    paired = {
        "scored_token_count": n,
        "mean_delta_logprob": _finite(math.fsum(deltas_lp) / n) if n else None,
        "mean_delta_nll_from_paired": _finite(-math.fsum(deltas_lp) / n) if n else None,
        "median_delta_logprob": _finite(statistics.median(deltas_lp)) if n else None,
        "pstdev_delta_logprob": _finite(statistics.pstdev(deltas_lp)) if n > 1 else (0.0 if n == 1 else None),
        "min_delta_logprob": _finite(sorted_d[0]) if n else None,
        "max_delta_logprob": _finite(sorted_d[-1]) if n else None,
        "p5_delta_logprob": _finite(percentile(sorted_d, 0.05)),
        "p95_delta_logprob": _finite(percentile(sorted_d, 0.95)),
        "frac_other_worse": _finite(sum(1 for d in deltas_lp if d < 0) / n) if n else None,
        "frac_other_better": _finite(sum(1 for d in deltas_lp if d > 0) / n) if n else None,
        "frac_equal": _finite(sum(1 for d in deltas_lp if d == 0) / n) if n else None,
    }
    return {"delta_mean_nll": _finite(delta_mean_nll),
            "perplexity_ratio": _finite(ppl_ratio),
            "perplexity_delta_pct": _finite((ppl_ratio - 1.0) * 100.0) if ppl_ratio is not None else None,
            "paired": paired, "per_case": per_case, "mismatches": mismatches,
            "valid": not mismatches and n > 0}


def rate(results: dict[str, dict], pred) -> tuple[int, int, float | None]:
    vals = list(results.values())
    ok = sum(1 for r in vals if pred(r))
    return ok, len(vals), (_finite(ok / len(vals)) if vals else None)


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------

def run_endpoint(ep: Endpoint, cases: list[Case], args: argparse.Namespace,
                 errors: list[str]) -> dict:
    started = time.perf_counter()
    text_scored: dict[str, dict] = {}
    needle_results: dict[str, dict] = {}
    tool_results: dict[str, dict] = {}
    for case in cases:
        try:
            if case.kind == "text":
                text_scored[case.id] = score_text_case(ep, case, args.timeout, args.prompt_logprobs_topk)
            elif case.kind == "needle":
                needle_results[case.id] = eval_needle(ep, case, args, args.timeout)
            else:
                tool_results[case.id] = eval_tool(ep, case, args, args.timeout)
        except QualityABError as e:
            errors.append(str(e))
            failed = {"id": case.id, "pass": False, "error": str(e)}
            if case.kind == "needle":
                failed.update({"expected": case.expected, "got": None})
                needle_results[case.id] = failed
            elif case.kind == "tool":
                failed.update({"name_match": False, "json_valid": False, "shape_valid": False,
                               "args_exact": False, "tool_call_count": 0, "expected_name": (case.expected_tool or {}).get("name"),
                               "got_name": None, "got_arguments_raw": None})
                tool_results[case.id] = failed
            # text failures: no scored entry -> paired comparison will flag missing/mismatch
    result = {"endpoint": {"name": ep.name, "url": ep.url, "model": ep.model, "role": ep.role},
              "elapsed_s": time.perf_counter() - started,
              "text": text_scored, "needle": needle_results, "tool": tool_results}
    result["text_metrics"] = endpoint_text_metrics(text_scored) if any(c.kind == "text" for c in cases) else None
    # Metrics must only pool cases actually scored; note coverage.
    expected_text = {c.id for c in cases if c.kind == "text"}
    result["text_missing_case_ids"] = sorted(expected_text - set(text_scored))
    return result


def fmt(x: Any, nd: int = 6) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def print_summary(report: dict) -> None:
    print(f"quality_ab: suite={report['cases_path']} cases={report['case_counts']}")
    for name, ep in report["endpoints"].items():
        tm = report["per_endpoint"][name]["text_metrics"]
        if tm:
            print(f"  [{name}] text: scored={tm['scored_tokens']} meanNLL={fmt(tm['mean_nll'])} "
                  f"PPL={fmt(tm['perplexity'], 4)}")
        nd = report["per_endpoint"][name]["needle_summary"]
        td = report["per_endpoint"][name]["tool_summary"]
        if nd["total"]:
            print(f"  [{name}] needle: {nd['passed']}/{nd['total']} pass (rate={fmt(nd['rate'], 3)})")
        if td["total"]:
            print(f"  [{name}] tool: pass {td['passed']}/{td['total']} (rate={fmt(td['rate'], 3)}) "
                  f"json={fmt(td['json_valid_rate'], 3)} name={fmt(td['name_match_rate'], 3)} "
                  f"shape={fmt(td['shape_valid_rate'], 3)} exact={fmt(td['args_exact_rate'], 3)}")
    for comp in report["comparisons"]:
        p = comp["paired"]
        print(f"  delta {comp['other']} vs baseline: dNLL={fmt(comp['delta_mean_nll'])} "
              f"PPLratio={fmt(comp['perplexity_ratio'], 4)} paired_n={p['scored_token_count']} "
              f"mean_dlogp={fmt(p.get('mean_delta_logprob'))} frac_worse={fmt(p.get('frac_other_worse'), 3)} "
              f"valid={comp['valid']}")
    if report["gates"]:
        for g in report["gates"]:
            print(f"  gate {g['status']:13s} {g['metric']} observed={fmt(g['observed'])} threshold={g['threshold']} ({g['detail']})")
    else:
        print("  gates: REPORT-ONLY (no thresholds supplied; quality failures do not fail this run)")
    if report["errors"]:
        print(f"  HARD ERRORS: {len(report['errors'])} (see stderr/report)")
    print(f"  verdict: {report['verdict']} (exit {report['exit_code']})")


def write_report(path: str | None, report: dict) -> None:
    if not path:
        return
    Path(path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def unique_name(want: str, taken: set[str]) -> str:
    name, i = want, 2
    while name in taken:
        name = f"{want}-{i}"
        i += 1
    taken.add(name)
    return name


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quality_ab.py",
        description="Sprint 35.0 teacher-forced perplexity/logprob A/B vs a named baseline, plus needle and tool-JSON checks (stdlib only).",
        epilog="Exit: 0 pass/report-only, 1 gate failure, 2 hard error. See module docstring for the server and suite contracts.")
    p.add_argument("--cases", default=None,
                   help=f"JSONL suite path (default: {DEFAULT_CASES})")
    p.add_argument("--baseline-name", default="baseline")
    p.add_argument("--baseline-url", default=None, help="e.g. http://127.0.0.1:8000 (not needed for --list-cases)")
    p.add_argument("--baseline-model", default=None, help="model field to send to baseline (omit = server default)")
    p.add_argument("--candidate-name", default="candidate")
    p.add_argument("--candidate-url", default=None, help="omit only with --baseline-repeats >= 1 (baseline-vs-baseline)")
    p.add_argument("--candidate-model", default=None, help="model field to send to candidate (omit = server default)")
    p.add_argument("--baseline-repeats", type=int, default=0,
                   help="extra baseline passes reported as a noise floor (default 0)")
    p.add_argument("--kinds", default="text,needle,tool", help="comma list subset of text,needle,tool")
    p.add_argument("--case-ids", default=None, help="comma list of case ids to keep")
    p.add_argument("--max-cases", type=int, default=None, help="cap suite cases")
    p.add_argument("--needle-max-tokens", type=int, default=128)
    p.add_argument("--tool-max-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--reasoning-effort", default="off", choices=["off", "none", "low", "high", "xhigh"],
                   help="chat reasoning_effort; 'off' is DraghaEngine reasoning-off (empty think block)")
    p.add_argument("--prompt-logprobs-topk", type=int, default=0,
                   help="0 = legacy prompt_logprobs:true (DraghaEngine flat contract); >0 sends integer top-k (vLLM-style nested logprobs)")
    p.add_argument("--timeout", type=float, default=300.0, help="per-request timeout seconds")
    p.add_argument("--max-delta-nll", type=float, default=None, help="gate: candidate delta_mean_nll <= X")
    p.add_argument("--max-ppl-ratio", type=float, default=None, help="gate: candidate/baseline PPL ratio <= X")
    p.add_argument("--min-needle-rate", type=float, default=None, help="gate: candidate needle pass rate >= X (0..1)")
    p.add_argument("--min-tool-rate", type=float, default=None, help="gate: candidate tool pass rate >= X (0..1)")
    p.add_argument("--min-tool-json-rate", type=float, default=None, help="gate: candidate tool JSON-valid rate >= X (0..1)")
    p.add_argument("--out", default=None, help="write JSON report to this path")
    p.add_argument("--list-cases", action="store_true", help="validate suite and list cases; no HTTP")
    return p


def validate_args(args: argparse.Namespace) -> None:
    if not args.baseline_name.strip() or not args.candidate_name.strip():
        raise QualityABError("--baseline-name/--candidate-name must be non-empty")
    if args.candidate_name == args.baseline_name:
        raise QualityABError("--candidate-name must differ from --baseline-name")
    if args.baseline_repeats < 0:
        raise QualityABError("--baseline-repeats must be >= 0")
    if args.prompt_logprobs_topk < 0:
        raise QualityABError("--prompt-logprobs-topk must be >= 0")
    if not getattr(args, "list_cases", False):
        if not args.baseline_url:
            raise QualityABError("--baseline-url is required (omit only for --list-cases)")
        if not args.candidate_url and args.baseline_repeats < 1:
            raise QualityABError("--candidate-url is required unless --baseline-repeats >= 1 (baseline-vs-baseline noise floor)")
    if args.timeout <= 0:
        raise QualityABError("--timeout must be > 0")
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    if not kinds or any(k not in KINDS for k in kinds):
        raise QualityABError(f"--kinds must be a non-empty subset of {KINDS}, got {args.kinds!r}")
    args._kinds = kinds
    for flag, val in (("--min-needle-rate", args.min_needle_rate), ("--min-tool-rate", args.min_tool_rate),
                      ("--min-tool-json-rate", args.min_tool_json_rate)):
        if val is not None and not (0.0 <= val <= 1.0):
            raise QualityABError(f"{flag} must be in 0..1, got {val}")
    if args.max_ppl_ratio is not None and args.max_ppl_ratio <= 0:
        raise QualityABError("--max-ppl-ratio must be > 0")
    for flag, val in (("--max-delta-nll", args.max_delta_nll), ("--max-ppl-ratio", args.max_ppl_ratio)):
        if val is not None and not math.isfinite(val):
            raise QualityABError(f"{flag} must be finite")
    if args.max_cases is not None and args.max_cases < 1:
        raise QualityABError("--max-cases must be >= 1")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validate_args(args)
        cases_path = Path(args.cases) if args.cases else DEFAULT_CASES
        cases = load_cases(cases_path)
        if args.max_cases is not None:
            cases = cases[: args.max_cases]
        if args.case_ids:
            keep = {s.strip() for s in args.case_ids.split(",") if s.strip()}
            cases = [c for c in cases if c.id in keep]
        cases = [c for c in cases if c.kind in set(args._kinds)]
        ids = [c.id for c in cases]
        if len(ids) != len(set(ids)):
            raise QualityABError("duplicate case ids after filtering")
        if not cases:
            raise QualityABError("no cases to run after filtering (check --cases/--kinds/--case-ids)")
        if args.list_cases:
            counts = {k: sum(1 for c in cases if c.kind == k) for k in KINDS}
            print(f"suite OK: {cases_path} counts={counts}")
            for c in cases:
                extra = f" prompt_chars={len(c.prompt)}" if c.kind == "needle" and c.prompt else ""
                print(f"  {c.kind:6s} {c.id}{extra}")
            return EXIT_OK

        taken: set[str] = {args.baseline_name}
        endpoints: list[Endpoint] = [Endpoint(args.baseline_name,
                                              validate_base_url(args.baseline_url, "--baseline-url"),
                                              args.baseline_model, "baseline")]
        if args.candidate_url:
            endpoints.append(Endpoint(unique_name(args.candidate_name, taken),
                                      validate_base_url(args.candidate_url, "--candidate-url"),
                                      args.candidate_model, "candidate"))
        for i in range(args.baseline_repeats):
            endpoints.append(Endpoint(unique_name(f"{args.baseline_name}-repeat-{i + 2}", taken),
                                      endpoints[0].url, args.baseline_model, "baseline-repeat"))
    except QualityABError as e:
        print(f"quality_ab: error: {e}", file=sys.stderr)
        return EXIT_HARD

    errors: list[str] = []
    per_endpoint: dict[str, dict] = {}
    for ep in endpoints:
        res = run_endpoint(ep, cases, args, errors)
        # Drop bulky per-token lists from the stored result after metrics/comparison inputs are kept separately.
        per_endpoint[ep.name] = res

    baseline = per_endpoint[endpoints[0].name]
    comparisons = []
    headline_name = None
    for ep in endpoints[1:]:
        other = per_endpoint[ep.name]
        if ep.role == "candidate":
            headline_name = ep.name
        comp = paired_comparison(baseline["text"], other["text"],
                                 baseline["text_metrics"] or endpoint_text_metrics({}),
                                 other["text_metrics"] or endpoint_text_metrics({}),
                                 f"[{ep.name} vs baseline]", errors) if any(c.kind == "text" for c in cases) else \
            {"delta_mean_nll": None, "perplexity_ratio": None, "perplexity_delta_pct": None,
             "paired": {"scored_token_count": 0, "mean_delta_logprob": None, "mean_delta_nll_from_paired": None,
                        "median_delta_logprob": None, "pstdev_delta_logprob": None, "min_delta_logprob": None,
                        "max_delta_logprob": None, "p5_delta_logprob": None, "p95_delta_logprob": None,
                        "frac_other_worse": None, "frac_other_better": None, "frac_equal": None},
             "per_case": [], "mismatches": [], "valid": True}
        comp["other"] = ep.name
        comp["other_role"] = ep.role
        comparisons.append(comp)
    if headline_name is None and comparisons:
        headline_name = comparisons[0]["other"]  # baseline-vs-baseline: first repeat is the comparison of record

    for ep in endpoints:
        res = per_endpoint[ep.name]
        np_, nt, nr = rate(res["needle"], lambda r: r.get("pass"))
        tp, tt, tr = rate(res["tool"], lambda r: r.get("pass"))
        _, _, jr = rate(res["tool"], lambda r: r.get("json_valid"))
        _, _, nmr = rate(res["tool"], lambda r: r.get("name_match"))
        _, _, sr = rate(res["tool"], lambda r: r.get("shape_valid"))
        _, _, er = rate(res["tool"], lambda r: r.get("args_exact"))
        res["needle_summary"] = {"passed": np_, "total": nt, "rate": nr,
                                 "failures": [r for r in res["needle"].values() if not r.get("pass")]}
        res["tool_summary"] = {"passed": tp, "total": tt, "rate": tr, "json_valid_rate": jr,
                               "name_match_rate": nmr, "shape_valid_rate": sr, "args_exact_rate": er,
                               "failures": [r for r in res["tool"].values() if not r.get("pass")]}

    gates: list[dict] = []

    def add_gate(metric: str, observed, threshold, kind: str, detail: str, *, skip_if_none: bool = False) -> None:
        if threshold is None:
            return
        if observed is None:
            gates.append({"metric": metric, "observed": None, "threshold": threshold,
                          "status": "SKIP" if skip_if_none else "FAIL",
                          "detail": detail + (" (skipped: no cases of this kind ran)" if skip_if_none else " (no observed value: comparison invalid)")})
            return
        ok = observed <= threshold if kind == "max" else observed >= threshold
        gates.append({"metric": metric, "observed": observed, "threshold": threshold,
                      "status": "PASS" if ok else "FAIL", "detail": detail})

    for comp in comparisons:
        det = f"{comp['other']} vs baseline"
        no_text = not any(c.kind == "text" for c in cases)
        # An invalid/incomparable comparison must never pass an explicit
        # gate: force observed to None (FAIL when text ran; SKIP only when
        # no text cases ran at all, via skip_if_none=no_text).
        comp_valid = bool(comp.get("valid", False))
        delta_observed = comp["delta_mean_nll"] if comp_valid else None
        ppl_observed = comp["perplexity_ratio"] if comp_valid else None
        add_gate(f"max_delta_nll[{comp['other']}]", delta_observed, args.max_delta_nll, "max", det, skip_if_none=no_text)
        add_gate(f"max_ppl_ratio[{comp['other']}]", ppl_observed, args.max_ppl_ratio, "max", det, skip_if_none=no_text)
    if headline_name:
        h = per_endpoint[headline_name]
        add_gate(f"min_needle_rate[{headline_name}]", h["needle_summary"]["rate"] if h["needle_summary"]["total"] else None,
                 args.min_needle_rate, "min", f"{headline_name} needle pass rate", skip_if_none=not h["needle_summary"]["total"])
        add_gate(f"min_tool_rate[{headline_name}]", h["tool_summary"]["rate"] if h["tool_summary"]["total"] else None,
                 args.min_tool_rate, "min", f"{headline_name} tool pass rate", skip_if_none=not h["tool_summary"]["total"])
        add_gate(f"min_tool_json_valid_rate[{headline_name}]", h["tool_summary"]["json_valid_rate"] if h["tool_summary"]["total"] else None,
                 args.min_tool_json_rate, "min", f"{headline_name} tool JSON-valid rate", skip_if_none=not h["tool_summary"]["total"])

    gate_failed = any(g["status"] == "FAIL" for g in gates)
    hard_failed = bool(errors)
    if hard_failed:
        verdict, exit_code = "FAIL (hard errors)", EXIT_HARD
    elif gate_failed:
        verdict, exit_code = "FAIL (gate)", EXIT_GATE
    else:
        verdict, exit_code = "PASS" if gates else "REPORT-ONLY (no hard errors)", EXIT_OK

    # Stored per-endpoint text keeps token ids/scored logprobs out of the JSON report except metrics:
    # they can be huge for long prompts. Per-case metrics are retained via text_metrics.
    report_endpoints = {}
    for ep in endpoints:
        res = per_endpoint[ep.name]
        report_endpoints[ep.name] = {
            "endpoint": res["endpoint"], "elapsed_s": res["elapsed_s"],
            "text_metrics": res["text_metrics"], "text_missing_case_ids": res["text_missing_case_ids"],
            "needle_summary": res["needle_summary"], "tool_summary": res["tool_summary"],
        }
    report = {
        "schema_version": SCHEMA_VERSION,
        "cases_path": str(cases_path),
        "case_counts": {k: sum(1 for c in cases if c.kind == k) for k in KINDS},
        "endpoints": {ep.name: {"name": ep.name, "url": ep.url, "model": ep.model, "role": ep.role} for ep in endpoints},
        "baseline": endpoints[0].name,
        "headline_candidate": headline_name,
        "thresholds": {"max_delta_nll": args.max_delta_nll, "max_ppl_ratio": args.max_ppl_ratio,
                       "min_needle_rate": args.min_needle_rate, "min_tool_rate": args.min_tool_rate,
                       "min_tool_json_rate": args.min_tool_json_rate},
        "per_endpoint": report_endpoints,
        "comparisons": comparisons,
        "gates": gates,
        "errors": errors,
        "verdict": verdict,
        "exit_code": exit_code,
    }
    try:
        write_report(args.out, report)
    except OSError as e:
        print(f"quality_ab: error writing --out {args.out!r}: {e}", file=sys.stderr)
        return EXIT_HARD
    for err in errors:
        print(f"quality_ab: error: {err}", file=sys.stderr)
    print_summary(report)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
