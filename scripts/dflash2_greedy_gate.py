"""Compare nonstreaming greedy native responses, including pre-parser token IDs.
Run with an isolated, instrumented genai_perf_server (see docs/dflash2-parity.md).
"""
import argparse
import gzip
import json
import pathlib
import re
import urllib.request


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def read_tokens(log, offset):
    with log.open("rb") as source:
        source.seek(offset)
        return [int(v) for v in re.findall(rb"^\[parity-token\] (\d+)\r?$",
                                           source.read(), re.MULTILINE)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--log", required=True, type=pathlib.Path)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--reference", type=pathlib.Path)
    args = ap.parse_args()
    cases = [
        ("code", {"messages": [{"role": "user", "content":
            "Write a Rust function that parses an HTTP header block into a HashMap."}],
            "max_tokens": 256}),
        ("prose", {"messages": [{"role": "user", "content":
            "Explain B-tree versus B+tree storage with a concrete example."}],
            "max_tokens": 256}),
    ]
    with gzip.open(args.suite, "rt", encoding="utf-8") as source:
        record = next(json.loads(line) for line in source if line.strip())
    cases.append(("agent_tool", dict(record["request_body"], max_tokens=1536)))
    result = {}
    for name, case in cases:
        body = dict(case, model=args.model, stream=False, temperature=0,
                    reasoning_effort="high")
        body.pop("max_completion_tokens", None)
        offset = args.log.stat().st_size
        obj = post(args.url.rstrip("/") + "/v1/chat/completions", body)
        ids = read_tokens(args.log, offset)
        if not ids or len(ids) != obj["usage"]["completion_tokens"]:
            raise RuntimeError(f"{name}: incomplete raw token trace")
        choice = obj["choices"][0]
        msg = choice["message"]
        calls = [c["function"] for c in msg.get("tool_calls") or []]
        for call in calls:
            json.loads(call["arguments"])
        if name == "agent_tool" and not calls:
            raise RuntimeError("agent_tool: missing tool call")
        result[name] = dict(ids=ids, finish=choice["finish_reason"],
                            content=msg.get("content"), reasoning=msg.get("reasoning_content"),
                            tools=calls)
    args.out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    if args.reference:
        ref = json.loads(args.reference.read_text(encoding="utf-8"))
        if ref.keys() != result.keys():
            raise SystemExit("fixture mismatch")
        failed = False
        for name, row in result.items():
            expected = ref[name]
            fields = [key for key in row if row[key] != expected[key]]
            if fields:
                failed = True
                a, b = row["ids"], expected["ids"]
                first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                             min(len(a), len(b)))
                print(f"{name}: different {fields}; common token prefix {first}/{len(b)}")
        if failed:
            raise SystemExit(1)
        print("Exact match on all greedy fixtures")


if __name__ == "__main__":
    main()
