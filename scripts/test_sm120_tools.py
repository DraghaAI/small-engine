"""CPU unit tests for SM120 MoE synthetic fixture and ABBA reduction helpers.

Run from repo root:
  python -m unittest scripts/test_sm120_tools.py -v
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import bench_gpu_roofline as bgr  # noqa: E402
import bench_sm120_moe as gate  # noqa: E402
import build_synthetic_w4 as w4  # noqa: E402


def _gzip_rows(path: Path) -> list[dict]:
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


class _MockOpenAIServer:
    def __init__(self, response_fn):
        self.response_fn = response_fn
        self.requests: list[tuple[str, dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                outer.requests.append((self.path, body))
                payload = json.dumps(outer.response_fn(body)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):  # noqa: A002
                return

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class SyntheticW4Tests(unittest.TestCase):
    def test_pattern_generator_is_prevalidated_and_exact(self):
        self.assertEqual(w4.DEFAULT_TOKENS, 420668)
        self.assertEqual(w4.DEFAULT_PATTERN_TOKEN, "</think>")
        self.assertEqual(
            len(w4.generate_pattern("</think>", w4.DEFAULT_TOKENS)),
            420668 * len("</think>"),
        )
        self.assertEqual(w4.generate_pattern("<|im_end|>", 7), "<|im_end|>" * 7)
        for bad_token in ("hello", "a", "", " special", "\n"):
            with self.assertRaises(w4.FixtureError):
                w4.generate_pattern(bad_token, 10)
        for bad_tokens in (0, -5, True, "10", 1.5):
            with self.assertRaises(w4.FixtureError):
                w4.generate_pattern("</think>", bad_tokens)

    def test_write_fixture_row_metadata_schema_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / "w4_synthetic_64_suite.jsonl.gz"
            request_out = tmp / "w4_synthetic_request.json"
            metadata = w4.write_fixture(
                out,
                tokens=64,
                seed=7,
                request_out=request_out,
            )
            rows = _gzip_rows(out)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertTrue(row["workload"].startswith("W4_"))
            self.assertEqual(row["step"], 1)
            self.assertEqual(row["path"], "/v1/completions")
            self.assertIs(row["synthetic"], True)
            self.assertIn("synthetic", row["workload"])
            self.assertEqual(row["seed"], 7)
            self.assertEqual(row["prompt_tokens_expected"], 64)
            body = row["request_body"]
            self.assertEqual(body["prompt"], "</think>" * 64)
            self.assertEqual(len(body["prompt"]), 64 * len("</think>"))
            self.assertIs(body["ignore_eos"], True)
            self.assertEqual(body["max_tokens"], 8)
            self.assertEqual(body["seed"], 7)
            self.assertIs(body["stream"], True)
            self.assertEqual(body["stream_options"], {"include_usage": True})
            self.assertEqual(row["orig_prompt_tokens"], 64)
            self.assertEqual(row["orig_tool_call_names"], [])
            self.assertEqual(request_out.read_text(encoding="utf-8").strip(), json.dumps(body, indent=2, allow_nan=False, sort_keys=True))

            self.assertIs(metadata["synthetic"], True)
            self.assertIs(metadata["is_historical_agentic_suite"], False)
            self.assertIn("not the historical", metadata["warning"])
            self.assertEqual(metadata["seed"], 7)
            self.assertEqual(metadata["expected_prompt_tokens"], 64)
            self.assertEqual(metadata["expected_completion_tokens"], 8)
            self.assertEqual(metadata["prompt_token_repeats"], 64)
            self.assertEqual(metadata["prompt_token_count_method"], "prevalidated_special_token_repeat")
            self.assertEqual(metadata["prompt_text_sha256"], w4.sha256_text(body["prompt"]))
            self.assertEqual(metadata["request_body_sha256"], w4.sha256_json(body))
            self.assertEqual(metadata["fixture_sha256"], w4.sha256_file(out))
            self.assertEqual(metadata["fixture_size_bytes"], out.stat().st_size)
            self.assertEqual(row["prompt_sha256"], metadata["prompt_text_sha256"])
            self.assertEqual(row["request_body_sha256"], metadata["request_body_sha256"])
            self.assertTrue((tmp / "w4_synthetic_64_suite.metadata.json").is_file())
            # Metadata content hash covers metadata before that field is added.
            saved = json.loads((tmp / "w4_synthetic_64_suite.metadata.json").read_text(encoding="utf-8"))
            claimed = saved.pop("metadata_content_sha256")
            self.assertEqual(claimed, w4.sha256_json(saved))

            # Existing bench runner contract: read_w4_turn selects this row.
            selected = bgr.read_w4_turn(out)
            self.assertEqual(selected["workload"], row["workload"])
            self.assertEqual(selected["step"], 1)
            self.assertEqual(selected["path"], "/v1/completions")

    def test_fixture_is_deterministic_given_seed_and_hashes_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            a = tmp / "a" / "w4_synthetic_32_suite.jsonl.gz"
            b = tmp / "b" / "w4_synthetic_32_suite.jsonl.gz"
            c = tmp / "c" / "w4_synthetic_32_suite.jsonl.gz"
            meta_a = w4.write_fixture(a, tokens=32, seed=11)
            meta_b = w4.write_fixture(b, tokens=32, seed=11)
            meta_c = w4.write_fixture(c, tokens=32, seed=12)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(meta_a["fixture_sha256"], meta_b["fixture_sha256"])
            self.assertEqual(meta_a["prompt_text_sha256"], meta_b["prompt_text_sha256"])
            self.assertEqual(meta_a["request_body_sha256"], meta_b["request_body_sha256"])
            self.assertNotEqual(a.read_bytes(), c.read_bytes())
            self.assertEqual(meta_c["seed"], 12)
            # Seed is preserved in the request body, so prompt text hash is
            # unchanged while request/fixture hashes must differ.
            self.assertEqual(meta_a["prompt_text_sha256"], meta_c["prompt_text_sha256"])
            self.assertNotEqual(meta_a["request_body_sha256"], meta_c["request_body_sha256"])
            self.assertNotEqual(meta_a["fixture_sha256"], meta_c["fixture_sha256"])
            self.assertEqual(_gzip_rows(c)[0]["request_body"]["seed"], 12)
            self.assertEqual(_gzip_rows(c)[0]["seed"], 12)

    def test_refuses_historical_names_and_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with self.assertRaises(w4.FixtureError):
                w4.validate_output_path(tmp / "agentic_suite.jsonl.gz")
            with self.assertRaises(w4.FixtureError):
                w4.validate_output_path(tmp / "real_world_agentic" / "w4_synthetic_x.jsonl.gz")
            with self.assertRaises(w4.FixtureError):
                w4.validate_output_path(tmp / "three_engine_bench" / "synthetic" / "x.jsonl.gz")
            with self.assertRaises(w4.FixtureError):
                w4.validate_output_path(tmp / "w4_plain.jsonl.gz")
            with self.assertRaises(w4.FixtureError):
                w4.validate_metadata_path(tmp / "agentic_suite.jsonl.gz")
            ok = tmp / "w4_synthetic_ok.jsonl.gz"
            self.assertEqual(w4.validate_output_path(ok), ok)
            rc = w4.main(["--out", str(tmp / "agentic_suite.jsonl.gz"), "--tokens", "8"])
            self.assertEqual(rc, 2)
            self.assertFalse((tmp / "agentic_suite.jsonl.gz").exists())

    def test_cli_main_writes_fixture_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / "cli_w4_synthetic_8_suite.jsonl.gz"
            rc = w4.main(["--out", str(out), "--tokens", "8", "--seed", "11"])
            self.assertEqual(rc, 0)
            meta = json.loads((tmp / "cli_w4_synthetic_8_suite.metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["expected_prompt_tokens"], 8)
            self.assertEqual(meta["seed"], 11)
            self.assertEqual(_gzip_rows(out)[0]["request_body"]["prompt"], "</think>" * 8)

    def test_server_verification_reads_prompt_tokens_and_rejects_mismatch(self):
        prompt = w4.generate_pattern("</think>", 17)

        def response_ok(body):
            self.assertEqual(body["prompt"], prompt)
            return {
                "id": "mock-1",
                "usage": {
                    "prompt_tokens": 17,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            }

        with _MockOpenAIServer(response_ok) as server:
            result = w4.verify_prompt_tokens(
                server.base_url,
                model="Qwen4-35B-A3B-FP8",
                prompt=prompt,
                expected_tokens=17,
                timeout=5.0,
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["observed_prompt_tokens"], 17)
            self.assertEqual(result["cached_tokens"], 0)
            self.assertTrue(result["cached_tokens_reported"])
            self.assertEqual(len(server.requests), 1)
            path, body = server.requests[0]
            self.assertEqual(path, "/v1/completions")
            self.assertEqual(body["prompt"], prompt)
            self.assertEqual(body["max_tokens"], 1)
            self.assertIs(body["stream"], False)

        def response_wrong(body):
            return {"id": "mock-2", "usage": {"prompt_tokens": 16, "completion_tokens": 1}}

        with _MockOpenAIServer(response_wrong) as server:
            with self.assertRaises(RuntimeError):
                w4.verify_prompt_tokens(
                    server.base_url,
                    model="Qwen4-35B-A3B-FP8",
                    prompt=prompt,
                    expected_tokens=17,
                    timeout=5.0,
                )

        with self.assertRaises(w4.FixtureError):
            w4.verify_prompt_tokens("not-a-url", model="m", prompt=prompt, expected_tokens=17)


class ReductionTests(unittest.TestCase):
    def make_samples(self, w4_values, tok_s=20000.0, tpot_ms=20.0):
        return {
            "w4_ttft_ms": list(w4_values),
            "prefill_8192/1_input_tok_s": [tok_s, tok_s],
            "W-fixed_c1_tpot_ms": [tpot_ms, tpot_ms],
        }

    def make_arm(self, case, w4_values, tok_s=20000.0, tpot_ms=20.0):
        return gate.make_arm_result(case, self.make_samples(w4_values, tok_s, tpot_ms))

    def passing_arms(self):
        return [
            self.make_arm("baseline", [100.0, 100.0], 20000.0, 20.0),
            self.make_arm("candidate", [95.0, 95.5], 21000.0, 20.1),
            self.make_arm("candidate", [94.5, 95.0], 21200.0, 20.1),
            self.make_arm("baseline", [100.5, 100.0], 20100.0, 20.0),
        ]

    def test_validate_w4_rows_accepts_exact_and_rejects_violations(self):
        good = {
            "ok": True,
            "prompt_tokens": 420668,
            "cached_tokens": 0,
            "completion_tokens": 8,
            "ttft_ms": 20000.0,
            "error": "",
        }
        summary = gate.validate_w4_rows([good, dict(good, ttft_ms=20010.0)], 420668, 8, 2)
        self.assertEqual(summary["rows_validated"], 2)
        self.assertEqual(summary["ttft_ms_median"], 20005.0)
        bad_variants = [
            {"ok": False},
            {"prompt_tokens": 420667},
            {"cached_tokens": 1},
            {"completion_tokens": 7},
            {"ttft_ms": 0.0},
            {"ttft_ms": float("nan")},
            {"ttft_ms": True},
            {"prompt_tokens": True},
        ]
        for patch in bad_variants:
            row = dict(good)
            row.update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                gate.validate_w4_rows([row], 420668, 8, 1)
        with self.assertRaises(ValueError):
            gate.validate_w4_rows([], 420668, 8, 1)
        with self.assertRaises(ValueError):
            gate.validate_w4_rows([good], 420668, 8, 2)

    def test_arm_samples_and_medians(self):
        arm = self.make_arm("baseline", [100.0, 102.0], 20000.0, 20.0)
        self.assertEqual(arm["medians"]["w4_ttft_ms"], 101.0)
        self.assertEqual(arm["medians"]["prefill_8192/1_input_tok_s"], 20000.0)
        for bad in (
            {},
            {"w4_ttft_ms": []},
            {"w4_ttft_ms": [0.0]},
            {"w4_ttft_ms": [float("nan")]},
            {"prefill_8192/1_input_tok_s": [20000.0]},
            {"w4_ttft_ms": [100.0, float("inf")]},
            {"w4_ttft_ms": [True]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gate.validate_arm_samples(bad)
        with self.assertRaises(ValueError):
            gate.validate_arm_samples({"w4_ttft_ms": [100.0]}, expected_w4_repeats=2)

    def test_abba_pass_matches_existing_evaluator_semantics(self):
        arms = self.passing_arms()
        verdict = gate.evaluate_abba_results(arms, 3.0)
        reference = bgr.evaluate_prefill_abba(arms, 3.0)
        self.assertTrue(verdict["passed"])
        for key in ("threshold_pct", "delta_pct", "w4_pair_delta_pct", "regressions", "passed"):
            self.assertEqual(verdict[key], reference[key])
        self.assertLess(verdict["delta_pct"]["w4_ttft_ms"], -3.0)
        self.assertTrue(all(pair < 0 for pair in verdict["w4_pair_delta_pct"]))
        self.assertEqual(verdict["regressions"], [])
        self.assertEqual(verdict["arm_cases"], ["baseline", "candidate", "candidate", "baseline"])

    def test_abba_fails_when_w4_improvement_not_over_three_percent(self):
        arms = [
            self.make_arm("baseline", [100.0, 100.0]),
            self.make_arm("candidate", [98.0, 98.0]),
            self.make_arm("candidate", [98.0, 98.0]),
            self.make_arm("baseline", [100.0, 100.0]),
        ]
        verdict = gate.evaluate_abba_results(arms, 3.0)
        self.assertFalse(verdict["passed"])
        self.assertGreater(verdict["delta_pct"]["w4_ttft_ms"], -3.0)
        self.assertTrue(all(pair < 0 for pair in verdict["w4_pair_delta_pct"]))

    def test_abba_fails_when_one_adjacent_pair_does_not_improve(self):
        arms = [
            self.make_arm("baseline", [100.0, 100.0]),
            self.make_arm("candidate", [103.0, 103.0]),
            self.make_arm("candidate", [90.0, 90.0]),
            self.make_arm("baseline", [120.0, 120.0]),
        ]
        verdict = gate.evaluate_abba_results(arms, 3.0)
        self.assertFalse(verdict["passed"])
        self.assertLess(verdict["delta_pct"]["w4_ttft_ms"], -3.0)
        self.assertGreater(max(verdict["w4_pair_delta_pct"]), 0.0)

    def test_abba_fails_on_ms_or_throughput_regression_over_three_percent(self):
        arms = [
            self.make_arm("baseline", [100.0, 100.0], tpot_ms=20.0),
            self.make_arm("candidate", [95.0, 95.0], tpot_ms=21.0),
            self.make_arm("candidate", [95.0, 95.0], tpot_ms=21.0),
            self.make_arm("baseline", [100.0, 100.0], tpot_ms=20.0),
        ]
        verdict = gate.evaluate_abba_results(arms, 3.0)
        self.assertFalse(verdict["passed"])
        self.assertIn("W-fixed_c1_tpot_ms", verdict["regressions"])

        arms = [
            self.make_arm("baseline", [100.0, 100.0], tok_s=20000.0),
            self.make_arm("candidate", [95.0, 95.0], tok_s=19000.0),
            self.make_arm("candidate", [95.0, 95.0], tok_s=19000.0),
            self.make_arm("baseline", [100.0, 100.0], tok_s=20000.0),
        ]
        verdict = gate.evaluate_abba_results(arms, 3.0)
        self.assertFalse(verdict["passed"])
        self.assertIn("prefill_8192/1_input_tok_s", verdict["regressions"])

    def test_abba_reduction_rejects_invalid_inputs(self):
        arms = self.passing_arms()
        with self.assertRaises(ValueError):
            gate.evaluate_abba_results(arms[:3], 3.0)
        with self.assertRaises(ValueError):
            gate.evaluate_abba_results(arms, 0.0)
        unmatched = [dict(a, samples={**a["samples"], "extra_metric": [1.0]}) for a in arms]
        # medians also need the key for our pre-check; use both to exercise evaluator path.
        for a in unmatched[1:]:
            a["medians"] = dict(a["medians"], extra_metric=1.0)
            a["samples"] = dict(a["samples"], extra_metric=[1.0])
        with self.assertRaises(ValueError):
            gate.evaluate_abba_results(unmatched, 3.0)
        bad_order = [
            dict(arms[0], case="baseline"),
            dict(arms[1], case="candidate"),
            dict(arms[2], case="other"),
            dict(arms[3], case="baseline"),
        ]
        with self.assertRaises(ValueError):
            gate.evaluate_abba_results(bad_order, 3.0)
        with self.assertRaises(ValueError):
            self.make_arm("candidate", [100.0, float("nan")])

    def test_env_overrides_parse_and_reject_reserved_or_malformed(self):
        self.assertEqual(
            gate.parse_env_overrides(["DRAGHAENGINE_MOE_SCATTER_F4=1", "FOO=a=b"]),
            {"DRAGHAENGINE_MOE_SCATTER_F4": "1", "FOO": "a=b"},
        )
        self.assertEqual(gate.parse_env_overrides(None), {})
        for items in (
            ["NO_EQUALS"],
            ["=1"],
            ["BAD KEY=1"],
            ["DRAGHAENGINE_CUDA_SHIM_DIR=/tmp/x"],
            ["DRAGHAENGINE_PROFILE=fast"],
        ):
            with self.subTest(items=items), self.assertRaises(ValueError):
                gate.parse_env_overrides(items)

    def test_build_manifest_hashes_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "repo" / "scripts").mkdir(parents=True)
            (root / "repo" / "scripts" / "bench_gpu_roofline.py").write_text("# dummy\n", encoding="utf-8")
            (root / "repo" / "scripts" / "bench_sm120_moe.py").write_text("# dummy\n", encoding="utf-8")
            (root / "base_bin").write_bytes(b"baseline binary")
            (root / "cand_bin").write_bytes(b"candidate binary")
            (root / "base_shim").mkdir()
            (root / "base_shim" / "libdragha_engine_gemm_moe.so").write_bytes(b"base shim")
            (root / "cand_shim").mkdir()
            (root / "cand_shim" / "libdragha_engine_gemm_moe.so").write_bytes(b"cand shim")
            (root / "model").mkdir()
            (root / "model" / "config.json").write_text("{}", encoding="utf-8")
            (root / "suite.jsonl.gz").write_bytes(b"suite")
            kwargs = dict(
                baseline_binary=root / "base_bin",
                baseline_shim_dir=root / "base_shim",
                candidate_binary=root / "cand_bin",
                candidate_shim_dir=root / "cand_shim",
                model_path=root / "model",
                suite=root / "suite.jsonl.gz",
                repo=root / "repo",
            )
            manifest = gate.build_manifest(**kwargs)
            self.assertEqual(manifest["baseline_binary"]["sha256"], gate.sha256_file(root / "base_bin"))
            self.assertEqual(manifest["candidate_binary"]["size_bytes"], len(b"candidate binary"))
            self.assertEqual(manifest["baseline_shim_dir"]["library_count"], 1)
            self.assertIn("libdragha_engine_gemm_moe.so", manifest["baseline_shim_dir"]["libraries"])
            self.assertEqual(manifest["suite"]["sha256"], gate.sha256_file(root / "suite.jsonl.gz"))
            self.assertIn("bench_gpu_roofline.py", manifest["scripts"])
            self.assertIn("config.json", manifest["model_files"])
            fp1 = gate.artifact_fingerprint(manifest)
            manifest["generated_at_utc"] = "1999-01-01T00:00:00Z"
            self.assertEqual(gate.artifact_fingerprint(manifest), fp1)
            (root / "cand_bin").write_bytes(b"candidate binary changed")
            manifest2 = gate.build_manifest(**kwargs)
            self.assertNotEqual(gate.artifact_fingerprint(manifest2), fp1)
            with self.assertRaises(FileNotFoundError):
                gate.build_manifest(**dict(kwargs, suite=root / "missing.jsonl.gz"))

    def test_reduce_from_run_dir_is_cpu_only_and_writes_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_out = Path(tmp) / "run1"
            run_out.mkdir()
            arms = self.passing_arms()
            payloads = []
            for index, (case, arm) in enumerate(
                zip(["baseline", "candidate", "candidate", "baseline"], arms), 1
            ):
                payloads.append(
                    {
                        "index": index,
                        "case": case,
                        "binary": "dummy",
                        "shim_dir": "dummy",
                        "env_overrides": {},
                        "w4_validation": {"rows_validated": 2},
                        "result": arm,
                    }
                )
            (run_out / "arms.json").write_text(
                json.dumps({"schema": 1, "arms": payloads}) + "\n", encoding="utf-8"
            )
            (run_out / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "artifact_fingerprint": "abc123",
                        "artifacts_unchanged_during_run": True,
                        "config": {"threshold_pct": 3.0},
                        "suite": {"workload": "W4_synthetic_special_pattern_64"},
                        "artifacts": {
                            "baseline_binary": {"sha256": "b"},
                            "candidate_binary": {"sha256": "c"},
                            "baseline_shim_dir": {"path": "baseline"},
                            "candidate_shim_dir": {"path": "candidate"},
                            "suite": {"sha256": "s"},
                            "model_files": {},
                            "scripts": {},
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            doc = gate.reduce_from_run_dir(run_out)
            self.assertTrue(doc["passed"])
            self.assertLess(doc["w4_ttft_delta_pct"], -3.0)
            self.assertTrue((run_out / "verdict.json").is_file())
            saved = json.loads((run_out / "verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["manifest"]["artifact_fingerprint"], "abc123")
            self.assertEqual(saved["suite"]["workload"], "W4_synthetic_special_pattern_64")
            self.assertEqual(saved["arms"][0]["case"], "baseline")
            # Threshold override changes the verdict and CLI exit code.
            strict = gate.reduce_from_run_dir(run_out, threshold_pct=10.0, out_path=run_out / "strict.json")
            self.assertFalse(strict["passed"])
            self.assertEqual(gate.main(["reduce", "--run-out", str(run_out)]), 0)
            self.assertEqual(
                gate.main(["reduce", "--run-out", str(run_out), "--threshold-pct", "10"]), 1
            )

    def test_run_gate_orchestration_with_fake_roofline_then_reduce(self):
        import argparse
        import contextlib

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            base_bin = root / "base_bin"
            cand_bin = root / "cand_bin"
            base_bin.write_bytes(b"base binary")
            cand_bin.write_bytes(b"cand binary")
            base_shim = root / "base_shim"
            cand_shim = root / "cand_shim"
            base_shim.mkdir()
            cand_shim.mkdir()
            (base_shim / "libdragha_engine_gemm_moe.so").write_bytes(b"base shim")
            (cand_shim / "libdragha_engine_gemm_moe.so").write_bytes(b"cand shim")
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text("{}", encoding="utf-8")
            suite = root / "w4_synthetic_64_suite.jsonl.gz"
            w4.write_fixture(suite, tokens=64)

            class FakeRoofline:
                evaluate_prefill_abba = staticmethod(bgr.evaluate_prefill_abba)

                @staticmethod
                def read_w4_turn(path):
                    return bgr.read_w4_turn(path)

                @staticmethod
                def artifact_hashes(arm_args):
                    return {"binary": str(arm_args.binary)}

                @staticmethod
                @contextlib.contextmanager
                def perf_server(arm_args, overrides, arm_dir):
                    (arm_dir / "server-config.json").write_text(
                        json.dumps({"overrides": overrides}), encoding="utf-8"
                    )
                    yield ("http://127.0.0.1:1", 123)

                @staticmethod
                def prefill_screen(arm_args, output, url, pid, turn):
                    is_base = arm_args.shim_dir.name == "base_shim"
                    ttft = (
                        [100.0 + i for i in range(arm_args.w4_repeats)]
                        if is_base
                        else [95.0 + 0.5 * i for i in range(arm_args.w4_repeats)]
                    )
                    rows = [
                        {
                            "ok": True,
                            "prompt_tokens": arm_args.w4_tokens,
                            "cached_tokens": 0,
                            "completion_tokens": 8,
                            "ttft_ms": value,
                            "error": "",
                        }
                        for value in ttft
                    ]
                    (Path(output) / "w4.json").write_text(
                        json.dumps(rows), encoding="utf-8"
                    )
                    tok = 20000.0 if is_base else 21000.0
                    return {
                        "w4_ttft_ms": ttft,
                        "prefill_8192/1_input_tok_s": [tok, tok],
                        "prefill_16384/1_input_tok_s": [tok, tok],
                    }

                @staticmethod
                def decode_screen(arm_args, output, url, pid):
                    return {
                        "W-fixed_c1_tpot_ms": [20.0, 20.0],
                        "W-fixed_c1_out_tok_s": [250.0, 250.0],
                    }

            out = root / "run_out"
            args = argparse.Namespace(
                repo=repo,
                baseline_binary=base_bin,
                baseline_shim_dir=base_shim,
                candidate_binary=cand_bin,
                candidate_shim_dir=cand_shim,
                model_path=model,
                model="Qwen4-35B-A3B-FP8",
                suite=suite,
                w4_tokens=64,
                w4_repeats=2,
                decode_repeats=1,
                prefill_chunk=8192,
                candidate_name="candidate",
                candidate_env=["DRAGHAENGINE_MOE_SCATTER_F4=1"],
                baseline_env=[],
                threshold_pct=3.0,
                out=out,
            )
            old_load = gate.load_roofline
            old_run = gate.subprocess.run

            def fake_run(cmd, **kwargs):
                self.assertEqual(cmd[:2], ["nvidia-smi", "-q"])
                if kwargs.get("stdout") is not None:
                    kwargs["stdout"].write("fake gpu\n")

                class Result:
                    returncode = 0

                return Result()

            gate.load_roofline = lambda: FakeRoofline
            gate.subprocess.run = fake_run
            try:
                rc = gate.run_gate(args)
            finally:
                gate.load_roofline = old_load
                gate.subprocess.run = old_run
            self.assertEqual(rc, 0)
            verdict = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
            self.assertTrue(verdict["passed"])
            self.assertLess(verdict["w4_ttft_delta_pct"], -3.0)
            self.assertEqual(
                verdict["config"]["candidate_env"], {"DRAGHAENGINE_MOE_SCATTER_F4": "1"}
            )
            self.assertEqual(
                verdict["config"]["abba_order"],
                ["baseline", "candidate", "candidate", "baseline"],
            )
            self.assertTrue((out / "manifest.json").is_file())
            self.assertTrue((out / "arms.json").is_file())
            arms = json.loads((out / "arms.json").read_text(encoding="utf-8"))["arms"]
            self.assertEqual(
                [a["case"] for a in arms],
                ["baseline", "candidate", "candidate", "baseline"],
            )
            self.assertEqual(len([a for a in arms if a["env_overrides"]]), 2)
            self.assertIs(verdict["manifest"]["artifacts_unchanged_during_run"], True)
            reduced = gate.reduce_from_run_dir(out, out_path=out / "verdict-reduced.json")
            self.assertTrue(reduced["passed"])
            self.assertEqual(
                reduced["suite"]["workload"], "W4_synthetic_special_pattern_64"
            )


if __name__ == "__main__":
    unittest.main()
