"""Regression tests for sync_docs.py hardening and claims verification."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import sync_docs  # noqa: E402


def _write(tmp: Path, name: str, text: str) -> Path:
    p = tmp / name
    p.write_text(text, encoding="utf-8")
    return p


class TestExtractPythonConstant(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def test_min_wrapped_getenv_returns_default_not_clamp(self):
        # Mirrors bitnet_engine.py: BFS over the AST hits the literal 255 before "240".
        f = _write(self.tmp, "m.py",
                   "import os\nX = min(int(os.getenv('X', '240')), 255)\n")
        self.assertEqual(sync_docs.extract_python_constant(f, "X"), 240)

    def test_plain_int_getenv(self):
        f = _write(self.tmp, "m.py",
                   "import os\nX = int(os.getenv('X', '16'))\n")
        self.assertEqual(sync_docs.extract_python_constant(f, "X"), 16)

    def test_unsupported_expression_fails_closed(self):
        # Old code returned 7 (first int literal found anywhere in the call).
        f = _write(self.tmp, "m.py", "X = compute(7)\n")
        with self.assertRaises(ValueError):
            sync_docs.extract_python_constant(f, "X")

    def test_regex_fallback_removed(self):
        # Old code fell back to "first digit run on the line" for non-Assign shapes.
        f = _write(self.tmp, "m.py", "X: int = compute(9)\n")
        with self.assertRaises((ValueError, FileNotFoundError)):
            sync_docs.extract_python_constant(f, "X")


class TestFormatRules(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        (self.root / "a.json").write_text(
            json.dumps({"s": {"ci": [0.673, 0.919], "pct": 82.857}}), encoding="utf-8")

    def tearDown(self):
        self._td.cleanup()

    def _resolve(self, cfg):
        cfg = {"source_artifact": "a.json", **cfg}
        return sync_docs.resolve_claim_value("c", cfg, repo_root=self.root)

    def test_named_ci_rule_renders(self):
        self.assertEqual(self._resolve({"json_path": "s.ci", "format_rule": "ci_pct"}),
                         "[67.3%, 91.9%]")

    def test_list_value_with_non_named_rule_fails_closed(self):
        # Old code silently ignored format_rule for 2-element lists.
        with self.assertRaises(ValueError):
            self._resolve({"json_path": "s.ci", "format_rule": "{value}"})

    def test_expression_in_format_string_gives_clear_error(self):
        with self.assertRaises(ValueError) as ctx:
            self._resolve({"json_path": "s.pct", "format_rule": "{value*100:.1f}"})
        self.assertIn("format_rule", str(ctx.exception))

    def test_scalar_rule_unchanged(self):
        self.assertEqual(self._resolve({"json_path": "s.pct", "format_rule": "{value:.1f}%"}),
                         "82.9%")

    def test_registry_has_no_expression_style_format_rules(self):
        reg = json.loads((REPO_ROOT / "docs" / "claims_registry.json").read_text(encoding="utf-8"))
        bad = [k for k, v in reg["claims"].items() if "[0]" in v.get("format_rule", "")]
        self.assertEqual(bad, [], f"registry claims with dead expression-style format_rule: {bad}")


class TestMainOutput(unittest.TestCase):
    def _run_main(self, ast_result):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["sync_docs.py", "--check"]), \
             mock.patch.object(sync_docs, "independent_recompute_metrics", return_value=(True, [])), \
             mock.patch.object(sync_docs, "lint_script_conclusions", return_value=ast_result), \
             mock.patch.object(sync_docs, "sync_document", return_value=(True, [])), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                sync_docs.main()
        return ctx.exception.code, out.getvalue(), err.getvalue()

    def test_no_pass_banner_when_ast_lint_fails(self):
        code, out, err = self._run_main((False, ["boom"]))
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] boom", err)
        self.assertNotIn("[PASS] Script conclusion", out)

    def test_pass_banner_when_ast_lint_passes(self):
        code, out, _ = self._run_main((True, []))
        self.assertEqual(code, 0)
        self.assertIn("[PASS] Script conclusion", out)

    def test_check_and_write_are_mutually_exclusive(self):
        with mock.patch.object(sys, "argv", ["sync_docs.py", "--check", "--write"]), \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                sync_docs.main()
        self.assertEqual(ctx.exception.code, 2)


class TestRecomputeHardening(unittest.TestCase):
    """Fixtures exercise independent_recompute_metrics; see sync_docs_recompute_hardening.patch."""

    @staticmethod
    def _artifact(n=35, hits=29, **over):
        qs = [{"id": f"q{i}", "rankings": {"bm25": {
            "top1_hit": i < hits, "top3_hit": i < hits, "rr": 1.0 if i < hits else 0.0}}} for i in range(n)]
        ci1 = sync_docs.independent_wilson_score_interval(hits, n)
        summ = {"bm25": {"top1_hits": hits, "top3_hits": hits, "mrr": hits / n,
                         "top1_recall_pct": round(100 * hits / n, 1), "top3_recall_pct": round(100 * hits / n, 1),
                         "top1_ci_95": list(ci1), "top3_ci_95": list(ci1)}}
        art = {"full_corpus_benchmark": {"queries_count": n, "query_details": qs, "summary": summ}}
        art["full_corpus_benchmark"].update(over)
        return art

    def _check(self, art):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "b.json"
            p.write_text(json.dumps(art), encoding="utf-8")
            return sync_docs.independent_recompute_metrics(p)

    def test_consistent_artifact_passes(self):
        ok, errs = self._check(self._artifact())
        self.assertTrue(ok, errs)

    def test_missing_query_details_fails_closed(self):
        ok, errs = self._check({"full_corpus_benchmark": {"summary": {}}})
        self.assertFalse(ok)
        self.assertTrue(any("no full_corpus_benchmark.query_details" in e for e in errs), errs)

    def test_wrong_top3_ci_detected(self):
        art = self._artifact()
        art["full_corpus_benchmark"]["summary"]["bm25"]["top3_ci_95"] = [0.5, 0.6]
        ok, errs = self._check(art)
        self.assertFalse(ok)
        self.assertTrue(any("top3_ci_95" in e for e in errs), errs)

    def test_wrong_rendered_percentage_detected(self):
        art = self._artifact()
        art["full_corpus_benchmark"]["summary"]["bm25"]["top1_recall_pct"] = 88.6
        ok, errs = self._check(art)
        self.assertFalse(ok)
        self.assertTrue(any("top1_recall_pct" in e for e in errs), errs)

    def test_queries_count_mismatch_detected(self):
        ok, errs = self._check(self._artifact(queries_count=40))
        self.assertFalse(ok)
        self.assertTrue(any("queries_count" in e for e in errs), errs)

    def test_hit_flag_disagreeing_with_rr_detected(self):
        art = self._artifact()
        art["full_corpus_benchmark"]["query_details"][0]["rankings"]["bm25"]["rr"] = 0.25
        ok, errs = self._check(art)
        self.assertFalse(ok)
        self.assertTrue(any("disagree with rr=0.25" in e for e in errs), errs)

    def test_summary_method_without_records_detected(self):
        art = self._artifact()
        art["full_corpus_benchmark"]["summary"]["ghost"] = dict(art["full_corpus_benchmark"]["summary"]["bm25"])
        ok, errs = self._check(art)
        self.assertFalse(ok)
        self.assertTrue(any("ghost" in e for e in errs), errs)

    def test_derived_rank_mismatch_warning(self):
        art = self._artifact(n=2, hits=2)
        # Add ranked_ids and relevant_ids where derived rank doesn't match top1_hit
        art["full_corpus_benchmark"]["query_details"][0]["relevant_ids"] = ["target_chunk"]
        art["full_corpus_benchmark"]["query_details"][0]["rankings"]["bm25"]["ranked_ids"] = ["other_chunk", "target_chunk"]
        # Stored says top1_hit=True, but ranked_ids has target at rank 2 -> must fail closed
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            ok, errs = self._check(art)
        self.assertFalse(ok)
        self.assertIn("[WARN]", buf.getvalue())
        self.assertIn("disagree with derived rank 2", buf.getvalue())
        self.assertTrue(any("disagree with derived rank 2" in e for e in errs))


class TestClaimTermsValidation(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        (self.tmp / "evidence.py").write_text("def verify_all_sources():\n    pass\n", encoding="utf-8")
        self.reg_file = self.tmp / "claims_registry.json"
        self.reg_file.write_text(
            json.dumps(
                {
                    "version": "2.0.0",
                    "claim_terms": {
                        "verified": {
                            "term": "verified",
                            "evidence": ["evidence.py:verify_all_sources"],
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self._td.cleanup()

    def test_valid_claim_term_passes(self):
        text = "This statute is <!-- claim_term:verified -->verified<!-- /claim_term --> by the parser."
        ok, errs = sync_docs.lint_prose_and_words(
            text, "test.md", registry_path=self.reg_file, repo_root=self.tmp
        )
        self.assertTrue(ok, errs)

    def test_unregistered_claim_term_fails(self):
        text = "This statute is <!-- claim_term:unregistered -->verified<!-- /claim_term --> by the parser."
        ok, errs = sync_docs.lint_prose_and_words(
            text, "test.md", registry_path=self.reg_file, repo_root=self.tmp
        )
        self.assertFalse(ok)
        self.assertTrue(any("unknown claim_term ID 'unregistered'" in e for e in errs))

    def test_mismatched_claim_term_text_fails(self):
        text = "This statute is <!-- claim_term:verified -->authentic<!-- /claim_term --> by the parser."
        ok, errs = sync_docs.lint_prose_and_words(
            text, "test.md", registry_path=self.reg_file, repo_root=self.tmp
        )
        self.assertFalse(ok)
        self.assertTrue(any("does not match registered term" in e for e in errs))

    def test_missing_claim_term_evidence_fails_closed(self):
        bad_reg = self.tmp / "bad_reg.json"
        bad_reg.write_text(
            json.dumps({"version": "2.0.0", "claim_terms": {"verified": {"term": "verified"}}}),
            encoding="utf-8",
        )
        text = "This statute is <!-- claim_term:verified -->verified<!-- /claim_term -->."
        ok, errs = sync_docs.lint_prose_and_words(
            text, "test.md", registry_path=bad_reg, repo_root=self.tmp
        )
        self.assertFalse(ok)
        self.assertTrue(any("missing required non-empty 'evidence'" in e for e in errs), errs)


class TestHardenedClaimsBackport(unittest.TestCase):
    def test_strict_json_rejects_nan_float_overflow_and_duplicate_keys(self):
        for bad_raw, sub in (
            ('{"v": NaN}', "Non-standard non-finite"),
            ('{"v": 1e309}', "Non-finite JSON floating-point"),
            ('{"k": 1, "k": 2}', "Duplicate JSON object member"),
        ):
            with self.assertRaises(ValueError) as ctx:
                sync_docs._loads_strict_json(bad_raw)
            self.assertIn(sub, str(ctx.exception))

    def test_personal_host_paths_and_unified_prohibited_words(self):
        reg_path = REPO_ROOT / "docs" / "claims_registry.json"
        for leaked in (
            "Path /Users/alice/ml",
            "Path /home/alice/ml",
            r"Path C:\Users\alice\ml",
        ):
            ok, errs = sync_docs.lint_prose_and_words(leaked, "doc.md", registry_path=reg_path)
            self.assertFalse(ok, leaked)
            self.assertTrue(any("Personal path leak" in e for e in errs), errs)

        ok_p, errs_p = sync_docs.lint_prose_and_words(
            "This model is rock solid and infinitely scalable.", "doc.md", registry_path=reg_path
        )
        self.assertFalse(ok_p)
        self.assertGreaterEqual(len(errs_p), 2)
        self.assertTrue(any("rock solid" in e for e in errs_p), errs_p)
        self.assertTrue(any("infinitely scalable" in e for e in errs_p), errs_p)

    def test_validate_claims_registry_passes_committed_and_catches_orphans(self):
        reg_path = REPO_ROOT / "docs" / "claims_registry.json"
        ok, errs = sync_docs.validate_claims_registry(reg_path, repo_root=REPO_ROOT)
        self.assertTrue(ok, errs)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "docs").mkdir()
            (tmp_root / "a.json").write_text('{"x": 1}', encoding="utf-8")
            bad = tmp_root / "docs" / "reg.json"
            bad.write_text(
                json.dumps(
                    {
                        "version": "2.0.0",
                        "claims": {
                            "orphan": {
                                "source_artifact": "a.json",
                                "json_path": "x",
                                "format_rule": "{value}",
                                "used_in": [],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            ok_b, errs_b = sync_docs.validate_claims_registry(bad, repo_root=tmp_root)
            self.assertFalse(ok_b)
            self.assertTrue(any("orphaned claim" in e for e in errs_b), errs_b)

    def test_cross_doc_marker_linter_and_empirical_header_bypass_blocked(self):
        reg_path = REPO_ROOT / "docs" / "claims_registry.json"

        ok_fence, errs_fence = sync_docs.lint_claim_markers_and_regions(
            "```markdown\n<!-- claim:fake -->1<!-- /claim -->\n<!-- BEGIN_EMPIRICAL -->\n```\n",
            "doc.md",
            registry_path=reg_path,
        )
        self.assertTrue(ok_fence, errs_fence)

        for bad_doc, sub in (
            ("<!-- claim:nonexistent_xyz -->1<!-- /claim -->", "unknown claim ID"),
            ("<!-- claim:bm25_mrr -->0.89", "unclosed"),
            ("orphan <!-- /claim -->", "orphan closing"),
            ("<!-- BEGIN_RETRIEVAL_BENCHMARK_TABLE -->\n| A | B | C |\n", "unbalanced empirical delimiters"),
        ):
            ok_m, errs_m = sync_docs.lint_claim_markers_and_regions(bad_doc, "doc.md", registry_path=reg_path)
            self.assertFalse(ok_m, bad_doc)
            self.assertTrue(any(sub in e for e in errs_m), (bad_doc, errs_m))

        # Data row mentioning "Top-1" must NOT bypass unmanaged-digit detection in empirical table!
        bypass_tbl = (
            "<!-- BEGIN_RETRIEVAL_BENCHMARK_TABLE -->\n"
            "| Retrieval Method | Top-1 Recall | Role |\n"
            "| :--- | :--- | :--- |\n"
            "| **Fake** | Top-1 99.9% | Baseline |\n"
            "<!-- END_RETRIEVAL_BENCHMARK_TABLE -->\n"
        )
        ok_b, errs_b = sync_docs.check_empirical_regions(bypass_tbl, "bypass.md")
        self.assertFalse(ok_b)
        self.assertTrue(any("unmanaged digits" in e for e in errs_b), errs_b)

    def test_recompute_rejects_string_bool_flags_and_ast_skips_format_specs(self):
        art = TestRecomputeHardening._artifact(n=2, hits=1)
        art["full_corpus_benchmark"]["query_details"][1]["rankings"]["bm25"]["top1_hit"] = "false"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_bool.json"
            p.write_text(json.dumps(art), encoding="utf-8")
            ok, errs = sync_docs.independent_recompute_metrics(p)
            self.assertFalse(ok)
            self.assertTrue(any("must be booleans" in e for e in errs), errs)

            sdir = Path(tmp) / "scripts"
            sdir.mkdir()
            (sdir / "sample_bench.py").write_text(
                'def build_conclusion(mrr):\n    return f"Measured MRR {mrr:.4f}"\n',
                encoding="utf-8",
            )
            ok_ast, errs_ast = sync_docs.lint_script_conclusions(sdir)
            self.assertTrue(ok_ast, errs_ast)


if __name__ == "__main__":
    unittest.main()
