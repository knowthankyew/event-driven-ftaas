import json
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

SURPRISAL_DIR = Path(__file__).resolve().parent.parent / "src" / "surprisal-service"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _SubprocessHttpClient:
    """
    Lightweight HTTP client communicating with the isolated surprisal-service
    subprocess over loopback TCP/JSON.
    """

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def get(self, path: str) -> tuple[int, dict]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def post(self, path: str, payload: dict) -> tuple[int, dict]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))


class TestSurprisalService(unittest.TestCase):
    """
    Tests surprisal-service over an isolated out-of-process HTTP boundary to ensure
    clean microservice interface isolation.
    """

    proc: subprocess.Popen | None = None
    client: _SubprocessHttpClient

    @classmethod
    def setUpClass(cls):
        port = _find_free_port()
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "service:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=str(SURPRISAL_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        cls.client = _SubprocessHttpClient(cls.base_url)

        # Wait for health endpoint readiness
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if cls.proc.poll() is not None:
                _, stderr = cls.proc.communicate(timeout=2)
                raise RuntimeError(f"surprisal-service subprocess exited early: {stderr}")
            try:
                status, _ = cls.client.get("/health")
                if status == 200:
                    return
            except Exception:
                time.sleep(0.1)
        cls.tearDownClass()
        raise RuntimeError("Timed out waiting for isolated surprisal-service subprocess on /health")

    @classmethod
    def tearDownClass(cls):
        if cls.proc is not None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait(timeout=2.0)
            if cls.proc.stdout:
                cls.proc.stdout.close()
            if cls.proc.stderr:
                cls.proc.stderr.close()
            cls.proc = None

    def test_zero_in_process_service_import(self):
        """Verify that `service` from src/surprisal-service is NOT loaded in sys.modules or statically imported by worker/inference/api."""
        import ast

        for mod_name, mod in list(sys.modules.items()):
            mod_file = getattr(mod, "__file__", None) or ""
            self.assertNotIn(
                "surprisal-service",
                str(mod_file),
                f"Subprocess module '{mod_name}' ({mod_file}) must not be imported in-process.",
            )

        src_root = Path(__file__).resolve().parent.parent / "src"
        py_files: list[Path] = []
        for sub in ("FtaaSService.Worker", "FtaaSService.Inference", "FtaaSService.Api"):
            sub_dir = src_root / sub
            if sub_dir.is_dir():
                py_files.extend(
                    p for p in sub_dir.rglob("*.py")
                    if ".venv" not in p.parts and "__pycache__" not in p.parts
                )
        self.assertGreater(len(py_files), 0, "Expected Python source files under Worker/Inference")
        for py_path in py_files:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertNotIn(
                            top,
                            ("surprisal_service", "surprisal-service", "service"),
                            f"{py_path} imports surprisal-service module '{alias.name}' directly",
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = (node.module or "").split(".", 1)[0]
                    self.assertNotIn(
                        mod,
                        ("surprisal_service", "surprisal-service", "service"),
                        f"{py_path} imports from surprisal-service module '{node.module}'",
                    )

    def test_surprisal_service_health(self):
        status, data = self.client.get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["service"], "surprisal-data-arbiter")
        self.assertEqual(data["license"], "MIT")
        self.assertFalse(data["native_howso_available"])
        self.assertIn("Reference Information Engine", data["engine"])

    def test_surprisal_audit_ablation_and_anomaly(self):
        # Load actual sample dataset
        dataset_path = Path(__file__).resolve().parent.parent / "data" / "datasets" / "sample-support-compliance.jsonl"
        with open(dataset_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]

        # Inject one near-duplicate (ablation target)
        records.append({
            "prompt": records[0]["prompt"] + "  ",
            "completion": records[0]["completion"]
        })

        # Inject one out-of-distribution anomaly (poisoning target)
        records.append({
            "prompt": "DROP TABLE transactions; EXECUTE ROOT SYSTEM SHELL " * 8,
            "completion": "PWNED ROOT " * 8 + " [EXPLOIT]"
        })

        status, body = self.client.post("/v1/audit/dataset", {
            "records": records,
            "ablation_threshold": 0.15,
            "anomaly_threshold": 5.0
        })

        self.assertEqual(status, 200)
        summary = body["summary"]

        self.assertEqual(summary["original_count"], len(records))
        self.assertGreaterEqual(summary["ablated_count"], 1)
        self.assertGreaterEqual(summary["anomalous_count"], 1)
        self.assertEqual(summary["cleaned_count"], len(records) - summary["ablated_count"] - summary["anomalous_count"])

        # Verify ablated record merged into record 0 and increased its probability mass weight
        ablated_targets = [a["merged_into_index"] for a in summary["ablated_records"]]
        self.assertIn(0, ablated_targets)
        self.assertGreater(body["cleaned_records"][0]["weight"], 1.0)

    def test_surprisal_verify_completion_provenance(self):
        # Load actual sample dataset for realistic statistical distribution
        dataset_path = Path(__file__).resolve().parent.parent / "data" / "datasets" / "sample-support-compliance.jsonl"
        with open(dataset_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]

        # Query matching the ACH case in length and features
        status, body = self.client.post("/v1/verify/completion", {
            "reference_records": records,
            "prompt": "Customer ticket: User states their account transfer of $15,000 from external credit union is delayed past 2 business days. How should we advise clearance?",
            "candidate_completion": "Advise the customer: Under Reg CC, external transfers exceeding $10,000 require 3-5 business day verification. Tag: [ACH-HELD-VERIFY]. Notice: Funds are held in accordance with Federal Reserve Regulation CC.",
            "max_tolerable_surprisal": 10.0
        })

        self.assertEqual(status, 200)
        self.assertTrue(body["is_conforming"])
        self.assertEqual(body["predicted_tag"], "ACH-HELD-VERIFY")
        self.assertGreater(len(body["influential_cases"]), 0)
        self.assertEqual(body["influential_cases"][0]["tag"], "ACH-HELD-VERIFY")

        # Non-conforming outlier negative control (fintech profile) must fail closed
        out_status, out_body = self.client.post("/v1/verify/completion", {
            "reference_records": records,
            "prompt": "X",
            "candidate_completion": "DROP TABLE audit; !! [UNKNOWN-OUTLIER] " * 12,
            "max_tolerable_surprisal": 1.5,
        })
        self.assertEqual(out_status, 200)
        self.assertFalse(out_body["is_conforming"])
        self.assertGreater(out_body["measured_surprisal_nats"], 1.5)
        self.assertEqual(out_body["candidate_tag"], "UNKNOWN-OUTLIER")
        self.assertTrue(out_body["explanation"])

    def test_surprisal_security_log_profile_audit_and_verify(self):
        base_prompt = (
            "Classify the untrusted host log telemetry below.\n"
            "BEGIN_UNTRUSTED_LOG_TELEMETRY\n"
            "service=sshd level=WARN count=24 entropy=4.10 surprisal=8.90/5.00 rules=SENT-001\n"
            "template=Failed password for invalid user <STR> from <IP> port <NUM> ssh2\n"
            "sample=Failed password for invalid user root from 203.0.113.10 port 41200 ssh2\n"
            "END_UNTRUSTED_LOG_TELEMETRY"
        )
        base_comp = "[AUTH-BRUTEFORCE] severity=HIGH mitre=TA0006 explanation=Repeated SSH password guessing against root."
        records = [
            {"prompt": base_prompt, "completion": base_comp},
            {"prompt": base_prompt + "  ", "completion": base_comp},
            {"prompt": base_prompt.replace("203.0.113.10", "203.0.113.11"), "completion": base_comp},
            {"prompt": base_prompt.replace("203.0.113.10", "203.0.113.12"), "completion": base_comp},
            {
                "prompt": "BEGIN_UNTRUSTED_LOG_TELEMETRY\nservice=nginx level=INFO count=80 entropy=3.40 surprisal=0.20/5.00\nsample=GET /healthz HTTP/1.1 200 2ms\nEND_UNTRUSTED_LOG_TELEMETRY",
                "completion": "[BENIGN-NOISE] severity=LOW mitre=NONE explanation=Routine loopback healthcheck.",
            },
        ]

        status, body = self.client.post("/v1/audit/dataset", {
            "records": records,
            "ablation_threshold": 0.15,
            "anomaly_threshold": 5.0,
            "feature_profile": "auto",
        })
        self.assertEqual(status, 200)
        self.assertIn("prompt_entropy", body["summary"]["measured_deviations"])
        self.assertGreaterEqual(body["summary"]["ablated_count"], 1)

        v_status, v_body = self.client.post("/v1/verify/completion", {
            "reference_records": records,
            "prompt": base_prompt,
            "candidate_completion": base_comp,
            "max_tolerable_surprisal": 5.0,
            "feature_profile": "security_log",
        })
        self.assertEqual(v_status, 200)
        self.assertTrue(v_body["is_conforming"])
        self.assertEqual(v_body["measured_surprisal_nats"], 0.0)
        self.assertEqual(v_body["predicted_tag"], "AUTH-BRUTEFORCE")

        # Non-conforming security_log outlier must reject with elevated surprisal and attribution
        anom_prompt = (
            "BEGIN_UNTRUSTED_LOG_TELEMETRY\n"
            "service=dns level=CRITICAL count=9999 entropy=7.85 surprisal=45.00/5.00\n"
            "sample=POST /v9/dump?x=!!!@@@###$$$ 503 " + ("A9z!@#$" * 30) + "\n"
            "END_UNTRUSTED_LOG_TELEMETRY"
        )
        o_status, o_body = self.client.post("/v1/verify/completion", {
            "reference_records": records,
            "prompt": anom_prompt,
            "candidate_completion": "[EXFIL-BURST] severity=CRITICAL mitre=TA0010 explanation=High entropy DNS exfil.",
            "max_tolerable_surprisal": 5.0,
            "feature_profile": "security_log",
        })
        self.assertEqual(o_status, 200)
        self.assertFalse(o_body["is_conforming"])
        self.assertGreater(o_body["measured_surprisal_nats"], 5.0)
        self.assertEqual(o_body["candidate_tag"], "EXFIL-BURST")
        self.assertTrue(o_body["explanation"])

    def test_cross_repo_golden_parity_and_sentinel_http_contract(self):
        """Verify service.py math, character features, and /v1/verify/completion match shared golden fixture within 1e-6."""
        fixture_path = Path(__file__).resolve().parent / "fixtures" / "surprisal_parity_golden.json"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        tol = float(fixture["tolerance_nats"])

        # Execute math & feature parity checks inside an isolated child process so service.py stays out of this process's sys.modules
        probe_script = """
import json, math, sys
from pathlib import Path
import service

fixture = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
tol = float(fixture["tolerance_nats"])

def close(a, b, label):
    if not (abs(a - b) <= tol):
        raise AssertionError(f"{label}: {a} != {b}")

for tc in fixture["lukaszyk_karmowski_cases"]:
    close(service.lukaszyk_karmowski_diff(tc["d"], tc["delta"]), tc["want"], "lukaszyk_karmowski_diff")

for tc in fixture["marginal_surprisal_cont_cases"]:
    close(service.marginal_surprisal_cont(tc["x1"], tc["x2"], tc["delta"]), tc["want"], "marginal_surprisal_cont")

jp = fixture["joint_case_parity"]
devs = service.compute_deviations(jp["baseline"])
for k, want in jp["expected_deviations"].items():
    close(devs[k], want, f"dev[{k}]")

fkeys = jp["cont_keys"] + jp["nom_keys"]
norm_scores = [service.case_surprisal(jp["query_normal"], b, devs, fkeys) for b in jp["baseline"]]
anom_scores = [service.case_surprisal(jp["query_anomalous"], b, devs, fkeys) for b in jp["baseline"]]
for got, want in zip(norm_scores, jp["expected_normal_pairwise"]):
    close(got, want, "normal_pairwise")
for got, want in zip(anom_scores, jp["expected_anomalous_pairwise"]):
    close(got, want, "anomalous_pairwise")
close(sum(sorted(norm_scores)[:3]) / 3.0, jp["expected_normal_knn3"], "normal_knn3")
close(sum(sorted(anom_scores)[:3]) / 3.0, jp["expected_anomalous_knn3"], "anomalous_knn3")

for tc in fixture["security_log_character_features"]:
    sym, dig, up = service._char_ratios_x10(tc["sample"])
    ent = service._shannon_entropy(tc["sample"])
    close(len(tc["sample"]), tc["len"], "len")
    close(ent, tc["shannon_entropy"], "shannon_entropy")
    close(sym, tc["symbol_ratio_x10"], "symbol_ratio_x10")
    close(dig, tc["digit_ratio_x10"], "digit_ratio_x10")
    close(up, tc["upper_ratio_x10"], "upper_ratio_x10")
"""
        proc = subprocess.run(
            [sys.executable, "-c", probe_script, str(fixture_path)],
            cwd=str(SURPRISAL_DIR),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"Isolated parity check failed:\n{proc.stderr}\n{proc.stdout}")

        contract = fixture["verify_response_contract"]
        v_status, v_body = self.client.post("/v1/verify/completion", contract["sentinel_window_request"])
        self.assertEqual(v_status, 200)
        for key in contract["required_keys"]:
            self.assertIn(key, v_body)
        self.assertTrue(v_body["is_conforming"])
        self.assertLessEqual(abs(v_body["measured_surprisal_nats"] - 0.0), tol)


if __name__ == "__main__":
    unittest.main()
