import os
import json
import types
import socket
import shutil
import tempfile
import unittest
import urllib.request
from unittest import mock
import sys
from pathlib import Path

# Add worker directory to sys.path
worker_dir = Path(__file__).resolve().parent.parent / "src" / "FtaaSService.Worker"
sys.path.insert(0, str(worker_dir))

from exporter import export_to_edge_onnx, compute_file_sha256

class TestOnnxExporter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_root = Path(self.temp_dir.name)
        self.artifacts_root = self.data_root / "artifacts"
        self.job_id = "job-test-onnx-export"
        
        # Patch config ARTIFACTS_ROOT
        import exporter
        self.orig_artifacts_root = exporter.ARTIFACTS_ROOT
        exporter.ARTIFACTS_ROOT = self.artifacts_root

        # Create mock valid adapter
        self.adapter_dir = self.artifacts_root / self.job_id / "model_adapters"
        self.adapter_dir.mkdir(parents=True, exist_ok=True)
        
        (self.adapter_dir / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": "HuggingFaceTB/SmolLM2-135M",
            "peft_type": "LORA",
            "r": 8,
            "lora_alpha": 32
        }))
        # Write valid > 100KB mock weights
        (self.adapter_dir / "adapter_model.safetensors").write_bytes(b"A" * (120 * 1024))
        (self.adapter_dir / "tokenizer.json").write_text('{"mock": "tokenizer"}')

    def tearDown(self):
        import exporter
        exporter.ARTIFACTS_ROOT = self.orig_artifacts_root
        self.temp_dir.cleanup()

    def test_missing_adapter_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            export_to_edge_onnx(job_id="non-existent-job", mock_for_test=True)

    def test_truncated_config_raises_runtime_error(self):
        (self.adapter_dir / "adapter_config.json").write_text("")
        with self.assertRaises(RuntimeError):
            export_to_edge_onnx(job_id=self.job_id, mock_for_test=True)

    def test_truncated_weights_raises_runtime_error(self):
        (self.adapter_dir / "adapter_model.safetensors").write_bytes(b"A" * 100)
        with self.assertRaises(RuntimeError):
            export_to_edge_onnx(job_id=self.job_id, mock_for_test=True)

    def test_successful_edge_export_generates_valid_manifest(self):
        out_dir = self.data_root / "custom_edge_out"
        res = export_to_edge_onnx(job_id=self.job_id, output_dir=out_dir, quantize=True, mock_for_test=True)

        self.assertEqual(res["jobId"], self.job_id)
        manifest = res["manifest"]
        
        self.assertEqual(manifest["jobId"], self.job_id)
        self.assertEqual(manifest["baseModel"], "HuggingFaceTB/SmolLM2-135M")
        self.assertEqual(manifest["architecture"], "CausalLM")
        self.assertEqual(manifest["quantization"], "fp32")
        self.assertEqual(manifest["supportedExecutionProviders"], ["webgpu", "wasm"])
        self.assertEqual(manifest["manifestSchemaVersion"], 2)
        self.assertTrue(manifest["zeroEgressInvariant"])
        self.assertEqual(manifest["zeroEgressGuard"]["blockedAttempts"], 0)
        self.assertTrue(manifest["zeroEgressGuard"]["localFilesOnlyEnforced"])
        self.assertIn("socket.getaddrinfo", manifest["zeroEgressGuard"]["enforcedHooks"])
        self.assertIn("socket.sendto", manifest["zeroEgressGuard"]["enforcedHooks"])
        self.assertIn("onnxSha256", manifest)
        
        # Verify files generated in output directory
        manifest_path = out_dir / "edge_model_manifest.json"
        onnx_path = out_dir / "model.onnx"
        tok_path = out_dir / "tokenizer.json"

        self.assertTrue(manifest_path.exists())
        self.assertTrue(onnx_path.exists())
        self.assertTrue(tok_path.exists())

        # Verify sha256 calculation and keyed HMAC manifestSignature
        expected_sha = compute_file_sha256(onnx_path)
        self.assertEqual(manifest["onnxSha256"], expected_sha)

        import hmac as _hmac
        import hashlib as _hashlib
        import subprocess as _subprocess
        from exporter import compute_manifest_signature
        test_key = "test-manifest-hmac-key-v2"
        with mock.patch.dict(os.environ, {"FTAAS_MANIFEST_HMAC_KEY": test_key}):
            signed_res = export_to_edge_onnx(job_id=self.job_id, output_dir=out_dir, quantize=False, mock_for_test=True)
        signed_manifest = signed_res["manifest"]
        expected_sig = _hmac.new(
            test_key.encode("utf-8"),
            f"v2|{self.job_id}|{signed_manifest['onnxSha256']}|2|true|0".encode("utf-8"),
            _hashlib.sha256,
        ).hexdigest()
        self.assertEqual(signed_manifest["manifestSignature"], expected_sig)
        with mock.patch.dict(os.environ, {"FTAAS_MANIFEST_HMAC_KEY": "different-hmac-key"}):
            alt_res = export_to_edge_onnx(job_id=self.job_id, output_dir=out_dir, quantize=False, mock_for_test=True)
        self.assertNotEqual(alt_res["manifest"]["manifestSignature"], expected_sig)

        # Cross-language canonical HMAC parity vectors (pinned identically in EdgeExportTests.cs)
        parity_key = b"kty-manifest-parity-test-key"
        self.assertEqual(
            compute_manifest_signature(
                "parity-job-001",
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                2,
                True,
                0,
                hmac_key=parity_key,
            ),
            "36512fb13a6bdda609cdff491a0e41a917e64a7f8f2e79d7e978fd50971247c2",
        )
        self.assertEqual(
            compute_manifest_signature(
                "parity-job-002",
                "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210",
                2,
                False,
                2,
                hmac_key=parity_key,
            ),
            "a78f66a45b99fccdac323482bea5d768fe176bed51b89ec75154697deae462ef",
        )

        orig_connect = socket.socket.connect
        orig_connect_ex = socket.socket.connect_ex
        orig_create_conn = socket.create_connection
        orig_getaddrinfo = socket.getaddrinfo
        orig_gethostbyname = socket.gethostbyname
        orig_gethostbyname_ex = socket.gethostbyname_ex
        orig_getnameinfo = socket.getnameinfo
        orig_sendto = socket.socket.sendto
        orig_send = socket.socket.send
        orig_sendall = socket.socket.sendall
        orig_urlopen = urllib.request.urlopen
        orig_popen = _subprocess.Popen
        orig_hf_offline = os.environ.get("HF_HUB_OFFLINE")
        orig_tf_offline = os.environ.get("TRANSFORMERS_OFFLINE")

        # Negative control 1: outbound socket/urllib/DNS/UDP calls during export fail closed, write no manifest, and restore state
        blocked_out = self.data_root / "blocked_egress_out"

        def _egress_attempt(*_args, **_kwargs):
            socket.create_connection(("huggingface.co", 443), timeout=1)

        with mock.patch("exporter.compute_file_sha256", side_effect=_egress_attempt):
            with self.assertRaisesRegex(RuntimeError, "Zero-egress violation"):
                export_to_edge_onnx(job_id=self.job_id, output_dir=blocked_out, quantize=False, mock_for_test=True)
        self.assertFalse((blocked_out / "edge_model_manifest.json").exists())
        self.assertIs(socket.socket.connect, orig_connect)
        self.assertIs(socket.socket.connect_ex, orig_connect_ex)
        self.assertIs(socket.create_connection, orig_create_conn)
        self.assertIs(socket.getaddrinfo, orig_getaddrinfo)
        self.assertIs(socket.socket.sendto, orig_sendto)
        self.assertIs(urllib.request.urlopen, orig_urlopen)
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), orig_hf_offline)
        self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), orig_tf_offline)

        def _dns_attempt(*_args, **_kwargs):
            socket.getaddrinfo("huggingface.co", 443)

        with mock.patch("exporter.compute_file_sha256", side_effect=_dns_attempt):
            with self.assertRaisesRegex(RuntimeError, "Zero-egress violation"):
                export_to_edge_onnx(job_id=self.job_id, output_dir=blocked_out, quantize=False, mock_for_test=True)
        self.assertFalse((blocked_out / "edge_model_manifest.json").exists())
        self.assertIs(socket.getaddrinfo, orig_getaddrinfo)

        def _udp_attempt(*_args, **_kwargs):
            udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                udp_sock.sendto(b"leak", ("93.184.216.34", 53))
            finally:
                udp_sock.close()

        with mock.patch("exporter.compute_file_sha256", side_effect=_udp_attempt):
            with self.assertRaisesRegex(RuntimeError, "Zero-egress violation"):
                export_to_edge_onnx(job_id=self.job_id, output_dir=blocked_out, quantize=False, mock_for_test=True)
        self.assertFalse((blocked_out / "edge_model_manifest.json").exists())
        self.assertIs(socket.socket.sendto, orig_sendto)

        def _http_attempt(*_args, **_kwargs):
            urllib.request.urlopen("https://huggingface.co/api/models")

        with mock.patch("exporter.compute_file_sha256", side_effect=_http_attempt):
            with self.assertRaisesRegex(RuntimeError, "Zero-egress violation"):
                export_to_edge_onnx(job_id=self.job_id, output_dir=blocked_out, quantize=False, mock_for_test=True)
        self.assertFalse((blocked_out / "edge_model_manifest.json").exists())
        self.assertIs(urllib.request.urlopen, orig_urlopen)

        # Additional DNS, UDP send/sendall, and subprocess.Popen negative controls
        def _ghbn_attempt(*_a, **_kw):
            socket.gethostbyname("huggingface.co")

        def _ghbn_ex_attempt(*_a, **_kw):
            socket.gethostbyname_ex("huggingface.co")

        def _gni_attempt(*_a, **_kw):
            socket.getnameinfo(("93.184.216.34", 443), 0)

        def _udp_send_attempt(*_a, **_kw):
            udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                udp_sock.send(b"leak")
            finally:
                udp_sock.close()

        def _udp_sendall_attempt(*_a, **_kw):
            udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                udp_sock.sendall(b"leak")
            finally:
                udp_sock.close()

        def _popen_attempt(*_a, **_kw):
            _subprocess.Popen(["echo", "hi"])

        for _fn in (_ghbn_attempt, _ghbn_ex_attempt, _gni_attempt, _udp_send_attempt, _udp_sendall_attempt, _popen_attempt):
            with mock.patch("exporter.compute_file_sha256", side_effect=_fn):
                with self.assertRaisesRegex(RuntimeError, "Zero-egress violation"):
                    export_to_edge_onnx(job_id=self.job_id, output_dir=blocked_out, quantize=False, mock_for_test=True)
            self.assertFalse((blocked_out / "edge_model_manifest.json").exists())

        self.assertIs(socket.gethostbyname, orig_gethostbyname)
        self.assertIs(socket.gethostbyname_ex, orig_gethostbyname_ex)
        self.assertIs(socket.getnameinfo, orig_getnameinfo)
        self.assertIs(socket.socket.send, orig_send)
        self.assertIs(socket.socket.sendall, orig_sendall)
        self.assertIs(_subprocess.Popen, orig_popen)

        # Swallowed RuntimeError path: if a library catches the guard error and continues,
        # the manifest MUST record zeroEgressInvariant=False, blockedAttempts>=1, and a valid signature.
        swallowed_out = self.data_root / "swallowed_egress_out"

        def _swallowed_egress_attempt(path):
            try:
                socket.create_connection(("huggingface.co", 443), timeout=1)
            except RuntimeError:
                pass
            return compute_file_sha256(path)

        with mock.patch.dict(os.environ, {"FTAAS_MANIFEST_HMAC_KEY": test_key}):
            with mock.patch("exporter.compute_file_sha256", side_effect=_swallowed_egress_attempt):
                swallowed_res = export_to_edge_onnx(
                    job_id=self.job_id,
                    output_dir=swallowed_out,
                    quantize=False,
                    mock_for_test=True,
                )
        swallowed_manifest = swallowed_res["manifest"]
        self.assertFalse(swallowed_manifest["zeroEgressInvariant"])
        self.assertGreaterEqual(swallowed_manifest["zeroEgressGuard"]["blockedAttempts"], 1)
        expected_swallowed_sig = compute_manifest_signature(
            self.job_id,
            swallowed_manifest["onnxSha256"],
            2,
            False,
            swallowed_manifest["zeroEgressGuard"]["blockedAttempts"],
            hmac_key=test_key.encode("utf-8"),
        )
        self.assertEqual(swallowed_manifest["manifestSignature"], expected_swallowed_sig)

        # Concurrency check: sibling worker thread loopback I/O and env vars are NOT affected by exporter guard
        import threading
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv.settimeout(3.0)
        srv.settimeout(3)  # fail instead of hanging forever if the peer thread never connects
        port = srv.getsockname()[1]
        thread_result = {"ok": False, "err": None, "hf_offline": "UNSET"}

        def _concurrent_loopback_peer():
            try:
                thread_result["hf_offline"] = os.environ.get("HF_HUB_OFFLINE")
                with socket.create_connection(("127.0.0.1", port), timeout=2) as cli:
                    cli.sendall(b"ping")
                thread_result["ok"] = True
            except Exception as exc:
                thread_result["err"] = str(exc)

        def _compute_during_thread_check(path):
            peer = threading.Thread(target=_concurrent_loopback_peer)
            peer.start()
            conn, _ = srv.accept()
            with conn:
                conn.recv(4)
            peer.join(timeout=3)
            return compute_file_sha256(path)

        try:
            with mock.patch("exporter.compute_file_sha256", side_effect=_compute_during_thread_check):
                concurrent_res = export_to_edge_onnx(
                    job_id=self.job_id,
                    output_dir=self.data_root / "concurrent_out",
                    quantize=False,
                    mock_for_test=True,
                )
        finally:
            srv.close()

        self.assertTrue(thread_result["ok"], f"Sibling thread blocked by exporter guard: {thread_result['err']}")
        self.assertEqual(thread_result["hf_offline"], orig_hf_offline)
        self.assertTrue(concurrent_res["manifest"]["zeroEgressInvariant"])

        # Positive control on non-mock path: verifies local_files_only=True is enforced without mutating global env
        offline_out = self.data_root / "offline_nonmock_out"
        observed_calls = []

        class _FakeTokenizer:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                observed_calls.append(("tokenizer", kwargs.get("local_files_only")))
                return object()

        class _FakeMerged:
            def eval(self):
                return None

        class _FakePeft:
            @classmethod
            def from_pretrained(cls, *_args, **kwargs):
                observed_calls.append(("peft", kwargs.get("local_files_only")))
                return cls()

            def merge_and_unload(self):
                return _FakeMerged()

        class _FakeAutoModel:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                observed_calls.append(("base_model", kwargs.get("local_files_only")))
                return object()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = _FakeTokenizer
        fake_transformers.AutoModelForCausalLM = _FakeAutoModel
        fake_peft = types.ModuleType("peft")
        fake_peft.PeftModel = _FakePeft
        fake_onnx = types.ModuleType("onnx")
        fake_onnx.checker = types.SimpleNamespace(check_model=lambda _p: None)

        def _fake_torch_export(_model, _args, path, **_kwargs):
            Path(path).write_bytes(b"FAKE_ONNX_MODEL" * 100)

        with mock.patch.dict(
            sys.modules,
            {"transformers": fake_transformers, "peft": fake_peft, "onnx": fake_onnx},
        ), mock.patch("exporter.torch.onnx.export", side_effect=_fake_torch_export):
            nonmock_res = export_to_edge_onnx(
                job_id=self.job_id,
                output_dir=offline_out,
                quantize=False,
                mock_for_test=False,
            )

        self.assertTrue(nonmock_res["manifest"]["zeroEgressInvariant"])
        self.assertEqual(
            observed_calls,
            [
                ("tokenizer", True),
                ("base_model", True),
                ("peft", True),
            ],
        )

    def test_swallowed_egress_violation_yields_unverified_signed_manifest(self):
        """A library that catches the guard's RuntimeError and carries on (as huggingface_hub does
        when falling back to its cache) must NOT produce a verified manifest. The export completes,
        but zeroEgressInvariant is False, blockedAttempts > 0, and the signature covers those values."""
        import hmac as _hmac
        import hashlib as _hashlib

        attempts = []

        def _swallowing_egress_attempt(path):
            try:
                socket.create_connection(("huggingface.co", 443), timeout=1)
            except Exception as exc:  # simulates a library's try/except fallback
                attempts.append(str(exc))
            return compute_file_sha256(path)

        out_dir = self.data_root / "swallowed_egress_out"
        test_key = "swallowed-violation-test-key"
        with mock.patch.dict(os.environ, {"FTAAS_MANIFEST_HMAC_KEY": test_key}), \
                mock.patch("exporter.compute_file_sha256", side_effect=_swallowing_egress_attempt):
            res = export_to_edge_onnx(job_id=self.job_id, output_dir=out_dir, quantize=False, mock_for_test=True)

        # The violation really was attempted and really was blocked (not silently allowed)
        self.assertTrue(attempts, "egress attempt was never made; test would be vacuous")
        self.assertTrue(all("Zero-egress violation" in a for a in attempts))

        manifest = res["manifest"]
        blocked = manifest["zeroEgressGuard"]["blockedAttempts"]
        self.assertEqual(blocked, len(attempts))
        self.assertGreaterEqual(blocked, 1)
        self.assertFalse(manifest["zeroEgressInvariant"])

        # The persisted manifest tells the same story
        on_disk = json.loads((out_dir / "edge_model_manifest.json").read_text(encoding="utf-8"))
        self.assertFalse(on_disk["zeroEgressInvariant"])
        self.assertEqual(on_disk["zeroEgressGuard"]["blockedAttempts"], blocked)

        # The signature is valid for the UNVERIFIED state, so the API rejects it on the
        # invariant itself, not on a bad signature.
        expected_sig = _hmac.new(
            test_key.encode("utf-8"),
            f"v2|{self.job_id}|{manifest['onnxSha256']}|2|false|{blocked}".encode("utf-8"),
            _hashlib.sha256,
        ).hexdigest()
        self.assertEqual(manifest["manifestSignature"], expected_sig)

    def test_invalid_job_id_raises_value_error(self):
        with self.assertRaises(ValueError):
            export_to_edge_onnx(job_id="../../etc/passwd", mock_for_test=True)
        with self.assertRaises(ValueError):
            export_to_edge_onnx(job_id="job;rm -rf /", mock_for_test=True)
        with self.assertRaises(ValueError):
            export_to_edge_onnx(job_id="", mock_for_test=True)

    def test_unquantized_manifest_specifies_fp32(self):
        out_dir = self.data_root / "fp32_edge_out"
        res = export_to_edge_onnx(job_id=self.job_id, output_dir=out_dir, quantize=False, mock_for_test=True)
        self.assertEqual(res["manifest"]["quantization"], "fp32")


class TestOnnxExporterGemmaManifest(unittest.TestCase):
    """
    Verifies that the exporter correctly populates manifest metadata for Gemma 2B
    and that the SmolLM2 regression case still produces correct metadata post-refactor.
    """

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_root = Path(self.temp_dir.name)
        self.artifacts_root = self.data_root / "artifacts"
        self.job_id = "job-test-gemma-export"

        import exporter
        self.orig_artifacts_root = exporter.ARTIFACTS_ROOT
        exporter.ARTIFACTS_ROOT = self.artifacts_root

        self.adapter_dir = self.artifacts_root / self.job_id / "model_adapters"
        self.adapter_dir.mkdir(parents=True, exist_ok=True)
        (self.adapter_dir / "adapter_model.safetensors").write_bytes(b"A" * (120 * 1024))
        (self.adapter_dir / "tokenizer.json").write_text('{"mock": "tokenizer"}')

    def tearDown(self):
        import exporter
        exporter.ARTIFACTS_ROOT = self.orig_artifacts_root
        self.temp_dir.cleanup()

    def _write_adapter_config(self, base_model_name: str):
        (self.adapter_dir / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": base_model_name,
            "peft_type": "LORA",
            "r": 8,
            "lora_alpha": 32,
        }))

    def test_gemma_manifest_has_correct_metadata(self):
        self._write_adapter_config("google/gemma-2-2b-it")
        out_dir = self.data_root / "gemma_edge_out"
        res = export_to_edge_onnx(job_id=self.job_id, output_dir=out_dir, quantize=False, mock_for_test=True)
        manifest = res["manifest"]

        self.assertEqual(manifest["baseModel"], "google/gemma-2-2b-it")
        self.assertEqual(manifest["parameterCount"], "2B")
        self.assertEqual(manifest["contextLength"], 8192)
        self.assertEqual(manifest["chatTemplate"], "gemma")
        self.assertEqual(manifest["quantization"], "fp32")
        self.assertTrue(manifest["zeroEgressInvariant"])
        self.assertEqual(manifest["supportedExecutionProviders"], ["cuda", "cpu", "directml"])

    def test_smollm2_manifest_regression(self):
        """SmolLM2 manifest fields must still be correct after the registry refactor."""
        self._write_adapter_config("HuggingFaceTB/SmolLM2-135M")
        out_dir = self.data_root / "smollm2_regression_out"
        res = export_to_edge_onnx(job_id=self.job_id, output_dir=out_dir, quantize=False, mock_for_test=True)
        manifest = res["manifest"]

        self.assertEqual(manifest["baseModel"], "HuggingFaceTB/SmolLM2-135M")
        self.assertEqual(manifest["parameterCount"], "135M")
        self.assertEqual(manifest["contextLength"], 2048)
        self.assertEqual(manifest["chatTemplate"], "chatml")
        self.assertTrue(manifest["zeroEgressInvariant"])

    def test_unknown_model_uses_fallback_metadata(self):
        """A model ID not in the registry should use the fallback values, not crash."""
        self._write_adapter_config("some/future-model-v9")
        out_dir = self.data_root / "unknown_edge_out"
        res = export_to_edge_onnx(job_id=self.job_id, output_dir=out_dir, quantize=False, mock_for_test=True)
        manifest = res["manifest"]

        self.assertEqual(manifest["baseModel"], "some/future-model-v9")
        self.assertEqual(manifest["parameterCount"], "unknown")
        self.assertEqual(manifest["chatTemplate"], "unknown")
        self.assertEqual(manifest["contextLength"], 2048)


if __name__ == "__main__":
    unittest.main()

