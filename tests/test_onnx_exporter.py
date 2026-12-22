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

        # Verify sha256 calculation
        expected_sha = compute_file_sha256(onnx_path)
        self.assertEqual(manifest["onnxSha256"], expected_sha)

        orig_connect = socket.socket.connect
        orig_connect_ex = socket.socket.connect_ex
        orig_create_conn = socket.create_connection
        orig_getaddrinfo = socket.getaddrinfo
        orig_sendto = socket.socket.sendto
        orig_urlopen = urllib.request.urlopen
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

        # Concurrency check: sibling worker thread loopback I/O and env vars are NOT affected by exporter guard
        import threading
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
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

