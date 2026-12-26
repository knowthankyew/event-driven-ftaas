import os
import re
import hmac
import json
import time
import shutil
import socket
import hashlib
import logging
import threading
import subprocess
import urllib.request
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, Optional

import torch

from config import DATA_ROOT, ARTIFACTS_ROOT, DEVICE
from model_registry import get_model_spec, SMOLLM2

logger = logging.getLogger("FtaaSService.Worker.Exporter")

_GUARD_LOCK = threading.Lock()
_GUARD_LOCAL = threading.local()
_ACTIVE_GUARD_COUNT = 0
_ORIG_SOCKET_CONNECT = None
_ORIG_SOCKET_CONNECT_EX = None
_ORIG_CREATE_CONNECTION = None
_ORIG_GETADDRINFO = None
_ORIG_GETHOSTBYNAME = None
_ORIG_GETHOSTBYNAME_EX = None
_ORIG_GETNAMEINFO = None
_ORIG_SOCKET_SENDTO = None
_ORIG_SOCKET_SEND = None
_ORIG_SOCKET_SENDALL = None
_ORIG_URLOPEN = None
_ORIG_SUBPROCESS_POPEN = None


def _current_thread_guards() -> list:
    guards = getattr(_GUARD_LOCAL, "guards", None)
    if guards is None:
        guards = []
        _GUARD_LOCAL.guards = guards
    return guards


def _record_block_and_raise(label: str) -> None:
    guards = getattr(_GUARD_LOCAL, "guards", None)
    if guards:
        guards[-1].blocked_attempts += 1
        raise RuntimeError(
            f"Zero-egress violation: {label} attempted during offline edge ONNX export"
        )


def _guarded_socket_connect(self, *args, **kwargs):
    _record_block_and_raise("outbound network connection")
    return _ORIG_SOCKET_CONNECT(self, *args, **kwargs)


def _guarded_socket_connect_ex(self, *args, **kwargs):
    _record_block_and_raise("outbound network connection")
    return _ORIG_SOCKET_CONNECT_EX(self, *args, **kwargs)


def _guarded_create_connection(*args, **kwargs):
    _record_block_and_raise("outbound network connection")
    return _ORIG_CREATE_CONNECTION(*args, **kwargs)


def _guarded_getaddrinfo(*args, **kwargs):
    _record_block_and_raise("outbound DNS resolution (getaddrinfo)")
    return _ORIG_GETADDRINFO(*args, **kwargs)


def _guarded_gethostbyname(*args, **kwargs):
    _record_block_and_raise("outbound DNS resolution (gethostbyname)")
    return _ORIG_GETHOSTBYNAME(*args, **kwargs)


def _guarded_gethostbyname_ex(*args, **kwargs):
    _record_block_and_raise("outbound DNS resolution (gethostbyname_ex)")
    return _ORIG_GETHOSTBYNAME_EX(*args, **kwargs)


def _guarded_getnameinfo(*args, **kwargs):
    _record_block_and_raise("outbound DNS resolution (getnameinfo)")
    return _ORIG_GETNAMEINFO(*args, **kwargs)


def _guarded_socket_sendto(self, *args, **kwargs):
    _record_block_and_raise("outbound UDP sendto")
    return _ORIG_SOCKET_SENDTO(self, *args, **kwargs)


def _guarded_socket_send(self, *args, **kwargs):
    if getattr(self, "family", None) in (socket.AF_INET, socket.AF_INET6):
        _record_block_and_raise("outbound network send")
    return _ORIG_SOCKET_SEND(self, *args, **kwargs)


def _guarded_socket_sendall(self, *args, **kwargs):
    if getattr(self, "family", None) in (socket.AF_INET, socket.AF_INET6):
        _record_block_and_raise("outbound network sendall")
    return _ORIG_SOCKET_SENDALL(self, *args, **kwargs)


def _guarded_urlopen(*args, **kwargs):
    _record_block_and_raise("outbound HTTP request (urlopen)")
    return _ORIG_URLOPEN(*args, **kwargs)


def _guarded_subprocess_popen(*args, **kwargs):
    _record_block_and_raise("child subprocess launch (subprocess.Popen)")
    return _ORIG_SUBPROCESS_POPEN(*args, **kwargs)


class _ZeroEgressExportGuard:
    """Thread-scoped guard blocking outbound Python socket, DNS, UDP, urllib, and subprocess calls.

    Enforced scope (exporting thread only):
      - socket.socket.connect / socket.socket.connect_ex / socket.create_connection
      - socket.getaddrinfo / gethostbyname / gethostbyname_ex / getnameinfo
      - socket.socket.sendto / socket.socket.send (AF_INET/6) / socket.socket.sendall (AF_INET/6)
      - urllib.request.urlopen
      - subprocess.Popen
      - local_files_only=True passed explicitly to HuggingFace / PEFT loaders

    Does NOT mutate process-wide os.environ (e.g. HF_HUB_OFFLINE) so concurrent worker threads
    running other jobs in the same process are unaffected.

    Out of scope:
      - Native C/C++ extensions bypassing Python's socket/subprocess modules
      - Low-level OS process launchers (os.system, os.exec*, os.posix_spawn)
      - Sibling worker threads
    """

    ENFORCED_HOOK_NAMES = (
        "socket.connect",
        "socket.connect_ex",
        "socket.create_connection",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyname_ex",
        "socket.getnameinfo",
        "socket.sendto",
        "socket.send",
        "socket.sendall",
        "urllib.request.urlopen",
        "subprocess.Popen",
    )

    def __init__(self) -> None:
        self.blocked_attempts = 0
        self.verified = False

    def is_actively_enforcing(self) -> bool:
        return (
            self in _current_thread_guards()
            and socket.socket.connect is _guarded_socket_connect
            and socket.socket.connect_ex is _guarded_socket_connect_ex
            and socket.create_connection is _guarded_create_connection
            and socket.getaddrinfo is _guarded_getaddrinfo
            and socket.gethostbyname is _guarded_gethostbyname
            and socket.gethostbyname_ex is _guarded_gethostbyname_ex
            and socket.getnameinfo is _guarded_getnameinfo
            and socket.socket.sendto is _guarded_socket_sendto
            and socket.socket.send is _guarded_socket_send
            and socket.socket.sendall is _guarded_socket_sendall
            and urllib.request.urlopen is _guarded_urlopen
            and subprocess.Popen is _guarded_subprocess_popen
        )

    def __enter__(self) -> "_ZeroEgressExportGuard":
        global _ACTIVE_GUARD_COUNT, _ORIG_SOCKET_CONNECT, _ORIG_SOCKET_CONNECT_EX, _ORIG_CREATE_CONNECTION
        global _ORIG_GETADDRINFO, _ORIG_GETHOSTBYNAME, _ORIG_GETHOSTBYNAME_EX, _ORIG_GETNAMEINFO
        global _ORIG_SOCKET_SENDTO, _ORIG_SOCKET_SEND, _ORIG_SOCKET_SENDALL, _ORIG_URLOPEN, _ORIG_SUBPROCESS_POPEN
        _current_thread_guards().append(self)
        with _GUARD_LOCK:
            if _ACTIVE_GUARD_COUNT == 0:
                _ORIG_SOCKET_CONNECT = socket.socket.connect
                _ORIG_SOCKET_CONNECT_EX = socket.socket.connect_ex
                _ORIG_CREATE_CONNECTION = socket.create_connection
                _ORIG_GETADDRINFO = socket.getaddrinfo
                _ORIG_GETHOSTBYNAME = socket.gethostbyname
                _ORIG_GETHOSTBYNAME_EX = socket.gethostbyname_ex
                _ORIG_GETNAMEINFO = socket.getnameinfo
                _ORIG_SOCKET_SENDTO = socket.socket.sendto
                _ORIG_SOCKET_SEND = socket.socket.send
                _ORIG_SOCKET_SENDALL = socket.socket.sendall
                _ORIG_URLOPEN = urllib.request.urlopen
                _ORIG_SUBPROCESS_POPEN = subprocess.Popen

                socket.socket.connect = _guarded_socket_connect  # type: ignore[method-assign]
                socket.socket.connect_ex = _guarded_socket_connect_ex  # type: ignore[method-assign]
                socket.create_connection = _guarded_create_connection  # type: ignore[assignment]
                socket.getaddrinfo = _guarded_getaddrinfo  # type: ignore[assignment]
                socket.gethostbyname = _guarded_gethostbyname  # type: ignore[assignment]
                socket.gethostbyname_ex = _guarded_gethostbyname_ex  # type: ignore[assignment]
                socket.getnameinfo = _guarded_getnameinfo  # type: ignore[assignment]
                socket.socket.sendto = _guarded_socket_sendto  # type: ignore[method-assign]
                socket.socket.send = _guarded_socket_send  # type: ignore[method-assign]
                socket.socket.sendall = _guarded_socket_sendall  # type: ignore[method-assign]
                urllib.request.urlopen = _guarded_urlopen  # type: ignore[assignment]
                subprocess.Popen = _guarded_subprocess_popen  # type: ignore[misc,assignment]
            _ACTIVE_GUARD_COUNT += 1
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        global _ACTIVE_GUARD_COUNT, _ORIG_SOCKET_CONNECT, _ORIG_SOCKET_CONNECT_EX, _ORIG_CREATE_CONNECTION
        global _ORIG_GETADDRINFO, _ORIG_GETHOSTBYNAME, _ORIG_GETHOSTBYNAME_EX, _ORIG_GETNAMEINFO
        global _ORIG_SOCKET_SENDTO, _ORIG_SOCKET_SEND, _ORIG_SOCKET_SENDALL, _ORIG_URLOPEN, _ORIG_SUBPROCESS_POPEN
        was_enforcing = self.is_actively_enforcing()
        guards = _current_thread_guards()
        if guards and guards[-1] is self:
            guards.pop()
        elif self in guards:
            guards.remove(self)

        with _GUARD_LOCK:
            _ACTIVE_GUARD_COUNT = max(0, _ACTIVE_GUARD_COUNT - 1)
            if _ACTIVE_GUARD_COUNT == 0:
                if _ORIG_SOCKET_CONNECT is not None:
                    socket.socket.connect = _ORIG_SOCKET_CONNECT  # type: ignore[method-assign]
                    _ORIG_SOCKET_CONNECT = None
                if _ORIG_SOCKET_CONNECT_EX is not None:
                    socket.socket.connect_ex = _ORIG_SOCKET_CONNECT_EX  # type: ignore[method-assign]
                    _ORIG_SOCKET_CONNECT_EX = None
                if _ORIG_CREATE_CONNECTION is not None:
                    socket.create_connection = _ORIG_CREATE_CONNECTION  # type: ignore[assignment]
                    _ORIG_CREATE_CONNECTION = None
                if _ORIG_GETADDRINFO is not None:
                    socket.getaddrinfo = _ORIG_GETADDRINFO  # type: ignore[assignment]
                    _ORIG_GETADDRINFO = None
                if _ORIG_GETHOSTBYNAME is not None:
                    socket.gethostbyname = _ORIG_GETHOSTBYNAME  # type: ignore[assignment]
                    _ORIG_GETHOSTBYNAME = None
                if _ORIG_GETHOSTBYNAME_EX is not None:
                    socket.gethostbyname_ex = _ORIG_GETHOSTBYNAME_EX  # type: ignore[assignment]
                    _ORIG_GETHOSTBYNAME_EX = None
                if _ORIG_GETNAMEINFO is not None:
                    socket.getnameinfo = _ORIG_GETNAMEINFO  # type: ignore[assignment]
                    _ORIG_GETNAMEINFO = None
                if _ORIG_SOCKET_SENDTO is not None:
                    socket.socket.sendto = _ORIG_SOCKET_SENDTO  # type: ignore[method-assign]
                    _ORIG_SOCKET_SENDTO = None
                if _ORIG_SOCKET_SEND is not None:
                    socket.socket.send = _ORIG_SOCKET_SEND  # type: ignore[method-assign]
                    _ORIG_SOCKET_SEND = None
                if _ORIG_SOCKET_SENDALL is not None:
                    socket.socket.sendall = _ORIG_SOCKET_SENDALL  # type: ignore[method-assign]
                    _ORIG_SOCKET_SENDALL = None
                if _ORIG_URLOPEN is not None:
                    urllib.request.urlopen = _ORIG_URLOPEN  # type: ignore[assignment]
                    _ORIG_URLOPEN = None
                if _ORIG_SUBPROCESS_POPEN is not None:
                    subprocess.Popen = _ORIG_SUBPROCESS_POPEN  # type: ignore[misc,assignment]
                    _ORIG_SUBPROCESS_POPEN = None

        self.verified = (
            exc_type is None
            and was_enforcing
            and self.blocked_attempts == 0
        )

_EPHEMERAL_MANIFEST_HMAC_KEY = os.urandom(32)


def _resolve_manifest_hmac_key(hmac_key: Optional[bytes] = None) -> bytes:
    if hmac_key:
        return hmac_key
    configured = os.environ.get("FTAAS_MANIFEST_HMAC_KEY", "").strip()
    if configured:
        return configured.encode("utf-8")
    return _EPHEMERAL_MANIFEST_HMAC_KEY


def compute_manifest_signature(
    job_id: str,
    onnx_sha256: str,
    schema_version: int,
    zero_egress: bool,
    blocked_attempts: int,
    hmac_key: Optional[bytes] = None,
) -> str:
    """Compute HMAC-SHA256 over the canonical manifest string.

    Trust boundary: both the API and the worker hold FTAAS_MANIFEST_HMAC_KEY. This signature
    defends against on-disk tampering, corruption, and legacy pre-fix manifests, NOT against
    a compromised or lying exporter process that possesses the shared key.
    """
    key_bytes = _resolve_manifest_hmac_key(hmac_key)
    canonical = (
        f"v2|{job_id}|{onnx_sha256}|{schema_version}|"
        f"{'true' if zero_egress else 'false'}|{blocked_attempts}"
    )
    return hmac.new(key_bytes, canonical.encode("utf-8"), hashlib.sha256).hexdigest()


def compute_file_sha256(filepath: Path) -> str:
    """Computes SHA-256 hash of a given file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

class LlamaONNXWrapper(torch.nn.Module):
    """
    Wraps a CausalLM to provide a clean single-input ['input_ids'] -> ['logits'] signature.
    Setting use_cache=False prevents dynamic kv-cache slicing artifacts in ONNX.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        outputs = self.model(input_ids=input_ids, use_cache=False)
        return outputs.logits

def export_to_edge_onnx(
    job_id: str,
    output_dir: Optional[Path] = None,
    quantize: bool = False,
    mock_for_test: bool = False
) -> Dict[str, Any]:
    """
    Exports a trained LoRA adapter and base model to a web-optimized ONNX package
    and generates an edge model manifest for in-browser client execution (e.g. lease-audit).
    """
    if not job_id or not re.match(r"^[a-zA-Z0-9_-]+$", job_id):
        raise ValueError(f"Invalid job_id format: '{job_id}'")

    logger.info(f"Starting edge ONNX export for Job {job_id} (quantize={quantize})")
    start_time = time.time()

    with _ZeroEgressExportGuard() as egress_guard:
        manifest, manifest_file, edge_output_dir, base_model_name, adapter_size_bytes = _export_to_edge_onnx_impl(
            job_id=job_id,
            output_dir=output_dir,
            quantize=quantize,
            mock_for_test=mock_for_test,
            egress_guard=egress_guard,
        )

    duration_sec = round(time.time() - start_time, 3)
    logger.info(f"Edge export completed in {duration_sec}s. Manifest written to {manifest_file}")

    # 7. Safe Lifecycle Telemetry Emission
    try:
        from consumer import emit_lifecycle_span
        emit_lifecycle_span(
            span_name="job.edge_exported",
            job_id=job_id,
            status="Succeeded",
            duration_sec=duration_sec,
            attributes={
                "base_model": base_model_name,
                "adapter_size_bytes": adapter_size_bytes,
                "device": str(DEVICE),
                "action": "export_edge_onnx"
            }
        )
    except Exception as telex:
        logger.warning(f"Could not emit edge export telemetry span: {telex}")

    return {
        "jobId": job_id,
        "manifest": manifest,
        "outputDir": str(edge_output_dir),
        "durationSec": duration_sec
    }


def _export_to_edge_onnx_impl(
    job_id: str,
    output_dir: Optional[Path],
    quantize: bool,
    mock_for_test: bool,
    egress_guard: _ZeroEgressExportGuard,
) -> tuple:
    # 1. Resolve and verify adapter directory
    adapter_dir = ARTIFACTS_ROOT / job_id / "model_adapters"
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found at {adapter_dir}")

    config_file = adapter_dir / "adapter_config.json"
    if not config_file.exists() or config_file.stat().st_size < 10:
        raise RuntimeError(f"Invalid or truncated adapter_config.json in {adapter_dir}")

    with open(config_file, "r", encoding="utf-8") as f:
        adapter_config = json.load(f)

    base_model_name = adapter_config.get("base_model_name_or_path", SMOLLM2)

    safetensors_file = adapter_dir / "adapter_model.safetensors"
    bin_file = adapter_dir / "adapter_model.bin"
    weights_file = safetensors_file if safetensors_file.exists() else bin_file

    if not weights_file.exists() or weights_file.stat().st_size < 100 * 1024:
        raise RuntimeError(f"Missing or truncated adapter weights file in {adapter_dir}")

    adapter_size_bytes = weights_file.stat().st_size

    # 2. Setup output directory
    edge_output_dir = output_dir or (ARTIFACTS_ROOT / job_id / "edge_onnx")
    edge_output_dir.mkdir(parents=True, exist_ok=True)

    model_onnx_path = edge_output_dir / "model.onnx"
    quantization_type = "fp32"

    # 3. Export / Package ONNX model
    published_model_path = model_onnx_path
    if mock_for_test:
        # Fast path for automated unit test execution
        logger.info("Executing mock ONNX export for test validation...")
        model_onnx_path.write_bytes(b"ONNX_MOCK_WEIGHTS_FOR_TESTING" * 1024)
        published_model_path = model_onnx_path
    else:
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            from peft import PeftModel
            import onnx

            logger.info(f"Loading base model {base_model_name} to merge with LoRA weights...")
            tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), local_files_only=True)

            # If model.onnx already exists and is valid, validate and reuse it
            if model_onnx_path.exists() and model_onnx_path.stat().st_size > 1024 * 1024:
                try:
                    onnx.checker.check_model(str(model_onnx_path))
                    logger.info(f"Reusing existing valid ONNX model at {model_onnx_path}")
                except Exception as check_ex:
                    logger.warning(f"Existing model at {model_onnx_path} failed onnx check ({check_ex}); re-exporting.")
                    model_onnx_path.unlink(missing_ok=True)

            if not model_onnx_path.exists():
                base_model = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    torch_dtype=torch.float32,
                    trust_remote_code=True,
                    local_files_only=True,
                )
                peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), local_files_only=True)
                merged_model = peft_model.merge_and_unload()
                merged_model.eval()

                wrapped_model = LlamaONNXWrapper(merged_model)

                tmp_onnx_path = edge_output_dir / "model.onnx.tmp"
                logger.info(f"Tracing and exporting merged model to temporary ONNX: {tmp_onnx_path}")
                dummy_input = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
                torch.onnx.export(
                    wrapped_model,
                    (dummy_input,),
                    str(tmp_onnx_path),
                    input_names=["input_ids"],
                    output_names=["logits"],
                    dynamic_axes={
                        "input_ids": {0: "batch_size", 1: "sequence_length"},
                        "logits": {0: "batch_size", 1: "sequence_length"}
                    },
                    opset_version=17,
                    do_constant_folding=True,
                    dynamo=False
                )

                # Verify ONNX model integrity with file path (supports models > 2GB)
                onnx.checker.check_model(str(tmp_onnx_path))
                shutil.move(str(tmp_onnx_path), str(model_onnx_path))
                logger.info("ONNX model structure checked and atomically moved into place.")

            if quantize and model_onnx_path.stat().st_size > 300 * 1024 * 1024:
                logger.info("Applying dynamic INT8 quantization to ONNX graph...")
                from onnxruntime.quantization import quantize_dynamic, QuantType
                quantized_path = edge_output_dir / "model_int8.onnx"
                quantize_dynamic(
                    str(model_onnx_path),
                    str(quantized_path),
                    weight_type=QuantType.QInt8,
                    extra_options={"EnableExternalData": True}
                )
                onnx.checker.check_model(str(quantized_path))
                quantization_type = "int8"
                published_model_path = quantized_path
                logger.info(f"Quantization complete: {published_model_path.name} ({published_model_path.stat().st_size / 1024 / 1024:.1f} MB)")
        except Exception as ex:
            logger.error(f"Full PyTorch-to-ONNX tracing failed for Job {job_id}: {ex}")
            raise RuntimeError(f"Edge ONNX export failed: {ex}") from ex

    # 4. Copy Tokenizer & Config Files to edge output directory
    for fname in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"]:
        src_file = adapter_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, edge_output_dir / fname)

    # Copy adapter config as metadata
    shutil.copy2(config_file, edge_output_dir / "adapter_config.json")

    # 5. Compute Artifact Metadata & Checksums
    published_file_name = published_model_path.name
    onnx_size_bytes = published_model_path.stat().st_size
    onnx_sha256 = compute_file_sha256(published_model_path)

    # Collect all exported artifacts in edge_output_dir with their sizes and SHA-256
    artifacts_manifest = {}
    for f in sorted(edge_output_dir.iterdir()):
        if f.is_file() and f.name != "edge_model_manifest.json" and not f.name.endswith(".tmp"):
            artifacts_manifest[f.name] = {
                "sizeBytes": f.stat().st_size,
                "sha256": compute_file_sha256(f)
            }

    # Resolve model-specific manifest metadata from the registry (safe fallback for unknowns)
    try:
        _manifest_spec = get_model_spec(base_model_name)
        _param_count = _manifest_spec.parameter_count_display
        _context_length = _manifest_spec.context_length
        _chat_template = _manifest_spec.chat_template.value
        # Ground runtime providers: models with supports_browser_runtime=True support in-browser webgpu/wasm.
        # Larger models (or models without browser runtime) require desktop/server execution providers.
        _execution_providers = (
            ["webgpu", "wasm"]
            if getattr(_manifest_spec, "supports_browser_runtime", False)
            else ["cuda", "cpu", "directml"]
        )
    except ValueError:
        logger.warning(f"Model '{base_model_name}' not in registry — using fallback manifest metadata.")
        _param_count = "unknown"
        _context_length = 2048
        _chat_template = "unknown"
        _execution_providers = ["cpu"]

    zero_egress_verified = (
        egress_guard.is_actively_enforcing()
        and egress_guard.blocked_attempts == 0
    )

    # 6. Generate Edge Model Manifest (HMAC-SHA256 signed over canonical zero-egress fields)
    schema_version = 2
    manifest_signature = compute_manifest_signature(
        job_id=job_id,
        onnx_sha256=onnx_sha256,
        schema_version=schema_version,
        zero_egress=zero_egress_verified,
        blocked_attempts=egress_guard.blocked_attempts,
    )
    manifest = {
        "manifestSchemaVersion": schema_version,
        "jobId": job_id,
        "modelName": f"ftaas-edge-{job_id[:8]}",
        "baseModel": base_model_name,
        "architecture": "CausalLM",
        "parameterCount": _param_count,
        "adapterSizeBytes": adapter_size_bytes,
        "onnxFileName": published_file_name,
        "onnxSizeBytes": onnx_size_bytes,
        "onnxSha256": onnx_sha256,
        "quantization": quantization_type,
        "contextLength": _context_length,
        "supportedExecutionProviders": _execution_providers,
        "chatTemplate": _chat_template,
        "artifacts": artifacts_manifest,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "zeroEgressInvariant": zero_egress_verified,
        "zeroEgressGuard": {
            "enforcedHooks": list(_ZeroEgressExportGuard.ENFORCED_HOOK_NAMES),
            "blockedAttempts": egress_guard.blocked_attempts,
            "localFilesOnlyEnforced": True,
        },
        "manifestSignature": manifest_signature,
    }

    manifest_file = edge_output_dir / "edge_model_manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest, manifest_file, edge_output_dir, base_model_name, adapter_size_bytes
