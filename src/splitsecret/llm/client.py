"""Unified LLM client with AWS Bedrock Converse API, caching, retries, and cost logging."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional at runtime if env already set
    load_dotenv = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_YAML = PROJECT_ROOT / "configs" / "models.yaml"


def load_project_dotenv() -> None:
    """Load ``.env`` from project root (or cwd) without overriding existing environment variables."""
    if load_dotenv is None:
        return
    env_file = PROJECT_ROOT / ".env"
    try:
        if env_file.exists():
            load_dotenv(dotenv_path=env_file, override=False)
        else:
            load_dotenv(override=False)
    except Exception:
        pass


def _is_valid_bearer_token(token: str | None) -> bool:
    cleaned = (token or "").strip()
    return bool(cleaned) and not cleaned.endswith("...")

_RETRYABLE_ERROR_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "ModelTimeoutException",
        "ModelErrorException",
        "InternalServerException",
        "ModelNotReadyException",
        "RequestLimitExceeded",
    }
)

_AUTH_ERROR_CODES = frozenset(
    {
        "ExpiredTokenException",
        "ExpiredToken",
        "UnauthorizedException",
        "InvalidSignatureException",
        "UnrecognizedClientException",
        "InvalidClientTokenId",
    }
)

_TRACE_LOCKS_GUARD = threading.Lock()
_TRACE_LOCKS: dict[Path, threading.Lock] = {}


def _get_trace_lock(trace_path: Path) -> threading.Lock:
    resolved = trace_path.resolve()
    with _TRACE_LOCKS_GUARD:
        lock = _TRACE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _TRACE_LOCKS[resolved] = lock
        return lock


class BedrockAuthError(RuntimeError):
    """Raised when AWS Bedrock credentials or Bearer token are invalid or expired."""


def is_auth_error(exc: BaseException | None, *, include_403: bool = True) -> bool:
    """Return True if ``exc`` (or its causal chain) indicates expired/unauthorized Bedrock auth."""
    visited: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if isinstance(cur, BedrockAuthError):
            return True
        resp = getattr(cur, "response", None)
        if isinstance(resp, dict):
            code = str(resp.get("Error", {}).get("Code", "") or "")
            status = int(resp.get("ResponseMetadata", {}).get("HTTPStatusCode", 0) or 0)
            if code in _AUTH_ERROR_CODES or status == 401:
                return True
            if include_403 and status == 403:
                return True
        msg = str(cur)
        low = msg.lower()
        if any(code.lower() in low for code in _AUTH_ERROR_CODES):
            return True
        if "http 401" in low or "status code: 401" in low or "(401)" in low:
            return True
        if include_403 and ("http 403" in low or "status code: 403" in low or "(403)" in low):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


@dataclass(frozen=True)
class ModelSpec:
    """Model specification loaded from ``configs/models.yaml``."""

    key: str
    backend: str
    model_id: str
    display_name: str = ""
    input_cost_per_1m_usd: float = 0.0
    output_cost_per_1m_usd: float = 0.0
    max_context_tokens: int = 128000
    extra: dict[str, Any] = field(default_factory=dict)

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate USD cost from token counts and per-1M pricing."""
        in_cost = (max(0, input_tokens) / 1_000_000.0) * self.input_cost_per_1m_usd
        out_cost = (max(0, output_tokens) / 1_000_000.0) * self.output_cost_per_1m_usd
        return round(in_cost + out_cost, 8)


@dataclass(frozen=True)
class LLMResponse:
    """Standardized response returned by every LLM backend."""

    text: str
    model_id: str
    backend: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cached: bool = False
    prompt_hash: str = ""
    raw_metadata: dict[str, Any] = field(default_factory=dict)


def load_models_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load ``configs/models.yaml`` and return raw YAML dictionary."""
    load_project_dotenv()
    path = Path(config_path) if config_path is not None else DEFAULT_MODELS_YAML
    if not path.exists():
        raise FileNotFoundError(f"Models config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return dict(data)


def resolve_model_spec(
    model_name_or_id: str | None = None,
    config_path: Path | None = None,
) -> tuple[ModelSpec, dict[str, Any]]:
    """Resolve a model key (or raw Bedrock/HF model ID) from ``configs/models.yaml``."""
    cfg = load_models_config(config_path)
    defaults = dict(cfg.get("defaults", {}))
    models = dict(cfg.get("models", {}))

    key = model_name_or_id or str(defaults.get("chat_model", "claude_sonnet"))
    if key in models:
        entry = dict(models[key])
        spec = ModelSpec(
            key=key,
            backend=str(entry.pop("backend", "bedrock")),
            model_id=str(entry.pop("model_id")),
            display_name=str(entry.pop("display_name", key)),
            input_cost_per_1m_usd=float(entry.pop("input_cost_per_1m_usd", 0.0)),
            output_cost_per_1m_usd=float(entry.pop("output_cost_per_1m_usd", 0.0)),
            max_context_tokens=int(entry.pop("max_context_tokens", 128000)),
            extra=entry,
        )
        return spec, defaults

    # Allow passing raw model_id matching one of the registered specs
    for m_key, m_entry in models.items():
        if m_entry.get("model_id") == key:
            return resolve_model_spec(m_key, config_path)

    # Fallback: treat as raw Bedrock model_id (or HF if it contains '/')
    backend = "huggingface" if "/" in key and not key.startswith("us.") else "bedrock"
    return ModelSpec(key=key, backend=backend, model_id=key, display_name=key), defaults


def get_bedrock_auth_mode(region_name: str | None = None) -> Literal["bearer_token", "iam", "none"]:
    """Detect whether AWS Bedrock will authenticate via Bearer token, IAM, or neither."""
    load_project_dotenv()
    if _is_valid_bearer_token(os.getenv("AWS_BEARER_TOKEN_BEDROCK")):
        return "bearer_token"
    try:
        import boto3

        session = boto3.Session(region_name=region_name or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION"))
        creds = session.get_credentials()
        if creds is None:
            return "none"
        frozen = creds.get_frozen_credentials()
        if frozen.access_key and frozen.secret_key:
            return "iam"
    except Exception:
        pass
    return "none"


def has_aws_credentials(region_name: str | None = None) -> bool:
    """Return True if ``AWS_BEARER_TOKEN_BEDROCK`` or AWS IAM credentials are available."""
    return get_bedrock_auth_mode(region_name=region_name) != "none"


def _compute_prompt_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class BaseLLMClient(ABC):
    """Shared interface with disk prompt-hash caching and token/USD trace logging."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        cache_dir: Path | str | None = ".llm_cache",
        use_cache: bool = True,
        trace_path: Path | str | None = None,
        default_temperature: float = 0.0,
        default_max_tokens: int = 1024,
    ) -> None:
        self.spec = spec
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.use_cache = use_cache and self.cache_dir is not None
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self._telemetry_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._local_usage = threading.local()

    def reset_local_usage(self) -> None:
        """Reset thread-local token/cost counters for per-episode accounting."""
        self._local_usage.input_tokens = 0
        self._local_usage.output_tokens = 0
        self._local_usage.cost_usd = 0.0
        self._local_usage.all_calls = 0
        self._local_usage.all_tokens = 0
        self._local_usage.all_cost_usd = 0.0

    def get_local_usage(self) -> tuple[int, int, float]:
        """Return ``(input_tokens, output_tokens, cost_usd)`` accumulated on the calling thread."""
        in_tok = int(getattr(self._local_usage, "input_tokens", 0))
        out_tok = int(getattr(self._local_usage, "output_tokens", 0))
        cost = float(getattr(self._local_usage, "cost_usd", 0.0))
        return in_tok, out_tok, round(cost, 8)

    def get_local_all_usage(self) -> tuple[int, int, float]:
        """Return ``(calls, total_tokens, cost_usd)`` across both live calls and cache hits."""
        calls = int(getattr(self._local_usage, "all_calls", 0))
        tokens = int(getattr(self._local_usage, "all_tokens", 0))
        cost = float(getattr(self._local_usage, "all_cost_usd", 0.0))
        return calls, tokens, round(cost, 8)

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
        stop_sequences: Sequence[str] | None = None,
    ) -> LLMResponse:
        """Single-turn convenience wrapper around :meth:`chat`."""
        return self.chat(
            [{"role": "user", "content": prompt}],
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            json_schema=json_schema,
            stop_sequences=stop_sequences,
        )

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
        stop_sequences: Sequence[str] | None = None,
    ) -> LLMResponse:
        """Run chat completion with disk prompt-hash cache and token/cost logging."""
        temp = self.default_temperature if temperature is None else float(temperature)
        max_tok = self.default_max_tokens if max_tokens is None else int(max_tokens)
        effective_system = system
        if json_schema is not None:
            schema_note = (
                "Respond ONLY with valid JSON conforming to this schema:\n"
                f"{json.dumps(json_schema, sort_keys=True)}"
            )
            effective_system = f"{system}\n\n{schema_note}" if system else schema_note

        cache_payload = {
            "model_id": self.spec.model_id,
            "backend": self.spec.backend,
            "system": effective_system,
            "messages": list(messages),
            "temperature": temp,
            "max_tokens": max_tok,
            "stop_sequences": list(stop_sequences) if stop_sequences else None,
        }
        prompt_hash = _compute_prompt_hash(cache_payload)

        if self.use_cache and self.cache_dir is not None:
            cached_resp = self._read_cache(prompt_hash)
            if cached_resp is not None:
                self._record_telemetry(cached_resp, messages)
                return cached_resp

        t0 = time.perf_counter()
        raw_text, in_tok, out_tok, meta = self._invoke_backend(
            messages=messages,
            system=effective_system,
            temperature=temp,
            max_tokens=max_tok,
            stop_sequences=stop_sequences,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        cost_usd = self.spec.estimate_cost_usd(in_tok, out_tok)
        response = LLMResponse(
            text=raw_text,
            model_id=self.spec.model_id,
            backend=self.spec.backend,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            cached=False,
            prompt_hash=prompt_hash,
            raw_metadata=meta,
        )
        if self.use_cache and self.cache_dir is not None:
            self._write_cache(prompt_hash, response)
        self._record_telemetry(response, messages)
        return response

    def _read_cache(self, prompt_hash: str) -> LLMResponse | None:
        if self.cache_dir is None:
            return None
        path = self.cache_dir / f"{prompt_hash}.json"
        if not path.exists():
            return None
        try:
            with self._cache_lock:
                data = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(
                text=str(data["text"]),
                model_id=str(data["model_id"]),
                backend=str(data["backend"]),
                input_tokens=int(data.get("input_tokens", 0)),
                output_tokens=int(data.get("output_tokens", 0)),
                total_tokens=int(data.get("total_tokens", 0)),
                cost_usd=float(data.get("cost_usd", 0.0)),
                latency_ms=0.0,
                cached=True,
                prompt_hash=prompt_hash,
                raw_metadata=dict(data.get("raw_metadata", {})),
            )
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
            return None

    def _write_cache(self, prompt_hash: str, response: LLMResponse) -> None:
        if self.cache_dir is None:
            return
        payload = json.dumps(asdict(response), indent=2, ensure_ascii=False)
        with self._cache_lock:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self.cache_dir / f"{prompt_hash}.json"
            tmp_path = self.cache_dir / f".{prompt_hash}.{threading.get_ident()}.tmp"
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, path)

    def _record_telemetry(self, response: LLMResponse, messages: Sequence[dict[str, str]]) -> None:
        self._local_usage.all_calls = int(getattr(self._local_usage, "all_calls", 0)) + 1
        self._local_usage.all_tokens = int(getattr(self._local_usage, "all_tokens", 0)) + response.total_tokens
        self._local_usage.all_cost_usd = round(
            float(getattr(self._local_usage, "all_cost_usd", 0.0)) + response.cost_usd,
            8,
        )
        if not response.cached:
            with self._telemetry_lock:
                self.total_input_tokens += response.input_tokens
                self.total_output_tokens += response.output_tokens
                self.total_cost_usd = round(self.total_cost_usd + response.cost_usd, 8)
            self._local_usage.input_tokens = int(getattr(self._local_usage, "input_tokens", 0)) + response.input_tokens
            self._local_usage.output_tokens = (
                int(getattr(self._local_usage, "output_tokens", 0)) + response.output_tokens
            )
            self._local_usage.cost_usd = round(
                float(getattr(self._local_usage, "cost_usd", 0.0)) + response.cost_usd,
                8,
            )
        logger.info(
            "LLM call model=%s cached=%s in_tok=%d out_tok=%d cost_usd=%.6f latency_ms=%.1f",
            response.model_id,
            response.cached,
            response.input_tokens,
            response.output_tokens,
            response.cost_usd,
            response.latency_ms,
        )
        if self.trace_path is not None:
            record = {
                "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                "model_id": response.model_id,
                "backend": response.backend,
                "prompt_hash": response.prompt_hash,
                "cached": response.cached,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "total_tokens": response.total_tokens,
                "cost_usd": response.cost_usd,
                "latency_ms": response.latency_ms,
                "prompt_preview": messages[-1]["content"][:200] if messages else "",
                "response_preview": response.text[:200],
            }
            line = json.dumps(record, ensure_ascii=False) + "\n"
            with _get_trace_lock(self.trace_path):
                self.trace_path.parent.mkdir(parents=True, exist_ok=True)
                with self.trace_path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()

    @abstractmethod
    def _invoke_backend(
        self,
        *,
        messages: Sequence[dict[str, str]],
        system: str | None,
        temperature: float,
        max_tokens: int,
        stop_sequences: Sequence[str] | None,
    ) -> tuple[str, int, int, dict[str, Any]]:
        """Execute backend call and return ``(text, input_tokens, output_tokens, metadata)``."""


class BedrockLLMClient(BaseLLMClient):
    """AWS Bedrock Converse API client with exponential backoff retry and timeouts."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        region_name: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 6,
        base_backoff_s: float = 1.0,
        max_backoff_s: float = 32.0,
        max_pool_connections: int = 32,
        abort_event: threading.Event | None = None,
        bedrock_client: Any | None = None,
        cache_dir: Path | str | None = ".llm_cache",
        use_cache: bool = True,
        trace_path: Path | str | None = None,
        default_temperature: float = 0.0,
        default_max_tokens: int = 1024,
    ) -> None:
        super().__init__(
            spec,
            cache_dir=cache_dir,
            use_cache=use_cache,
            trace_path=trace_path,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
        )
        load_project_dotenv()
        self.region_name = region_name or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.base_backoff_s = float(base_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self.max_pool_connections = max(16, int(max_pool_connections))
        self.abort_event = abort_event
        self._client = bedrock_client
        self._thread_clients = threading.local()

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        tl_client = getattr(self._thread_clients, "bedrock", None)
        if tl_client is not None:
            return tl_client
        load_project_dotenv()
        import boto3
        from botocore.config import Config

        # Never hardcode aws_access_key_id/aws_secret_access_key so botocore natively
        # attaches Authorization: Bearer when AWS_BEARER_TOKEN_BEDROCK is set.
        cfg = Config(
            region_name=self.region_name,
            connect_timeout=min(10.0, self.timeout_s),
            read_timeout=self.timeout_s,
            max_pool_connections=self.max_pool_connections,
            retries={"max_attempts": 1},
        )
        tl_client = boto3.client("bedrock-runtime", region_name=self.region_name, config=cfg)
        self._thread_clients.bedrock = tl_client
        return tl_client

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        try:
            from botocore.exceptions import (
                ClientError,
                ConnectionClosedError,
                ConnectTimeoutError,
                EndpointConnectionError,
                HTTPClientError,
                IncompleteReadError,
                ReadTimeoutError,
            )
        except ImportError:
            return isinstance(exc, (ConnectionError, TimeoutError))
        if isinstance(
            exc,
            (
                ReadTimeoutError,
                ConnectTimeoutError,
                EndpointConnectionError,
                ConnectionClosedError,
                IncompleteReadError,
                HTTPClientError,
                ConnectionError,
                TimeoutError,
            ),
        ):
            return True
        if isinstance(exc, ClientError):
            err = exc.response.get("Error", {})
            code = str(err.get("Code", ""))
            status = int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0) or 0)
            return code in _RETRYABLE_ERROR_CODES or status in (429, 500, 502, 503, 504)
        return False

    def _invoke_backend(
        self,
        *,
        messages: Sequence[dict[str, str]],
        system: str | None,
        temperature: float,
        max_tokens: int,
        stop_sequences: Sequence[str] | None,
    ) -> tuple[str, int, int, dict[str, Any]]:
        client = self._get_client()
        bedrock_messages = [
            {
                "role": m["role"],
                "content": [{"text": m["content"]}],
            }
            for m in messages
        ]
        inference_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxTokens": max_tokens,
        }
        if stop_sequences:
            inference_cfg["stopSequences"] = list(stop_sequences)

        kwargs: dict[str, Any] = {
            "modelId": self.spec.model_id,
            "messages": bedrock_messages,
            "inferenceConfig": inference_cfg,
        }
        if system:
            kwargs["system"] = [{"text": system}]

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if self.abort_event is not None and self.abort_event.is_set():
                raise BedrockAuthError("Aborted Bedrock request because global abort event is set.")
            try:
                resp = client.converse(**kwargs)
                output_msg = resp.get("output", {}).get("message", {})
                blocks = output_msg.get("content", [])
                text = "\n".join(b["text"] for b in blocks if "text" in b)
                usage = resp.get("usage", {})
                in_tok = int(usage.get("inputTokens", 0))
                out_tok = int(usage.get("outputTokens", 0))
                meta = {
                    "stopReason": resp.get("stopReason"),
                    "attempts": attempt + 1,
                    "region": self.region_name,
                }
                return text, in_tok, out_tok, meta
            except Exception as exc:
                last_exc = exc
                if is_auth_error(exc):
                    raise
                if attempt >= self.max_retries or not self._is_retryable(exc):
                    raise
                # Drop potentially broken keep-alive TLS client before retrying
                self._thread_clients.bedrock = None
                client = self._get_client()
                delay = min(self.max_backoff_s, self.base_backoff_s * (2**attempt))
                jitter = random.uniform(0.0, 0.25 * delay)
                wait_s = delay + jitter
                logger.warning(
                    "Bedrock converse retry attempt=%d/%d model=%s delay=%.2fs err=%s",
                    attempt + 1,
                    self.max_retries,
                    self.spec.model_id,
                    wait_s,
                    exc,
                )
                if self.abort_event is not None:
                    if self.abort_event.wait(wait_s):
                        raise BedrockAuthError("Aborted Bedrock retry due to global abort event.") from exc
                else:
                    time.sleep(wait_s)

        assert last_exc is not None
        raise last_exc


class LocalHFLLMClient(BaseLLMClient):
    """Local HuggingFace / vLLM backend (e.g. ``Qwen/Qwen2.5-7B-Instruct``)."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        use_vllm: bool = False,
        cache_dir: Path | str | None = ".llm_cache",
        use_cache: bool = True,
        trace_path: Path | str | None = None,
        default_temperature: float = 0.0,
        default_max_tokens: int = 1024,
    ) -> None:
        super().__init__(
            spec,
            cache_dir=cache_dir,
            use_cache=use_cache,
            trace_path=trace_path,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
        )
        self.use_vllm = use_vllm
        self._pipeline: Any | None = None
        self._vllm_engine: Any | None = None

    def _load_hf_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        except ImportError as exc:
            raise ImportError(
                "LocalHFLLMClient requires `transformers` and `torch`. Install extras with `pip install -e '.[gpu]'`."
            ) from exc

        token = os.getenv("HF_TOKEN") or os.getenv("hugging_token")
        tok = AutoTokenizer.from_pretrained(self.spec.model_id, token=token)
        model_kwargs: dict[str, Any] = {
            "device_map": self.spec.extra.get("device_map", "auto"),
            "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        }
        model = AutoModelForCausalLM.from_pretrained(self.spec.model_id, token=token, **model_kwargs)
        self._pipeline = pipeline("text-generation", model=model, tokenizer=tok)
        return self._pipeline

    def _invoke_backend(
        self,
        *,
        messages: Sequence[dict[str, str]],
        system: str | None,
        temperature: float,
        max_tokens: int,
        stop_sequences: Sequence[str] | None,
    ) -> tuple[str, int, int, dict[str, Any]]:
        chat_msgs = list(messages)
        if system:
            chat_msgs = [{"role": "system", "content": system}, *chat_msgs]

        if self.use_vllm:
            try:
                from vllm import LLM, SamplingParams
            except ImportError as exc:
                raise ImportError("vLLM backend requested but `vllm` is not installed.") from exc
            if self._vllm_engine is None:
                self._vllm_engine = LLM(model=self.spec.model_id)
            prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in chat_msgs)
            params = SamplingParams(
                temperature=temperature,
                max_tokens=max_tokens,
                stop=list(stop_sequences) if stop_sequences else None,
            )
            outputs = self._vllm_engine.generate([prompt_text], params)
            gen = outputs[0].outputs[0]
            in_tok = len(outputs[0].prompt_token_ids)
            out_tok = len(gen.token_ids)
            return gen.text, in_tok, out_tok, {"engine": "vllm"}

        pipe = self._load_hf_pipeline()
        tok = pipe.tokenizer
        prompt_text = tok.apply_chat_template(chat_msgs, tokenize=False, add_generation_prompt=True)
        in_tok = len(tok.encode(prompt_text))
        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "return_full_text": False,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
        out = pipe(prompt_text, **gen_kwargs)
        text = str(out[0]["generated_text"])
        out_tok = len(tok.encode(text))
        return text, in_tok, out_tok, {"engine": "transformers"}


class MockLLMClient(BaseLLMClient):
    """Deterministic zero-network LLM client for unit and integration tests."""

    def __init__(
        self,
        spec: ModelSpec | None = None,
        *,
        responder: Callable[[Sequence[dict[str, str]], str | None], str] | None = None,
        responses: Sequence[str] | None = None,
        default_response: str = '{"ok": true}',
        cache_dir: Path | str | None = None,
        use_cache: bool = False,
        trace_path: Path | str | None = None,
    ) -> None:
        super().__init__(
            spec or ModelSpec(key="mock", backend="mock", model_id="mock-llm-v1", display_name="Mock LLM"),
            cache_dir=cache_dir,
            use_cache=use_cache,
            trace_path=trace_path,
        )
        self.responder = responder
        self._queue = list(responses) if responses else []
        self.default_response = default_response
        self.calls: list[dict[str, Any]] = []
        self._mock_lock = threading.Lock()

    def _invoke_backend(
        self,
        *,
        messages: Sequence[dict[str, str]],
        system: str | None,
        temperature: float,
        max_tokens: int,
        stop_sequences: Sequence[str] | None,
    ) -> tuple[str, int, int, dict[str, Any]]:
        with self._mock_lock:
            self.calls.append({"messages": list(messages), "system": system, "temperature": temperature})
            if self.responder is not None:
                text = self.responder(messages, system)
            elif self._queue:
                text = self._queue.pop(0)
            else:
                text = self.default_response
        in_tok = sum(max(1, len(m["content"].split())) for m in messages) + (len(system.split()) if system else 0)
        out_tok = max(1, len(text.split()))
        return text, in_tok, out_tok, {"engine": "mock"}


def create_llm_client(
    model_name_or_id: str | None = None,
    *,
    config_path: Path | None = None,
    backend: str | None = None,
    region_name: str | None = None,
    cache_dir: Path | str | None = None,
    use_cache: bool = True,
    trace_path: Path | str | None = None,
    **kwargs: Any,
) -> BaseLLMClient:
    """Instantiate an LLM client from ``configs/models.yaml``."""
    spec, defaults = resolve_model_spec(model_name_or_id, config_path=config_path)
    chosen_backend = backend or spec.backend
    resolved_cache = defaults.get("cache_dir", ".llm_cache") if cache_dir is None else cache_dir
    temp = float(defaults.get("temperature", 0.0))
    max_tok = int(defaults.get("max_tokens", 1024))

    if chosen_backend == "mock":
        return MockLLMClient(spec=spec, cache_dir=resolved_cache, use_cache=use_cache, trace_path=trace_path)
    if chosen_backend == "bedrock":
        resolved_region = (
            region_name
            or os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
            or str(defaults.get("region", "us-east-1"))
        )
        effective_retries = int(kwargs.pop("max_retries", max(6, int(defaults.get("max_retries", 6)))))
        return BedrockLLMClient(
            spec=spec,
            region_name=resolved_region,
            timeout_s=float(defaults.get("timeout_s", 60.0)),
            max_retries=effective_retries,
            cache_dir=resolved_cache,
            use_cache=use_cache,
            trace_path=trace_path,
            default_temperature=temp,
            default_max_tokens=max_tok,
            **kwargs,
        )
    if chosen_backend in ("huggingface", "vllm"):
        return LocalHFLLMClient(
            spec=spec,
            use_vllm=(chosen_backend == "vllm"),
            cache_dir=resolved_cache,
            use_cache=use_cache,
            trace_path=trace_path,
            default_temperature=temp,
            default_max_tokens=max_tok,
        )
    raise ValueError(f"Unsupported LLM backend: {chosen_backend!r}")
