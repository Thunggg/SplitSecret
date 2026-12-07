"""Quick health & permission check for all Bedrock LLM and Embedding models in configs/models.yaml."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from splitsecret.llm.client import (  # noqa: E402
    BedrockLLMClient,
    ModelSpec,
    get_bedrock_auth_mode,
    load_models_config,
    load_project_dotenv,
)
from splitsecret.rag.retriever import BedrockEmbeddingProvider  # noqa: E402


@dataclass(frozen=True)
class ModelCheckResult:
    """Status record for a single Bedrock LLM or Embedding check."""

    key: str
    kind: str
    model_id: str
    status: str
    latency_ms: float
    detail: str


def _format_error(exc: Exception) -> tuple[str, str]:
    try:
        from botocore.exceptions import ClientError

        if isinstance(exc, ClientError):
            err = exc.response.get("Error", {})
            code = str(err.get("Code", "ClientError"))
            msg = str(err.get("Message", str(exc))).replace("\n", " ")
            return code, msg
    except ImportError:
        pass
    return type(exc).__name__, str(exc).replace("\n", " ")


def check_models(
    *,
    config_path: Path = ROOT / "configs" / "models.yaml",
    region_name: str | None = None,
    include_embeddings: bool = True,
    bedrock_client: Any | None = None,
) -> list[ModelCheckResult]:
    """Send a minimal probe (``maxTokens=5``, prompt ``\"OK\"``) to every Bedrock model."""
    load_project_dotenv()
    cfg = load_models_config(config_path)
    defaults = dict(cfg.get("defaults", {}))
    resolved_region = (
        region_name
        or os.getenv("AWS_REGION")
        or os.getenv("AWS_DEFAULT_REGION")
        or str(defaults.get("region", "us-east-1"))
    )
    results: list[ModelCheckResult] = []

    for key, entry in dict(cfg.get("models", {})).items():
        if str(entry.get("backend", "")) != "bedrock":
            continue
        spec = ModelSpec(
            key=key,
            backend="bedrock",
            model_id=str(entry["model_id"]),
            display_name=str(entry.get("display_name", key)),
            input_cost_per_1m_usd=float(entry.get("input_cost_per_1m_usd", 0.0)),
            output_cost_per_1m_usd=float(entry.get("output_cost_per_1m_usd", 0.0)),
        )
        client = BedrockLLMClient(
            spec,
            region_name=resolved_region,
            timeout_s=20.0,
            max_retries=0,
            bedrock_client=bedrock_client,
            cache_dir=None,
            use_cache=False,
            default_temperature=0.0,
            default_max_tokens=5,
        )
        t0 = time.perf_counter()
        try:
            resp = client.generate("OK", max_tokens=5, temperature=0.0)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            preview = resp.text.strip().replace("\n", " ")[:40]
            results.append(
                ModelCheckResult(
                    key=key,
                    kind="llm",
                    model_id=spec.model_id,
                    status="OK",
                    latency_ms=elapsed,
                    detail=f"reply={preview!r} tokens={resp.total_tokens}",
                )
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            code, msg = _format_error(exc)
            results.append(
                ModelCheckResult(
                    key=key,
                    kind="llm",
                    model_id=spec.model_id,
                    status=code,
                    latency_ms=elapsed,
                    detail=msg[:140],
                )
            )

    if include_embeddings:
        for key, entry in dict(cfg.get("embeddings", {})).items():
            if str(entry.get("backend", "")) != "bedrock":
                continue
            model_id = str(entry["model_id"])
            dim = int(entry.get("dimension", 1024))
            emb = BedrockEmbeddingProvider(
                model_id=model_id,
                dimension=dim,
                region_name=resolved_region,
                timeout_s=20.0,
                bedrock_client=bedrock_client,
            )
            t0 = time.perf_counter()
            try:
                vec = emb.embed_query("OK")
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                results.append(
                    ModelCheckResult(
                        key=key,
                        kind="embedding",
                        model_id=model_id,
                        status="OK",
                        latency_ms=elapsed,
                        detail=f"shape={tuple(vec.shape)}",
                    )
                )
            except Exception as exc:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                code, msg = _format_error(exc)
                results.append(
                    ModelCheckResult(
                        key=key,
                        kind="embedding",
                        model_id=model_id,
                        status=code,
                        latency_ms=elapsed,
                        detail=msg[:140],
                    )
                )

    return results


def _print_table(results: Sequence[ModelCheckResult], auth_mode: str, region: str) -> None:
    print(f"Bedrock Auth Mode: {auth_mode} | Region: {region}")
    headers = ("Key", "Kind", "Model ID", "Status", "Latency (ms)", "Detail")
    rows = [
        (r.key, r.kind, r.model_id, r.status, f"{r.latency_ms:.1f}", r.detail)
        for r in results
    ]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i]) for i in range(6)]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt.format(*row))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Bedrock LLM & Embedding model access from configs/models.yaml.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "models.yaml")
    parser.add_argument("--region", type=str, default=None)
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(list(argv) if argv is not None else None)

    load_project_dotenv()
    region = args.region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
    auth_mode = get_bedrock_auth_mode(region_name=region)
    results = check_models(
        config_path=args.config,
        region_name=region,
        include_embeddings=not args.skip_embeddings,
    )
    if args.as_json:
        print(
            json.dumps(
                {"auth_mode": auth_mode, "region": region, "results": [asdict(r) for r in results]},
                indent=2,
            )
        )
    else:
        _print_table(results, auth_mode=auth_mode, region=region)

    return 0 if results and all(r.status == "OK" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
