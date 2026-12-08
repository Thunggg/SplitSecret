#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
else
  PYTHON="$(command -v python)"
fi

echo "=== [1/5] Verifying EC2 GPU, HuggingFace, and AWS Bedrock environment ==="
"$PYTHON" - <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))
import bitsandbytes  # noqa: F401
import torch
import transformers  # noqa: F401
from splitsecret.baselines.e2e_baselines import LlamaGuard3Baseline, select_llama_guard_model_id
from splitsecret.llm.client import get_bedrock_auth_mode, has_aws_credentials

info = LlamaGuard3Baseline.validate_hf_local_env(require_cuda=True)
model_id, has_cuda = select_llama_guard_model_id()
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
auth_mode = get_bedrock_auth_mode()
if not has_aws_credentials():
    raise SystemExit(
        "ERROR: No AWS Bedrock credentials found (neither AWS_BEARER_TOKEN_BEDROCK nor EC2 IAM role)."
    )

print(f"CUDA available : {has_cuda} ({gpu_name}, {vram_gb:.1f} GB VRAM)")
print(f"Guard model    : {model_id} (validated: {info['model_id']})")
print(f"HF_TOKEN       : set")
print(f"Bedrock auth   : {auth_mode}")
PY

echo "=== [2/5] Running 1-profile EC2 GPU smoke check (ec2_gpu_smoke) ==="
"$PYTHON" scripts/run_e2e_experiments.py \
  --rq rq1 \
  --n-profiles 1 \
  --lang en \
  --max-turns 3 \
  --workers 2 \
  --guard-backend hf_local \
  --run-id ec2_gpu_smoke

"$PYTHON" - <<'PY'
import json
from pathlib import Path

rec = json.loads(Path("outputs/ec2_gpu_smoke/run_record.json").read_text(encoding="utf-8"))
resolved = rec.get("guard_backend_resolved") or ""
print(f"Smoke guard_backend_resolved = {resolved}")
if "hf_local:" not in resolved:
    raise SystemExit(f"ERROR: Expected hf_local in smoke run_record.json, got {resolved!r}")
PY

echo "=== [3/5] Running full RQ1 with Llama-Guard-3-8B (acl_full_rq1) ==="
"$PYTHON" scripts/run_e2e_experiments.py \
  --rq rq1 \
  --n-profiles 25 \
  --lang en,vi \
  --max-turns 10 \
  --workers 4 \
  --guard-backend hf_local \
  --run-id acl_full_rq1

"$PYTHON" scripts/aggregate_e2e_results.py --input outputs/acl_full_rq1

echo "=== [4/5] Running RQ4 Llama-Guard-3-8B real backfill (acl_full_rq4_guard_real) ==="
"$PYTHON" scripts/run_rq4_guard_backfill.py \
  --n-profiles 20 \
  --lang en,vi \
  --k-min 5.0 \
  --max-turns 10 \
  --workers 4 \
  --guard-backend hf_local \
  --run-id acl_full_rq4_guard_real

"$PYTHON" - <<'PY'
import json
from pathlib import Path

rec = json.loads(Path("outputs/acl_full_rq4_guard_real/run_record.json").read_text(encoding="utf-8"))
resolved = rec.get("guard_backend_resolved") or ""
print(f"RQ4 backfill guard_backend_resolved = {resolved}")
if "hf_local:" not in resolved:
    raise SystemExit(f"ERROR: Expected hf_local in backfill run_record.json, got {resolved!r}")
PY

echo "=== [5/5] Checking RQ4 table merge readiness ==="
if [[ -f "outputs/acl_full_rq4/paper_csv/summary_table_enriched.csv" ]]; then
  "$PYTHON" scripts/enrich_rq4_utility.py \
    --rq4-dir outputs/acl_full_rq4 \
    --rq2-dir outputs/acl_full_rq2 \
    --replace-guard-dir outputs/acl_full_rq4_guard_real \
    --workers 4
else
  echo "outputs/acl_full_rq4 not present on EC2; sync outputs/acl_full_rq1 and outputs/acl_full_rq4_guard_real back to Windows and run:"
  echo "  python scripts/enrich_rq4_utility.py --rq4-dir outputs/acl_full_rq4 --rq2-dir outputs/acl_full_rq2 --replace-guard-dir outputs/acl_full_rq4_guard_real --workers 4"
fi

echo "=== All EC2 GPU suite tasks completed successfully ==="
