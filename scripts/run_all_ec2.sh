#!/usr/bin/env bash
# Full campaign. Runs every config in configs/ec2/campaign.yaml, skips configs that already
# finished (resume after interruption), and logs to outputs/logs/.
# Usage: bash scripts/run_all_ec2.sh            (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/logs
python - <<'PY' > outputs/logs/campaign_list.txt
import yaml
print("\n".join(yaml.safe_load(open("configs/ec2/campaign.yaml"))["runs"]))
PY
while read -r cfg; do
  [ -z "$cfg" ] && continue
  name=$(basename "$cfg" .yaml)
  done_marker="outputs/logs/${name}.done"
  if [ -f "$done_marker" ]; then
    echo "[skip] $cfg (finished earlier)"
    continue
  fi
  echo "[run ] $cfg"
  python -m splitsecret.cli run --config "$cfg" --stage all 2>&1 | tee "outputs/logs/${name}.log"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$done_marker"
done < outputs/logs/campaign_list.txt
echo "Campaign finished. Export with: python scripts/export_for_paper.py --input outputs/<rq2 run_id> --paper-dir ../paper"
