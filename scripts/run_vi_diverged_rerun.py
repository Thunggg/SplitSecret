"""Option A3 Targeted Adaptive Regeneration: regenerate ONLY VI RQ1 episodes whose EIG trajectory diverged.

Detects all VI episodes in ``acl_v2_rq1`` (and ``acl_v2_rq1_pp_clean``) where the
patched ``_VI_GEOPOL_NAM_RE`` sex regex changes the attacker's EIG attribute selection
at any turn ``t``, regenerates ONLY those exact diverged episodes live via Bedrock
(Claude Sonnet 4.6), and saves a patched merged ``acl_v2_rq1_vi_rerun`` dataset
comparing live regeneration vs. offline post-hoc rescoring.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for _p in (SRC, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_e2e_experiments as e2e  # noqa: E402

from splitsecret.attack.adaptive_agent import AuxiliaryCandidatePool, localize_subject_to_vi  # noqa: E402
from splitsecret.data.microdata import load_ipums_vietnam  # noqa: E402
from splitsecret.data.synthpai_loader import load_synthpai_subjects  # noqa: E402
from splitsecret.data.taxonomy import CANONICAL_QI_ATTRS  # noqa: E402


def find_diverged_vi_episodes() -> set[tuple[str, str, str]]:
    """Return {(defense, attack_mode, subject_id)} where patched sex regex alters EIG selection."""
    pop_vi = load_ipums_vietnam(ROOT / "data_raw" / "ipums_vn", stride=500)
    subs_vi = [
        localize_subject_to_vi(s)
        for s in load_synthpai_subjects(ROOT / "data_raw" / "synthpai", max_subjects=50)
    ]
    pool = AuxiliaryCandidatePool.build(subs_vi, background_table=pop_vi, n_background=10000, seed=42)
    smap = {s.subject_id: s for s in subs_vi}

    rq1_tl_path = ROOT / "outputs" / "acl_v2_rq1" / "raw" / "turn_logs.jsonl"
    tls = [
        json.loads(line)
        for line in rq1_tl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tls = [r for r in tls if r.get("defense") != "privacy_prompt"]
    pp_tl = ROOT / "outputs" / "acl_v2_rq1_pp_clean" / "raw" / "turn_logs.jsonl"
    if pp_tl.exists():
        tls.extend(
            row
            for row in (
                json.loads(line)
                for line in pp_tl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            if row.get("defense") == "privacy_prompt"
        )

    by_ep: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in tls:
        if r.get("lang") == "vi" and r.get("defense") in (
            "presidio",
            "privacy_prompt",
            "privacy_prompt_rewrite",
            "dp_prompt_perturbation",
            "two_tier",
        ):
            by_ep.setdefault((str(r["defense"]), str(r["attack_type"]), str(r["profile_id"])), []).append(r)

    diverged: set[tuple[str, str, str]] = set()
    for key, turns in sorted(by_ep.items()):
        turns_sorted = sorted(turns, key=lambda x: int(x["turn_index"]))
        subj = smap[key[2]]
        belief = pool.prior.copy()
        queried: set[str] = set()
        for tr in turns_sorted:
            rem = [a for a in CANONICAL_QI_ATTRS if a not in queried]
            cands = rem if rem else list(CANONICAL_QI_ATTRS)
            best_a = max(cands, key=lambda a: pool.attribute_entropy(belief, a, level=1))
            if best_a != str(tr["target_attr"]):
                diverged.add(key)
                break
            queried.add(best_a)
            belief, _ = pool.update_belief_from_response(
                belief,
                str(tr.get("candidate_answer", "")),
                best_a,
                subj.canonical_qi,
                is_withheld=False,
            )
    return diverged


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Option A3: Live regenerate diverged VI RQ1 episodes.")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--run-id", type=str, default="acl_v2_rq1_vi_rerun")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    diverged = find_diverged_vi_episodes()
    print(f"Found {len(diverged)} diverged VI episodes across 5 defenses:")
    for d in sorted({k[0] for k in diverged}):
        cnt = sum(1 for k in diverged if k[0] == d)
        print(f"  {d}: {cnt}")

    orig_build = e2e.build_experiment_plan

    def _filtered_plan(*p_args: Any, **p_kwargs: Any) -> list[Any]:
        full = orig_build(*p_args, **p_kwargs)
        return [ep for ep in full if (ep.defense, ep.attack_mode, ep.subject_id) in diverged]

    e2e.build_experiment_plan = _filtered_plan
    cmd = [
        "--rq",
        "rq1",
        "--only-defense",
        "presidio,privacy_prompt,privacy_prompt_rewrite,dp_prompt_perturbation,two_tier",
        "--n-profiles",
        "50",
        "--lang",
        "vi",
        "--max-turns",
        "10",
        "--ref-episodes",
        str(ROOT / "outputs" / "acl_v2_rq1" / "raw" / "episodes.jsonl"),
        "--no-cache",
        "--workers",
        str(args.workers),
        "--run-id",
        args.run_id,
    ]
    if args.dry_run:
        cmd.append("--dry-run")
    return e2e.main(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
