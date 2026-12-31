"""Build dist/splitsecret_anonymous.zip for anonymous ACL artifact submission.

Excludes outputs, backups, caches, raw datasets, keys, build logs, and VCS
metadata, and fails if any included file contains an identifying pattern
(author names, local user paths, EC2 hosts/IPs, keys, or e-mail addresses).
"""

import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {
    ".git",
    ".agents",
    "academic-humanizer",
    "_backup",
    "outputs",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    ".env",
    ".llm_cache",
    "data_raw",
    "models_cache",
    "reviews",
    "ai-review",
    "audits",
    "figure_previews",
    "reference_figures",
}
EXCLUDE_PATH_PREFIXES = (
    "paper/audit/",
    "paper/code/",
    "docs/e2e_plan/",
    "paper/results/",
    "paper/tables/",
)
EXCLUDE_FILES = {
    "bundle.txt",
    "acl-style-files-master.zip",
    "nul",
    "_compile.txt",
    "NEON_REPORT.md",
    "pgfplots_results.tex",
    ".anon_blocklist.txt",
    "master_research_specification_splitsecret_topic_a5.md",
    "splitsecret_a5_technical_implementation_checklist_ai_prompt.md",
}
INCLUDE_HUMAN_EVAL_FILES = (
    Path("outputs/acl_v2_human_eval/annotate.html"),
    Path("outputs/acl_v2_human_eval/blind_items.json"),
    Path("outputs/acl_v2_human_eval/blind_key.json"),
)
INCLUDE_EXTRA_ARTIFACT_FILES = (
    Path("outputs/acl_v2_human_eval_v2/annotate.html"),
    Path("outputs/acl_v2_human_eval_v2/blind_items.json"),
    Path("outputs/acl_v2_human_eval_v2/blind_key.json"),
    Path("outputs/acl_v2_human_eval_v2/questions.json"),
    Path("outputs/acl_v2_human_eval_v2/netlify_questions.json"),
    Path("outputs/acl_v2_human_eval_v2/blind_key_netlify_recovered.json"),
    Path("outputs/acl_v2_human_eval_v2/recovered_summary.json"),
    Path("outputs/acl_v2_human_eval_v2/recovered_report.md"),
    Path("outputs/acl_v2_human_eval_v2/anonymized_ratings/external_v2_01.json"),
    Path("outputs/acl_v2_human_eval_v2/anonymized_ratings/external_v2_02.json"),
    Path("outputs/acl_v2_human_eval_v2/anonymized_ratings/external_v2_03.json"),
    Path("outputs/acl_v2_human_eval_v2/anonymized_ratings/external_v2_04.json"),
    Path("outputs/acl_v2_human_eval_v2/anonymized_ratings/external_v2_05.json"),
    Path("outputs/acl_v2_human_eval_v2/anonymized_ratings/external_v2_06.json"),
    Path("outputs/acl_v2_analysis/bilingual_error_analysis.json"),
    Path("outputs/acl_v2_target_absent/paper_csv/offline_rq1_target_absent_summary.csv"),
    Path("outputs/acl_v2_target_absent/paper_csv/live_target_absent_summary.csv"),
    Path("outputs/acl_v2_paux_controls/run_record.json"),
    Path("outputs/acl_v2_rq1_vi_rerun/run_record.json"),
)
HUMAN_EVAL_DIR = Path("outputs/acl_v2_human_eval")
EXCLUDE_SUFFIXES = {
    ".pem",
    ".key",
    ".log",
    ".aux",
    ".bbl",
    ".blg",
    ".out",
    ".toc",
    ".fls",
    ".fdb_latexmk",
    ".synctex.gz",
    ".pyc",
}
PATTERNS = [
    re.compile(r"[A-Za-z]:[/\\](?:Users|NCKH)[/\\]", re.IGNORECASE),
    re.compile(r"/home/[a-z]"),
    re.compile(r"/Users/[A-Za-z]"),
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    re.compile(r"ec2-\d+-\d+-\d+-\d+", re.IGNORECASE),
]
_extra_blocklist = ROOT / ".anon_blocklist.txt"
if _extra_blocklist.exists():
    for _raw_pat in _extra_blocklist.read_text(encoding="utf-8").splitlines():
        _pat = _raw_pat.strip()
        if _pat and not _pat.startswith("#"):
            PATTERNS.append(re.compile(_pat, re.IGNORECASE))
for _env_pat in os.environ.get("SPLITSECRET_ANON_PATTERNS", "").split("||"):
    if _env_pat.strip():
        PATTERNS.append(re.compile(_env_pat.strip(), re.IGNORECASE))
ALLOWED = {"noreply@anthropic.com"}


def main() -> int:
    out = ROOT / "dist" / "splitsecret_anonymous.zip"
    out.parent.mkdir(exist_ok=True)
    problems = []
    files = [
        p
        for p in sorted(ROOT.rglob("*"))
        if p.is_file()
        and not (set(p.relative_to(ROOT).parts) & EXCLUDE_DIRS)
        and not p.relative_to(ROOT).as_posix().startswith(EXCLUDE_PATH_PREFIXES)
        and p.name not in EXCLUDE_FILES
        and not p.name.endswith("_ai_prompt.md")
        and not any(p.name.lower().endswith(sfx) for sfx in EXCLUDE_SUFFIXES)
        and not (
            p.suffix.lower() == ".png"
            and p.parts[-3:-1] == ("generated", "figures")
            and p.with_suffix(".pdf").exists()
        )
        and not p.name.endswith(".egg-info")
        and ".egg-info" not in p.as_posix()
    ]
    for rel_he in (*INCLUDE_HUMAN_EVAL_FILES, *INCLUDE_EXTRA_ARTIFACT_FILES):
        he_path = ROOT / rel_he
        if he_path.exists():
            files.append(he_path)

    # Anonymize human-rater IDs & filenames before bundling human_eval_report and raters/*.json
    import json as _json

    virtual_files: list[tuple[Path, str]] = []
    he_root = ROOT / HUMAN_EVAL_DIR
    report_json_p = he_root / "human_eval_report.json"
    if report_json_p.exists():
        report_data = _json.loads(report_json_p.read_text(encoding="utf-8"))
        per_rater = report_data.get("multi_rater_panel", {}).get("per_rater", [])
        alias_map: dict[str, str] = {}
        ext_idx = 0
        auth_idx = 0
        for rec in sorted(per_rater, key=lambda r: str(r.get("rater_id", ""))):
            rid = str(rec.get("rater_id", ""))
            if not rid:
                continue
            if rec.get("role") == "author":
                auth_idx += 1
                alias_map[rid] = f"author_{auth_idx:02d}"
            else:
                ext_idx += 1
                alias_map[rid] = f"external_{ext_idx:02d}"

        def _anonymize_text(txt: str) -> str:
            for orig, alias in sorted(alias_map.items(), key=lambda kv: -len(kv[0])):
                txt = txt.replace(orig, alias)
            return txt

        import hashlib as _hashlib

        sha_updates: dict[str, str] = {}
        for rel_he in INCLUDE_HUMAN_EVAL_FILES:
            hp = ROOT / rel_he
            if hp.exists():
                sha_updates[hp.name] = _hashlib.sha256(hp.read_bytes()).hexdigest()

        for report_name in ("human_eval_report.json", "human_eval_report.md"):
            rp = he_root / report_name
            if rp.exists():
                anon_rep = _anonymize_text(rp.read_text(encoding="utf-8"))
                sha_updates[report_name] = _hashlib.sha256(anon_rep.encode("utf-8")).hexdigest()
                virtual_files.append((HUMAN_EVAL_DIR / report_name, anon_rep))

        rr_p = he_root / "run_record.json"
        if rr_p.exists():
            rr_data = _json.loads(rr_p.read_text(encoding="utf-8"))
            rr_data.pop("git_commit", None)
            if isinstance(rr_data.get("package_versions"), dict):
                rr_data["package_versions"]["splitsecret"] = "0.2.0"
            rr_data["output_sha256"] = sha_updates
            virtual_files.append((HUMAN_EVAL_DIR / "run_record.json", _json.dumps(rr_data, indent=2) + "\n"))
        raters_dir = he_root / "raters"
        if raters_dir.is_dir():
            for rf in sorted(raters_dir.glob("human_ratings_*.json")):
                raw_id = rf.stem.removeprefix("human_ratings_")
                alias = alias_map.get(raw_id, f"rater_{len(alias_map) + 1:02d}")
                anon_txt = _anonymize_text(rf.read_text(encoding="utf-8"))
                virtual_files.append((HUMAN_EVAL_DIR / "raters" / f"human_ratings_{alias}.json", anon_txt))

    def _scan_text(label: str, text: str, fname: str) -> None:
        for pat in PATTERNS:
            for m in pat.finditer(text):
                if m.group(0) in ALLOWED:
                    continue
                if (
                    fname == "references_verified.bib"
                    and text[max(0, m.start() - 12) : m.start()].endswith("Dat Quoc ")
                ):
                    continue
                problems.append(f"{label}: {m.group(0)}")

    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        _scan_text(str(p.relative_to(ROOT)), text, p.name)
    for rel_v, v_text in virtual_files:
        _scan_text(str(rel_v), v_text, rel_v.name)
    if problems:
        print("identifying content found:\n" + "\n".join(problems), file=sys.stderr)
        return 1
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, Path("splitsecret") / p.relative_to(ROOT))
        for rel_v, v_text in virtual_files:
            zf.writestr((Path("splitsecret") / rel_v).as_posix(), v_text.encode("utf-8"))
    (ROOT / "outputs").mkdir(exist_ok=True)
    total_files = len(files) + len(virtual_files)
    print(f"{out} ({total_files} files, {out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
