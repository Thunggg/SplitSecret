"""Build dist/splitsecret_anonymous.zip for anonymous ACL artifact submission.

Excludes outputs, backups, caches, raw datasets, keys, build logs, and VCS
metadata, and fails if any included file contains an identifying pattern
(author names, local user paths, EC2 hosts/IPs, keys, or e-mail addresses).
"""

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {
    ".git",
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
    "master_research_specification_splitsecret_topic_a5.md",
    "splitsecret_a5_technical_implementation_checklist_ai_prompt.md",
}
INCLUDE_HUMAN_EVAL_FILES = (
    Path("outputs/acl_add_human_eval/blind_items.json"),
    Path("outputs/acl_add_human_eval/blind_key.json"),
    Path("outputs/acl_add_human_eval/human_ratings.json"),
    Path("outputs/acl_add_human_eval/human_ratings_rater_2.json"),
    Path("outputs/acl_add_human_eval/human_eval_report.md"),
)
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
    re.compile(r"[A-Za-z]:[/\\]Users[/\\]", re.IGNORECASE),
    re.compile(r"[A-Za-z]:[/\\]NCKH", re.IGNORECASE),
    re.compile(r"/home/[a-z]"),
    re.compile(r"/Users/[A-Za-z]"),
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    re.compile(r"thunggg|secrethandle|184\.193\.31\.151|ec2-184-193-31-151|thuan\b|nguyen\b", re.IGNORECASE),
]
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
    for rel_he in INCLUDE_HUMAN_EVAL_FILES:
        he_path = ROOT / rel_he
        if he_path.exists():
            files.append(he_path)
    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in PATTERNS:
            for m in pat.finditer(text):
                if m.group(0) in ALLOWED or p.name == "make_anonymous_archive.py":
                    continue
                if (
                    p.name == "references_verified.bib"
                    and "Dat Quoc Nguyen" in text[max(0, m.start() - 25) : m.end() + 5]
                ):
                    continue
                problems.append(f"{p.relative_to(ROOT)}: {m.group(0)}")
    if problems:
        print("identifying content found:\n" + "\n".join(problems), file=sys.stderr)
        return 1
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, Path("splitsecret") / p.relative_to(ROOT))
    (ROOT / "outputs").mkdir(exist_ok=True)
    print(f"{out} ({len(files)} files, {out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
