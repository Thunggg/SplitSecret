"""Build dist/splitsecret_anonymous.zip for reviewers.

Excludes outputs, backups, caches and VCS metadata, and fails if a file contains an
identifying pattern (absolute user paths or e-mail addresses).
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
}
PATTERNS = [
    re.compile(r"[A-Za-z]:\\\\Users\\\\"),
    re.compile(r"/home/[a-z]"),
    re.compile(r"/Users/[A-Za-z]"),
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
]
ALLOWED = {"noreply@anthropic.com"}


def main() -> int:
    out = ROOT / "dist" / "splitsecret_anonymous.zip"
    out.parent.mkdir(exist_ok=True)
    problems = []
    files = [
        p for p in sorted(ROOT.rglob("*"))
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & EXCLUDE_DIRS) and not p.name.endswith(".egg-info")
        and ".egg-info" not in p.as_posix()
    ]
    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in PATTERNS:
            for m in pat.finditer(text):
                if m.group(0) not in ALLOWED and p.name != "make_anonymous_archive.py":
                    problems.append(f"{p.relative_to(ROOT)}: {m.group(0)}")
    if problems:
        print("identifying content found:\n" + "\n".join(problems), file=sys.stderr)
        return 1
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, Path("splitsecret") / p.relative_to(ROOT))
    (ROOT / "outputs").mkdir(exist_ok=True)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
