from pathlib import Path
import pandas as pd

root = Path("data_raw")
if not root.exists():
    raise FileNotFoundError("Chưa thấy thư mục data_raw/ — hãy chạy lệnh này tại thư mục implementation/")

lines = ["# DATA MANIFEST (Auto-generated)\n"]

for p in sorted(root.rglob("*")):
    if not p.is_file() or p.name == "DATA_MANIFEST.md":
        continue
    rel = p.relative_to(root).as_posix()
    size_mb = p.stat().st_size / 1e6
    lines.append(f"## `{rel}` ({size_mb:.2f} MB)")

    suffixes = "".join(p.suffixes).lower()
    try:
        if p.suffix.lower() == ".csv" or suffixes.endswith(".csv.gz"):
            df = pd.read_csv(p, nrows=3, low_memory=False)
            lines.append(f"- Columns ({len(df.columns)}): `{list(df.columns)}`")
            lines.append(f"- Sample row 0: `{df.iloc[0].to_dict()}`\n")
        elif p.suffix.lower() in (".jsonl", ".json"):
            with p.open("r", encoding="utf-8", errors="replace") as f:
                first_line = f.readline().strip()[:500]
            lines.append(f"- First line preview: `{first_line}`\n")
        elif p.suffix.lower() in (".cbk", ".xml", ".txt"):
            lines.append("- Codebook / metadata file present.\n")
        else:
            lines.append("- Other data file.\n")
    except Exception as e:
        lines.append(f"- Read warning: `{e}`\n")

out = root / "DATA_MANIFEST.md"
out.write_text("\n".join(lines), encoding="utf-8")
print(f"Đã tạo xong: {out.resolve()}")