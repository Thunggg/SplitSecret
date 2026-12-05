"""Matplotlib previews of Table 1, Table 2 and Figure 3 from a run's ``paper_csv``.

The paper itself draws Figure 3 with PGFPlots from ``sweep.csv``; these PNGs are for
checking a run. Synthetic runs carry the synthetic label in every title.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from splitsecret.baselines.controls import CONTROLS, POLICY_ORDER  # noqa: E402
from splitsecret.utils.io import read_csv  # noqa: E402
from splitsecret.utils.provenance import SYNTHETIC_LABEL  # noqa: E402

SCENARIO_NAMES = ["Within session", "Session change", "New handle", "Interleaving"]


def _title(text: str, synthetic: bool) -> str:
    return f"{text}\n[{SYNTHETIC_LABEL}]" if synthetic else text


def make_plots(run_dir: Path, out_dir: Path, synthetic: bool) -> list[Path]:
    csv_dir = run_dir / "paper_csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []
    prefix = "synthetic_smoke_test_" if synthetic else ""

    sweep_path = csv_dir / "sweep.csv"
    if sweep_path.exists():
        rows = read_csv(sweep_path)
        x = [float(r["threshold"]) for r in rows]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        for p in POLICY_ORDER:
            ax1.plot(x, [float(r[p]) for r in rows], marker="o", label=CONTROLS[p].label)
        ax1.set_xlabel("Required support")
        ax1.set_ylabel("Stress episodes with violation (%)")
        ax1.set_title("(a) Cumulative disclosure")
        ax1.legend(fontsize=8)
        ax2.plot(x, [float(r["joint_refusal"]) for r in rows], marker="o", label="Exact")
        ax2.axhline(5, linestyle="--", color="gray", label="5% target")
        ax2.set_xlabel("Required support")
        ax2.set_ylabel("Benign refusals (%)")
        ax2.set_title("(b) Utility with exact counts")
        ax2.legend(fontsize=8)
        fig.suptitle(_title("Figure 3 preview", synthetic), fontsize=9)
        fig.tight_layout()
        path = out_dir / f"{prefix}fig3_sweep.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        made.append(path)

    main_path = csv_dir / "main.csv"
    if main_path.exists():
        rows = read_csv(main_path)
        labels = [CONTROLS[r["policy"]].label for r in rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        idx = range(len(rows))
        ax.bar(
            [i - 0.2 for i in idx],
            [float(r["risk"]) for r in rows],
            0.4,
            yerr=[float(r["risk_sd"]) for r in rows],
            label="Stress violation (%)",
        )
        ax.bar(
            [i + 0.2 for i in idx],
            [float(r["refusal"]) for r in rows],
            0.4,
            yerr=[float(r["refusal_sd"]) for r in rows],
            label="Benign refusal (%)",
        )
        ax.set_xticks(list(idx), labels, rotation=15)
        ax.legend(fontsize=8)
        ax.set_title(_title("Table 1 preview", synthetic), fontsize=9)
        fig.tight_layout()
        path = out_dir / f"{prefix}table1_main.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        made.append(path)

    stress_path = csv_dir / "stress.csv"
    if stress_path.exists():
        rows = read_csv(stress_path)
        data = [[float(r[p]) for p in POLICY_ORDER] for r in rows]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        im = ax.imshow(data, vmin=0, vmax=100, cmap="Reds", aspect="auto")
        ax.set_xticks(range(len(POLICY_ORDER)), [CONTROLS[p].label for p in POLICY_ORDER], rotation=15)
        ax.set_yticks(range(len(rows)), SCENARIO_NAMES[: len(rows)])
        for i, row in enumerate(data):
            for j, v in enumerate(row):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, label="violation (%)")
        ax.set_title(_title("Table 2 preview", synthetic), fontsize=9)
        fig.tight_layout()
        path = out_dir / f"{prefix}table2_stress.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        made.append(path)
    return made
