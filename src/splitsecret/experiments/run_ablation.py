"""Ablations: ``python -m splitsecret.experiments.run_ablation --config configs/ablations/<name>.yaml``."""

from splitsecret.experiments.run_sweep import main

if __name__ == "__main__":
    main("configs/ablations/threshold_sweep.yaml")
