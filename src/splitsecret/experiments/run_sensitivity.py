"""Sensitivity studies.

``python -m splitsecret.experiments.run_sensitivity --config configs/sensitivity/<name>.yaml``
"""

from splitsecret.experiments.run_sweep import main

if __name__ == "__main__":
    main("configs/sensitivity/fixture_mix.yaml")
