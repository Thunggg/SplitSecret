"""Synthetic smoke test: python scripts/run_synthetic_demo.py --config configs/synthetic_demo.yaml"""

import sys

from splitsecret.cli import main

if __name__ == "__main__":
    sys.exit(main(["demo", *sys.argv[1:]]))
