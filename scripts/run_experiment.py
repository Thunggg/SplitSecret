"""Run a config stage: python scripts/run_experiment.py --config configs/rq1.yaml --stage <prepare|run|evaluate|all>"""

import sys

from splitsecret.cli import main

if __name__ == "__main__":
    sys.exit(main(["run", *sys.argv[1:]]))
