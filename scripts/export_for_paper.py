"""Copy real_experiment CSVs into the paper.

python scripts/export_for_paper.py --input outputs/<run_id> --paper-dir ../paper

Refuses synthetic_smoke_test runs and runs whose CSVs no longer match run_record.json.
Use --dry-run to list the files that would be written.
"""

import sys

from splitsecret.cli import main

if __name__ == "__main__":
    sys.exit(main(["export", *sys.argv[1:]]))
