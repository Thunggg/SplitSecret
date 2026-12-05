"""Plot previews: python scripts/make_plots.py --input outputs/<run_id> --output outputs/<run_id>/plots"""

import sys

from splitsecret.cli import main

if __name__ == "__main__":
    sys.exit(main(["plots", *sys.argv[1:]]))
