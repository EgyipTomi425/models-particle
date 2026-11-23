"""Build the combined A+B hit file with the x/y/z_trans and x/y/z_local columns.

The event pairs of the existing combined v3 file are kept; see common/combine.py.

python build_combined_coords.py                     defaults from common/datasets.py
python build_combined_coords.py --out other.csv
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from lib.common import datasets  # noqa: E402
from lib.common.combine import build  # noqa: E402


def main():
    target = datasets.get("combined_20k_v3_coords")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--combined", default=datasets.get("combined_20k_v3").paths[0])
    parser.add_argument("--source", default=target.source_paths[0])
    parser.add_argument("--out", default=target.paths[0])
    args = parser.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"{args.out} already exists; remove it first or pass --out")
    build(args.combined, args.source, args.out)


if __name__ == "__main__":
    main()
