"""Run both experiments and emit machine-readable results."""

import argparse
import json

from .model import compare
from .numerics import rounding_example


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore reduction grouping and greedy decoding on a CPU.")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--fixed-chunk-size", type=int, default=2)
    args = parser.parse_args()
    try:
        result = {"rounding": rounding_example(), "comparison": compare(args.batch_sizes, args.fixed_chunk_size)}
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
