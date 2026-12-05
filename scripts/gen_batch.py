#!/usr/bin/env python3
"""Print a calibration/inference request body as JSON on stdout.

Usage: gen_batch.py ROWS MEAN_SHIFT SEED

Simulates the new camera: features are drawn from N(shift, 1) scaled by a
fixed per-channel factor, i.e. a distribution shift vs. version-1 stats
(mean 0, var 1).
"""

import json
import sys

import numpy as np

FEATURE_DIM = 8


def main() -> None:
    rows = int(sys.argv[1])
    shift = float(sys.argv[2])
    seed = int(sys.argv[3])
    rng = np.random.default_rng(seed)
    scale = np.linspace(0.5, 1.5, FEATURE_DIM)
    x = rng.normal(shift, 1.0, size=(rows, FEATURE_DIM)) * scale
    json.dump({"features": x.tolist()}, sys.stdout)


if __name__ == "__main__":
    main()
