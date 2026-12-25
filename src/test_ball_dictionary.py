
import csv
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ball_dictionary import recognise
from make_datasets import CLASSES, random_params
from sampler import sample_shape

N = 10000
PER_SHAPE = 20
MAX_NOISE = 0.02
FIRST_SEED = 2000
OUT = Path(__file__).resolve().parent.parent / "data" / "stress_results"


def run(job):
    shape, seed, max_noise = job
    rng = np.random.default_rng([seed, CLASSES.index(shape)])
    params, noise = random_params(shape, rng), rng.uniform(0, max_noise)
    points = sample_shape(shape, N, params, rng, noise_std=noise)
    points = Rotation.random(random_state=seed).apply(points) + rng.uniform(-5, 5, 3)
    name, story, bettis = recognise(points)
    size = " ".join(f"{k}={v:.2f}" for k, v in params.items() if np.ndim(v) == 0 and v != 1)
    return [shape, name, size, round(noise, 4), ">".join(story), " ".join(bettis)]


if __name__ == "__main__":
    max_noise = float(sys.argv[1]) if len(sys.argv) > 1 else MAX_NOISE
    per_shape = int(sys.argv[2]) if len(sys.argv) > 2 else PER_SHAPE
    file = OUT / ("ball_dictionary.csv" if max_noise == MAX_NOISE else f"ball_dictionary_noise_{max_noise}.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(file, "w", newline="") as f, Pool() as pool:
        w = csv.writer(f)
        w.writerow(["true shape", "recognised as", "proportions", "noise", "story", "Betti numbers for every ball size"])
        jobs = [(shape, FIRST_SEED + s, max_noise) for shape in CLASSES for s in range(per_shape)]
        for r in pool.imap(run, jobs):
            rows.append(r)
            w.writerow(r)
            f.flush()
            if r[0] != r[1]:
                print("WRONG:", *r[:5], flush=True)
    for shape in CLASSES:
        print(f"{shape:15s}", dict(Counter(r[1] for r in rows if r[0] == shape)))
    right = sum(r[0] == r[1] for r in rows)
    print(f"{right} of {len(rows)} right ({100 * right / len(rows):.1f}%)")
