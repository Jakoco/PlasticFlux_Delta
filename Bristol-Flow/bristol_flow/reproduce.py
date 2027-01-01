"""Full replay in a new folder. Compare every raw metric except wall-clock time."""
import os
import argparse
import math
import csv
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def check(result, original):
    checked = 0
    for path in sorted(original.rglob('*_raw.csv')):
        relative = path.relative_to(original)
        with path.open(encoding='utf-8') as a, (result/relative).open(encoding='utf-8') as b:
            expected, actual = csv.DictReader(a), csv.DictReader(b)
            if expected.fieldnames != actual.fieldnames:
                raise AssertionError(f"schema differs in {relative}")
            for n, (u, v) in enumerate(zip(expected, actual, strict=True), 2):
                for k in u:
                    if k == 'seconds' or u[k] == v[k]:
                        continue
                    try:
                        if math.isclose(float(u[k]),float(v[k]), abs_tol=1e-10,rel_tol=1e-10):
                            continue
                    except ValueError:
                        pass
                    raise AssertionError(f"mismatch in {relative} line {n} column {k}: {v[k]} vs {u[k]}")
                checked += 1
    if checked == 0:
        raise ValueError("No reference rows")
    print(f"Verified {checked} raw rows. Timing excluded.",flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/replay'))
    p.add_argument('--jobs', type=int, default=3)
    args = p.parse_args()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        p.error('choose an empty output directory')
    if args.jobs < 1:
        p.error('jobs must be positive')
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for fn, dest in [('run.py',out), ('preflow.py',out/'pre'), ('replicate.py',out/'replication')]:
        subprocess.run([sys.executable,str(HERE/fn),'--out',str(dest),'--jobs',str(args.jobs)],
                       check=True,env=env)
    check(out, HERE/'results')
