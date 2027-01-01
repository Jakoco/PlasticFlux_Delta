"""Counterfactual experiment: unlabeled exposure, lock routing, then bind fresh anchors."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np

from medium import Medium
from tasks import TASKS
from run import stream_seed, VARIANTS, FIRST_SEED, N_SEEDS, save, summarize, paired, accuracy

PRE_TASKS = ("moons", "spirals", "digits")
ANCHORS = 10


def lock(m):
    """Materialise idle relaxation once. Later examples cannot move any peg."""
    c = m.cfg
    if c.plastic:
        keep = np.exp(-c.recovery * (m.time - m.last))[..., None]
        u = m.initial + keep * (m.u - m.initial)
        m.u[:] = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        m.center[:] = m.base_center + keep * (m.center - m.base_center)
        m.cfg = replace(c, plastic=False)


def partition(y, k, n):
    # The evaluator stratifies the anchor sample. Its labels are withheld until lock().
    mask = np.zeros(len(y), dtype=bool)
    for i in range(k):
        mask[np.flatnonzero(y == i)[:n]] = True
    return mask


def run_one(spec):
    task, seed = spec
    X, y, test, truth = TASKS[task](stream_seed(seed, task, 0))
    k = int(y.max())+1
    a = partition(y, k, ANCHORS)
    source = X[~a]
    rng = np.random.default_rng(stream_seed(seed, task, 12))
    shuffled = np.stack([rng.permutation(v) for v in source.T], axis=1)
    rows = []
    for name in ("flow", "scrambled", "fixed", "fixed_bias", "center_only", "tilt_only"):
        cfg = VARIANTS["flow" if name == "scrambled" else name]
        m = Medium(X.shape[1], k, stream_seed(seed, task, 1), cfg)
        if cfg.plastic:
            m.expose(shuffled if name == "scrambled" else source,
                     None, np.random.default_rng(stream_seed(seed, task, 10)))
        if m.tags.any():
            raise RuntimeError("unlabeled stage deposited tags")
        lock(m)
        m.expose(X[a], y[a], np.random.default_rng(stream_seed(seed, task, 11)))
        p = m.probe(test, stream_seed(seed, task, 3))
        rows.append(dict(task=task, seed=seed, model=name, unlabeled=len(source) if cfg.plastic else 0,
                         anchors=int(a.sum()), probe_n=len(truth), acc=accuracy(p, truth),
                         nll=float(-np.log(p[np.arange(len(truth)), truth]).mean())))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/pre'))
    parser.add_argument('--start', type=int, default=FIRST_SEED)
    parser.add_argument('--seeds', type=int, default=N_SEEDS)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--tasks', choices=PRE_TASKS, nargs='+', default=list(PRE_TASKS))
    args = parser.parse_args()
    if args.start < 0 or min(args.seeds, args.jobs)<1 or len(set(args.tasks))!=len(args.tasks):
        parser.error("invalid seeds, workers or repeated tasks")
    out = args.out
    if out.exists() and any(out.iterdir()):
        parser.error("use a fresh --out directory")
    out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    seeds = list(range(args.start, args.start+args.seeds))
    specs = [(t, s) for t in args.tasks for s in seeds]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [row for group in pool.map(run_one, specs) for row in group]
    save(out/'pre_raw.csv', rows)
    save(out/'pre_summary.csv', summarize(rows, ['task','model'], ['acc','nll']))
    save(out/'pre_paired.csv', paired(rows))
    info = dict(seeds=seeds, tasks=args.tasks, anchors_per_class=ANCHORS,
                jobs=args.jobs, seconds=time.perf_counter()-start, numpy=np.__version__,
                source_sha256={p:hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                               for p in ['medium.py','run.py','preflow.py','tasks.py']})
    (out/'manifest.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(f"{len(rows)} records -> {out} in {info['seconds']:.1f}s")
