"""Follow-up on fresh RNG seeds. Same split protocol, with a global-mean baseline.
No hyperparameter changes. Low-label probes are repeated with and without
routing noise and within-pair repulsion. Initial wiring remains random.
"""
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
from run import stream_seed, VARIANTS, N_SEEDS, save, summarize, paired, accuracy
from preflow import partition, lock, PRE_TASKS, ANCHORS


def one(spec):
    task, seed, stochastic = spec
    X, y, x, truth = TASKS[task](stream_seed(seed, task, 0))
    k = int(y.max())+1
    a = partition(y, k, ANCHORS)
    source = X[~a]
    rng = np.random.default_rng(stream_seed(seed, task, 12))
    scrambled = np.stack([rng.permutation(v) for v in source.T], axis=1)
    rows = []
    for name, variant in [("flow", "flow"), ("scrambled", "flow"), ("fixed","fixed"),
                          ("global_center","fixed"), ("center_only","center_only")]:
        cfg = VARIANTS[variant]
        if not stochastic:
            cfg = replace(cfg, noise=0., crowd=0.)
        m = Medium(X.shape[1], k, stream_seed(seed, task, 1), cfg)
        if name == 'global_center':
            # Equal input cost. This control broadcasts ONE mean instead of local adaptation.
            m.center[:] = source.mean(axis=0)[m.wires][:, None, :]
        if cfg.plastic:
            m.expose(scrambled if name == "scrambled" else source,
                     None, np.random.default_rng(stream_seed(seed, task, 10)))
        lock(m)
        m.expose(X[a], y[a], np.random.default_rng(stream_seed(seed, task, 11)))
        p = m.probe(x, stream_seed(seed, task, 3))
        rows.append(dict(task=task, seed=seed, mode="stochastic" if stochastic else "deterministic",
                         model=name, acc=accuracy(p, truth),
                         nll=float(-np.log(p[np.arange(len(truth)), truth]).mean())))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/replication'))
    parser.add_argument('--start', type=int, default=201)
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
    specs = [(t, s, q) for t in args.tasks for s in seeds for q in (True, False)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [row for group in pool.map(one, specs) for row in group]
    save(out/'rep_raw.csv', rows)
    save(out/'rep_summary.csv', summarize(rows, ['task','mode','model'], ['acc','nll']))
    pairs = [dict(mode=mode, **r) for mode in ('stochastic','deterministic')
             for r in paired([v for v in rows if v['mode']==mode])]
    save(out/'rep_paired.csv', pairs)
    info = dict(seeds=seeds, tasks=args.tasks, anchors_per_class=ANCHORS,
                jobs=args.jobs, seconds=time.perf_counter()-start, numpy=np.__version__,
                source_sha256={p:hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                               for p in ['medium.py','run.py','preflow.py','replicate.py','tasks.py']})
    (out/'manifest.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(f"{len(rows)} records -> {out} in {info['seconds']:.1f}s")
