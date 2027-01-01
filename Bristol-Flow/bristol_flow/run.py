"""Run paired experiments, saving raw observations, summaries and a manifest."""
import argparse
import csv
import hashlib
import json
import platform
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from medium import Medium, Config
from tasks import TASKS

FIRST_SEED = 101
N_SEEDS = 16
BASE = Config()
VARIANTS = {
    "flow": BASE,
    "fixed": replace(BASE, plastic=False),
    "fixed_bias": replace(BASE, plastic=False, initial_bias=.5),
    "center_only": replace(BASE, tilt=0.),
    "tilt_only": replace(BASE, center=0.),
    "no_crowd": replace(BASE, crowd=0.),
    "no_noise": replace(BASE, noise=0.),
    "neither": replace(BASE, noise=0., crowd=0.),
    "shuffled": BASE,
}
TASK_ID = dict(recall=1, xor=2, moons=3, spirals=4, digits=5, chain=6, stream=7)


def stream_seed(seed, task, channel):
    """Separate RNGs for samples, wiring, impacts, test flow and negative controls."""
    return np.random.SeedSequence([seed, TASK_ID[task], channel]).generate_state(1).item()


def fractions(scores, y):
    # Never award a full point for class 0 just because all channels were silent.
    win = scores == scores.max(axis=1, keepdims=True)
    return win[np.arange(len(y)), y] / win.sum(axis=1)


def accuracy(scores, y):
    return float(fractions(scores, y).mean())


def centroid_scores(X, Y, x):
    centroids = np.array([X[Y == k].mean(axis=0) for k in range(int(Y.max())+1)])
    return -np.square(x[:, None] - centroids).sum(axis=2)


def fit(task, seed, variant, X, Y, k):
    m = Medium(X.shape[1], k, stream_seed(seed, task, 1), VARIANTS[variant])
    ytrain = Y
    if variant == "shuffled":
        ytrain = np.random.default_rng(stream_seed(seed, task, 4)).permutation(Y)
    m.expose(X, ytrain, np.random.default_rng(stream_seed(seed, task, 2)))
    return m


def classification(task, seed):
    X, Y, x, y = TASKS[task](stream_seed(seed, task, 0))
    k = int(Y.max()) + 1
    query = stream_seed(seed, task, 3)
    # Additional exact truth-table probe, separated from the noisy probes.
    if task == "xor":
        x = np.vstack((x, [[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]]))
    rows = []
    def log(name, scores, seconds, changed=None, entropy=None, bound=None):
        p = scores[:len(y)]
        nll = None
        if name != "centroid":
            if not (np.allclose(p.sum(axis=1), 1.) and (p > 0).all()):
                raise RuntimeError("bad probability distribution")
            nll = float(-np.log(p[np.arange(len(y)), y]).mean())
        clean = accuracy(scores[-4:], np.array([0, 1, 1, 0])) if task == "xor" else None
        rows.append(dict(task=task, seed=seed, model=name, train_n=len(Y), probe_n=len(y),
                         acc=accuracy(p, y), nll=nll, xor_clean=clean,
                         path_change=changed, path_bits=entropy, active_links=bound,
                         seconds=seconds))
    for name in VARIANTS:
        t0 = time.perf_counter()
        m = fit(task, seed, name, X, Y, k)
        p, leaves = m.probe(x, query, paths=True)
        dt = time.perf_counter() - t0
        h = np.array([np.bincount(v.ravel(), minlength=m.nleaf)
                      for v in leaves[:len(y)].transpose(1, 0, 2)])
        freq = h / h.sum(axis=1, keepdims=True)
        bits = float(-(freq * np.log2(np.maximum(freq, 1e-100))).sum(axis=1).mean())
        changed = None
        if name == "flow":
            # Intervene only AFTER the normal probe. Keep the same query noise.
            t = time.perf_counter()
            m.reset_interior()
            reset, orig = m.probe(x, query, paths=True)
            changed = float(np.mean(leaves[:len(y)] != orig[:len(y)]))
            log("reset", reset, time.perf_counter()-t)
        log(name, p, dt, changed, bits, int(np.count_nonzero(m.tags)))
        if name == "flow":
            # Restore a live interior from a separate, label-free pass.
            t = time.perf_counter()
            bare = Medium(X.shape[1], k, stream_seed(seed, task, 1), BASE)
            bare.expose(X, None, np.random.default_rng(stream_seed(seed, task, 2)))
            log("unbound", bare.probe(x, query), time.perf_counter()-t)
    t = time.perf_counter()
    scores = centroid_scores(X, Y, x)
    log("centroid", scores, time.perf_counter()-t)
    return rows


def chain(seed):
    """A->B and B->C never A->C. The known B channel bank is explicitly relayed."""
    task, k = "chain", 6
    rng = np.random.default_rng(stream_seed(seed, task, 0))
    symbols = rng.choice([-1., 1.], size=(2*k, 24))
    ab, bc = rng.permutation(k), rng.permutation(k)
    a = rng.permutation(np.tile(np.arange(k), 18))
    b = rng.permutation(np.tile(np.arange(k), 18))
    X = np.vstack((symbols[a], symbols[k+b]))
    Y = np.r_[ab[a], k+bc[b]]
    broken = np.r_[ab[a], k+rng.permutation(bc[b])]
    rows = []
    for name, cfg, sy in [("flow", BASE, Y), ("fixed", VARIANTS["fixed"], Y),
                          ("broken_bc", BASE, broken)]:
        m = Medium(X.shape[1], 2*k, stream_seed(seed, task, 1), cfg)
        m.expose(X, sy, np.random.default_rng(stream_seed(seed, task, 2)))
        p = m.probe(symbols, stream_seed(seed, task, 3))
        # Unnormalised mass reaching C via B, with no ground truth in the relay.
        via = p[:k, :k] @ p[k:, k:]
        truth = bc[ab]
        rows.append(dict(seed=seed, model=name, pairs=k, ab=accuracy(p[:k, :k], ab),
                         bc=accuracy(p[k:, k:], bc), direct=accuracy(p[:k, k:], truth),
                         via=accuracy(via, truth), propagated_mass=float(via.sum(1).mean())))
    return rows


def continual(seed):
    """Disjoint pairs, one pass, no task ID or class masking at probe time."""
    rng = np.random.default_rng(stream_seed(seed, "stream", 0))
    X, Y, x, y = TASKS["digits"](stream_seed(seed, "digits", 0))
    classes = rng.permutation(10).reshape(5, 2)
    rows = []
    for name in ("flow", "fixed", "fixed_bias", "center_only"):
        m = Medium(64, 10, stream_seed(seed, "digits", 1), VARIANTS[name])
        impacts = np.random.default_rng(stream_seed(seed, "digits", 2))
        matrix = np.full((5, 5), np.nan)
        for stage, pair in enumerate(classes):
            mask = np.isin(Y, pair)
            m.expose(X[mask], Y[mask], impacts)
            p = m.probe(x, stream_seed(seed, "digits", 3))
            for j in range(stage+1):
                mask = np.isin(y, classes[j])
                matrix[stage, j] = accuracy(p[mask], y[mask])
            gap = (float(np.mean(np.nanmax(matrix[:stage, :stage], axis=0) -
                                matrix[stage, :stage])) if stage else None)
            rows.append(dict(seed=seed, model=name, stage=stage+1, added=",".join(map(str, pair)),
                             seen=float(np.nanmean(matrix[stage])), forgetting=gap,
                             **{f"pair_{j+1}": float(v) if np.isfinite(v) else None
                                for j, v in enumerate(matrix[stage])}))
    return rows


def summarize(rows, groups, metrics):
    bins = defaultdict(list)
    for row in rows:
        bins[tuple(row[key] for key in groups)].append(row)
    result = []
    for key, block in bins.items():
        record = dict(zip(groups, key), n=len(block))
        for field in metrics:
            data = [r[field] for r in block if r[field] is not None]
            record[field] = float(np.mean(data)) if data else None
            record[field+"_sd"] = float(np.std(data, ddof=1)) if len(data)>1 else None
        result.append(record)
    return result


def paired(rows):
    ref = {(r['task'], r['seed']): r['acc'] for r in rows if r['model'] == 'flow'}
    deltas = defaultdict(list)
    for r in rows:
        if r["model"] != "flow":
            deltas[r["task"], r["model"]].append(ref[r["task"], r["seed"]] - r['acc'])
    result = []
    for (task, comp), vals in deltas.items():
        d = np.array(vals)
        # Descriptive variability of the paired runs, not a population guarantee.
        result.append(dict(task=task, comparison=comp, n=len(d), delta_pp=100*d.mean(),
                           sd_pp=100*d.std(ddof=1) if len(d)>1 else None,
                           wins=int((d>1e-12).sum()), ties=int((np.abs(d)<=1e-12).sum()),
                           losses=int((d < -1e-12).sum())))
    return result


def save(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def worker(item):
    task, seed = item
    if task == "chain":
        return "chain", chain(seed)
    if task == "stream":
        return "stream", continual(seed)
    return "class", classification(task, seed)


def run(out, seeds, tasklist, jobs):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new --out directory to preserve completed runs.")
    out.mkdir(exist_ok=True, parents=True)
    t0 = time.perf_counter()
    blocks = defaultdict(list)
    specs = [(t, s) for t in tasklist for s in seeds]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (kind, rows) in enumerate(pool.map(worker, specs), 1):
            blocks[kind].extend(rows)
            if i % min(8, len(seeds)) == 0:
                print(f"{i}/{len(specs)}  {specs[i-1][0]}  {time.perf_counter()-t0:.1f}s", flush=True)
    desc = {
        "class": (["task", "model"], ["acc","nll","xor_clean","path_change","path_bits","active_links","seconds"]),
        "chain": (["model"], ["ab","bc","direct","via","propagated_mass"]),
        "stream": (["model", "stage"], ["seen","forgetting", *[f"pair_{i+1}" for i in range(5)]])}
    for kind, rows in blocks.items():
        save(out / f"{kind}_raw.csv", rows)
        save(out / f"{kind}_summary.csv", summarize(rows, *desc[kind]))
        if kind == 'class':
            save(out / 'paired.csv', paired(rows))
    info = dict(seeds=seeds, tasks=tasklist, jobs=jobs, seconds=time.perf_counter()-t0,
                python=platform.python_version(), numpy=np.__version__, platform=platform.system(),
                variants={k:asdict(v) for k,v in VARIANTS.items()},
                source_sha256={p:hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                               for p in ['medium.py', 'tasks.py', 'run.py']})
    if set(tasklist) & {"digits", "stream"}:
        import sklearn
        info['sklearn'] = sklearn.__version__
    (out/'manifest.json').write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--start", type=int, default=FIRST_SEED)
    parser.add_argument("--tasks", nargs="+", choices=list(TASK_ID), default=list(TASK_ID))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("runs/new"))
    args = parser.parse_args()
    if min(args.jobs, args.seeds) < 1 or args.start < 0 or len(set(args.tasks)) != len(args.tasks):
        parser.error("invalid seeds, workers or repeated tasks")
    run(args.out, list(range(args.start, args.start + args.seeds)), args.tasks, args.jobs)
