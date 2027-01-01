"""Build the offline companion for the supplied results only (commentary is specific to them)."""
from pathlib import Path
import json
import csv

import numpy as np
from medium import Medium
from run import BASE, stream_seed
from tasks import moons

HERE = Path(__file__).resolve().parent


def trace():
    seed = 101
    x, y, test, truth = moons(stream_seed(seed, 'moons', 0))
    m = Medium(2, 2, stream_seed(seed, 'moons', 1), BASE)
    rng = np.random.default_rng(stream_seed(seed, 'moons', 2))
    qseed = stream_seed(seed, 'moons', 3)
    prev = 0
    frames = []
    for end in [0, 1, 5, 10, 25, 50, 100, 200, 300, 400]:
        m.expose(x[prev:end], y[prev:end], rng)
        p, visits = m.probe(test[:1], qseed, paths=True)
        frames.append(dict(n=end, p=float(p[0,truth[0]]), cells=visits[0].tolist()))
        prev = end
    return dict(label=int(truth[0]), xy=test[0].tolist(), frames=frames)


def rows(name):
    with (HERE/'results'/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    data = {k:rows(file) for k,file in dict(online='class_raw.csv',warm='pre/pre_raw.csv',
                repeat='replication/rep_raw.csv',stream='stream_summary.csv',
                chain='chain_summary.csv').items()}
    data['trace'] = trace()
    text = (HERE/'report_template.html').read_text(encoding='utf-8')
    out = HERE/'Bristol-Results.html'
    out.write_text(text.replace('__PAYLOAD__',json.dumps(data,separators=(',',':')).replace('<','\\u003c')),encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
