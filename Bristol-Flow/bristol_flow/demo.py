"""A one-seed demonstration of unlabeled adaptation. Only NumPy is required."""
import numpy as np

from preflow import lock, partition, run_one
from run import BASE, stream_seed, accuracy
from tasks import moons
from medium import Medium

if __name__ == "__main__":
    seed, task = 101, "moons"
    X, Y, q, truth = moons(stream_seed(seed, task, 0))
    anchor = partition(Y, 2, 10)
    substrate = Medium(2, 2, stream_seed(seed, task, 1), BASE)
    query_seed = stream_seed(seed, task, 3)
    _, before = substrate.probe(q, query_seed, paths=True)
    substrate.expose(X[~anchor], None, np.random.default_rng(stream_seed(seed, task, 10)))
    lock(substrate)
    no_labels, after = substrate.probe(q, query_seed, paths=True)
    assert not substrate.tags.any()
    print(f"Moons | seed {seed} | {len(q)} test points")
    print(f"After 380 unlabeled inputs, {np.mean(before != after):.2%} of endpoints changed.")
    print(f"No label bindings: {accuracy(no_labels, truth):.2%} (random tie credit)")
    substrate.expose(X[anchor], Y[anchor], np.random.default_rng(stream_seed(seed, task, 11)))
    p, bound = substrate.probe(q, query_seed, paths=True)
    np.testing.assert_array_equal(after, bound)
    print(f"After 20 labeled anchors, internal paths stayed fixed. Accuracy: {accuracy(p, truth):.2%}")
    print("Paired controls using the same anchors:")
    for row in run_one((task,seed)):
        print(f"  {row['model']:<14} {row['acc']:.2%}  NLL {row['nll']:.4f}")
