"""Data generation is independent of board seeds. No fitting on probe data."""
import numpy as np


def mixed(x, y, rng):
    order = rng.permutation(len(y))
    return x[order], y[order]


def recall(seed):
    rng = np.random.default_rng(seed)
    # Three arbitrary, fixed cues, one per tag. Distorted copies only at test.
    patterns = np.array([[1, 1, -1, -1, 1, -1], [-1, 1, 1, -1, -1, 1],
                         [1, -1, 1, 1, -1, -1]], dtype=float)
    y = np.repeat(np.arange(3), 12)
    train = mixed(patterns[y], y, rng)
    z = np.repeat(np.arange(3), 90)
    return *train, patterns[z] + rng.normal(0, .60, (len(z), 6)), z


def xor(seed):
    rng = np.random.default_rng(seed)
    corners = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    labels = np.array([0, 1, 1, 0])
    x, y = mixed(np.tile(corners, (24, 1)), np.tile(labels, 24), rng)
    # These are noisy repeats, not unseen Boolean combinations.
    z = np.tile(corners, (80, 1)) + rng.normal(0., .32, size=(320, 2))
    return x, y, z, np.tile(labels, 80)


def moons(seed):
    rng = np.random.default_rng(seed)
    def sample(n):
        t = rng.uniform(0., np.pi, n)
        y = np.repeat([0, 1], n // 2)
        x = np.column_stack((np.cos(t) - .5, np.sin(t) - .25))
        x[y == 1] *= -1.
        return mixed(x + rng.normal(0., .16, x.shape), y, rng)
    return *sample(400), *sample(500)


def digits(seed):
    # Optional offline dataset. No sklearn estimator or preprocessing pipeline.
    from sklearn.datasets import load_digits
    rng = np.random.default_rng(seed)
    x, y = load_digits(return_X_y=True)
    x = x / 8. - 1.
    train, test = [], []
    for k in range(10):
        p = rng.permutation(np.flatnonzero(y == k))
        test.extend(p[:45])
        train.extend(p[45:])
    return *mixed(x[train], y[train], rng), x[test], y[test]


TASKS = dict(recall=recall, xor=xor, moons=moons, digits=digits)


def spirals(seed):
    rng = np.random.default_rng(seed)
    def sample(n):
        r = rng.uniform(.12, 1., n)
        t = r * (3.0 * np.pi)
        y = np.repeat([0, 1], n // 2)
        x = r[:, None] * np.column_stack((np.cos(t), np.sin(t)))
        x[y == 1] *= -1.
        return mixed(x + rng.normal(0., .035, x.shape), y, rng)
    return *sample(600), *sample(500)


TASKS["spirals"] = spirals
