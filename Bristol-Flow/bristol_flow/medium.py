"""Bristol local-flow experiment. NumPy only. No fitted external readout."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Config:
    boards: int = 64
    depth: int = 5
    fan_in: int = 16
    noise: float = 0.10        # logistic noise scale
    crowd: float = 0.12        # second traveller avoids the first at a shared peg
    tilt: float = 0.09         # local, signed Hebbian trace
    center: float = 0.10       # response to local mean
    recovery: float = 0.0001   # per example, idle pegs approach their initial state
    capacity: float = 48.0     # per terminal, across all tags
    prior: float = 0.25        # total uniform background per terminal
    initial_bias: float = 0.0  # rms threshold in signed projection units
    plastic: bool = True       # interior only
    bind: bool = True          # terminal tag synapses

    def __post_init__(self):
        if min(self.boards, self.depth, self.fan_in) < 1:
            raise ValueError("positive dimensions required")
        if self.depth > 14:
            raise ValueError("depth > 14 requires a sparse implementation")
        if self.initial_bias < 0:
            raise ValueError("bias spread must be nonnegative")
        if min(self.prior, self.capacity) <= 0 or min(self.noise, self.crowd, self.recovery) < 0:
            raise ValueError("invalid physical parameters")
        if not (0 <= self.center <= 1 and self.tilt >= 0):
            raise ValueError("invalid plasticity")


class Medium:
    """Each board routes two particles per stimulus. Only contacted sites can write.

    An internal peg has a local centre and a unit normal. Its two outgoing
    edges are addressed by a noisy signed projection. A terminal co-fires with
    a tag channel during exposure. A probe has no tag input and no writes.
    """
    def __init__(self, features: int, classes: int, seed: int, cfg=Config()):
        if features < 1 or classes < 2:
            raise ValueError("bad input or label dimensions")
        self.cfg, self.features, self.classes = cfg, features, classes
        b, self.nleaf = cfg.boards, 1 << cfg.depth
        rng = np.random.default_rng(seed)
        self.wires = np.argsort(rng.random((b, features)), axis=1)[:, :cfg.fan_in]
        shape = (b, self.nleaf - 1, self.wires.shape[1])
        u = rng.standard_normal(shape)
        self.initial = u / np.linalg.norm(u, axis=-1, keepdims=True)
        self.initial.flags.writeable = False
        self.u = self.initial.copy()
        self.base_center = self.initial * rng.normal(0., cfg.initial_bias, (*shape[:2], 1))
        self.base_center.flags.writeable = False
        self.center = self.base_center.copy()
        self.last = np.zeros(shape[:2], dtype=np.int64)
        self.tags = np.zeros((b, self.nleaf, classes))
        self.time = 0
        self._rows = np.arange(b)[:, None]

    def _noise(self, rng, n):
        # Also draw on deterministic runs to keep streams paired across conditions.
        return self.cfg.noise * rng.logistic(size=(n, self.cfg.depth, self.cfg.boards, 2))

    def _route(self, x, noise, write):
        """The routing rule cannot access labels, terminal tags or correctness."""
        c = self.cfg
        v = x[self.wires]
        idx = np.zeros((c.boards, 2), dtype=np.int64)
        for level in range(c.depth):
            key = (self._rows, idx)
            direction = self.u[key]
            origin = self.center[key]
            if c.plastic and c.recovery:
                # Lazy relaxation. No time passes during frozen probes.
                keep = np.exp(-c.recovery * (self.time - self.last[key]))[..., None]
                base = self.initial[key]
                direction = base + keep * (direction - base)
                direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-12)
                if c.initial_bias:
                    base_center = self.base_center[key]
                    origin = base_center + keep * (origin - base_center)
                else:
                    origin *= keep
            residual = v[:, None, :] - origin
            field = np.einsum('bpf,bpf->bp', direction, residual) + noise[level]
            shared = idx[:, 0] == idx[:, 1]
            first = np.where(field[:, 0] >= 0, 1., -1.)
            field[:, 1] -= c.crowd * shared * first
            right = field >= 0
            if write and c.plastic:
                # Average the two signed impacts ONCE when they hit the same peg.
                sign = 2.0 * right - 1.
                sign[shared] = sign[shared].mean(axis=1, keepdims=True)
                new_u = direction + c.tilt * sign[..., None] * residual
                norm = np.linalg.norm(new_u, axis=-1, keepdims=True)
                # Duplicate indices receive identical states.
                self.u[key] = np.where(norm > 1e-12, new_u / np.maximum(norm, 1e-12), direction)
                self.center[key] = origin + c.center * residual
                self.last[key] = self.time
            idx = 2 * idx + 1 + right
        return idx - (self.nleaf - 1)

    def _check_x(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.features or not np.isfinite(X).all():
            raise ValueError("expected a finite (n, features) matrix")
        return X

    def expose(self, X, tags, rng):
        """One online pass. With tags=None only the interior can adapt."""
        X = self._check_x(X)
        if tags is not None:
            tags = np.asarray(tags)
            if (tags.shape != (len(X),) or tags.dtype.kind not in 'iu' or
                    np.any((tags < 0) | (tags >= self.classes))):
                raise ValueError("invalid tag channel")
        for start in range(0, len(X), 128):
            chunk = X[start:start + 128]
            noise = self._noise(rng, len(chunk))
            for i, x in enumerate(chunk):
                self.time += 1
                leaf = self._route(x, noise[i], True)
                if tags is not None and self.cfg.bind:
                    # Both particles carry half a unit. Repeated indices must sum.
                    np.add.at(self.tags, (self._rows, leaf, tags[start+i]), 0.5)
                    hit = self.tags[self._rows, leaf]
                    hit /= np.maximum(1., hit.sum(axis=-1, keepdims=True) / self.cfg.capacity)
                    self.tags[self._rows, leaf] = hit

    def probe(self, X, seed=0, *, paths=False):
        """Read-only. Fresh independent stream per probe; no advance of training clock."""
        X = self._check_x(X)
        rng = np.random.default_rng(seed)
        scores = np.empty((len(X), self.classes))
        visits = np.empty((len(X), self.cfg.boards, 2), dtype=int) if paths else None
        for start in range(0, len(X), 128):
            chunk = X[start:start + 128]
            noise = self._noise(rng, len(chunk))
            for i, x in enumerate(chunk):
                leaf = self._route(x, noise[i], False)
                if paths:
                    visits[start+i] = leaf
                hit = self.tags[self._rows, leaf]
                mass = hit.sum(axis=-1, keepdims=True)
                scores[start+i] = ((hit + self.cfg.prior / self.classes) /
                                   (mass + self.cfg.prior)).mean(axis=(0, 1))
        return (scores, visits) if paths else scores

    def reset_interior(self):
        """Intervention. Keep ALL tag deposits at their old addresses."""
        self.u[:] = self.initial
        self.center[:] = self.base_center
        self.last.fill(0)

    def clear_tags(self):
        self.tags.fill(0)
