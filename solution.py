"""Fit an overcomplete ReLU dictionary and measure seed stability."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent

HEADER = "split,x0,x1,x2,x3,x4"
SEEDS = (7, 17, 27)


def atoms():
    # Used only by the data generator and the post-training oracle.
    d = np.vstack([np.eye(5), [-1.,-1,0,0,0], [0,0,-1.,-1,0], [0,0,0,1.,-2.]])
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def generate():
    rng = np.random.default_rng(9104)
    code = (rng.random((768,8)) < .13) * rng.uniform(.4,1.6,(768,8))
    h = code @ atoms() + rng.normal(0., .008, (len(code),5))
    return np.c_[np.arange(len(code)) >= 576, h]


def normalize(d):
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1.e-12)


def objective(x, E, b, D, lam):
    """Mean per-row loss plus analytic gradients for E, b, D."""
    # TASK 1. Half squared error plus lam times code L1. Use zero slope at zero.
    u = x @ E + b
    z = np.maximum(0., u)
    error = z @ D - x
    n = len(x)
    loss = (.5*np.sum(error**2) + lam*np.sum(z)) / n
    dz = (error @ D.T + lam) * (u > 0) / n
    return float(loss), (x.T @ dz, dz.sum(0), z.T @ error/n)


def train(x, lam, seed, steps=500):
    """Fit twelve atoms to five-dimensional data, with row-normalized decoder."""
    rng = np.random.default_rng(seed)
    D = normalize(rng.normal(size=(12,5)))
    E = .5 * D.T.copy()
    bias = np.full(12, .02)
    params = [E, bias, D]
    velocity = [np.zeros_like(p) for p in params]
    square = [np.zeros_like(p) for p in params]
    # TASK 2. Implement Adam with bias correction. Project decoder rows after each step.
    for step in range(1, steps+1):
        _, grads = objective(x, *params, lam)
        for j, (p,g) in enumerate(zip(params, grads)):
            velocity[j] = .9*velocity[j] + .1*g
            square[j] = .999*square[j] + .001*g*g
            m = velocity[j] / (1. - .9**step)
            v = square[j] / (1. - .999**step)
            p -= .012*m / (np.sqrt(v) + 1.e-8)
        D[:] = normalize(D)
    return params


def metrics(x, E, b, D):
    """Evaluate on held-out rows only, ignoring decoder atoms that never fire."""
    # TASK 3. Score relative squared error, sparsity, dead units, and oracle matches.
    z = np.maximum(0., x@E + b)
    active = z > 1.e-6
    live = active.any(axis=0)
    similarity = atoms() @ D[live].T
    best = similarity.max(axis=1) if live.any() else np.zeros(len(atoms()))
    return dict(relative_mse=float(np.sum((x-z@D)**2)/np.sum(x*x)),
                mean_l0=float(active.sum(1).mean()), dead=int((~live).sum()),
                coverage=int(np.sum(best >= .95)))


def run(rows):
    a, b = rows[rows[:,0]==0,1:], rows[rows[:,0]==1,1:]
    return {str(lam): [dict(seed=s, **metrics(b,*train(a,lam,s))) for s in SEEDS]
            for lam in (0., .035, .12)}

def load():
    return np.loadtxt(ROOT / "data.csv", delimiter=",", skiprows=1)


if __name__ == "__main__":
    print(json.dumps(run(load()), ensure_ascii=False, indent=2, allow_nan=False))
