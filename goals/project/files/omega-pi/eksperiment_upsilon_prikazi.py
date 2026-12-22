"""Test Upsilon through multiple views + Xi_T, blind transfer, 4 branches.

Upsilon_views: distill traces augmented with permuted views of the same
examples, forcing weights toward permutation-invariant structure
(relation, not symbol). Compared within same protocol as before.
"""
import importlib.util
import math
import random
import statistics

spec = importlib.util.spec_from_file_location(
    "exp", "/home/hatch/workspace/your_files/omega-pi/eksperiment_4_grane.py")
exp = importlib.util.module_from_spec(spec); spec.loader.exec_module(exp)
spec2 = importlib.util.spec_from_file_location(
    "xit", "/home/hatch/workspace/your_files/omega-pi/eksperiment_xi_transferna_vrijednost.py")
xit = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(xit)

def upsilon_views(agent, rng, n_views=4):
    # augment traces with permuted views; train weights on all views
    # with invariance pressure: same label under every recoding
    augmented = []
    for x, y, util in agent.traces:
        augmented.append((x, y, util))
        for _ in range(n_views):
            perm = list(range(exp.DIMS)); rng.shuffle(perm)
            xr = [0.0] * exp.DIMS
            for i, j in enumerate(perm):
                xr[j] = x[i]
            augmented.append((xr, y, util))
    w = [0.0] * exp.DIMS
    for _ in range(200):
        grad = [0.0] * exp.DIMS
        for x, y, util in augmented:
            p = exp.sigmoid(sum(wi * xi for wi, xi in zip(w, x)))
            err = (p - y) * (0.3 + util)
            for i in range(exp.DIMS):
                grad[i] += err * x[i]
        for i in range(exp.DIMS):
            w[i] -= 0.05 * grad[i] / max(1, len(augmented)) + 0.0005 * w[i]
    agent.weights = w

def run(branch, seed):
    rng = random.Random(seed)
    train = exp.gen(exp.TRAIN_N, rng)
    traces = [(x, y, min(1.0, abs(sum(w * v for w, v in zip(exp.TRUE_W, x))) / 3.0))
              for x, y in train]
    perm = list(range(exp.DIMS)); rng.shuffle(perm)
    cal = exp.gen(exp.CAL_N, rng, perm=perm)
    test = exp.gen(exp.TEST_N, rng, perm=perm)
    agent = exp.Agent(traces[:])
    k0 = exp.kappa(agent, cal, test)
    if branch in ("B", "D"):
        xit.xi_transfer(agent)
    if branch in ("C", "D"):
        upsilon_views(agent, rng)
    k1 = exp.kappa(agent, cal, test)
    return k0, k1

if __name__ == "__main__":
    for branch, label in [("A", "bez Xi, bez Upsilon"), ("B", "Xi_T bez Upsilon"),
                          ("C", "Upsilon_views bez Xi"), ("D", "Xi_T + Upsilon_views")]:
        results = [run(branch, seed) for seed in range(40)]
        dk = [k1 - k0 for k0, k1 in results]
        print(f"{branch} {label:24s} kappa {statistics.mean(r[0] for r in results):.3f}"
              f" -> {statistics.mean(r[1] for r in results):.3f}  "
              f"Delta={statistics.mean(dk):+.4f}  P(Delta>=0)={statistics.mean([d>=0 for d in dk]):.2f}")
