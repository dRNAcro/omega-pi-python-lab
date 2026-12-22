"""Test Xi by transfer value T(z) approximation, blind transfer, 4 branches.

T(z) approximated by trace uniqueness: distance to nearest same-label
trace (structure-carrying traces are hard to replace) + utility.
Xi_T drops traces with lowest T(z) instead of lowest local utility.
"""
import importlib.util
import math
import random
import statistics

spec = importlib.util.spec_from_file_location(
    "exp", "/home/hatch/workspace/your_files/omega-pi/eksperiment_4_grane.py")
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)

def transfer_value(traces, idx):
    x, y, util = traces[idx]
    nearest = min(
        (sum((a - b) ** 2 for a, b in zip(x, tx))
         for j, (tx, ty, _) in enumerate(traces) if j != idx and ty == y),
        default=16.0)
    return nearest / 16.0 + 0.5 * util

def xi_transfer(agent, alpha=exp.ALPHA):
    k = int(alpha * len(agent.traces))
    scored = sorted(range(len(agent.traces)),
                    key=lambda i: transfer_value(agent.traces, i))
    drop = set(scored[:k])
    agent.traces = [t for i, t in enumerate(agent.traces) if i not in drop]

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
        xi_transfer(agent)
    if branch in ("C", "D"):
        agent.upsilon()
    k1 = exp.kappa(agent, cal, test)
    return k0, k1

if __name__ == "__main__":
    for branch, label in [("A", "bez Xi, bez Upsilon"), ("B", "Xi_T bez Upsilon"),
                          ("C", "Upsilon bez Xi"), ("D", "Xi_T + Upsilon")]:
        results = [run(branch, seed) for seed in range(40)]
        dk = [k1 - k0 for k0, k1 in results]
        print(f"{branch} {label:22s} kappa {statistics.mean(r[0] for r in results):.3f}"
              f" -> {statistics.mean(r[1] for r in results):.3f}  "
              f"Delta={statistics.mean(dk):+.4f}  P(Delta>=0)={statistics.mean([d>=0 for d in dk]):.2f}")
