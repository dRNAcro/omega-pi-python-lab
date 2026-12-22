"""Test equivariant Upsilon: h(pi x) = Pi(h(x)).

Upsilon_eq distills weights, then at transfer the weight vector itself
is permuted by the discovered mapping (model transforms with symbols),
instead of mapping inputs back. Compared in 4-branch blind protocol.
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

def kappa_eq(agent, cal, test):
    """Equivariant evaluation: permute the model, not the inputs."""
    mapping = agent.discover_mapping(cal)
    if agent.weights is not None:
        w_ext = [0.0] * exp.DIMS
        for i in range(exp.DIMS):
            w_ext[mapping[i]] = agent.weights[i]
        total = 0.0
        for x, y in test:
            p = min(0.999, max(0.001, exp.sigmoid(sum(wi * xi for wi, xi in zip(w_ext, x)))))
            total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
        return math.log(2) - total / len(test)
    return exp.kappa(agent, cal, test)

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
        agent.upsilon()
    k1 = kappa_eq(agent, cal, test)
    return k0, k1

if __name__ == "__main__":
    for branch, label in [("A", "bez Xi, bez Upsilon"), ("B", "Xi_T bez Upsilon"),
                          ("C", "Upsilon_eq bez Xi"), ("D", "Xi_T + Upsilon_eq")]:
        results = [run(branch, seed) for seed in range(40)]
        dk = [k1 - k0 for k0, k1 in results]
        print(f"{branch} {label:22s} kappa {statistics.mean(r[0] for r in results):.3f}"
              f" -> {statistics.mean(r[1] for r in results):.3f}  "
              f"Delta={statistics.mean(dk):+.4f}  P(Delta>=0)={statistics.mean([d>=0 for d in dk]):.2f}")
