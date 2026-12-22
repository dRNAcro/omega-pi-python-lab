"""Stronger central-prediction experiment: 4 branches, blind transfer.

Branches: A none, B Xi only, C Upsilon only, D Xi+Upsilon.
Blind transfer: D2 features are permuted; evaluator does NOT align.
Agent gets a small labeled calibration set in D2 and must discover
the feature mapping itself by correlation, then is tested on D2.
"""
import math
import random
import statistics

DIMS = 8
TRUE_W = [1.4, -1.1, 0.9, 0.0, 0.0, 0.6, 0.0, -0.5]
TRAIN_N, CAL_N, TEST_N = 250, 60, 300
ALPHA = 0.3

def sigmoid(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))

def gen(n, rng, perm=None, noise=0.1):
    data = []
    for _ in range(n):
        x = [rng.choice([-1.0, 1.0]) for _ in range(DIMS)]
        p = sigmoid(1.8 * sum(w * v for w, v in zip(TRUE_W, x)))
        y = 1 if rng.random() < p else 0
        if rng.random() < noise:
            y = 1 - y
        if perm:
            xr = [0.0] * DIMS
            for i, j in enumerate(perm):
                xr[j] = x[i]
            x = xr
        data.append((x, y))
    return data

class Agent:
    def __init__(self, traces):
        self.traces = traces
        self.weights = None

    def predict_p(self, x):
        if self.weights is not None:
            return sigmoid(sum(w * v for w, v in zip(self.weights, x)))
        score = total = 0.0
        for tx, ty, util in self.traces:
            dist = sum((a - b) ** 2 for a, b in zip(x, tx))
            w = (0.3 + util) * math.exp(-0.35 * dist)
            score += w * (1 if ty == 1 else -1)
            total += w
        return sigmoid(2.0 * score / total) if total else 0.5

    def xi(self, alpha=ALPHA):
        k = int(alpha * len(self.traces))
        self.traces.sort(key=lambda t: t[2])
        self.traces = self.traces[k:]

    def upsilon(self):
        w = [0.0] * DIMS
        for _ in range(250):
            grad = [0.0] * DIMS
            for x, y, util in self.traces:
                p = sigmoid(sum(wi * xi for wi, xi in zip(w, x)))
                err = (p - y) * (0.3 + util)
                for i in range(DIMS):
                    grad[i] += err * x[i]
            for i in range(DIMS):
                w[i] -= 0.05 * grad[i] / max(1, len(self.traces)) + 0.0005 * w[i]
        self.weights = w

    def discover_mapping(self, cal):
        """Agent aligns D2 features to its internal features by matching
        label-correlation profiles. Returns perm mapping internal->external."""
        # internal profile: correlation of each feature with label in memory
        def profile(data):
            prof = []
            for i in range(DIMS):
                ones = [x[i] for x, y in data if y == 1]
                zeros = [x[i] for x, y in data if y == 0]
                prof.append(statistics.mean(ones) - statistics.mean(zeros))
            return prof
        internal = profile([(x, y) for x, y, _ in self.traces]) if self.traces else [0]*DIMS
        external = profile(cal)
        # greedy matching by profile similarity
        mapping = {}
        used = set()
        pairs = sorted(((abs(internal[i] - external[j]), i, j)
                        for i in range(DIMS) for j in range(DIMS)))
        for _, i, j in pairs:
            if i not in mapping and j not in used:
                mapping[i] = j
                used.add(j)
        return mapping

def kappa(agent, cal, test):
    mapping = agent.discover_mapping(cal)
    total = 0.0
    for x_ext, y in test:
        x = [x_ext[mapping[i]] for i in range(DIMS)]
        p = min(0.999, max(0.001, agent.predict_p(x)))
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return math.log(2) - total / len(test)

def run(branch, seed):
    rng = random.Random(seed)
    train = gen(TRAIN_N, rng)
    traces = [(x, y, min(1.0, abs(sum(w * v for w, v in zip(TRUE_W, x))) / 3.0))
              for x, y in train]
    perm = list(range(DIMS)); rng.shuffle(perm)
    cal = gen(CAL_N, rng, perm=perm)
    test = gen(TEST_N, rng, perm=perm)
    agent = Agent(traces[:])
    k0 = kappa(agent, cal, test)
    if branch in ("B", "D"):
        agent.xi()
    if branch in ("C", "D"):
        agent.upsilon()
    k1 = kappa(agent, cal, test)
    return k0, k1

if __name__ == "__main__":
    for branch, label in [("A", "bez Xi, bez Upsilon"), ("B", "Xi bez Upsilon"),
                          ("C", "Upsilon bez Xi"), ("D", "Xi + Upsilon")]:
        results = [run(branch, seed) for seed in range(40)]
        dk = [k1 - k0 for k0, k1 in results]
        print(f"{branch} {label:22s} kappa {statistics.mean(r[0] for r in results):.3f}"
              f" -> {statistics.mean(r[1] for r in results):.3f}  "
              f"Delta={statistics.mean(dk):+.4f}  P(Delta>=0)={statistics.mean([d>=0 for d in dk]):.2f}")
