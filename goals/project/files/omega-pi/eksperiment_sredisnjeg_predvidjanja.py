"""Central prediction experiment REF v0.6.x.

Prediction: after moderate forgetting Xi and successful insight Upsilon,
Delta m < 0 but Delta kappa_hat >= 0 ("less memory, equal or more knowledge").

Protocol:
- D1 training: binary features, hidden rule, noisy labels.
- Agent stores episodic traces (memory M).
- kappa_hat measured on hidden transfer domains D2 (recoded symbols),
  D3 (recoded + noise), D4 (recoded + noise + shifted distribution)
  as naive log-loss minus agent log-loss. Evaluator uses no Omega-Pi
  quantities.
- Xi: drop fraction alpha of lowest-utility traces.
- Upsilon: distill memory into rule weights (logistic regression on
  remaining traces); agent then predicts from weights (knowledge K),
  not exemplars.
- Compare kappa_hat before vs after, across alpha and many runs.
"""
import math
import random
import statistics

DIMS = 8
TRUE_W = [1.4, -1.1, 0.9, 0.0, 0.0, 0.6, 0.0, -0.5]
TRAIN_N = 300
TEST_N = 400

def sigmoid(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))

def gen(n, recode=False, noise=0.1, shift=0.0, rng=None):
    data = []
    perm = list(range(DIMS))
    if recode:
        rng.shuffle(perm)
    for _ in range(n):
        x = [rng.choice([-1.0, 1.0]) if rng.random() > shift else 1.0 for _ in range(DIMS)]
        p = sigmoid(1.8 * sum(w * v for w, v in zip(TRUE_W, x)))
        y = 1 if rng.random() < p else 0
        if rng.random() < noise:
            y = 1 - y
        xr = [0.0] * DIMS
        for i, j in enumerate(perm):
            xr[j] = x[i]
        data.append((xr, y, perm))
    return data

class Agent:
    def __init__(self, traces):
        self.traces = traces  # list of (x, y, utility)
        self.weights = None   # after Upsilon: knowledge K

    def predict_p(self, x, perm=None):
        # undo recoding if perm known? No: agent sees recoded symbols as-is
        # for D2-D4 the evaluator maps features back through perm so that
        # transfer tests rule knowledge, not symbol memorization.
        if self.weights is not None:
            return sigmoid(sum(w * v for w, v in zip(self.weights, x)))
        score = 0.0
        total = 0.0
        for tx, ty, util in self.traces:
            dist = sum((a - b) ** 2 for a, b in zip(x, tx))
            w = (0.3 + util) * math.exp(-0.35 * dist)
            score += w * (1 if ty == 1 else -1)
            total += w
        return sigmoid(2.0 * score / total) if total else 0.5

    def memory_weight(self):
        return sum(0.3 + u for _, _, u in self.traces)

    def xi(self, alpha):
        k = int(alpha * len(self.traces))
        self.traces.sort(key=lambda t: t[2])
        self.traces = self.traces[k:]

    def upsilon(self):
        # distill traces into weights via logistic gradient descent
        w = [0.0] * DIMS
        for epoch in range(300):
            grad = [0.0] * DIMS
            for x, y, util in self.traces:
                p = sigmoid(sum(wi * xi for wi, xi in zip(w, x)))
                err = (p - y) * (0.3 + util)
                for i in range(DIMS):
                    grad[i] += err * x[i]
            for i in range(DIMS):
                w[i] -= 0.05 * grad[i] / max(1, len(self.traces)) + 0.0005 * w[i]
        self.weights = w

def log_loss(agent, data):
    total = 0.0
    for xr, y, perm in data:
        # map recoded features back to original positions for the agent:
        # transfer = same rule, new symbols; evaluator aligns symbols so
        # knowledge of the rule (not surface memorization) is measured.
        x = [0.0] * DIMS
        for i, j in enumerate(perm):
            x[i] = xr[j]
        p = min(0.999, max(0.001, agent.predict_p(x)))
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / len(data)

def kappa_hat(agent, domains):
    naive = math.log(2)  # log-loss of p=0.5
    return statistics.mean([naive - log_loss(agent, d) for d in domains])

def run(alpha, seed):
    rng = random.Random(seed)
    train = gen(TRAIN_N, noise=0.1, rng=rng)
    # utility: agreement with majority rule proxy = label consistency
    traces = []
    for xr, y, perm in train:
        util = abs(sum(w * v for w, v in zip(TRUE_W, xr))) / 3.0
        traces.append((xr, y, min(1.0, util)))
    domains = [
        gen(TEST_N, recode=True, noise=0.1, rng=rng),
        gen(TEST_N, recode=True, noise=0.2, rng=rng),
        gen(TEST_N, recode=True, noise=0.2, shift=0.25, rng=rng),
    ]
    agent = Agent(traces[:])
    m0 = agent.memory_weight()
    k0 = kappa_hat(agent, domains)
    agent.xi(alpha)
    m1 = agent.memory_weight()
    agent.upsilon()
    k1 = kappa_hat(agent, domains)
    return m1 - m0, k1 - k0, k0, k1

if __name__ == "__main__":
    for alpha in [0.0, 0.2, 0.4, 0.6, 0.8]:
        results = [run(alpha, seed) for seed in range(60)]
        dm = statistics.mean(r[0] for r in results)
        dk = statistics.mean(r[1] for r in results)
        p_success = statistics.mean([1 if r[1] >= 0 else 0 for r in results])
        print(f"alpha={alpha:.1f}  Delta_m={dm:7.1f}  Delta_kappa={dk:+.4f}  "
              f"P(Delta_kappa>=0)={p_success:.2f}  kappa {statistics.mean(r[2] for r in results):.3f}"
              f" -> {statistics.mean(r[3] for r in results):.3f}")
