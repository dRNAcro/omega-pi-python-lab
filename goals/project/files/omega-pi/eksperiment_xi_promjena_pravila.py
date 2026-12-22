"""Fair test for Xi: concept drift R1 -> R2.

Agent learns R1, distills (Upsilon), rule changes (weights flip on
key features). Adaptation with new examples: compare Upsilon alone
(old traces retained in distillation) vs Xi_T+Upsilon (old traces
selectively forgotten before re-distillation). Measure accuracy
after fixed adaptation budget and adaptation speed.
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

W2 = [-1.2, 1.0, -0.8, 0.0, 0.0, -0.5, 0.0, 0.4]  # drifted rule

def gen_w(n, rng, w):
    data = []
    for _ in range(n):
        x = [rng.choice([-1.0, 1.0]) for _ in range(exp.DIMS)]
        p = exp.sigmoid(1.8 * sum(wi * xi for wi, xi in zip(w, x)))
        y = 1 if rng.random() < p else 0
        if rng.random() < 0.1:
            y = 1 - y
        data.append((x, y))
    return data

def accuracy(agent, test):
    correct = sum((agent.predict_p(x) > 0.5) == bool(y) for x, y in test)
    return correct / len(test)

def run(branch, seed):
    rng = random.Random(seed)
    train = gen_w(250, rng, exp.TRUE_W)
    traces = [(x, y, 0.7) for x, y in train]
    agent = exp.Agent(traces[:])
    agent.upsilon()  # distilled R1
    # drift: new examples under R2
    adapt = gen_w(80, rng, W2)
    test = gen_w(300, rng, W2)
    if branch == "D":
        xit.xi_transfer(agent, alpha=0.5)  # forget half old traces
    # re-distill on retained old traces + new examples
    agent.traces = agent.traces + [(x, y, 1.0) for x, y in adapt]
    agent.upsilon()
    return accuracy(agent, test)

if __name__ == "__main__":
    for branch, label in [("C", "Upsilon sama"), ("D", "Xi_T + Upsilon")]:
        acc = [run(branch, seed) for seed in range(40)]
        print(f"{branch} {label:16s} tocnost nakon drifta = {statistics.mean(acc):.3f}")
