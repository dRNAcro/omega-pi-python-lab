"""Gradual drift R(t)=(1-beta)R1+beta R2, beta 0->1 in 10 steps.

Branches: A Upsilon no Xi, B constant Xi, C adaptive Xi (Zhat trigger).
Measure mean accuracy across drift (AUC_perf proxy).
"""
import importlib.util
import random
import statistics

spec = importlib.util.spec_from_file_location(
    "md", "/home/hatch/workspace/your_files/omega-pi/eksperiment_visestruki_drift.py")
md = importlib.util.module_from_spec(spec); spec.loader.exec_module(md)
drift, exp, xit = md.drift, md.exp, md.xit
R1, R2 = md.RULES[0], md.RULES[1]

def run(branch, seed):
    rng = random.Random(seed)
    train = drift.gen_w(250, rng, R1)
    agent = exp.Agent([(x, y, 0.7) for x, y in train])
    agent.upsilon()
    base = drift.gen_w(50, rng, R1)
    e_long = statistics.mean(abs(agent.predict_p(x) - y) for x, y in base)
    accs = []
    for step in range(1, 11):
        beta = step / 10
        rule = [(1 - beta) * a + beta * b for a, b in zip(R1, R2)]
        adapt = drift.gen_w(40, rng, rule)
        test = drift.gen_w(200, rng, rule)
        e_short = statistics.mean(abs(agent.predict_p(x) - y) for x, y in adapt[:20])
        zhat = e_short - e_long
        if branch == "B":
            xit.xi_transfer(agent, alpha=0.2)
        elif branch == "C" and zhat > 0.03:
            xit.xi_transfer(agent, alpha=0.3)
        agent.traces = agent.traces + [(x, y, 1.0) for x, y in adapt]
        agent.upsilon()
        accs.append(drift.accuracy(agent, test))
        e_long = 0.7 * e_long + 0.3 * e_short
    return statistics.mean(accs), accs[-1]

if __name__ == "__main__":
    for branch, label in [("A", "Upsilon bez Xi"), ("B", "Upsilon + stalni Xi"),
                          ("C", "Upsilon + adaptivni Xi")]:
        res = [run(branch, seed) for seed in range(30)]
        print(f"{branch} {label:24s} AUC_perf={statistics.mean(r[0] for r in res):.3f} "
              f"zavrsna={statistics.mean(r[1] for r in res):.3f}")
