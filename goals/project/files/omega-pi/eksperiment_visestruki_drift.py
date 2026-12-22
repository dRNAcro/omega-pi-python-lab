"""Multiple drift R1->R2->R3->R4: does Xi advantage grow with changes?"""
import importlib.util
import random
import statistics

spec = importlib.util.spec_from_file_location(
    "drift", "/home/hatch/workspace/your_files/omega-pi/eksperiment_xi_promjena_pravila.py")
drift = importlib.util.module_from_spec(spec); spec.loader.exec_module(drift)
exp, xit = drift.exp, drift.xit

RULES = [
    exp.TRUE_W,
    [-1.2, 1.0, -0.8, 0.0, 0.0, -0.5, 0.0, 0.4],
    [0.9, 1.3, -1.1, 0.0, 0.0, 0.7, 0.0, -0.6],
    [-1.4, -0.9, 1.0, 0.0, 0.0, -0.6, 0.0, 0.5],
]

def run(branch, seed):
    rng = random.Random(seed)
    train = drift.gen_w(250, rng, RULES[0])
    agent = exp.Agent([(x, y, 0.7) for x, y in train])
    agent.upsilon()
    accs = []
    for rule in RULES[1:]:
        adapt = drift.gen_w(80, rng, rule)
        test = drift.gen_w(300, rng, rule)
        if branch == "D":
            xit.xi_transfer(agent, alpha=0.5)
        agent.traces = agent.traces + [(x, y, 1.0) for x, y in adapt]
        agent.upsilon()
        accs.append(drift.accuracy(agent, test))
    return accs

if __name__ == "__main__":
    for branch, label in [("C", "Upsilon sama"), ("D", "Xi_T + Upsilon")]:
        all_acc = [run(branch, seed) for seed in range(30)]
        means = [statistics.mean(a[i] for a in all_acc) for i in range(3)]
        print(f"{branch} {label:16s} drift1={means[0]:.3f} drift2={means[1]:.3f} drift3={means[2]:.3f}")
