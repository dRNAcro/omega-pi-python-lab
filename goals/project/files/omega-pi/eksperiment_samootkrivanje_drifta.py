"""Self-detected drift: adaptive Xi vs constant Xi vs no Xi.

Agent estimates obsolescence Zhat from its own errors on new examples
(short vs long error average). Adaptive branch forgets only when
Zhat > Zcrit. Multiple drift protocol.
"""
import importlib.util
import random
import statistics

spec = importlib.util.spec_from_file_location(
    "md", "/home/hatch/workspace/your_files/omega-pi/eksperiment_visestruki_drift.py")
md = importlib.util.module_from_spec(spec); spec.loader.exec_module(md)
drift, exp, xit = md.drift, md.exp, md.xit

def run(branch, seed):
    rng = random.Random(seed)
    train = drift.gen_w(250, rng, md.RULES[0])
    agent = exp.Agent([(x, y, 0.7) for x, y in train])
    agent.upsilon()
    # baseline error under stable rule
    base = drift.gen_w(50, rng, md.RULES[0])
    e_long = statistics.mean(abs(agent.predict_p(x) - y) for x, y in base)
    accs = []
    for rule in md.RULES[1:]:
        adapt = drift.gen_w(80, rng, rule)
        test = drift.gen_w(300, rng, rule)
        e_short = statistics.mean(abs(agent.predict_p(x) - y) for x, y in adapt[:30])
        zhat = e_short - e_long
        if branch == "B":
            xit.xi_transfer(agent, alpha=0.5)
        elif branch == "C" and zhat > 0.05:
            xit.xi_transfer(agent, alpha=0.5)
        agent.traces = agent.traces + [(x, y, 1.0) for x, y in adapt]
        agent.upsilon()
        accs.append(drift.accuracy(agent, test))
        e_long = 0.7 * e_long + 0.3 * e_short
    return accs

if __name__ == "__main__":
    for branch, label in [("A", "Upsilon bez Xi"), ("B", "Upsilon + stalni Xi"),
                          ("C", "Upsilon + adaptivni Xi")]:
        all_acc = [run(branch, seed) for seed in range(30)]
        means = [statistics.mean(a[i] for a in all_acc) for i in range(3)]
        print(f"{branch} {label:24s} drift1={means[0]:.3f} drift2={means[1]:.3f} "
              f"drift3={means[2]:.3f} prosjek={statistics.mean(means):.3f}")
