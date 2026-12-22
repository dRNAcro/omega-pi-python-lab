"""Attack Xi front: alpha sweep for Xi_T + Upsilon, blind transfer.

Question: does any alpha give D >= C with Delta m < 0?
"""
import importlib.util
import random
import statistics

spec = importlib.util.spec_from_file_location(
    "exp", "/home/hatch/workspace/your_files/omega-pi/eksperiment_4_grane.py")
exp = importlib.util.module_from_spec(spec); spec.loader.exec_module(exp)
spec2 = importlib.util.spec_from_file_location(
    "xit", "/home/hatch/workspace/your_files/omega-pi/eksperiment_xi_transferna_vrijednost.py")
xit = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(xit)

def run(alpha, seed, upsilon=True):
    rng = random.Random(seed)
    train = exp.gen(exp.TRAIN_N, rng)
    traces = [(x, y, min(1.0, abs(sum(w * v for w, v in zip(exp.TRUE_W, x))) / 3.0))
              for x, y in train]
    perm = list(range(exp.DIMS)); rng.shuffle(perm)
    cal = exp.gen(exp.CAL_N, rng, perm=perm)
    test = exp.gen(exp.TEST_N, rng, perm=perm)
    agent = exp.Agent(traces[:])
    k0 = exp.kappa(agent, cal, test)
    if alpha > 0:
        xit.xi_transfer(agent, alpha=alpha)
    if upsilon:
        agent.upsilon()
    return exp.kappa(agent, cal, test) - k0

if __name__ == "__main__":
    for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        dk = [run(alpha, seed) for seed in range(40)]
        print(f"alpha={alpha:.1f}  Delta_kappa={statistics.mean(dk):+.4f}  "
              f"P(Delta>=0)={statistics.mean([d>=0 for d in dk]):.2f}")
