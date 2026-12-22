"""Core without built-in stabilization: uniform dynamics.

No use-dependent slowing/defense. Estimator sees only perturbation
responses (defense, recovery, rho drop), which are now uniform.
True core = counterfactual survival contribution (environment coupling).
Question: does a recognizable core emerge from selection alone?
"""
import random
import statistics

N = 12

def run(seed):
    rng = random.Random(seed)
    coupling = [rng.choice([0.0, 0.2, 0.5, 1.0]) for _ in range(N)]
    core = {i for i in range(N) if coupling[i] >= 0.5}
    if not core or len(core) == N:
        return None
    state = [rng.uniform(0.4, 0.6) for _ in range(N)]
    for t in range(3000):
        demand = [0.5 + 0.3 * ((t // 500 + i) % 3 - 1) for i in range(N)]
        for i in range(N):
            # identical dynamics for every variable, no stabilization
            state[i] += 0.05 * (demand[i] - state[i]) + rng.gauss(0, 0.005)
    est = []
    for v in range(N):
        total = 0.0
        for _ in range(20):
            shock = rng.uniform(0.5, 1.0)
            # uniform responses: no defense, same recovery for all
            d_rho = 0.1 * shock + rng.gauss(0, 0.05)
            defense = 0.1 * shock + rng.gauss(0, 0.05)
            t_rec = shock * 0.2 + rng.gauss(0, 0.05)
            total += abs(d_rho) + defense + t_rec
        est.append(total / 20)
    pairs = [(est[c] > est[p]) + 0.5 * (est[c] == est[p])
             for c in core for p in range(N) if p not in core]
    return statistics.mean(pairs)

if __name__ == "__main__":
    aucs = [a for a in (run(s) for s in range(60)) if a is not None]
    print(f"Okruzenja: {len(aucs)}")
    print(f"AUC prosjek: {statistics.mean(aucs):.3f}  min {min(aucs):.3f}  max {max(aucs):.3f}")
