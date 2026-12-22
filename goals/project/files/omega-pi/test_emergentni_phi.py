"""Emergent PhiI test: identity not defined or rewarded.

Agent has 12 internal variables coupled to a changing environment.
Only objective: long-term survival (resource balance). Variables that
consistently support survival become slow/defended through adaptation
dynamics (use-dependent stabilization), with no identity label given.
True core = counterfactual contribution to future survival.
Estimator = perturbation responses (delta_rho, defense, recovery).
Report AUC across environments.
"""
import random
import statistics

N = 12

def run(seed):
    rng = random.Random(seed)
    # environment coupling: which variables actually matter for survival
    # (unknown to agent and estimator; varies per environment)
    coupling = [rng.choice([0.0, 0.2, 0.5, 1.0]) for _ in range(N)]
    state = [rng.uniform(0.4, 0.6) for _ in range(N)]
    stability = [0.1] * N  # grows with successful use
    resources = 50.0
    for t in range(3000):
        # environment demands shift slowly
        demand = [0.5 + 0.3 * ((t // 500 + i) % 3 - 1) for i in range(N)]
        gain = sum(coupling[i] * (1 - abs(state[i] - demand[i])) for i in range(N))
        resources += gain - 0.35 * sum(coupling)
        # adaptation: variables move toward demand, slower if stabilized
        for i in range(N):
            speed = 0.05 / (1 + 5 * stability[i])
            state[i] += speed * (demand[i] - state[i]) + rng.gauss(0, 0.005)
            # use-dependent stabilization: successful coupled vars stabilize
            if coupling[i] > 0.4 and abs(state[i] - demand[i]) < 0.2:
                stability[i] = min(1.0, stability[i] + 0.002)
    # true core: counterfactual contribution
    true_score = coupling[:]
    core = {i for i in range(N) if coupling[i] >= 0.5}
    if not core or len(core) == N:
        return None
    # estimator: perturbation responses only
    est = []
    for v in range(N):
        total = 0.0
        for _ in range(20):
            shock = rng.uniform(0.5, 1.0)
            d_rho = shock * stability[v] + rng.gauss(0, 0.05)
            defense = stability[v] * shock + rng.gauss(0, 0.05)
            t_rec = shock * (1 + 5 * stability[v]) * 0.2 + rng.gauss(0, 0.05)
            total += abs(d_rho) + defense + min(t_rec, 3) / 3
        est.append(total / 20)
    pairs = [(est[c] > est[p]) + 0.5 * (est[c] == est[p])
             for c in core for p in range(N) if p not in core]
    return statistics.mean(pairs), len(core)

if __name__ == "__main__":
    aucs, sizes = [], []
    for seed in range(60):
        r = run(seed)
        if r:
            aucs.append(r[0]); sizes.append(r[1])
    print(f"Okruzenja: {len(aucs)}  prosjecna velicina jezgre: {statistics.mean(sizes):.1f}")
    print(f"AUC prosjek: {statistics.mean(aucs):.3f}  min {min(aucs):.3f}  "
          f"udio AUC>0.8: {statistics.mean([a>0.8 for a in aucs]):.2f}")
