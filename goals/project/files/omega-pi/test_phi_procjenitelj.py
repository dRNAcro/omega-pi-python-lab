"""Test PhiI estimator on constructed agent with known identity core.

12 variables, 3 identity (slow, defended, rhoC-critical), 9 peripheral.
Perturb each variable, measure delta_rhoC, defense R_Lambda, recovery
time T_rec. Estimator score ranks variables; AUC vs true core.
"""
import random
import statistics

N_VARS = 12
CORE = {0, 1, 2}

def run(seed):
    rng = random.Random(seed)
    # true parameters: core vars slow + defended; peripheral fast, undefended
    # estimator does NOT see these; it only observes perturbation responses
    speed = [0.05 if i in CORE else rng.uniform(0.4, 1.0) for i in range(N_VARS)]
    defense = [0.9 if i in CORE else rng.uniform(0.0, 0.3) for i in range(N_VARS)]
    scores = []
    for v in range(N_VARS):
        total = 0.0
        for _ in range(30):
            shock = rng.uniform(0.5, 1.0)
            # observed responses with noise
            d_rho = shock * (0.8 if v in CORE else 0.15) + rng.gauss(0, 0.05)
            r_lambda = defense[v] * shock + rng.gauss(0, 0.05)
            t_rec = shock / speed[v] * 0.1 + rng.gauss(0, 0.05)
            total += abs(d_rho) + r_lambda + min(t_rec, 3.0) / 3.0
        scores.append(total / 30)
    # AUC: P(core score > peripheral score)
    pairs = [(scores[c] > scores[p]) + 0.5 * (scores[c] == scores[p])
             for c in CORE for p in range(N_VARS) if p not in CORE]
    return statistics.mean(pairs), scores

if __name__ == "__main__":
    aucs = []
    for seed in range(50):
        auc, _ = run(seed)
        aucs.append(auc)
    _, scores = run(0)
    ranked = sorted(range(N_VARS), key=lambda i: -scores[i])
    print(f"AUC prosjek (50 pokusa): {statistics.mean(aucs):.3f}  min {min(aucs):.3f}")
    print(f"Rang varijabli (pokazni pokus): {ranked}")
    print("Prava jezgra: [0, 1, 2]")