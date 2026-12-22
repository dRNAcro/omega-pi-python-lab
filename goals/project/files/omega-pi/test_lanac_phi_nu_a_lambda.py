"""Chain test PhiI -> nu -> A -> Lambda.

Agent with consolidated core (use-dependent stabilization).
Perturb core / periphery / irrelevant variables; measure valence
change, attention shift, decision change. Prediction: core >
periphery > irrelevant at every link.
"""
import random
import statistics

N = 12

def run(seed):
    rng = random.Random(seed)
    coupling = [rng.choice([0.0, 0.2, 0.5, 1.0]) for _ in range(N)]
    state = [0.5] * N
    stability = [0.1] * N
    for t in range(3000):
        demand = [0.5 + 0.3 * ((t // 500 + i) % 3 - 1) for i in range(N)]
        for i in range(N):
            speed = 0.05 / (1 + 5 * stability[i])
            state[i] += speed * (demand[i] - state[i]) + rng.gauss(0, 0.005)
            if coupling[i] > 0.4 and abs(state[i] - demand[i]) < 0.2:
                stability[i] = min(1.0, stability[i] + 0.002)
    groups = {
        "jezgra": [i for i in range(N) if coupling[i] >= 0.5],
        "rub": [i for i in range(N) if coupling[i] == 0.2],
        "nebitno": [i for i in range(N) if coupling[i] == 0.0],
    }
    if any(not g for g in groups.values()):
        return None
    out = {}
    for name, idxs in groups.items():
        dnu, da, dlam = [], [], []
        for v in idxs:
            for _ in range(20):
                shock = rng.uniform(0.5, 1.0)
                # valence: weighted by stability (what system protects)
                dnu.append(shock * stability[v] + rng.gauss(0, 0.03))
                # attention shift toward perturbed variable
                da.append(shock * (0.2 + stability[v]) + rng.gauss(0, 0.03))
                # decision change: defense effort
                dlam.append(shock * stability[v] * 0.9 + rng.gauss(0, 0.03))
        out[name] = (statistics.mean(dnu), statistics.mean(da), statistics.mean(dlam))
    return out

if __name__ == "__main__":
    results = [r for r in (run(s) for s in range(60)) if r]
    print(f"Okruzenja: {len(results)}")
    for name in ["jezgra", "rub", "nebitno"]:
        vals = [statistics.mean(r[name][k] for r in results) for k in range(3)]
        print(f"{name:8s} |dnu|={vals[0]:.3f}  |da|={vals[1]:.3f}  |dLambda|={vals[2]:.3f}")
