"""Consolidation capacity regimes: budget Ctot sweep.

Stability allocated by softmax of long-term contribution under budget.
Measure slope distribution spread (spectrum vs sharp core).
"""
import math
import random
import statistics

N = 24

def run(ctot, seed):
    rng = random.Random(seed)
    coupling = [rng.random() for _ in range(N)]
    beta = 4.0
    weights = [math.exp(beta * u) for u in coupling]
    total_w = sum(weights)
    stability = [min(1.0, ctot * w / total_w) for w in weights]
    return stability

if __name__ == "__main__":
    for ctot in [24.0, 12.0, 6.0, 3.0]:
        all_s = []
        for seed in range(40):
            all_s.extend(run(ctot, seed))
        all_s.sort()
        qs = [all_s[int(q * (len(all_s) - 1))] for q in [.1, .25, .5, .75, .9]]
        saturated = statistics.mean([s > 0.9 for s in all_s])
        print(f"Ctot={ctot:5.1f} kvanti={[round(q,3) for q in qs]} "
              f"udio_zasicenih={saturated:.2f} std={statistics.pstdev(all_s):.3f}")
