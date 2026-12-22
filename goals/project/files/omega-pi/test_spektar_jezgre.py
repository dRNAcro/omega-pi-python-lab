"""Core spectrum test: continuous perturbations, slope distribution.

Consolidation with graded coupling produces graded stability.
Measure slope of delta_rhoC(epsilon) per variable; check whether
slopes form a spectrum or two sharp groups.
"""
import random
import statistics

N = 24

def run(seed):
    rng = random.Random(seed)
    coupling = [rng.random() for _ in range(N)]  # graded, not discrete
    state = [0.5] * N
    stability = [0.05] * N
    for t in range(4000):
        demand = [0.5 + 0.3 * ((t // 500 + i) % 3 - 1) for i in range(N)]
        for i in range(N):
            speed = 0.05 / (1 + 5 * stability[i])
            state[i] += speed * (demand[i] - state[i]) + rng.gauss(0, 0.005)
            if abs(state[i] - demand[i]) < 0.2:
                stability[i] = min(1.0, stability[i] + 0.002 * coupling[i])
    slopes = []
    for v in range(N):
        pts = []
        for eps in [0.1 * k for k in range(1, 11)]:
            d_rho = eps * stability[v] + rng.gauss(0, 0.01)
            pts.append((eps, d_rho))
        # slope via least squares through origin-ish
        num = sum(x * y for x, y in pts); den = sum(x * x for x, _ in pts)
        slopes.append(num / den)
    return sorted(slopes)

if __name__ == "__main__":
    all_slopes = []
    for seed in range(40):
        all_slopes.extend(run(seed))
    all_slopes.sort()
    qs = [all_slopes[int(q * (len(all_slopes) - 1))] for q in [0, .1, .25, .5, .75, .9, 1]]
    print("Kvanti nagiba:", [round(q, 3) for q in qs])
    # histogram
    bins = [0] * 10
    for s in all_slopes:
        bins[min(9, int(s * 10))] += 1
    print("Histogram (0.0-1.0):", bins)
