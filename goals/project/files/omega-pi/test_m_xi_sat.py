"""Exact small SAT test of REF v0.5.4 memory m and forgetting operator Xi.

Formula over x,y,z:
  (x OR y) AND (not x OR z) AND (y OR not z)

Sectors partition all 8 assignments:
  memory  = satisfies all 3 clauses
  active  = satisfies exactly 2 clauses
  free    = satisfies 0 or 1 clause

s_R(x) = satisfied_clauses(x) - mean_satisfied_clauses, so the gauge
condition E_mu0[s_R] = 0 holds for uniform mu0.
"""
import itertools
import math

clauses = [
    ((0, True), (1, True)),    # x or y
    ((0, False), (2, True)),   # not x or z
    ((1, True), (2, False)),   # y or not z
]

assignments = list(itertools.product([False, True], repeat=3))

def satisfied_count(a):
    return sum(any(a[i] == val for i, val in clause) for clause in clauses)

counts = {a: satisfied_count(a) for a in assignments}
mean = sum(counts.values()) / len(assignments)
score = {a: counts[a] - mean for a in assignments}
weight = {a: math.exp(score[a]) / len(assignments) for a in assignments}

sectors = {
    "active": [a for a in assignments if counts[a] == 2],
    "memory": [a for a in assignments if counts[a] == 3],
    "free": [a for a in assignments if counts[a] <= 1],
}

def sector_weight(items):
    return sum(weight[a] for a in items)

W = {name: sector_weight(items) for name, items in sectors.items()}
omega, m, pi_f = (math.log(W["active"]), math.log(W["memory"]), math.log(W["free"]))
pi_tot = math.log(sum(W.values()))

print("assignments (xyz, satisfied, centered score, weight):")
for a in assignments:
    print("".join("1" if v else "0" for v in a), counts[a], f"{score[a]:+.3f}", f"{weight[a]:.6f}")
print()
print("sectors:", {k: ["".join("1" if v else "0" for v in a) for a in v] for k, v in sectors.items()})
print(f"mean satisfied = {mean:.6f}; gauge E[s] = {sum(score.values())/len(score):.3e}")
print(f"omega = {omega:.6f}, exp(omega) = {math.exp(omega):.6f}")
print(f"m     = {m:.6f}, exp(m)     = {math.exp(m):.6f}")
print(f"Pi_f  = {pi_f:.6f}, exp(Pi_f)  = {math.exp(pi_f):.6f}")
print(f"Pi_tot= {pi_tot:.6f}, exp(Pi_tot)= {math.exp(pi_tot):.6f}")
print(f"conservation residual = {math.exp(pi_tot) - sum(W.values()):.3e}")

for alpha in (0.25, 0.5, 1.0):
    m2 = m + math.log(1 - alpha) if alpha < 1 else float("-inf")
    pi_f2 = math.log(math.exp(pi_f) + alpha * math.exp(m))
    total2 = math.exp(omega) + (0 if alpha == 1 else math.exp(m2)) + math.exp(pi_f2)
    print(f"Xi alpha={alpha:.2f}: m'={m2:.6f}, Pi_f'={pi_f2:.6f}, total weight={total2:.6f}")

# Selective forgetting: release one memory assignment (a solution).
# Identity here is the solution set; releasing one of three solutions
# reduces identity weight by exactly that assignment's weight.
released = sectors["memory"][0]
remaining = [a for a in sectors["memory"] if a != released]
m_sel = math.log(sector_weight(remaining))
pi_f_sel = math.log(W["free"] + weight[released])
print(
    "selective Xi releases",
    "".join("1" if v else "0" for v in released),
    f"m'={m_sel:.6f}, Pi_f'={pi_f_sel:.6f}, "
    f"identity weight retained={sector_weight(remaining)/W['memory']:.3f}",
)
