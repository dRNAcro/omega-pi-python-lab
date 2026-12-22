"""Continuous paradox test: rigid identity model vs Omega-Pi identity.

Three paradoxes, each as a continuous trajectory (not a single question):
1. Ship of Theseus: parts replaced gradually; then a sudden perfect copy.
2. Sorites: identity-relevant memories removed one grain at a time.
3. Branching: one identity forks into two continuous trajectories.

Rigid model: identity holds iff invariant is exactly unchanged.
Omega-Pi model: identity holds iff invariant drift <= epsilon_I AND
path is continuous (no teleport/copy jump).
"""
import math

EPS = 0.35          # epsilon_I tolerance
JUMP = 0.25         # max continuous step in invariant space

def rigid_identity(drift, max_step):
    return 1.0 if drift == 0 else 0.0

def omega_identity(drift, max_step):
    if max_step > JUMP:
        return 0.0  # copy/teleport: new identity
    return max(0.0, 1.0 - drift / (2 * EPS)) if drift <= EPS else max(0.0, 0.5 - (drift - EPS))

def theseus(steps=100):
    """Gradual replacement: drift grows slowly, each step tiny.
    Then sudden copy: drift 0 but one huge discontinuity step."""
    rows = []
    for t in range(steps + 1):
        drift = 0.30 * t / steps          # total drift within tolerance
        max_step = 0.30 / steps
        rows.append((t, drift, rigid_identity(drift, max_step), omega_identity(drift, max_step)))
    copy = (steps + 1, 0.0, rigid_identity(0.0, 1.0), omega_identity(0.0, 1.0))
    return rows, copy

def sorites(steps=100):
    """Remove one memory grain at a time; drift accumulates beyond epsilon."""
    rows = []
    for t in range(steps + 1):
        drift = 0.80 * t / steps
        max_step = 0.80 / steps
        rows.append((t, drift, rigid_identity(drift, max_step), omega_identity(drift, max_step)))
    return rows

def branching(steps=100):
    """At t=50 trajectory forks; both branches continuous, drift apart."""
    rows = []
    for t in range(steps + 1):
        if t <= 50:
            drift_a = drift_b = 0.10 * t / 50
        else:
            drift_a = 0.10 + 0.15 * (t - 50) / 50
            drift_b = 0.10 + 0.45 * (t - 50) / 50
        max_step = 0.01
        rows.append((t, omega_identity(drift_a, max_step), omega_identity(drift_b, max_step),
                     rigid_identity(drift_a, max_step), rigid_identity(drift_b, max_step)))
    return rows

if __name__ == "__main__":
    rows, copy = theseus()
    print("1) TEZEJEV BROD (postupna zamjena, drift 0 -> 0.30)")
    for t in [0, 25, 50, 75, 100]:
        r = rows[t]
        print(f"   t={r[0]:3d} drift={r[1]:.2f} rigid={r[2]:.2f} omega={r[3]:.2f}")
    print(f"   iznenadna savrsena kopija: drift={copy[1]:.2f} rigid={copy[2]:.2f} omega={copy[3]:.2f}")

    rows = sorites()
    print("2) SORITES (uklanjanje zrna memorije, drift 0 -> 0.80)")
    for t in [0, 25, 44, 50, 75, 100]:
        r = rows[t]
        print(f"   t={r[0]:3d} drift={r[1]:.2f} rigid={r[2]:.2f} omega={r[3]:.2f}")

    rows = branching()
    print("3) GRANANJE (dvije neprekinute putanje nakon t=50)")
    for t in [0, 50, 75, 100]:
        r = rows[t]
        print(f"   t={r[0]:3d} omega A={r[1]:.2f} B={r[2]:.2f} | rigid A={r[3]:.2f} B={r[4]:.2f}")

    # Summary scores: fraction of trajectory where model gives a graded,
    # non-contradictory answer (identity in [0,1] changing continuously)
    def continuity_score(values):
        jumps = [abs(b - a) for a, b in zip(values, values[1:])]
        return 1.0 - min(1.0, max(jumps)) if jumps else 1.0
    th = theseus()[0]
    so = sorites()
    print("\nKontinuitet odgovora (1 = bez naglih skokova):")
    print(f"   Tezej:   rigid={continuity_score([r[2] for r in th]):.2f} omega={continuity_score([r[3] for r in th]):.2f}")
    print(f"   Sorites: rigid={continuity_score([r[2] for r in so]):.2f} omega={continuity_score([r[3] for r in so]):.2f}")
