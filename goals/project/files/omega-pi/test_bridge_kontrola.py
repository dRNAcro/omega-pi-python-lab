"""Kontrolni test za Bridge(v) = Δκfuture(v) (2026-12-13).

Originalni test (test_bridge_visestruke_jezgre.py) našao je dug rep B(v):
B99/B50 = 2.73, corr(B,γ)=0.375, 1.3% čvorova B > 5× medijana.
Ograda je bila: modularna struktura ugrađena je.

Ovaj test napada tri moguća artefakta tog rezultata:
1. Rep možda nastaje i bez modula (null model: promiješane težine iste mreže,
   ista raspodjela težina, modularnost uništena).
2. Rep možda nastaje i kad oznake jezgri ne prate strukturu (promiješane
   oznake na istoj modularnoj mreži) — tada ga stvara sama mjera.
3. Original uklanjanje čvora ponovno normira mrežu (spektralni radijus se
   računa iznova), što može napuhati B. Kontrola: fiksna norma iz bazne mreže.

Uz to provjerava gdje žive najveći B čvorovi (u jezgri ili na periferiji
60–74): uklanjanje čvora jezgre mehanički snižava prosjek |rezolvente| preko
blokova jer čvor ostaje u prosjeku s nulama, pa bi dominacija jezgri u vrhu
bila znak artefakta mjere, ne mostova.

Na kraju testira i "čistu" varijantu mjere: fiksna norma i uklonjeni čvor
izlazi i iz prosjeka blokova, na modularnoj mreži i na null modelu. Ako
dug rep i niska korelacija s γ prežive samo u originalnoj mjeri, zaključak
o Bridge(v) mora se suziti; ako prežive i u čistoj, hipoteza jača.

Ništa ovdje ne mijenja kanon; rezultat je prijedlog za Danijelovu i
Copilotovu provjeru.
"""
import numpy as np

rng = np.random.default_rng(20261213)
N = 75
MODS = [list(range(0, 20)), list(range(20, 40)), list(range(40, 60))]
TRIALS = 30


def performance(W, mods, scale=None):
    n = len(W)
    if scale is None:
        scale = max(abs(np.linalg.eigvals(W))) / 0.9
    R = np.linalg.inv(np.eye(n) - W / scale)
    vals = [np.mean(np.abs(R[np.ix_(mods[b], mods[a])]))
            for a in range(len(mods)) for b in range(len(mods)) if a != b]
    return float(np.mean(vals))


def bridge(W, mods, fixed_scale=False, exclude=False):
    scale = max(abs(np.linalg.eigvals(W))) / 0.9 if fixed_scale else None
    base = performance(W, mods, scale)
    B = np.zeros(len(W))
    for v in range(len(W)):
        W2 = W.copy(); W2[v, :] = 0; W2[:, v] = 0
        m2 = [[x for x in m if x != v] for m in mods] if exclude else mods
        B[v] = base - performance(W2, m2, scale)
    return B


def gammas(W, r=0.05):
    n = len(W); out = []
    Wn = W / max(abs(np.linalg.eigvals(W))) * 0.92
    for i in range(n):
        x = np.zeros(n); x[i] = r; tot = 0.0
        for _ in range(50):
            x = np.tanh(Wn @ x) * 0.92; tot += np.sum(np.abs(x))
        out.append(tot / r)
    return np.array(out)


def make_modular():
    W = rng.normal(0, 0.22 / np.sqrt(N), (N, N))
    for m in MODS:
        for i in m:
            for j in m:
                if i != j:
                    W[i, j] += rng.normal(0.09, 0.02)
    for i in range(N):
        for j in range(N):
            if rng.random() < 0.01:
                W[i, j] += rng.normal(0.15, 0.04)
    np.fill_diagonal(W, 0)
    return W


def shuffled_weights(W):
    off = W[~np.eye(N, dtype=bool)].copy()
    rng.shuffle(off)
    W2 = np.zeros_like(W)
    W2[~np.eye(N, dtype=bool)] = off
    return W2


def shuffled_labels():
    perm = rng.permutation(N)
    return [sorted(perm[0:20]), sorted(perm[20:40]), sorted(perm[40:60])]


conds = ["modularna (original)", "modularna, fiksna norma",
         "promijesane tezine (null)", "promijesane oznake",
         "cista mjera: fiksna norma + bez v u prosjeku",
         "cista mjera, promijesane tezine (null)"]
rows = {c: [] for c in conds}
top_core_share = {c: [] for c in conds}
corr_gamma = {c: [] for c in conds}
corr_pop = {c: [] for c in conds}

for _ in range(TRIALS):
    W = make_modular()
    Wnull = shuffled_weights(W)
    # (B, W za gamma/popularnost) po uvjetu; null mora imati vlastiti gamma
    Bs = {
        conds[0]: (bridge(W, MODS), W),
        conds[1]: (bridge(W, MODS, fixed_scale=True), W),
        conds[2]: (bridge(Wnull, MODS), Wnull),
        conds[3]: (bridge(W, shuffled_labels()), W),
        conds[4]: (bridge(W, MODS, fixed_scale=True, exclude=True), W),
        conds[5]: (bridge(Wnull, MODS, fixed_scale=True, exclude=True), Wnull),
    }
    for c, (B, Wc) in Bs.items():
        g = gammas(Wc)
        pop = np.sum(np.abs(Wc), axis=0) + np.sum(np.abs(Wc), axis=1)
        rows[c].append(B)
        top = np.argsort(B)[-8:]  # gornjih ~10%
        top_core_share[c].append(np.mean(top < 60))
        corr_gamma[c].append(np.corrcoef(B, g)[0, 1])
        corr_pop[c].append(np.corrcoef(B, pop)[0, 1])

print(f"trials={TRIALS} n={N} (jezgre 0-59, periferija 60-74)")
for c in conds:
    B = np.concatenate(rows[c])
    med, q90, q99 = np.median(B), np.quantile(B, 0.9), np.quantile(B, 0.99)
    per_trial_ratio = [np.quantile(b, 0.99) / np.median(b) for b in rows[c]
                       if np.median(b) > 0]
    print(f"\n{c}")
    print(f"  medijan B {med:.5f}  udio B<=0 {np.mean(B <= 0):.3f}  "
          f"B90 {q90:.5f}  B99 {q99:.5f}  max {B.max():.5f}")
    print(f"  B99/B50 (prosjek po trialu) {np.mean(per_trial_ratio):.2f}  "
          f"B99/B90 {q99 / q90:.2f}  udio B>5x medijan {np.mean(B > 5 * med):.3f}")
    print(f"  corr(B,gamma) {np.mean(corr_gamma[c]):.3f}  "
          f"corr(B,popularnost) {np.mean(corr_pop[c]):.3f}")
    print(f"  udio cvorova jezgre medju top-8 B: {np.mean(top_core_share[c]):.3f} "
          f"(slucajno ocekivano 0.800)")
