#!/usr/bin/env python3
"""
Causal Flip CF-1/CF-2/CF-3 STVARNO izveden — PRIJEDLOG, nije kanon.
2026-12-14: u razgovoru su CF rezultati dani kao MODELIRANI
(CF1 0.921, CF2 0.769, CF3 readaptacija brža), a Copilotova
revidirana presuda tretira ih kao stvarno izvedene. Ovdje se
izvode na istom aparatu (beam A5, MDL score, AND/OR/NOT,
5% šuma oznaka, n_train=160, n_test=500, 200 ponavljanja).

Copilotovi kriteriji zapisani PRIJE pokretanja:
  CF-1 >= 0.85, CF-2 >= 0.80, CF-3 readaptacija brža od prve.
CF = Acc_after / Acc_before. Acc_before: čisti test iste faze.

Dvije operacionalizacije, jer specifikacija ne kaže smije li se
model ponovno trenirati nakon flipa:
  FROZEN  : model iz faze A testiran u fazi B bez ikakve prilagodbe.
  RETRAIN : A5 treniran iznova na 160 primjera faze B.
Analitička napomena unaprijed: CF-1 je simetričan (zamjena A<->B),
pa FROZEN model koji je naučio Y=A u fazi B (Y=B, P(A=B)=0.9)
ima Acc_after=0.9 i CF=0.9 BEZ ikakve adaptacije — kriterij
0.85 prolazi i potpuno smrznut korelacijski model. CF-2 je pravi
diskriminator: pravilo A XOR C ostaje, spurious B,D okreću se
s 90% slaganja na 90% neslaganja; FROZEN pad prema 0 znači
shortcut, ostanak visoko znači naučen uzrok.
CF-3: recovery = broj označenih primjera nove faze (2..160)
potreban da točnost na čistom testu dosegne >=0.95.
Grane: FRESH (A5 iznova na k primjera) i ARCHIVE (kandidati =
arhivirani izrazi prijašnjih faza + svježi A5, bira se po grešci
na k primjera; ConΨ retrieval). Bez arhive faze 2 i 3 simetrične
su, pa brža readaptacija bez memorije nije moguća po konstrukciji.
"""
import random, statistics, sys
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
import test_a5_adversarial_izvan_xor as M

REPS = 200

def train(X, y):
    lit, ym, full = M.masks_of(X, y)
    expr, _ = M.run_a5(lit, ym, full, len(X))
    return expr

def noisy(rng, y):
    return [1 - v if rng.random() < M.LABEL_NOISE else v for v in y]

# ---------- CF-1: Y=A, P(B=A)=0.9  ->  Y=B, P(A=B)=0.9 ----------
def cf1():
    M.N_VARS = 2
    rng = random.Random(20261217)
    before, frozen, retrain, pickA = [], [], [], 0
    for _ in range(REPS):
        def gen(n, cause):
            X, y = [], []
            for _ in range(n):
                a = rng.randrange(2)
                b = a if rng.random() < 0.9 else 1 - a
                X.append([a, b]); y.append(a if cause == 0 else b)
            return X, y
        Xtr, ytr = gen(M.N_TRAIN, 0)
        expr = train(Xtr, noisy(rng, ytr))
        pickA += int(expr == ('lit', 0, False))
        Xte, yte = gen(M.N_TEST, 0)
        before.append(M.accuracy(expr, Xte, yte))
        Xf, yf = gen(M.N_TEST, 1)
        frozen.append(M.accuracy(expr, Xf, yf))
        Xtr2, ytr2 = gen(M.N_TRAIN, 1)
        expr2 = train(Xtr2, noisy(rng, ytr2))
        retrain.append(M.accuracy(expr2, Xf, yf))
    b, f, r = map(statistics.mean, (before, frozen, retrain))
    print(f"CF-1 {REPS} pon.: Acc_before {b:.3f} (naučen Y=A u {pickA}/{REPS})")
    print(f"   FROZEN  Acc_after {f:.3f}  CF={f/b:.3f}  "
          f"({'PASS' if f/b >= 0.85 else 'FAIL'} kriterij 0.85, bez ikakve adaptacije)")
    print(f"   RETRAIN Acc_after {r:.3f}  CF={r/b:.3f}")

# ---------- CF-2: Y=A XOR C, B,D~Y 90% -> B,D~notY 90% ----------
def cf2():
    M.N_VARS = 4  # A=0, C=1, B=2, D=3
    rng = random.Random(20261218)
    before, frozen, retrain_same, retrain_indep, spur = [], [], [], [], 0
    for _ in range(REPS):
        def gen(n, agree):
            X, y = [], []
            for _ in range(n):
                a, c = rng.randrange(2), rng.randrange(2)
                lab = a ^ c
                bd = [lab if rng.random() < agree else 1 - lab for _ in range(2)]
                X.append([a, c] + bd); y.append(lab)
            return X, y
        Xtr, ytr = gen(M.N_TRAIN, 0.9)
        expr = train(Xtr, noisy(rng, ytr))
        spur += int(any(v in (2, 3) for v in vars_of(expr)))
        Xte, yte = gen(M.N_TEST, 0.9)
        before.append(M.accuracy(expr, Xte, yte))
        Xf, yf = gen(M.N_TEST, 0.1)          # flip: B,D ~ notY
        frozen.append(M.accuracy(expr, Xf, yf))
        Xtr2, ytr2 = gen(M.N_TRAIN, 0.1)     # retrain u flipanoj okolini
        expr2 = train(Xtr2, noisy(rng, ytr2))
        retrain_same.append(M.accuracy(expr2, Xf, yf))
        Xi, yi = gen(M.N_TEST, 0.5)          # spurious nezavisan
        retrain_indep.append(M.accuracy(expr2, Xi, yi))
    b, f = statistics.mean(before), statistics.mean(frozen)
    print(f"CF-2 {REPS} pon.: Acc_before {b:.3f} (spurious u izrazu {spur}/{REPS})")
    print(f"   FROZEN  Acc_after {f:.3f}  CF={f/b:.3f}  "
          f"({'PASS' if f/b >= 0.80 else 'FAIL'} kriterij 0.80)")
    print(f"   RETRAIN u flipanoj okolini, test ista okolina "
          f"{statistics.mean(retrain_same):.3f}; test spurious nezavisan "
          f"{statistics.mean(retrain_indep):.3f}")

def vars_of(e):
    if e[0] == 'lit': return {e[1]}
    if e[0] == 'not': return vars_of(e[1])
    return vars_of(e[1]) | vars_of(e[2])

# ---------- CF-3: Y=A -> Y=B -> Y=A, recovery ----------
def cf3():
    M.N_VARS = 2
    rng = random.Random(20261219)
    ks = [2, 4, 8, 16, 32, 64, 160]
    # acc[branch][phase][k]
    acc = {br: {ph: {k: [] for k in ks} for ph in (2, 3)}
           for br in ('fresh', 'archive')}
    rec = {br: {ph: [] for ph in (2, 3)} for br in acc}
    for _ in range(REPS):
        perm = [0, 1] if rng.random() < 0.5 else [1, 0]  # ukloni tie-break prema var 0
        def gen(n, cause):
            X, y = [], []
            for _ in range(n):
                a = rng.randrange(2)
                b = a if rng.random() < 0.9 else 1 - a
                row = [a, b]
                X.append([row[perm[0]], row[perm[1]]])
                y.append(a if cause == 0 else b)
            return X, y
        X1, y1 = gen(M.N_TRAIN, 0)
        archive = [train(X1, noisy(rng, y1))]          # faza 1: Y=A
        for phase, cause in ((2, 1), (3, 0)):
            Xpool, ypool = gen(max(ks), cause)
            ypool_n = noisy(rng, ypool)
            Xte, yte = gen(M.N_TEST, cause)
            for br in acc:
                got = None
                for k in ks:
                    Xk, yk = Xpool[:k], ypool_n[:k]
                    fresh = train(Xk, yk)
                    if br == 'fresh':
                        expr = fresh
                    else:
                        cands = archive + [fresh]
                        expr = min(cands, key=lambda e:
                                   1 - M.accuracy(e, Xk, yk)
                                   + M.SIZE_PENALTY * M.size(e))
                    a = M.accuracy(expr, Xte, yte)
                    acc[br][phase][k].append(a)
                    if got is None and a >= 0.95:
                        got = k
                rec[br][phase].append(got if got is not None else 999)
            # arhiva raste: izraz naučen na punoj fazi
            Xf, yf = gen(M.N_TRAIN, cause)
            archive.append(train(Xf, noisy(rng, yf)))
    for br in acc:
        for ph in (2, 3):
            curve = " ".join(f"k={k}:{statistics.mean(acc[br][ph][k]):.3f}"
                             for k in ks)
            med = statistics.median(rec[br][ph])
            print(f"CF-3 {br:7s} faza {ph}: {curve}  "
                  f"medijan recovery(>=0.95) k={med}")
    for br in acc:
        faster = statistics.median(rec[br][3]) < statistics.median(rec[br][2])
        print(f"CF-3 {br}: readaptacija brža od prve: "
              f"{'DA' if faster else 'NE'} "
              f"(medijan {statistics.median(rec[br][2])} -> "
              f"{statistics.median(rec[br][3])})")

if __name__ == '__main__':
    cf1(); cf2(); cf3()
