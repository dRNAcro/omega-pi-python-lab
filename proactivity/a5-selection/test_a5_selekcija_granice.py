#!/usr/bin/env python3
"""
Granice selekcijskih popravaka — STVARNO, PRIJEDLOG, nije kanon.
Eksploratorni nastavak test_a5_selekcija.py (2026-12-14):
 A) C k=8 penalty 0: CF 0.376, oracle score bolji u 192/200,
    oracle-ekvivalentan 0/200 => bez kazne selekcija bi
    izabrala oracle, ali ga pretraga (ROUNDS=3) ne nalazi.
 B) S k=4 stabilnost 90%/60%: CF 1.000 u svim granama,
    savrsen rezultat trazi granicu, ne slavlje.

Provjere, kriterij CF>=0.80 zapisan prije pokretanja:
 A2) C k=8, penalty 0, BEAM=16, ROUNDS u {4,5} (sve ostalo
     identicno, isti seed 20261238, 200 pon.). Pitanje je li
     dubina pretrage ono sto nedostaje.
 B2) S k=4, stabilnost mean i max, BEAM=32, okolina A 90%,
     okolina B agree u {0.85, 0.80, 0.70} (80+80, isti seed
     20261224, 200 pon.). Pitanje koliko slaba varijacija
     korelacije jos spasava selekciju.
Ograde iste kao u prvom testu. Nista nije kanon.
"""
import random, statistics, sys
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-selection')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of, xor_expr, dnf_pairs_expr, all_input_masks
from test_a5_selekcija import run_a5_envs, report, REPS

def run_a2(rounds):
    M.SIZE_PENALTY = 0.0; M.BEAM = 16; M.ROUNDS = rounds
    rng = random.Random(20261238)
    rule = lambda x: int(any(x[i] & x[i+1] for i in range(0, 8, 2)))
    oracle = dnf_pairs_expr(8); spur_idx = [8, 9]; M.N_VARS = 10
    all_lit, all_full = all_input_masks(10)
    oracle_mask = M.eval_mask(oracle, all_lit, all_full)
    def gen(n, agree):
        X, y = [], []
        for _ in range(n):
            x = [rng.randrange(2) for _ in range(8)] + [0]*2
            lab = rule(x)
            for j in spur_idx:
                x[j] = lab if rng.random() < agree else 1-lab
            X.append(x); y.append(lab)
        return X, y
    before, after, cfs, sizes = [], [], [], []
    spur = equiv = oracle_better = 0
    for _ in range(REPS):
        Xtr, yc = gen(M.N_TRAIN, 0.9)
        ytr = [1-v if rng.random() < M.LABEL_NOISE else v for v in yc]
        lit, ym, full = M.masks_of(Xtr, ytr)
        expr, _b = M.run_a5(lit, ym, full, M.N_TRAIN)
        spur += int(bool(vars_of(expr) & set(spur_idx)))
        sizes.append(M.size(expr))
        equiv += int(M.eval_mask(expr, all_lit, all_full) == oracle_mask)
        o = M.score(M.eval_mask(oracle, lit, full), ym, M.N_TRAIN, oracle)
        c = M.score(M.eval_mask(expr, lit, full), ym, M.N_TRAIN, expr)
        oracle_better += int(o < c - 1e-9)
        Xb, yb = gen(M.N_TEST, 0.9); Xa, ya = gen(M.N_TEST, 0.1)
        ab = M.accuracy(expr, Xb, yb); aa = M.accuracy(expr, Xa, ya)
        before.append(ab); after.append(aa); cfs.append(aa/ab)
    M.ROUNDS = 3
    return report(f"A2 C k=8 penalty=0 BEAM=16 ROUNDS={rounds}",
                  before, after, cfs, spur, equiv, sizes, rng,
                  f" (oracle 15), oracle score < izabrani {oracle_better}/{REPS}")

def run_b2(mode, agree_b):
    M.SIZE_PENALTY = 0.008
    rng = random.Random(20261224)
    rule = lambda x: x[0] ^ x[1]
    oracle = xor_expr(0, 1); spur_idx = [2, 3, 4, 5]; M.N_VARS = 6
    all_lit, all_full = all_input_masks(6)
    oracle_mask = M.eval_mask(oracle, all_lit, all_full)
    def gen(n, agree):
        X, y = [], []
        for _ in range(n):
            x = [rng.randrange(2) for _ in range(2)] + [0]*4
            lab = rule(x)
            for j in spur_idx:
                x[j] = lab if rng.random() < agree else 1-lab
            X.append(x); y.append(lab)
        return X, y
    before, after, cfs, sizes = [], [], [], []
    spur = equiv = 0
    for _ in range(REPS):
        envs = []
        for agree in (0.9, agree_b):
            X, yc = gen(80, agree)
            ytr = [1-v if rng.random() < M.LABEL_NOISE else v for v in yc]
            lit, ym, full = M.masks_of(X, ytr)
            envs.append((lit, ym, full, 80))
        expr = run_a5_envs(envs, 32, mode)
        spur += int(bool(vars_of(expr) & set(spur_idx)))
        sizes.append(M.size(expr))
        equiv += int(M.eval_mask(expr, all_lit, all_full) == oracle_mask)
        Xb, yb = gen(M.N_TEST, 0.9); Xa, ya = gen(M.N_TEST, 0.1)
        ab = M.accuracy(expr, Xb, yb); aa = M.accuracy(expr, Xa, ya)
        before.append(ab); after.append(aa); cfs.append(aa/ab)
    return report(f"B2 S k=4 stabilnost-{mode} BEAM=32 B={agree_b}",
                  before, after, cfs, spur, equiv, sizes, rng, " (oracle 7)")

if __name__ == '__main__':
    print(f"Granice selekcije, {REPS} pon., kriterij CF>=0.80 "
          "zapisan prije pokretanja")
    for r in (4, 5):
        run_a2(r)
    for agree_b in (0.85, 0.80, 0.70):
        for mode in ('mean', 'max'):
            run_b2(mode, agree_b)
