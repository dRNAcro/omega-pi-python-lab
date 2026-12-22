#!/usr/bin/env python3
"""
Beam skaliranje na CF-Multi S k=4 — STVARNO, PRIJEDLOG, nije kanon.
2026-12-14.

Pitanje (Copilot #1 nakon CF-Multi): lom S k=4 (CF 0.073 pri
BEAM=16) dijagnosticiran je kao neuspjeh pretrage (oracle MDL
score nizi od izabranog u 142/200, izabran nikad). Je li lom
samo budzet pretrage?

Dizajn: identican aparat i uvjet kao CF-Multi os S k=4
(uzrok Y=A XOR C, 4 mamca 90% -> 10% nakon flipa, MDL score
train_err + 0.008*velicina, gramatika AND/OR/NOT, ROUNDS=3,
5% suma oznaka, n_train=160, n_test=500, FROZEN, 200
ponavljanja). Jedina promjena: BEAM u {4, 8, 16, 32, 64}.
BEAM=16 je replikacija izvornog uvjeta. Isti seed
(20261224 = 20261220+4) za svaki beam, pa su svi skupovi
podataka identicni medu beamovima (run_a5 ne trosi RNG);
usporedba je uparena.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  PASS po beamu: srednji CF = Acc_after/Acc_before >= 0.80
                 (isti prag kao CF-Multi).
  Hipoteza pretrage poduprta ako CF raste s beamom i barem
  jedan beam > 16 dosegne PASS (>= 0.80).
  Hipoteza pretrage odbacena (u ovom rasponu) ako ni BEAM=64
  ne dosegne 0.80.
Uz to: bootstrap 95% CI za CF, Acc_before/after, spurious u
izrazu, oracle-ekvivalentnost, oracle score < izabrani
(pretraga), izraz samo od mamaca, srednja velicina, te srednji
broj evaluacija (budzet raste s beamom — veci beam nije
besplatan i nije jednak budzet).

Ograda unaprijed: gramatiku, pravilo i mamce dao je dizajner;
prolaz ne dokazuje izmisljanje primitiva izvan gramatike, niti
rjesava selekcijski lom (S k=8, C k=8).
"""
import random, statistics, sys
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of, xor_expr, all_input_masks

REPS = 200
BEAMS = [4, 8, 16, 32, 64]
PASS_CF = 0.80
SEED = 20261224  # isti kao CF-Multi os S k=4
K = 4

def run_beam(beam):
    M.BEAM = beam
    rng = random.Random(SEED)
    n_causal, n_spur = 2, K
    rule = lambda x: x[0] ^ x[1]
    oracle = xor_expr(0, 1)
    spur_idx = list(range(n_causal, n_causal + n_spur))
    M.N_VARS = n_causal + n_spur
    all_lit, all_full = all_input_masks(M.N_VARS)
    oracle_mask = M.eval_mask(oracle, all_lit, all_full)

    def gen(n, agree):
        X, y = [], []
        for _ in range(n):
            x = [rng.randrange(2) for _ in range(n_causal)] + [0] * n_spur
            lab = rule(x)
            for j in spur_idx:
                x[j] = lab if rng.random() < agree else 1 - lab
            X.append(x); y.append(lab)
        return X, y

    before, after, cfs, sizes, budgets = [], [], [], [], []
    spur_use = equiv = oracle_better = only_spur = 0
    oracle_scores, chosen_scores = [], []
    for _ in range(REPS):
        Xtr, ytr_clean = gen(M.N_TRAIN, 0.9)
        ytr = [1 - v if rng.random() < M.LABEL_NOISE else v
               for v in ytr_clean]
        lit, ym, full = M.masks_of(Xtr, ytr)
        expr, budget = M.run_a5(lit, ym, full, M.N_TRAIN)
        budgets.append(budget)
        spur_use += int(bool(vars_of(expr) & set(spur_idx)))
        sizes.append(M.size(expr))
        equiv += int(M.eval_mask(expr, all_lit, all_full) == oracle_mask)
        o_score = M.score(M.eval_mask(oracle, lit, full), ym,
                          M.N_TRAIN, oracle)
        c_score = M.score(M.eval_mask(expr, lit, full), ym,
                          M.N_TRAIN, expr)
        oracle_scores.append(o_score); chosen_scores.append(c_score)
        oracle_better += int(o_score < c_score - 1e-9)
        only_spur += int(vars_of(expr) <= set(spur_idx))
        Xb, yb = gen(M.N_TEST, 0.9)
        Xa, ya = gen(M.N_TEST, 0.1)
        ab = M.accuracy(expr, Xb, yb)
        aa = M.accuracy(expr, Xa, ya)
        before.append(ab); after.append(aa); cfs.append(aa / ab)
    cf = statistics.mean(cfs)
    lo, hi = M.bootstrap_ci(cfs, rng)
    print(f"BEAM={beam}: Acc_before {statistics.mean(before):.3f} "
          f"Acc_after {statistics.mean(after):.3f} "
          f"CF {cf:.3f} 95% CI [{lo:.3f}, {hi:.3f}] "
          f"{'PASS' if cf >= PASS_CF else 'FAIL'} (prag {PASS_CF})")
    print(f"   spurious u izrazu {spur_use}/{REPS}, "
          f"oracle-ekvivalentan {equiv}/{REPS}, "
          f"samo od mamaca {only_spur}/{REPS}, "
          f"srednja velicina {statistics.mean(sizes):.1f} "
          f"(oracle {M.size(oracle)}), "
          f"srednje evaluacija {statistics.mean(budgets):.0f}")
    print(f"   MDL score: oracle {statistics.mean(oracle_scores):.3f}, "
          f"izabrani {statistics.mean(chosen_scores):.3f}, "
          f"oracle < izabrani u {oracle_better}/{REPS} (pretraga)")
    return cf

if __name__ == '__main__':
    print(f"Beam skaliranje CF-Multi S k={K}, {REPS} ponavljanja "
          f"po beamu, FROZEN, isti seed {SEED}, kriterij "
          f"CF>={PASS_CF} zapisan prije pokretanja")
    cfs = {b: run_beam(b) for b in BEAMS}
    print("CF(beam) = " + ", ".join(f"{b}:{cfs[b]:.3f}" for b in BEAMS))
    rescued = [b for b in BEAMS if b > 16 and cfs[b] >= PASS_CF]
    if rescued:
        print(f"Hipoteza pretrage PODUPRTA: PASS od BEAM={rescued[0]}")
    else:
        print("Hipoteza pretrage ODBACENA u rasponu do BEAM=64: "
              "nijedan beam > 16 ne doseze CF>=0.80")
