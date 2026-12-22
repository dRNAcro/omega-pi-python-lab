#!/usr/bin/env python3
"""
A5 selekcijski lom: dva testa — STVARNO, PRIJEDLOG, nije kanon.
2026-12-14, nakon beam skaliranja (S k=4: BEAM64 CF 0.725,
oracle score nikad bolji od izabranog, spurious 61/200 =>
ostatak loma je selekcija, ne pretraga).

Test A (Copilot #2): bez kazne za velicinu na CF-Multi C k=8.
  Uvjet identican CF-Multi os C k=8 (8 uzrocnih, pravilo
  OR-of-AND-parova velicine 15, 2 mamca 90%->10%, BEAM=16,
  ROUNDS=3, 5% suma, n_train=160, n_test=500, FROZEN,
  200 pon., isti seed 20261238). Jedina promjena:
  SIZE_PENALTY u {0.008 (MDL, replikacija), 0.004, 0.002, 0}.
  Dodatno BEAM=64 uz penalty 0 (razdvaja pretragu od selekcije
  ako penalty 0 pri BEAM16 ne prodje).
  KRITERIJI PRIJE POKRETANJA: PASS po uvjetu CF>=0.80.
  Hipoteza kazne poduprta ako neki penalty<0.008 dosegne PASS
  dok 0.008 replicira FAIL; odbijena ako nijedan ne dosegne PASS.
  Dijagnostika: oracle score < izabrani (pretraga), spurious
  u izrazu, oracle-ekvivalentnost, velicina izraza.

Test B: selekcija stabilnosti kroz dvije okoline na S k=4.
  Uzrok Y=A XOR C, 4 mamca. Trening ukupno n=160 kao prije,
  ali podijeljen: okolina A n=80 mamci prate oznaku 90%,
  okolina B n=80 mamci prate oznaku 60% (ista semantika,
  slabija korelacija; flip u testu 10% nije vidjen u treningu).
  Score kandidata: (i) mean err kroz okoline + 0.008*velicina
  (= pooled), (ii) max err kroz okoline + 0.008*velicina
  (IRM-lik stabilnost). BEAM u {32,64}, ROUNDS=3, 5% suma,
  n_test=500, FROZEN, 200 pon., seed 20261224.
  Kontrola je poznata: jedna okolina 90%, n=160, BEAM32
  CF 0.700, BEAM64 CF 0.725 (beam skaliranje, isti seed).
  KRITERIJI PRIJE POKRETANJA: PASS CF>=0.80. Hipoteza
  stabilnosti poduprta ako max-score pri BEAM64 dosegne PASS;
  odbijena ako ne dosegne. Mean-score je usporedna grana.
  Dijagnostika: spurious u izrazu, oracle-ekvivalentnost.

Ograda unaprijed: gramatiku, pravila, mamce i okoline dao je
dizajner; prolaz ne dokazuje izmisljanje primitiva, a dvije
okoline s razlicitom jacinom korelacije pretpostavljaju da
sustav uopce ima pristup takvoj varijaciji prije flipa.
Nista nije kanon.
"""
import random, statistics, sys
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of, xor_expr, dnf_pairs_expr, all_input_masks

REPS = 200
PASS_CF = 0.80

def report(tag, before, after, cfs, spur, equiv, sizes, rng, extra=""):
    cf = statistics.mean(cfs)
    lo, hi = M.bootstrap_ci(cfs, rng)
    print(f"{tag}: Acc_before {statistics.mean(before):.3f} "
          f"Acc_after {statistics.mean(after):.3f} CF {cf:.3f} "
          f"95% CI [{lo:.3f}, {hi:.3f}] "
          f"{'PASS' if cf >= PASS_CF else 'FAIL'} (prag {PASS_CF})")
    print(f"   spurious u izrazu {spur}/{REPS}, oracle-ekvivalentan "
          f"{equiv}/{REPS}, srednja velicina {statistics.mean(sizes):.1f}{extra}")
    return cf

# ---------- Test A: C k=8, kazna za velicinu ----------
def run_a(penalty, beam):
    M.SIZE_PENALTY = penalty
    M.BEAM = beam
    rng = random.Random(20261238)  # isti kao CF-Multi C k=8
    n_causal, n_spur = 8, 2
    rule = lambda x: int(any(x[i] & x[i+1] for i in range(0, 8, 2)))
    oracle = dnf_pairs_expr(8)
    spur_idx = [8, 9]
    M.N_VARS = 10
    all_lit, all_full = all_input_masks(10)
    oracle_mask = M.eval_mask(oracle, all_lit, all_full)
    def gen(n, agree):
        X, y = [], []
        for _ in range(n):
            x = [rng.randrange(2) for _ in range(n_causal)] + [0]*n_spur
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
    return report(f"A C k=8 penalty={penalty} BEAM={beam}",
                  before, after, cfs, spur, equiv, sizes, rng,
                  f" (oracle 15), oracle score < izabrani {oracle_better}/{REPS}")

# ---------- Test B: stabilnost, S k=4 ----------
def run_a5_envs(envs, beam, mode):
    """envs: lista (lit_masks, ym, full, n). Score mean/max err + kazna."""
    pool = {}
    def errs(masks):
        return [bin(m ^ ym).count('1')/n for m, (_l, ym, _f, n) in zip(masks, envs)]
    def consider(e, masks):
        es = errs(masks)
        agg = max(es) if mode == 'max' else statistics.mean(es)
        s = agg + 0.008 * M.size(e)
        key = tuple(masks)
        if key not in pool or s < pool[key][0]:
            pool[key] = (s, e)
    def masks_of_expr(e):
        return [M.eval_mask(e, lit, full) for (lit, _ym, full, _n) in envs]
    for e in M.literals():
        consider(e, masks_of_expr(e))
    for _ in range(M.ROUNDS):
        beam_items = sorted(pool.items(), key=lambda kv: kv[1][0])[:beam]
        seeds = [(e, list(masks)) for masks, (_s, e) in beam_items]
        seeds += [(e, masks_of_expr(e)) for e in M.literals()]
        new = [(('not', e), [(~m) & envs[i][2] for i, m in enumerate(ms)])
               for e, ms in seeds]
        for i in range(len(seeds)):
            for j in range(i+1, len(seeds)):
                e1, m1 = seeds[i]; e2, m2 = seeds[j]
                new.append((('and', e1, e2), [a & b for a, b in zip(m1, m2)]))
                new.append((('or', e1, e2), [a | b for a, b in zip(m1, m2)]))
        for e, ms in new:
            consider(e, ms)
    return min(pool.items(), key=lambda kv: kv[1][0])[1][1]

def run_b(mode, beam):
    M.SIZE_PENALTY = 0.008
    rng = random.Random(20261224)  # isti kao S k=4 / beam
    n_causal, n_spur = 2, 4
    rule = lambda x: x[0] ^ x[1]
    oracle = xor_expr(0, 1)
    spur_idx = [2, 3, 4, 5]
    M.N_VARS = 6
    all_lit, all_full = all_input_masks(6)
    oracle_mask = M.eval_mask(oracle, all_lit, all_full)
    def gen(n, agree):
        X, y = [], []
        for _ in range(n):
            x = [rng.randrange(2) for _ in range(n_causal)] + [0]*n_spur
            lab = rule(x)
            for j in spur_idx:
                x[j] = lab if rng.random() < agree else 1-lab
            X.append(x); y.append(lab)
        return X, y
    def noisy(y):
        return [1-v if rng.random() < M.LABEL_NOISE else v for v in y]
    before, after, cfs, sizes = [], [], [], []
    spur = equiv = 0
    for _ in range(REPS):
        envs = []
        for agree in (0.9, 0.6):
            X, yc = gen(80, agree)
            lit, ym, full = M.masks_of(X, noisy(yc))
            envs.append((lit, ym, full, 80))
        expr = run_a5_envs(envs, beam, mode)
        spur += int(bool(vars_of(expr) & set(spur_idx)))
        sizes.append(M.size(expr))
        equiv += int(M.eval_mask(expr, all_lit, all_full) == oracle_mask)
        Xb, yb = gen(M.N_TEST, 0.9); Xa, ya = gen(M.N_TEST, 0.1)
        ab = M.accuracy(expr, Xb, yb); aa = M.accuracy(expr, Xa, ya)
        before.append(ab); after.append(aa); cfs.append(aa/ab)
    return report(f"B S k=4 stabilnost-{mode} BEAM={beam} (80+80, 90%/60%)",
                  before, after, cfs, spur, equiv, sizes, rng,
                  " (oracle 7)")

if __name__ == '__main__':
    print(f"A5 selekcija, {REPS} pon. po uvjetu, FROZEN, "
          f"kriterij CF>={PASS_CF} zapisan prije pokretanja")
    a = {}
    for p in (0.008, 0.004, 0.002, 0.0):
        a[(p, 16)] = run_a(p, 16)
    a[(0.0, 64)] = run_a(0.0, 64)
    rescued = [p for p in (0.004, 0.002, 0.0) if a[(p, 16)] >= PASS_CF]
    print("A: " + ("hipoteza kazne PODUPRTA, PASS od penalty "
          f"{max(rescued)}" if rescued and a[(0.008, 16)] < PASS_CF
          else "hipoteza kazne NIJE poduprta pri BEAM16")
          + f"; penalty0 BEAM64 CF {a[(0.0, 64)]:.3f}")
    b = {}
    for mode in ('mean', 'max'):
        for beam in (32, 64):
            b[(mode, beam)] = run_b(mode, beam)
    print("B: hipoteza stabilnosti (max, BEAM64) "
          + ("PODUPRTA" if b[('max', 64)] >= PASS_CF else "ODBIJENA")
          + f" CF {b[('max', 64)]:.3f} naspram kontrole jedne "
            "okoline BEAM64 0.725")
