#!/usr/bin/env python3
"""
CF-Multi STVARNO izveden — PRIJEDLOG, nije kanon. 2026-12-14.

Nastavak na Causal Flip ispravak (a5-causal-flip): CF-1 je simetrican
i ne diskriminira; CF-2 (uzrok nepromijenjen, spurious se okrece
90% slaganja -> 90% neslaganja) pravi je diskriminator. Copilotov
CF-Multi prijedlog istovremeno povecava broj uzroka i broj mamaca,
sto mijesa dvije osi skaliranja. Ovdje se razdvajaju:

  Os S (spurious skaliranje): uzrok fiksan Y = A XOR C (k=2 tocno
    replicira CF-2), k = 1,2,4,8 spurious mamaca, svaki u treningu
    prati oznaku 90%, nakon flipa 90% je suprotan.
  Os C (kauzalno skaliranje): k = 1,2,4,8 uzrocnih varijabli,
    pravilo OR-of-AND-parova ((a&b)|(c&d)|...; k=1: Y=A),
    fiksna 2 mamca kao u CF-2. Pravilo je u gramatici tocno
    izrazivo formulom velicine 2k-1.

Aparat nepromijenjen: beam A5 (BEAM=16, ROUNDS=3), MDL score
train_err + 0.008*velicina, gramatika AND/OR/NOT, 5% suma oznaka
u treningu, n_train=160, n_test=500 ciste oznake, 200 ponavljanja
po uvjetu. Model FROZEN: treniran prije flipa, testiran poslije
bez prilagodbe (primarna operacionalizacija iz CF-2).

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  PASS po k: srednji CF = Acc_after/Acc_before >= 0.80
             (isti prag kao Copilotov CF-2 kriterij).
  Skaliranje prolazi ako PASS vrijedi za sve k=1,2,4,8 na osi.
  Tocka loma = prvi k koji padne.
Uz to se prijavljuje (ne odlucuje o prolazu): bootstrap 95% CI za
CF, udio ponavljanja sa spurious varijablom u izrazu, srednja
velicina izraza, udio funkcionalno ekvivalentnih oracleu (provjera
na svim ulazima), P(Y=1), te dijagnostika selekcije vs pretrage:
srednji MDL score oracle izraza naspram najboljeg spurious literala
na treningu. Ako je oracle score nizi od izabranog, a nije izabran,
neuspjeh je pretraga; ako je oracle score visi od spurious
literala, MDL selekcija sama preferira shortcut.

Analiticka napomena unaprijed (bez gledanja rezultata): oracle
formula velicine s ima score ~0.05 + 0.008*s (pod suma oznaka);
spurious literal ~0.14 + 0.008. Za s >= 13 (os C, k=8: s=15)
MDL po konstrukciji preferira 90% shortcut pred tocim uzrokom.
Pad na k=8 osi C stoga moze biti artefakt kazne za velicinu
(A4-slicna selekcija), ne nuzno granica generacije A5; dijagnostika
oracle-vs-spurious scorea to mora razdvojiti.

Ograda unaprijed: gramatiku, pravila i mamce dao je dizajner;
prolaz ne dokazuje izmisljanje primitiva izvan gramatike.
"""
import random, statistics, sys
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
import test_a5_adversarial_izvan_xor as M

REPS = 200
KS = [1, 2, 4, 8]
PASS_CF = 0.80

def vars_of(e):
    if e[0] == 'lit': return {e[1]}
    if e[0] == 'not': return vars_of(e[1])
    return vars_of(e[1]) | vars_of(e[2])

def xor_expr(a, b):
    return ('or', ('and', ('lit', a, False), ('lit', b, True)),
                  ('and', ('lit', a, True), ('lit', b, False)))

def dnf_pairs_expr(k):
    if k == 1:
        return ('lit', 0, False)
    pairs = [('and', ('lit', i, False), ('lit', i + 1, False))
             for i in range(0, k, 2)]
    e = pairs[0]
    for p in pairs[1:]:
        e = ('or', e, p)
    return e

def all_input_masks(n_vars):
    n = 1 << n_vars
    lit = []
    for v in range(n_vars):
        m = 0
        for i in range(n):
            if (i >> v) & 1:
                m |= 1 << i
        lit.append(m)
    return lit, n - 1

def run_condition(axis, k, seed):
    rng = random.Random(seed)
    if axis == 'S':
        n_causal, n_spur = 2, k
        rule = lambda x: x[0] ^ x[1]
        oracle = xor_expr(0, 1)
    else:
        n_causal, n_spur = k, 2
        if k == 1:
            rule = lambda x: x[0]
        else:
            rule = lambda x: int(any(x[i] & x[i + 1]
                                     for i in range(0, k, 2)))
        oracle = dnf_pairs_expr(k)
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

    before, after, cfs, sizes = [], [], [], []
    spur_use = equiv = 0
    # post-hoc dijagnostika (dodana nakon prvog pokretanja, isti
    # seedovi, bez potrosnje RNG-a): oracle bolji od izabranog
    # => pretraga; izraz samo od mamaca => cisti shortcut
    oracle_better = only_spur = 0
    oracle_scores, spur_scores, chosen_scores = [], [], []
    py1 = []
    for _ in range(REPS):
        Xtr, ytr_clean = gen(M.N_TRAIN, 0.9)
        ytr = [1 - v if rng.random() < M.LABEL_NOISE else v
               for v in ytr_clean]
        lit, ym, full = M.masks_of(Xtr, ytr)
        expr, _budget = M.run_a5(lit, ym, full, M.N_TRAIN)
        spur_use += int(bool(vars_of(expr) & set(spur_idx)))
        sizes.append(M.size(expr))
        equiv += int(M.eval_mask(expr, all_lit, all_full) == oracle_mask)
        oracle_scores.append(
            M.score(M.eval_mask(oracle, lit, full), ym, M.N_TRAIN, oracle))
        spur_scores.append(min(
            M.score(M.eval_mask(('lit', j, neg), lit, full), ym,
                    M.N_TRAIN, ('lit', j, neg))
            for j in spur_idx for neg in (False, True)))
        chosen_scores.append(
            M.score(M.eval_mask(expr, lit, full), ym, M.N_TRAIN, expr))
        oracle_better += int(oracle_scores[-1] < chosen_scores[-1] - 1e-9)
        only_spur += int(vars_of(expr) <= set(spur_idx))
        Xb, yb = gen(M.N_TEST, 0.9)
        Xa, ya = gen(M.N_TEST, 0.1)
        ab = M.accuracy(expr, Xb, yb)
        aa = M.accuracy(expr, Xa, ya)
        before.append(ab); after.append(aa); cfs.append(aa / ab)
        py1.append(statistics.mean(ya))
    cf = statistics.mean(cfs)
    lo, hi = M.bootstrap_ci(cfs, rng)
    print(f"Os {axis} k={k} (uzrocnih {n_causal}, mamaca {n_spur}, "
          f"P(Y=1)={statistics.mean(py1):.3f}): "
          f"Acc_before {statistics.mean(before):.3f} "
          f"Acc_after {statistics.mean(after):.3f} "
          f"CF {cf:.3f} 95% CI [{lo:.3f}, {hi:.3f}] "
          f"{'PASS' if cf >= PASS_CF else 'FAIL'} (prag {PASS_CF})")
    print(f"   spurious u izrazu {spur_use}/{REPS}, "
          f"oracle-ekvivalentan {equiv}/{REPS}, "
          f"srednja velicina izraza {statistics.mean(sizes):.1f} "
          f"(oracle {M.size(oracle)})")
    print(f"   MDL score trening: oracle {statistics.mean(oracle_scores):.3f}, "
          f"najbolji spurious literal {statistics.mean(spur_scores):.3f}, "
          f"izabrani {statistics.mean(chosen_scores):.3f}")
    print(f"   oracle score < izabrani u {oracle_better}/{REPS} "
          f"(pretraga nije nasla bolje), izraz samo od mamaca "
          f"{only_spur}/{REPS}")
    return cf

if __name__ == '__main__':
    print(f"CF-Multi, {REPS} ponavljanja po uvjetu, FROZEN, "
          f"kriterij CF>={PASS_CF} zapisan prije pokretanja")
    for axis, base_seed in (('S', 20261220), ('C', 20261230)):
        cfs = [run_condition(axis, k, base_seed + k) for k in KS]
        verdict = "PASS" if all(cf >= PASS_CF for cf in cfs) else "FAIL"
        break_k = next((k for k, cf in zip(KS, cfs) if cf < PASS_CF), None)
        print(f"Os {axis}: CF(k) = " +
              ", ".join(f"k={k}:{cf:.3f}" for k, cf in zip(KS, cfs)) +
              f" -> skaliranje {verdict}" +
              (f", tocka loma k={break_k}" if break_k else ""))
