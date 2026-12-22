#!/usr/bin/env python3
"""
Selector Swap Test — STVARNO, PRIJEDLOG, nije kanon. 2026-12-14.

Copilotov prijedlog nakon oracle presude (primarno selektor):
isti A5 generator, isti pool, isti beam, vise selektora:
  S0 MDL, S1 oracle, S2 rank-sum, S3 majority-vote, S4 stability-aware.
Ako rank/stability dignu CF na ~0.9 dok MDL ostane ~0.70, slucaj
je zatvoren: problem je funkcija odabira, ne A5 generacija.

Dizajn: identican S k=4 aparat i podaci kao beam skaliranje /
beam-fixed (seed 20261224, 200 ponavljanja, Y=A XOR C, 4 mamca
90% -> 10%, n_train=160, n_test=500, 5% suma, ROUNDS=3, FROZEN).
Primarni BEAM=32 (MDL kontrola mora replicirati CF 0.700);
sekundarni BEAM=16 (MDL 0.073; pool bez oracle-ekvivalentnog
kandidata 0/200) — provjerava moze li selektor spasiti pool u
kojem punog kandidata nema. Svi selektori biraju iz ISTOG poola
generiranog MDL-vodenom pretragom (generator nepromijenjen;
ograda: pool je MDL-pristran, swap je samo zavrsna selekcija).

Selektori (definirani prije pokretanja):
  MDL          min train_err + 0.008*velicina (kontrola, S0).
  ORACLE-POOL  max slaganje s oracle funkcijom na svim ulazima,
               tie manja velicina (S1, dijagnostika, ne mehanizam).
  RANK-SUM     zbroj rangova kandidata po train_err i po velicini
               (jednake tezine, bez skale MDL kazne), tie manji
               train_err (S2).
  MAJORITY     vecinsko glasanje top-16 kandidata po MDL scoreu
               (ansambl, ne jedan izraz; tie -> MDL pobjednik) (S3).
  STABILITY-CV max err kroz dvije polovice treninga (80+80, ista
               okolina) + 0.008*velicina (S4, cisti swap: ista
               informacija kao MDL).
  STABILITY-ENV mean err kroz trening okolinu A (n=160, mamci 90%)
               i dodatnu okolinu B (n=80, mamci 60%, seed
               20261225, 5% suma) + 0.008*velicina. NIJE cisti
               swap: selektor dobiva dodatnu informaciju o
               invarijantnosti koju MDL nema; grana razdvaja
               "bolji selektor" od "vise informacije u kriteriju"
               (usp. selekcijski test: dvije okoline CF 1.000).

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  PASS po selektoru: CF >= 0.80 I Acc_after >= 0.85 (sam CF nije
    dovoljan: polu-XOR kandidat ima CF ~1 uz Acc ~0.75).
  Hipoteza selektora (Copilot) poduprta ako RANK-SUM ili
    STABILITY-CV prodje PASS pri BEAM=32 dok MDL replicira FAIL.
  Ako prodje samo STABILITY-ENV, zakljucak je da strop nije
    funkcija odabira nego informacija u kriteriju.
  ORACLE-POOL je gornja granica poola, ne prolaz mehanizma.
Dijagnostika: Acc_before/after, CF + bootstrap 95% CI, spurious
u izboru, oracle-ekvivalentnost, velicina.
Ograda: gramatiku, pravilo, mamce i okolinu B dao je dizajner.
"""
import random, statistics, sys
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of, xor_expr, all_input_masks
from test_a5_beam_fixed_oracle import gen_datasets, run_search, SPUR_IDX, ORACLE

REPS = 200
BEAMS = [32, 16]
PASS_CF, PASS_ACC = 0.80, 0.85
TOPK_VOTE = 16

def gen_env_b():
    rng = random.Random(20261225)
    data = []
    for _ in range(REPS):
        X, y = [], []
        for _ in range(80):
            x = [rng.randrange(2) for _ in range(2)] + [0] * 4
            lab = x[0] ^ x[1]
            for j in SPUR_IDX:
                x[j] = lab if rng.random() < 0.6 else 1 - lab
            if rng.random() < M.LABEL_NOISE:
                lab = 1 - lab
            X.append(x); y.append(lab)
        data.append((X, y))
    return data

def fractional_ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for t in range(i, j + 1):
            ranks[order[t]] = avg
        i = j + 1
    return ranks

def main():
    M.N_VARS = 6
    all_lit, _ = all_input_masks(6)
    all_full = (1 << 64) - 1
    oracle_all = M.eval_mask(ORACLE, all_lit, all_full)
    data = gen_datasets()
    env_b = gen_env_b()
    print(f"Selector swap S k=4, {REPS} ponavljanja, FROZEN, isti "
          f"pool/podaci, kriteriji prije pokretanja "
          f"(PASS CF>={PASS_CF} i Acc_after>={PASS_ACC})")
    boot_rng = random.Random(999)
    names = ['MDL', 'ORACLE-POOL', 'RANK-SUM', 'MAJORITY',
             'STABILITY-CV', 'STABILITY-ENV']
    for beam in BEAMS:
        res = {n: {'before': [], 'after': [], 'cf': [], 'spur': 0,
                   'equiv': 0, 'sizes': []} for n in names}
        for rep, (Xtr, ytr, Xb, yb, Xa, ya) in enumerate(data):
            lit, ym, full = M.masks_of(Xtr, ytr)
            pool, _budget, _hist = run_search(lit, ym, full,
                                              M.N_TRAIN, beam)
            Xb_env, yb_env = env_b[rep]
            lit_b, ym_b, full_b = M.masks_of(Xb_env, yb_env)
            half1 = (1 << 80) - 1
            cands = []
            for mask, (s, e) in pool.items():
                err = bin(mask ^ ym).count('1') / M.N_TRAIN
                err1 = bin((mask ^ ym) & half1).count('1') / 80
                err2 = bin((mask ^ ym) >> 80).count('1') / 80
                mask_b = M.eval_mask(e, lit_b, full_b)
                err_b = bin(mask_b ^ ym_b).count('1') / 80
                agree = 1 - bin(M.eval_mask(e, all_lit, all_full)
                                ^ oracle_all).count('1') / 64
                cands.append({'e': e, 'score': s, 'err': err,
                              'size': M.size(e), 'err1': err1,
                              'err2': err2, 'err_b': err_b,
                              'agree': agree})
            r_err = fractional_ranks([c['err'] for c in cands])
            r_size = fractional_ranks([c['size'] for c in cands])
            for c, re_, rs in zip(cands, r_err, r_size):
                c['rank_sum'] = re_ + rs
            picks = {
                'MDL': min(cands, key=lambda c: c['score']),
                'ORACLE-POOL': max(cands, key=lambda c: (c['agree'],
                                                         -c['size'])),
                'RANK-SUM': min(cands, key=lambda c: (c['rank_sum'],
                                                      c['err'])),
                'STABILITY-CV': min(cands, key=lambda c:
                                    max(c['err1'], c['err2'])
                                    + 0.008 * c['size']),
                'STABILITY-ENV': min(cands, key=lambda c:
                                     (c['err'] + c['err_b']) / 2
                                     + 0.008 * c['size']),
            }
            for name, c in picks.items():
                e = c['e']
                ab = M.accuracy(e, Xb, yb); aa = M.accuracy(e, Xa, ya)
                r = res[name]
                r['before'].append(ab); r['after'].append(aa)
                r['cf'].append(aa / ab); r['sizes'].append(c['size'])
                r['spur'] += int(bool(vars_of(e) & set(SPUR_IDX)))
                r['equiv'] += int(c['agree'] == 1.0)
            # MAJORITY: glas top-16 po MDL, tie -> MDL pobjednik
            top = sorted(cands, key=lambda c: c['score'])[:TOPK_VOTE]
            mdl_e = picks['MDL']['e']
            for X, y, key in ((Xb, yb, 'before'), (Xa, ya, 'after')):
                preds = [M.eval_rows(c['e'], X) for c in top]
                tie = M.eval_rows(mdl_e, X)
                acc = 0
                for i in range(len(X)):
                    votes = sum(p[i] for p in preds)
                    pred = 1 if votes * 2 > len(top) else \
                        0 if votes * 2 < len(top) else tie[i]
                    acc += int(pred == y[i])
                res['MAJORITY'][key].append(acc / len(X))
            r = res['MAJORITY']
            r['cf'].append(r['after'][-1] / r['before'][-1])
            r['sizes'].append(statistics.mean(c['size'] for c in top))
            r['spur'] += int(any(vars_of(c['e']) & set(SPUR_IDX)
                                 for c in top))
            r['equiv'] += int(any(c['agree'] == 1.0 for c in top))
        print(f"\nBEAM={beam} (isti pool za sve selektore):")
        for name in names:
            r = res[name]
            cf = statistics.mean(r['cf'])
            aa = statistics.mean(r['after'])
            lo, hi = M.bootstrap_ci(r['cf'], boot_rng)
            verdict = 'PASS' if cf >= PASS_CF and aa >= PASS_ACC \
                else 'FAIL'
            print(f"   {name:14s} Acc_before "
                  f"{statistics.mean(r['before']):.3f} Acc_after "
                  f"{aa:.3f} CF {cf:.3f} 95% CI [{lo:.3f}, {hi:.3f}] "
                  f"{verdict}; spurious {r['spur']}/{REPS}, "
                  f"oracle-ekviv. {r['equiv']}/{REPS}, velicina "
                  f"{statistics.mean(r['sizes']):.1f}")

if __name__ == '__main__':
    main()
