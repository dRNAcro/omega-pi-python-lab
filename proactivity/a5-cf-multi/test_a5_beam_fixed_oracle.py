#!/usr/bin/env python3
"""
Beam-fixed CF2 + oracle-selection — STVARNO, PRIJEDLOG, nije kanon.
2026-12-14.

Nastavak beam skaliranja (S k=4: BEAM 4/8/16 CF ~0.10/0.09/0.07,
32: 0.700, 64: 0.725). Copilotov prijedlog:
 (1) Beam-fixed: finija mreza BEAM u {4,8,12,16,20,24,32} na istom
     CF-2 uvjetu (S k=4: Y=A XOR C, 4 mamca 90% -> 10%), biljeziti
     broj kandidata, broj prezivjelih, raspodjelu scoreova i CF —
     gdje tocno nastaje lom izmedu 16 i 32.
 (2) Oracle-selection: zamijeni selekciju idealnom. Ako CF skoci
     na 0.9+, krivac je selektor; ako ostane <0.4, problem je u
     A5 dinamici (generacija/pretraga ne proizvodi dobrog kandidata).

Dizajn: identican aparat/podaci kao beam skaliranje (seed 20261224,
200 ponavljanja, n_train=160, n_test=500, 5% suma, MDL score
train_err + 0.008*velicina, AND/OR/NOT, ROUNDS=3, FROZEN).
Podaci se generiraju jednom (isti RNG slijed) i dijele medu
beamovima i varijantama selekcije — usporedba uparena.
BEAM 4/8/16/32 moraju replicirati ranije CF (0.102/0.085/0.073/
0.700) kao provjera aparata.

Varijante selekcije po beamu (isti pool kandidata iz pretrage):
  MDL            : standardni izbor, min MDL score (kontrola).
  ORACLE-POOL    : idealna selekcija UNUTAR poola — bira kandidata
                   s najvecim slaganjem s oracle funkcijom na svim
                   ulazima (tie: manja velicina). Testira: postoji
                   li dobar kandidat koji selektor ne bira?
  ORACLE-INJECT  : oracle izraz ubacen u pool, bira MDL. Testira:
                   bi li selektor izabrao uzrok kad bi bio kandidat?

Dijagnostika po beamu: evaluacija, velicina poola (kandidati),
sastav zadnjeg beama (prezivjeli: s mamcima / samo kauzalni /
oracle-ekvivalentni), oracle-ekvivalentan u poolu, scoreovi
(izabrani, oracle, medijan poola), rang najboljeg kauzalnog
kandidata u poolu po scoreu.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  PASS po beamu (MDL): CF >= 0.80.
  Kriticni prag loma: najmanji beam s CF >= 0.50 (oporavak);
    lom je lociran ako je prijelaz ostar (susjedni beam ispod 0.20).
  Oracle-selection presuda (po Copilotu), na beamovima gdje MDL
    pada (CF < 0.80):
    ORACLE-POOL CF >= 0.90  -> krivac selektor (kandidat postoji)
    ORACLE-POOL CF <  0.40  -> krivac A5 dinamika/pretraga
                               (pool nema dobrog kandidata)
    izmedu                  -> mjesovito.
  ORACLE-INJECT CF >= 0.90 -> MDL bi izabrao uzrok da je kandidat;
    nize -> sam MDL score preferira mamce.
Ograda: gramatiku, pravilo i mamce dao je dizajner; oracle
varijante su dijagnostika, ne mehanizam.
"""
import random, statistics, sys
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of, xor_expr, all_input_masks

REPS = 200
BEAMS = [4, 8, 12, 16, 20, 24, 32]
PASS_CF = 0.80
SEED = 20261224
K = 4
N_CAUSAL, N_SPUR = 2, K
SPUR_IDX = list(range(N_CAUSAL, N_CAUSAL + N_SPUR))
ORACLE = xor_expr(0, 1)

def gen_datasets():
    rng = random.Random(SEED)
    rule = lambda x: x[0] ^ x[1]
    def gen(n, agree):
        X, y = [], []
        for _ in range(n):
            x = [rng.randrange(2) for _ in range(N_CAUSAL)] + [0] * N_SPUR
            lab = rule(x)
            for j in SPUR_IDX:
                x[j] = lab if rng.random() < agree else 1 - lab
            X.append(x); y.append(lab)
        return X, y
    data = []
    for _ in range(REPS):
        Xtr, ytr_clean = gen(M.N_TRAIN, 0.9)
        ytr = [1 - v if rng.random() < M.LABEL_NOISE else v
               for v in ytr_clean]
        Xb, yb = gen(M.N_TEST, 0.9)
        Xa, ya = gen(M.N_TEST, 0.1)
        data.append((Xtr, ytr, Xb, yb, Xa, ya))
    return data

def run_search(lit, ym, full, n, beam):
    """Replika M.run_a5 s instrumentacijom; vraca pool, evaluacije,
    sastav beama po rundama."""
    pool = {}
    evaluated = 0
    def consider(e, mask):
        nonlocal evaluated
        evaluated += 1
        s = M.score(mask, ym, n, e)
        if mask not in pool or s < pool[mask][0]:
            pool[mask] = (s, e)
    for e in M.literals():
        consider(e, M.eval_mask(e, lit, full))
    beam_history = []
    for _ in range(M.ROUNDS):
        beam_items = sorted(pool.items(), key=lambda kv: kv[1][0])[:beam]
        beam_history.append([e for m, (s, e) in beam_items])
        seeds = [(e, m) for m, (s, e) in beam_items]
        seeds += [(e, M.eval_mask(e, lit, full)) for e in M.literals()]
        new = [(('not', e), (~m) & full) for e, m in seeds]
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                e1, m1 = seeds[i]; e2, m2 = seeds[j]
                new.append((('and', e1, e2), m1 & m2))
                new.append((('or', e1, e2), m1 | m2))
        for e, m in new:
            consider(e, m)
    return pool, evaluated, beam_history

def main():
    M.N_VARS = N_CAUSAL + N_SPUR
    all_lit, _ = all_input_masks(M.N_VARS)
    # NAPOMENA: all_input_masks vraca full=n-1 (63), sto krnji NOT
    # maske u ekvivalencijskoj provjeri ranijih testova; ovdje se
    # koristi ispravan puni mask preko svih 2^N_VARS ulaza.
    all_full = (1 << (1 << M.N_VARS)) - 1
    oracle_all = M.eval_mask(ORACLE, all_lit, all_full)
    n_all = 1 << M.N_VARS
    data = gen_datasets()
    print(f"Beam-fixed CF2 (S k={K}) + oracle-selection, {REPS} "
          f"ponavljanja, FROZEN, seed {SEED}, kriteriji zapisani "
          f"prije pokretanja (PASS CF>={PASS_CF})")
    boot_rng = random.Random(999)
    summary = {}
    for beam in BEAMS:
        variants = {'MDL': [], 'ORACLE-POOL': [], 'ORACLE-INJECT': []}
        before = {v: [] for v in variants}
        pool_sizes, budgets, chosen_scores, oracle_scores = [], [], [], []
        pool_median_scores, causal_ranks = [], []
        equiv_in_pool = spur_chosen = 0
        last_beam_spur, last_beam_causal, last_beam_equiv = [], [], []
        for Xtr, ytr, Xb, yb, Xa, ya in data:
            lit, ym, full = M.masks_of(Xtr, ytr)
            pool, budget, hist = run_search(lit, ym, full, M.N_TRAIN, beam)
            budgets.append(budget); pool_sizes.append(len(pool))
            ranked = sorted(pool.items(), key=lambda kv: kv[1][0])
            chosen_scores.append(ranked[0][1][0])
            pool_median_scores.append(statistics.median(
                s for s, e in pool.values()))
            o_score = M.score(M.eval_mask(ORACLE, lit, full), ym,
                              M.N_TRAIN, ORACLE)
            oracle_scores.append(o_score)
            # dijagnostika poola
            equiv_flags = {}
            best_causal_rank = None
            for rank, (mask, (s, e)) in enumerate(ranked, 1):
                eq = M.eval_mask(e, all_lit, all_full) == oracle_all
                equiv_flags[mask] = eq
                if best_causal_rank is None and not (
                        vars_of(e) & set(SPUR_IDX)):
                    best_causal_rank = rank
            equiv_in_pool += int(any(equiv_flags.values()))
            causal_ranks.append(best_causal_rank)
            last = hist[-1]
            last_beam_spur.append(sum(
                int(bool(vars_of(e) & set(SPUR_IDX))) for e in last))
            last_beam_causal.append(sum(
                int(not (vars_of(e) & set(SPUR_IDX))) for e in last))
            last_beam_equiv.append(sum(
                int(M.eval_mask(e, all_lit, all_full) == oracle_all)
                for e in last))
            # varijante
            mdl_expr = ranked[0][1][1]
            spur_chosen += int(bool(vars_of(mdl_expr) & set(SPUR_IDX)))
            def agreement(e):
                m = M.eval_mask(e, all_lit, all_full)
                return 1 - bin(m ^ oracle_all).count('1') / n_all
            oracle_pool_expr = max(
                (e for s, e in pool.values()),
                key=lambda e: (agreement(e), -M.size(e)))
            inject_expr = ORACLE if o_score < ranked[0][1][0] else mdl_expr
            for name, e in (('MDL', mdl_expr),
                            ('ORACLE-POOL', oracle_pool_expr),
                            ('ORACLE-INJECT', inject_expr)):
                ab = M.accuracy(e, Xb, yb); aa = M.accuracy(e, Xa, ya)
                before[name].append(ab); variants[name].append(aa / ab)
        print(f"\nBEAM={beam}: kandidata u poolu sr. "
              f"{statistics.mean(pool_sizes):.0f}, evaluacija sr. "
              f"{statistics.mean(budgets):.0f}, oracle-ekviv. u poolu "
              f"{equiv_in_pool}/{REPS}")
        print(f"   zadnji beam (prezivjeli od {beam}): s mamcima sr. "
              f"{statistics.mean(last_beam_spur):.1f}, samo kauzalni sr. "
              f"{statistics.mean(last_beam_causal):.1f}, oracle-ekviv. sr. "
              f"{statistics.mean(last_beam_equiv):.2f}")
        print(f"   scoreovi: izabrani {statistics.mean(chosen_scores):.3f}, "
              f"oracle {statistics.mean(oracle_scores):.3f}, medijan poola "
              f"{statistics.mean(pool_median_scores):.3f}; rang najboljeg "
              f"kauzalnog kandidata medijan "
              f"{statistics.median(causal_ranks):.0f}; spurious u MDL "
              f"izboru {spur_chosen}/{REPS}")
        summary[beam] = {}
        for name, cfs in variants.items():
            cf = statistics.mean(cfs)
            lo, hi = M.bootstrap_ci(cfs, boot_rng)
            summary[beam][name] = cf
            print(f"   {name:14s} Acc_before "
                  f"{statistics.mean(before[name]):.3f} CF {cf:.3f} "
                  f"95% CI [{lo:.3f}, {hi:.3f}]"
                  + (f" {'PASS' if cf >= PASS_CF else 'FAIL'}"
                     if name == 'MDL' else ""))
    print("\nCF_MDL(beam) = " + ", ".join(
        f"{b}:{summary[b]['MDL']:.3f}" for b in BEAMS))
    print("CF_ORACLE-POOL(beam) = " + ", ".join(
        f"{b}:{summary[b]['ORACLE-POOL']:.3f}" for b in BEAMS))
    print("CF_ORACLE-INJECT(beam) = " + ", ".join(
        f"{b}:{summary[b]['ORACLE-INJECT']:.3f}" for b in BEAMS))
    recovery = next((b for b in BEAMS
                     if summary[b]['MDL'] >= 0.50), None)
    print(f"Kriticni prag oporavka (prvi CF>=0.50): BEAM={recovery}")
    for b in BEAMS:
        if summary[b]['MDL'] < PASS_CF:
            op = summary[b]['ORACLE-POOL']
            verdict = ("selektor kriv" if op >= 0.90 else
                       "A5 dinamika/pretraga kriva" if op < 0.40
                       else "mjesovito")
            print(f"BEAM={b}: MDL {summary[b]['MDL']:.3f} FAIL, "
                  f"ORACLE-POOL {op:.3f} -> {verdict}; "
                  f"ORACLE-INJECT {summary[b]['ORACLE-INJECT']:.3f}")

if __name__ == '__main__':
    main()
