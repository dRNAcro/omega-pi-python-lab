#!/usr/bin/env python3
"""
Pool Coverage Test — STVARNO, PRIJEDLOG, nije kanon. 2026-12-14.

Pitanje (Copilot nakon selector swapa): za svaki beam izmjeri
  Coverage(beam) = P(oracle-ekvivalentan kandidat u poolu).
Ako pokrivenost naglo skoci oko kriticnog beama, slucaj je
rijesen: A5 proizvodi rjesenja, selektor moze raditi samo ako
rjesenje postoji u poolu, kritican je faktor pokrivenost
pretrage.

Dizajn: identican aparat/podaci kao beam-fixed/selector swap
(S k=4: Y=A XOR C, 4 mamca 90% -> 10%, MDL score
train_err + 0.008*velicina, AND/OR/NOT, ROUNDS=3, n=160/500,
5% suma, FROZEN, 200 ponavljanja, seed 20261224, isti podaci
za sve beamove — usporedba uparena).
BEAM u {4, 8, 16, 20, 24, 32, 64}.
NAPOMENA O STATUSU: coverage za beam <= 32 vec je izmjeren u
beam-fixed testu (0/0/0/77/127/178 od 200) — ovaj test je za
te beamove REPLIKACIJA na istim podacima, a beam=64 i
objedinjena krivulja s uparenim razlikama su novo. Kriteriji
ispod zapisani su u kodu prije pokretanja ovog testa, ali nisu
slijepi za beam <= 32.

Definicije:
  Coverage (primarni endpoint): udio ponavljanja u kojima
    zadrzani pool (dedup po trening maski, kao u beam-fixed)
    sadrzi barem jedan izraz funkcionalno ekvivalentan oracleu
    na svih 64 ulaza.
  Generated coverage (sekundarno): udio u kojima je
    oracle-ekvivalentan izraz ikad generiran/evaluiran tijekom
    pretrage, makar ga dedup kasnije izbacio iz poola.
  Final-beam coverage (sekundarno): ekvivalentan izraz u
    zadnjem beamu (prezivjeli prije zadnje ekspanzije).
  Selekcija uz pokrivenost: P(MDL izabere ekvivalentan |
    ekvivalentan u poolu) i CF uvjetno na pokrivenost da/ne.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Kriticni beam pokrivenosti: najmanji beam s Coverage >= 0.50.
  Visoka pokrivenost: Coverage >= 0.80.
  Ostar prijelaz: najveci porast Coverage medu susjednim
    beamovima >= 0.20 (uparena razlika, bootstrap 95% CI).
  Hipoteza pokrivenosti poduprta ako: Coverage pri beam<=16
    <= 0.05, kriticni beam postoji u rasponu, prijelaz je
    ostar, i CF uvjetno na pokrivenost znatno visi od CF bez
    pokrivenosti. Inace se izvjestava sto krivulja pokazuje.
  Replikacija: coverage beam 4/8/16/20/24/32 mora biti tocno
    0/0/0/77/127/178, MDL CF 0.102/0.085/0.073/0.367/0.506/
    0.700 (3 decimale); odstupanje = greska aparata.
Uz to: Wilson 95% CI za Coverage, velicina poola, evaluacije
(budzet raste s beamom — pokrivenost nije besplatna), rang
najboljeg ekvivalentnog kandidata, najbolje slaganje u poolu.

Ograda unaprijed: gramatiku, pravilo i mamce dao je dizajner;
oracle-ekvivalencija je dijagnostika, ne mehanizam; pool je
MDL-vodena pretraga, pa je pokrivenost svojstvo
generator+pretraga+score, ne cistog A5.
"""
import math, random, statistics, sys
from functools import lru_cache
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of, all_input_masks
from test_a5_beam_fixed_oracle import gen_datasets, ORACLE, SPUR_IDX, SEED

REPS = 200
BEAMS = [4, 8, 16, 20, 24, 32, 64]
EXPECTED_COV = {4: 0, 8: 0, 16: 0, 20: 77, 24: 127, 32: 178}
EXPECTED_CF = {4: 0.102, 8: 0.085, 16: 0.073, 20: 0.367,
               24: 0.506, 32: 0.700}

M.N_VARS = 6
ALL_LIT, _ = all_input_masks(M.N_VARS)
ALL_FULL = (1 << (1 << M.N_VARS)) - 1
ORACLE_ALL = M.eval_mask(ORACLE, ALL_LIT, ALL_FULL)
N_ALL = 1 << M.N_VARS

@lru_cache(maxsize=None)
def all_mask(e):
    return M.eval_mask(e, ALL_LIT, ALL_FULL)

@lru_cache(maxsize=None)
def is_equiv(e):
    return all_mask(e) == ORACLE_ALL

@lru_cache(maxsize=None)
def agreement(e):
    return 1 - bin(all_mask(e) ^ ORACLE_ALL).count('1') / N_ALL

def run_search(lit, ym, full, n, beam):
    """Replika pretrage iz beam-fixed, uz pracenje ikad
    generiranog ekvivalentnog kandidata. Bez RNG-a, bez
    utjecaja na pretragu."""
    pool = {}
    evaluated = 0
    generated_equiv = False
    def consider(e, mask):
        nonlocal evaluated, generated_equiv
        evaluated += 1
        if not generated_equiv and is_equiv(e):
            generated_equiv = True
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
    return pool, evaluated, beam_history, generated_equiv

def wilson(k, n, z=1.959964):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def paired_diff_ci(a, b, rng, B=2000):
    """Bootstrap CI za mean(b)-mean(a), upareno po ponavljanju."""
    diffs = [y - x for x, y in zip(a, b)]
    n = len(diffs)
    means = sorted(statistics.mean(diffs[rng.randrange(n)]
                                   for _ in range(n))
                   for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]

def main():
    data = gen_datasets()
    assert len(data) == REPS
    print(f"Pool Coverage (S k=4), {REPS} ponavljanja po beamu, "
          f"FROZEN, seed {SEED}, isti podaci za sve beamove, "
          f"kriteriji zapisani prije pokretanja")
    boot_rng = random.Random(999)
    cov_ind, summary = {}, {}
    for beam in BEAMS:
        cov = gen_cov = final_cov = chosen_equiv = 0
        chosen_equiv_given_cov = spur_given_cov = 0
        pool_sizes, budgets, best_agree, equiv_ranks = [], [], [], []
        cfs, cfs_cov, cfs_nocov, before, after = [], [], [], [], []
        ind = []
        for Xtr, ytr, Xb, yb, Xa, ya in data:
            lit, ym, full = M.masks_of(Xtr, ytr)
            pool, budget, hist, generated = run_search(
                lit, ym, full, M.N_TRAIN, beam)
            budgets.append(budget); pool_sizes.append(len(pool))
            ranked = sorted(pool.items(), key=lambda kv: kv[1][0])
            equiv_ranks_rep = [r for r, (m, (s, e))
                               in enumerate(ranked, 1) if is_equiv(e)]
            has_cov = bool(equiv_ranks_rep)
            ind.append(int(has_cov))
            cov += int(has_cov)
            gen_cov += int(generated)
            final_cov += int(any(is_equiv(e) for e in hist[-1]))
            if has_cov:
                equiv_ranks.append(equiv_ranks_rep[0])
            best_agree.append(max(agreement(e)
                                  for s, e in pool.values()))
            mdl_expr = ranked[0][1][1]
            ce = is_equiv(mdl_expr)
            chosen_equiv += int(ce)
            if has_cov:
                chosen_equiv_given_cov += int(ce)
                spur_given_cov += int(
                    bool(vars_of(mdl_expr) & set(SPUR_IDX)))
            ab = M.accuracy(mdl_expr, Xb, yb)
            aa = M.accuracy(mdl_expr, Xa, ya)
            before.append(ab); after.append(aa); cfs.append(aa / ab)
            (cfs_cov if has_cov else cfs_nocov).append(aa / ab)
        cov_ind[beam] = ind
        coverage = cov / REPS
        wlo, whi = wilson(cov, REPS)
        cf = statistics.mean(cfs)
        clo, chi = M.bootstrap_ci(cfs, boot_rng)
        summary[beam] = dict(coverage=coverage, cov=cov, cf=cf,
                             gen_cov=gen_cov, final_cov=final_cov)
        print(f"\nBEAM={beam}: Coverage {coverage:.3f} "
              f"({cov}/{REPS}) Wilson 95% CI [{wlo:.3f}, {whi:.3f}]; "
              f"generated {gen_cov}/{REPS}, final-beam "
              f"{final_cov}/{REPS}")
        print(f"   pool sr. {statistics.mean(pool_sizes):.0f} "
              f"kandidata, evaluacija sr. "
              f"{statistics.mean(budgets):.0f}, najbolje slaganje "
              f"u poolu sr. {statistics.mean(best_agree):.3f}"
              + (f", rang najboljeg ekvivalentnog medijan "
                 f"{statistics.median(equiv_ranks):.0f}"
                 if equiv_ranks else ""))
        print(f"   MDL Acc_before {statistics.mean(before):.3f} "
              f"Acc_after {statistics.mean(after):.3f} "
              f"CF {cf:.3f} 95% CI [{clo:.3f}, {chi:.3f}]; "
              f"izabran ekvivalentan {chosen_equiv}/{REPS}")
        if cov:
            print(f"   uz pokrivenost: MDL bira ekvivalentan "
                  f"{chosen_equiv_given_cov}/{cov} "
                  f"({chosen_equiv_given_cov / cov:.3f}), "
                  f"spurious u izboru {spur_given_cov}/{cov}; "
                  f"CF|cov {statistics.mean(cfs_cov):.3f} "
                  f"(n={len(cfs_cov)})"
                  + (f", CF|no-cov {statistics.mean(cfs_nocov):.3f} "
                     f"(n={len(cfs_nocov)})" if cfs_nocov else ""))
        else:
            print(f"   bez pokrivenosti u svim ponavljanjima; "
                  f"CF|no-cov {statistics.mean(cfs_nocov):.3f}")
        if beam in EXPECTED_COV:
            ok = (cov == EXPECTED_COV[beam]
                  and round(cf, 3) == EXPECTED_CF[beam])
            print(f"   replikacija beam-fixed: coverage "
                  f"{EXPECTED_COV[beam]}, CF {EXPECTED_CF[beam]:.3f} "
                  f"-> {'OK' if ok else 'ODSTUPANJE!'}")
    print("\nCoverage(beam) = " + ", ".join(
        f"{b}:{summary[b]['coverage']:.3f}" for b in BEAMS))
    print("CF_MDL(beam)   = " + ", ".join(
        f"{b}:{summary[b]['cf']:.3f}" for b in BEAMS))
    print("\nUpareni porasti pokrivenosti medu susjednim beamovima:")
    jumps = []
    for b1, b2 in zip(BEAMS, BEAMS[1:]):
        d = summary[b2]['coverage'] - summary[b1]['coverage']
        lo, hi = paired_diff_ci(cov_ind[b1], cov_ind[b2], boot_rng)
        jumps.append((d, b1, b2))
        print(f"   {b1}->{b2}: delta {d:+.3f} "
              f"bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}]")
    crit = next((b for b in BEAMS
                 if summary[b]['coverage'] >= 0.50), None)
    high = next((b for b in BEAMS
                 if summary[b]['coverage'] >= 0.80), None)
    dmax, b1, b2 = max(jumps)
    print(f"\nKriticni beam (Coverage>=0.50): {crit}; "
          f"visoka pokrivenost (>=0.80) od: {high}; "
          f"najveci skok {b1}->{b2} delta {dmax:+.3f} "
          f"({'ostar' if dmax >= 0.20 else 'nije ostar'} "
          f"po kriteriju >=0.20)")
    low_ok = all(summary[b]['coverage'] <= 0.05
                 for b in BEAMS if b <= 16)
    print(f"Hipoteza pokrivenosti: niska pokrivenost do 16: "
          f"{low_ok}, kriticni beam postoji: {crit is not None}, "
          f"ostar prijelaz: {dmax >= 0.20}")

if __name__ == '__main__':
    main()
