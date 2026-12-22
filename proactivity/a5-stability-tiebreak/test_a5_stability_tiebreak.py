#!/usr/bin/env python3
"""
Stability Tie-Break (ST-1) — STVARNO, PRIJEDLOG, nije kanon.
2026-12-14.

Copilotov prijedlog nakon top-m presude (top-m lokalni
popravak za k=8, ne skalira na k=16 jer je ekvivalentan
izraz rang medijan 99 po scoreu+dolasku unutar ciste maske):
ST-1 — za kandidate slicnog scorea odaberi stabilnijeg
preko okolina, bez drugih promjena. Stability-env
(0.940 PASS u selector swapu) najjaci je ne-oracle signal.

OPERACIONALIZACIJA (zapisana prije pokretanja):
  Zajednicko: S-os, uzrok Y=A XOR C, k=8 (BEAM=128) i
  k=16 (BEAM=512) mamaca (90% trening, 10% nakon flipa),
  n_train=160, 5% suma, n_test=500, ROUNDS=3, MDL score
  train_err + 0.008*velicina, okolina B n=80 mamci 60%,
  isti podaci/seedovi kao coverage scaling, retention
  ablation i top-m, 200 ponavljanja po k. Pretraga
  identicna R1 (dedup m=1 vodi beam; retencija je bocni
  kanal nad arhivom evaluiranih kandidata, ne beam —
  INT-m je pokazao da retencija u beamu unistava
  generaciju).
  ST-1 (primarno): dedup slot po maski puni se rangiranjem
  razlicitih izraza po (MDL score, stability-env score,
  redoslijed dolaska) — stability lomi tocna MDL
  izjednacenja (unutar maske MDL redoslijed = redoslijed
  velicine, pa je tie grupa = izrazi minimalne velicine).
  Zadrzava se 1 izraz po maski, kao R1. Zavrsna selekcija:
  min stability-env score medju zadrzanima, tie po ranijem
  dolasku. Epsilon-varijanta (slican, ne jednak score)
  NIJE testirana u ovom protokolu.
  Baseline: R1 / RET m=1 (dedup po scoreu+dolasku,
  stability-env zavrsna selekcija iz poola).
  Tocnost izracuna: zavrsni izbor racuna se tocno uz
  rezanje po donjoj ogradi (maske cija donja ograda
  err_a/2+0.008*min_velicina prelazi score zadrzanog
  kandidata ciste maske ne mogu pobijediti; ukljucene su
  sve maske s ogradom <= tom scoreu). Cijena se prijavljuje
  dvostruko: (a) pune tie evaluacije = zbroj velicina
  min-tie grupa >1 preko svih maski (stability evaluacije
  koje mehanizam treba da popuni dedup slotove), (b)
  stvarno izvedene evaluacije u rezanom izracunu.
  Survivor audit: rang prvog ekvivalentnog izraza unutar
  min-tie grupe ciste maske po (stability, dolazak);
  coverage = ekvivalentan izraz je ST-1 zadrzani ciste
  maske; survival = coverage/generated.
  Mjere po k: generated, coverage, survival, Acc
  before->after, CF, ekvivalentan/spurious izbor, rang
  ekvivalentnog, pune tie evaluacije (sr. i udio
  evaluacija pretrage), stvarne evaluacije (sr.),
  zadrzani unosi (= broj maski, kao R1 pool).

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacija baseline R1: k=8 coverage 61/200, CF 0.668;
    k=16 coverage 0/200, CF 0.493 (3 decimale).
    Odstupanje = greska aparata, test staje.
  PASS po k: CF>=0.80 i Acc_after>=0.85.
  Stability tie-break PODRZAN ako ST-1 PASS na oba k i
    uparena razlika CF(ST-1)-CF(R1) >= +0.10 na oba k uz
    bootstrap 95% CI iznad 0. JAK ako uz to survival>=0.90
    na oba k.
  Jeftino ako pune tie evaluacije sr. <= 50% evaluacija
    pretrage na oba k.
  Wilson 95% CI za coverage, bootstrap 95% CI za CF i
  uparenu razliku.

Ograda unaprijed: gramatiku, pravilo, mamce i okolinu B
dao je dizajner; stability tie-break dobiva informaciju o
invarijantnosti (okolina B) vec u retenciji, ne tek u
zavrsnoj selekciji — to je dodatna informacija u odnosu
na RET m=1, cijena je broj tie evaluacija; pretraga i
dalje evaluira sve kandidate R1 trajektorije (beam velik
i skup); tocna izjednacenja su artefakt diskretnog
scorea ovog aparata, epsilon slucaj nije testiran.
"""
import random, statistics, sys
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-retention')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of
from test_a5_coverage_scaling import (gen_data, is_equiv, wilson,
                                      pick_stability_env)
from test_a5_retention_ablation import (search_r1, stability_score,
                                        eval_pick, SIZE_PENALTY)

REPS = 200
BEAMS = {8: 128, 16: 512}
PASS_CF, PASS_ACC = 0.80, 0.85

def run_rep(args):
    k, beam, d = args
    spur = set(range(2, 2 + k))
    pool, archive, whitelist, generated, retained_r1, \
        first_hit, evaluated = search_r1(d, k, beam)
    clean = d['clean']
    # baseline R1
    e1 = pick_stability_env(pool, d['ym'], d['envb'])
    ab1, aa1, cf1 = eval_pick(e1, d)
    # min-tie grupe svih maski (razliciti izrazi minimalne
    # velicine; unutar maske MDL redoslijed = velicina)
    state = {}  # mask -> [min_sz, {e: seq}]
    for seq, (mask, e, sz, err_a) in enumerate(archive):
        st = state.get(mask)
        if st is None:
            state[mask] = [sz, {e: seq}]
        elif sz < st[0]:
            st[0] = sz
            st[1] = {e: seq}
        elif sz == st[0] and e not in st[1]:
            st[1][e] = seq
    full_tie_evals = sum(len(v[1]) for v in state.values()
                         if len(v[1]) > 1)
    memo = {}
    stab_cache = {}
    actual_evals = [0]
    def stab(e, mask, sz):
        s = stab_cache.get(id(e))
        if s is None:
            s = stability_score(e, mask, sz, d['ym'],
                                d['envb'], memo)
            stab_cache[id(e)] = s
            actual_evals[0] += 1
        return s
    # cista maska: ST rangiranje tie grupe
    rank_equiv = None
    coverage = False
    clean_best = None  # (score, seq, e)
    if clean in state:
        csz, cmap = state[clean]
        scored = sorted(
            ((stab(e, clean, csz), seq, e)
             for e, seq in cmap.items()),
            key=lambda t: (t[0], t[1]))
        clean_best = scored[0]
        coverage = bool(is_equiv(scored[0][2]))
        for i, (s, seq, e) in enumerate(scored):
            if is_equiv(e):
                rank_equiv = i + 1
                break
    if clean_best is not None:
        best_s, best_seq, best_e = clean_best
    else:
        # nema kandidata ciste maske: kreni od R1 izbora
        m1 = next(m for m, (s, e, sz) in pool.items() if e is e1)
        sz1 = next(sz for m, (s, e, sz) in pool.items()
                   if e is e1)
        best_s = stab(e1, m1, sz1)
        best_seq, best_e = -1, e1
    # tocna zavrsna selekcija uz rezanje po donjoj ogradi:
    # maske s ogradom > score cistog zadrzanog ne mogu
    # pobijediti (zavrsni best <= taj score)
    limit_s = best_s
    for mask, (sz, mp) in state.items():
        if mask == clean:
            continue
        err_a = (mask ^ d['ym']).bit_count() / M.N_TRAIN
        if err_a / 2 + SIZE_PENALTY * sz > limit_s:
            continue
        # ST-1 zadrzani ove maske: min po (stability, seq)
        # medju tie grupom; jedinstvena grupa ne trazi
        # tie evaluaciju, ali zavrsna selekcija evaluira
        # zadrzanog kandidata
        for e, seq in mp.items():
            s = stab(e, mask, sz)
            if s < best_s or (s == best_s and seq < best_seq):
                best_s, best_seq, best_e = s, seq, e
    ab, aa, cf = eval_pick(best_e, d)
    return {
        'generated': generated, 'evaluated': evaluated,
        'pool': len(pool), 'archive': len(archive),
        'base_cov': bool(retained_r1), 'base_cf': cf1,
        'base_ab': ab1, 'base_aa': aa1,
        'coverage': coverage, 'rank_equiv': rank_equiv,
        'ab': ab, 'aa': aa, 'cf': cf,
        'equiv_pick': bool(is_equiv(best_e)),
        'spur_pick': bool(vars_of(best_e) & spur),
        'full_tie_evals': full_tie_evals,
        'actual_evals': actual_evals[0],
        'clean_tie': len(state[clean][1]) if clean in state else 0,
    }

def summarize(k, beam, reps):
    gen = sum(r['generated'] for r in reps)
    cov = sum(r['coverage'] for r in reps)
    base_cov = sum(r['base_cov'] for r in reps)
    cfs = [r['cf'] for r in reps]
    base_cfs = [r['base_cf'] for r in reps]
    diffs = [a - b for a, b in zip(cfs, base_cfs)]
    cf_m = statistics.mean(cfs)
    aa_m = statistics.mean(r['aa'] for r in reps)
    ab_m = statistics.mean(r['ab'] for r in reps)
    lo, hi = M.bootstrap_ci(cfs, random.Random(999))
    dlo, dhi = M.bootstrap_ci(diffs, random.Random(998))
    wlo, whi = wilson(cov, REPS)
    ranks = sorted(r['rank_equiv'] for r in reps
                   if r['rank_equiv'] is not None)
    def pct(p):
        return ranks[min(len(ranks) - 1, int(p * len(ranks)))] \
            if ranks else None
    verdict = ('PASS' if cf_m >= PASS_CF and aa_m >= PASS_ACC
               else 'FAIL')
    tie_m = statistics.mean(r['full_tie_evals'] for r in reps)
    ev_m = statistics.mean(r['evaluated'] for r in reps)
    print(f"\nk={k} BEAM={beam}: generated {gen}/{REPS}; "
          f"evaluacija pretrage sr. {ev_m:.0f}; pool/zadrzani "
          f"sr. {statistics.mean(r['pool'] for r in reps):.0f}; "
          f"arhiva sr. {statistics.mean(r['archive'] for r in reps):.0f}")
    print(f"  baseline R1: coverage {base_cov}/{REPS}, "
          f"CF {statistics.mean(base_cfs):.3f}")
    print(f"  ST-1: coverage {cov}/{REPS}={cov/REPS:.3f} "
          f"Wilson [{wlo:.3f}, {whi:.3f}]; survival "
          f"{cov}/{gen}={cov/gen if gen else 0:.3f}; "
          f"Acc {ab_m:.3f}->{aa_m:.3f} CF {cf_m:.3f} "
          f"CI [{lo:.3f}, {hi:.3f}] {verdict}; "
          f"ekviv. izbor {sum(r['equiv_pick'] for r in reps)}/{REPS}, "
          f"spurious {sum(r['spur_pick'] for r in reps)}/{REPS}")
    print(f"  uparena razlika CF ST-1-R1 "
          f"{statistics.mean(diffs):+.3f} CI [{dlo:+.3f}, {dhi:+.3f}]")
    if ranks:
        print(f"  survivor audit ST rang ekvivalentnog "
              f"(cista tie grupa, stability+dolazak): medijan "
              f"{pct(0.5)}, Q1 {pct(0.25)}, Q3 {pct(0.75)}, "
              f"max {ranks[-1]}; rang=1 "
              f"{sum(r == 1 for r in ranks)}/{len(ranks)}; "
              f"cista tie grupa sr. "
              f"{statistics.mean(r['clean_tie'] for r in reps):.1f}")
    print(f"  cijena: pune tie evaluacije sr. {tie_m:.0f} "
          f"({tie_m/ev_m:.1%} evaluacija pretrage); stvarno "
          f"izvedene (rezani izracun) sr. "
          f"{statistics.mean(r['actual_evals'] for r in reps):.0f}")
    return {'cf': cf_m, 'aa': aa_m, 'verdict': verdict,
            'cov': cov, 'gen': gen, 'diff': statistics.mean(diffs),
            'dlo': dlo, 'tie_frac': tie_m / ev_m,
            'base_cov': base_cov,
            'base_cf': statistics.mean(base_cfs)}

def main():
    quick = '--quick' in sys.argv
    print(f"Stability Tie-Break ST-1, {REPS} ponavljanja po k, "
          f"kriteriji zapisani prije pokretanja"
          + (" [QUICK: 2 ponavljanja]" if quick else ""))
    results = {}
    for k in (8, 16):
        beam = BEAMS[k]
        data = gen_data(k)
        if quick:
            data = data[:2]
        args = [(k, beam, d) for d in data]
        with Pool(4) as p:
            reps = p.map(run_rep, args)
        if quick:
            for r in reps:
                print(k, 'gen', r['generated'], 'cov',
                      r['coverage'], 'rank', r['rank_equiv'],
                      'cf', round(r['cf'], 3),
                      'base_cf', round(r['base_cf'], 3),
                      'tie_evals', r['full_tie_evals'],
                      'actual', r['actual_evals'])
            continue
        results[k] = summarize(k, beam, reps)
        exp = {8: (61, 0.668), 16: (0, 0.493)}[k]
        ok = (results[k]['base_cov'] == exp[0]
              and round(results[k]['base_cf'], 3) == exp[1])
        print(f"  Replikacija baseline R1 k={k}: coverage "
              f"{results[k]['base_cov']} (ocekivano {exp[0]}), "
              f"CF {results[k]['base_cf']:.3f} "
              f"(ocekivano {exp[1]}) -> "
              + ("OK" if ok else "ODSTUPANJE"))
        if not ok:
            sys.exit(1)
    if quick:
        return
    print("\nPresuda po kriteriju prije pokretanja:")
    for k in (8, 16):
        r = results[k]
        print(f"ST-1 k={k}: {r['verdict']}, CF {r['cf']:.3f}, "
              f"razlika {r['diff']:+.3f}, survival "
              f"{r['cov']}/{r['gen']}, tie udio {r['tie_frac']:.1%}")
    supported = all(results[k]['verdict'] == 'PASS'
                    and results[k]['diff'] >= 0.10
                    and results[k]['dlo'] > 0 for k in (8, 16))
    strong = supported and all(
        results[k]['cov'] / results[k]['gen'] >= 0.90
        for k in (8, 16))
    cheap = all(results[k]['tie_frac'] <= 0.50 for k in (8, 16))
    print(f"podrzan: {supported}; jak: {strong}; "
          f"jeftin (tie<=50% pretrage): {cheap}")

if __name__ == '__main__':
    main()
