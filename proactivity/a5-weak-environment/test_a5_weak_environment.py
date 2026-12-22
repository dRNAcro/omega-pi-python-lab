#!/usr/bin/env python3
"""
Weak Environment Test (ST-1) — STVARNO, PRIJEDLOG, nije kanon.
2026-12-14.

Copilotov prijedlog nakon stability presude: slabija
okolina prije epsilon optimizacije, jer je slabija okolina
falsifikacija. Trenutna okolina B (mamci 60% prate oznaku,
n=80, 5% suma oznaka) dao je dizajner i mozda dijeli
strukturu s A. Pitanje: preuzivljava li stability
tie-break kad je druga okolina losija, sumnija ili
djelomicno pogresna. Copilotov kriterij: CF > 0.9.

OPERACIONALIZACIJA (zapisana prije pokretanja):
  Zajednicko: identican aparat kao ST-1 (S-os, Y=A XOR C,
  k=8 BEAM=128, k=16 BEAM=512, mamci 90% trening / 10%
  nakon flipa, n_train=160, 5% suma, n_test=500, ROUNDS=3,
  MDL score, R1 pretraga, dedup slot po maski rangiran po
  (MDL, stability-env, dolazak), m=1, bocni kanal nad
  arhivom, zavrsna selekcija min stability-env medju
  zadrzanima). Isti podaci/seedovi pretrage kao ST-1,
  200 ponavljanja po k. Pretraga i arhiva racunaju se
  jednom po ponavljanju; sve varijante okoline dijele istu
  arhivu (uparena usporedba, razlika je samo okolina).
  Varijante druge okoline (sve n=80, sum oznaka 5%, osim
  gdje je navedeno):
    B60   replikacija izvorne okoline B (mamci 60%)
    W70   mamci 70% prate oznaku
    W75   mamci 75%
    W80   mamci 80%
    W85   mamci 85%
    W90   mamci 90% (= trening korelacija; nema signala
          invarijantnosti, granica falsifikacije)
    SMALL n=20, mamci 60% (parcijalni signal)
    COMB  n=40, mamci 75%, sum oznaka 15%, svaka uzrocna
          znacajka okrenuta s vjerojatnoscu 10% u
          promatranju (oznaka iz pravih vrijednosti)
  W70-W90 dijele iste bazne uniformne izvucaje (common
  random numbers, seed 20261226; prag agree se mijenja),
  SMALL/COMB izvedeni iz istih izvucaja. B60 je izvorna
  okolina iz gen_data (seed 20261225) radi replikacije.
  Stability score: (err_A + err_env)/2 + 0.008*velicina,
  err_env na n varijante. Zavrsni izbor tocan uz rezanje
  po donjoj ogradi err_A/2 + 0.008*velicina.
  Mjere po (k, varijanta): coverage, survival, rang
  ekvivalentnog u cistoj tie grupi, Acc before->after,
  CF, ekvivalentan/spurious izbor, stvarne tie/zavrsne
  evaluacije.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacija B60: k=8 coverage 196/200, CF 0.990;
    k=16 coverage 197/200, CF 0.993 (3 decimale).
    Odstupanje = greska aparata, test staje.
  PASS po (k, varijanta): CF>=0.80 i Acc_after>=0.85.
  Weak environment PODRZAN ako W75 i W85 PASS na oba k.
  JAK (Copilotov prag) ako uz to CF>=0.90 i survival>=0.90
    na oba k za W75 i W85.
  W90, SMALL, COMB su granice/dijagnostika, ne uvjet
    prolaza; prijavljuju se kakvi god bili.
  Wilson 95% CI za coverage, bootstrap 95% CI za CF.

Ograda unaprijed: sve okoline i dalje dao dizajner;
slabija okolina i dalje nosi varijaciju korelacije koju
je netko servirao. Test mjeri koliko slaba okolina smije
biti, ne otkriva sustav okolinu sam. Gramatiku, pravilo
i mamce dao dizajner; beam i dalje skup; tocna MDL
izjednacenja artefakt diskretnog scorea.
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
                                      masks_of)
from test_a5_retention_ablation import search_r1, eval_pick, SIZE_PENALTY

REPS = 200
BEAMS = {8: 128, 16: 512}
PASS_CF, PASS_ACC = 0.80, 0.85
VARIANTS = ['B60', 'W70', 'W75', 'W80', 'W85', 'W90',
            'SMALL', 'COMB']

def gen_env_variants(k):
    """Bazni izvucaji po ponavljanju; varijante dijele
    common random numbers. Vraca listu dict varijanta ->
    (lit, ym, full, n)."""
    rng = random.Random(20261226)
    spur = list(range(2, 2 + k))
    out = []
    for _ in range(REPS):
        base = []
        for _ in range(80):
            a, c = rng.randrange(2), rng.randrange(2)
            lab = a ^ c
            u_spur = [rng.random() for _ in spur]
            u_noise = rng.random()
            u_flip = [rng.random(), rng.random()]
            base.append((a, c, lab, u_spur, u_noise, u_flip))
        def build(n, agree, noise, flip=0.0):
            X, y = [], []
            for a, c, lab, u_spur, u_noise, u_flip in base[:n]:
                x = [a, c] + [0] * k
                if flip:
                    if u_flip[0] < flip:
                        x[0] = 1 - x[0]
                    if u_flip[1] < flip:
                        x[1] = 1 - x[1]
                for idx, j in enumerate(spur):
                    x[j] = lab if u_spur[idx] < agree else 1 - lab
                yy = 1 - lab if u_noise < noise else lab
                X.append(x); y.append(yy)
            lit, ym, full = masks_of(X, y, 2 + k)
            return (lit, ym, full, n)
        out.append({
            'W70': build(80, 0.70, M.LABEL_NOISE),
            'W75': build(80, 0.75, M.LABEL_NOISE),
            'W80': build(80, 0.80, M.LABEL_NOISE),
            'W85': build(80, 0.85, M.LABEL_NOISE),
            'W90': build(80, 0.90, M.LABEL_NOISE),
            'SMALL': build(20, 0.60, M.LABEL_NOISE),
            'COMB': build(40, 0.75, 0.15, flip=0.10),
        })
    return out

def run_rep(args):
    k, beam, d, envs = args
    spur = set(range(2, 2 + k))
    pool, archive, whitelist, generated, retained_r1, \
        first_hit, evaluated = search_r1(d, k, beam)
    clean = d['clean']
    # min-tie grupe svih maski, jednom za sve varijante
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
    # maske sortirane po donjoj ogradi zavrsnog scorea
    masks_sorted = sorted(
        ((mask, sz, (mask ^ d['ym']).bit_count() / M.N_TRAIN, mp)
         for mask, (sz, mp) in state.items()),
        key=lambda t: t[2] / 2 + SIZE_PENALTY * t[1])
    env_all = dict(envs)
    lit_b, ym_b, full_b = d['envb']
    env_all['B60'] = (lit_b, ym_b, full_b, 80)
    res = {'generated': generated, 'evaluated': evaluated}
    for var in VARIANTS:
        lit_e, ym_e, full_e, n_e = env_all[var]
        memo = {}
        stab_cache = {}
        actual = [0]
        def mask_e(x):
            m = memo.get(id(x))
            if m is not None:
                return m
            if x[0] == 'lit':
                m = lit_e[x[1]] if not x[2] else (~lit_e[x[1]]) & full_e
            elif x[0] == 'not':
                m = (~mask_e(x[1])) & full_e
            elif x[0] == 'and':
                m = mask_e(x[1]) & mask_e(x[2])
            else:
                m = mask_e(x[1]) | mask_e(x[2])
            memo[id(x)] = m
            return m
        def stab(e, err_a, sz):
            s = stab_cache.get(id(e))
            if s is None:
                err_e = (mask_e(e) ^ ym_e).bit_count() / n_e
                s = (err_a + err_e) / 2 + SIZE_PENALTY * sz
                stab_cache[id(e)] = s
                actual[0] += 1
            return s
        # cista maska: rangiranje tie grupe po stability
        rank_equiv = None
        coverage = False
        best_s, best_seq, best_e = None, None, None
        if clean in state:
            csz, cmap = state[clean]
            cerr = (clean ^ d['ym']).bit_count() / M.N_TRAIN
            scored = sorted(
                ((stab(e, cerr, csz), seq, e)
                 for e, seq in cmap.items()),
                key=lambda t: (t[0], t[1]))
            best_s, best_seq, best_e = scored[0]
            coverage = bool(is_equiv(best_e))
            for i, (s, seq, e) in enumerate(scored):
                if is_equiv(e):
                    rank_equiv = i + 1
                    break
        # tocna zavrsna selekcija: maske po donjoj ogradi,
        # prekid kad ograda prelazi najbolji score
        for mask, sz, err_a, mp in masks_sorted:
            if mask == clean:
                continue
            if best_s is not None and \
                    err_a / 2 + SIZE_PENALTY * sz > best_s:
                break
            for e, seq in mp.items():
                s = stab(e, err_a, sz)
                if best_s is None or s < best_s or \
                        (s == best_s and seq < best_seq):
                    best_s, best_seq, best_e = s, seq, e
        ab, aa, cf = eval_pick(best_e, d)
        res[var] = {
            'coverage': coverage, 'rank_equiv': rank_equiv,
            'ab': ab, 'aa': aa, 'cf': cf,
            'equiv_pick': bool(is_equiv(best_e)),
            'spur_pick': bool(vars_of(best_e) & spur),
            'actual_evals': actual[0],
        }
    return res

def summarize(k, beam, reps):
    gen = sum(r['generated'] for r in reps)
    print(f"\nk={k} BEAM={beam}: generated {gen}/{REPS}; "
          f"evaluacija pretrage sr. "
          f"{statistics.mean(r['evaluated'] for r in reps):.0f}")
    out = {}
    for var in VARIANTS:
        cov = sum(r[var]['coverage'] for r in reps)
        cfs = [r[var]['cf'] for r in reps]
        cf_m = statistics.mean(cfs)
        aa_m = statistics.mean(r[var]['aa'] for r in reps)
        ab_m = statistics.mean(r[var]['ab'] for r in reps)
        lo, hi = M.bootstrap_ci(cfs, random.Random(999))
        wlo, whi = wilson(cov, REPS)
        ranks = sorted(r[var]['rank_equiv'] for r in reps
                       if r[var]['rank_equiv'] is not None)
        med = ranks[len(ranks) // 2] if ranks else None
        verdict = ('PASS' if cf_m >= PASS_CF and aa_m >= PASS_ACC
                   else 'FAIL')
        print(f"  {var:5s}: coverage {cov}/{REPS}={cov/REPS:.3f} "
              f"Wilson [{wlo:.3f}, {whi:.3f}]; survival "
              f"{cov}/{gen}={cov/gen if gen else 0:.3f}; "
              f"rang medijan {med}; Acc {ab_m:.3f}->{aa_m:.3f} "
              f"CF {cf_m:.3f} CI [{lo:.3f}, {hi:.3f}] {verdict}; "
              f"ekviv. {sum(r[var]['equiv_pick'] for r in reps)}/{REPS}, "
              f"spurious {sum(r[var]['spur_pick'] for r in reps)}/{REPS}; "
              f"evaluacija sr. "
              f"{statistics.mean(r[var]['actual_evals'] for r in reps):.0f}")
        out[var] = {'cf': cf_m, 'aa': aa_m, 'verdict': verdict,
                    'cov': cov, 'gen': gen}
    return out

def main():
    quick = '--quick' in sys.argv
    print(f"Weak Environment ST-1, {REPS} ponavljanja po k, "
          f"kriteriji zapisani prije pokretanja"
          + (" [QUICK: 2 ponavljanja]" if quick else ""))
    results = {}
    for k in (8, 16):
        beam = BEAMS[k]
        data = gen_data(k)
        envs = gen_env_variants(k)
        if quick:
            data, envs = data[:2], envs[:2]
        args = [(k, beam, d, e) for d, e in zip(data, envs)]
        with Pool(4) as p:
            reps = p.map(run_rep, args)
        if quick:
            for r in reps:
                print(k, 'gen', r['generated'],
                      {v: (r[v]['coverage'], round(r[v]['cf'], 3),
                           r[v]['rank_equiv']) for v in VARIANTS})
            continue
        results[k] = summarize(k, beam, reps)
        exp = {8: (196, 0.990), 16: (197, 0.993)}[k]
        got = results[k]['B60']
        ok = (got['cov'] == exp[0]
              and round(got['cf'], 3) == exp[1])
        print(f"  Replikacija B60 k={k}: coverage {got['cov']} "
              f"(ocekivano {exp[0]}), CF {got['cf']:.3f} "
              f"(ocekivano {exp[1]}) -> "
              + ("OK" if ok else "ODSTUPANJE"))
        if not ok:
            sys.exit(1)
    if quick:
        return
    print("\nPresuda po kriteriju prije pokretanja:")
    for var in VARIANTS:
        print(f"{var}: " + "; ".join(
            f"k={k} {results[k][var]['verdict']} "
            f"CF {results[k][var]['cf']:.3f} survival "
            f"{results[k][var]['cov']}/{results[k][var]['gen']}"
            for k in (8, 16)))
    supported = all(results[k][v]['verdict'] == 'PASS'
                    for k in (8, 16) for v in ('W75', 'W85'))
    strong = supported and all(
        results[k][v]['cf'] >= 0.90
        and results[k][v]['cov'] / results[k][v]['gen'] >= 0.90
        for k in (8, 16) for v in ('W75', 'W85'))
    print(f"weak environment podrzan (W75+W85 PASS oba k): "
          f"{supported}; jak (CF>=0.90 i survival>=0.90): {strong}")

if __name__ == '__main__':
    main()
