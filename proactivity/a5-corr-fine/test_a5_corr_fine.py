#!/usr/bin/env python3
"""
CORR Sweep Test (A5 stability) — STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Nastavak COMB dekompozicije: korupcija uzrocnih
znacajki jedina je lomna sama (CORR5 PASS 0.980/0.951,
CORR10 FAIL 0.728/0.475). Copilotov prijedlog: CORR sweep
0,2,4,6,8,10 da se nadje prag loma, linearnost pada i
postoji li nagli fazni prijelaz.

OPERACIONALIZACIJA (zapisana prije pokretanja):
  Identican aparat kao COMB dekompozicija / ST-1: S-os,
  Y=A XOR C, k=8 BEAM=128, k=16 BEAM=512, mamci 90%
  trening / 10% nakon flipa, n_train=160, 5% suma,
  n_test=500, ROUNDS=3, MDL score, R1 pretraga, dedup
  slot po maski rangiran po (MDL, stability-env, dolazak),
  m=1, bocni kanal nad arhivom, zavrsna selekcija min
  stability-env. 200 ponavljanja po k. Pretraga/arhiva
  jednom po ponavljanju; sve razine dijele istu arhivu
  (uparena usporedba).
  Varijante druge okoline (n=80, mamci 60% prate oznaku,
  sum oznaka 5%; korupcija = svaka uzrocna znacajka
  okrenuta s vjerojatnoscu p u promatranju, oznaka iz
  pravih vrijednosti):
    B60    replikacija izvorne okoline (bez korupcije,
           seed 20261225 iz gen_data)
    CORR0  p=0%   CORR2 p=2%   CORR4 p=4%
    CORR6  p=6%   CORR8 p=8%   CORR10 p=10%
  CORR varijante dijele common random numbers (seed
  20261226, isti bazni izvucaji kao weak-environment /
  COMB dekompozicija; mijenja se samo prag flipa), pa je
  CORR10 izravna replikacija, a CORR0 uparena kontrola
  bez korupcije na istim izvucajima.
  Mjere po (k, razina): coverage, survival, rang
  ekvivalentnog u cistoj tie grupi, Acc before->after,
  CF, ekvivalentan/spurious izbor, evaluacije.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacije moraju biti tocne (3 decimale za CF):
    B60:    k=8 coverage 196/200 CF 0.990;
            k=16 coverage 197/200 CF 0.993.
    CORR10: k=8 coverage 184/200 CF 0.728;
            k=16 coverage 149/200 CF 0.475.
    Odstupanje bilo koje = greska aparata, test staje.
  PASS po (k, razina): CF>=0.80 i Acc_after>=0.85.
  Prag loma po k: prva razina koja FAIL; robusna razina
    = najvisa razina koja PASS na tom k (i na oba k).
  Nagli fazni prijelaz: najveci pad CF izmedu susjednih
    razina (korak 2 postotna boda) >=0.15 na bilo kojem k,
    ili pad coverage >=0.25 izmedu susjednih razina.
    Inace, ako je CF monotono ne-rastuci po razinama na
    oba k (dopusteno odstupanje <=0.01), pad je gladak /
    kontinuirana robusnost. Ako ni jedno, opisuje se
    kakav jest, bez naknadnog kriterija.
  Linearnost deskriptivno: R^2 linearnog fita CF ~ p po k.
  Wilson 95% CI za coverage, bootstrap 95% CI za CF,
  upareni bootstrap CI za pad CF susjednih razina.

Ograda unaprijed: okolinu i varijaciju dao dizajner;
test mjeri prag korupcije servirane okoline, ne otkriva
li sustav okolinu sam. Gramatiku, pravilo i mamce dao
dizajner; beam skup; epsilon tie-break netestiran.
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
LEVELS = [6.0, 6.25, 6.5, 6.75, 7.0, 7.25, 7.5, 7.75, 8.0]
def vname(p):
    return f'CORR{p:.2f}'
VARIANTS = ['B60'] + [vname(p) for p in LEVELS]
# replikacije: (coverage, CF na 3 decimale) po k
REPLICATION = {
    8: {'B60': (196, 0.990), 'CORR6.00': (196, 0.975),
        'CORR8.00': (192, 0.878)},
    16: {'B60': (197, 0.993), 'CORR6.00': (194, 0.897),
         'CORR8.00': (179, 0.692)},
}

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
        out.append({vname(p): build(80, 0.60, M.LABEL_NOISE,
                                       flip=p / 100)
                    for p in LEVELS})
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


def quantile(sorted_vals, q):
    if not sorted_vals:
        return float('nan')
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos); hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)

def summarize(k, beam, reps):
    gen = sum(r['generated'] for r in reps)
    print(f"\nk={k} BEAM={beam}: generated {gen}/{REPS}; "
          f"evaluacija pretrage sr. "
          f"{statistics.mean(r['evaluated'] for r in reps):.0f}")
    out = {}
    for var in VARIANTS:
        cov = sum(r[var]['coverage'] for r in reps)
        cfs = [r[var]['cf'] for r in reps]
        aas = [r[var]['aa'] for r in reps]
        cf_m = statistics.mean(cfs)
        cf_sd = statistics.pstdev(cfs)
        cf_var = statistics.pvariance(cfs)
        scfs = sorted(cfs)
        iqr = quantile(scfs, 0.75) - quantile(scfs, 0.25)
        aa_m = statistics.mean(aas)
        ab_m = statistics.mean(r[var]['ab'] for r in reps)
        lo, hi = M.bootstrap_ci(cfs, random.Random(999))
        wlo, whi = wilson(cov, REPS)
        pass_rep = sum(1 for cf, aa in zip(cfs, aas)
                       if cf >= PASS_CF and aa >= PASS_ACC)
        plo, phi = wilson(pass_rep, REPS)
        ranks = sorted(r[var]['rank_equiv'] for r in reps
                       if r[var]['rank_equiv'] is not None)
        med = ranks[len(ranks) // 2] if ranks else None
        verdict = ('PASS' if cf_m >= PASS_CF and aa_m >= PASS_ACC
                   else 'FAIL')
        eq = sum(r[var]['equiv_pick'] for r in reps)
        print(f"  {var:9s}: coverage {cov}/{REPS}={cov/REPS:.3f} "
              f"Wilson [{wlo:.3f}, {whi:.3f}]; survival "
              f"{cov}/{gen}={cov/gen if gen else 0:.3f}; "
              f"rang medijan {med}; Acc {ab_m:.3f}->{aa_m:.3f} "
              f"CF {cf_m:.3f} CI [{lo:.3f}, {hi:.3f}] {verdict}; "
              f"SD {cf_sd:.3f} var {cf_var:.4f} IQR {iqr:.3f}; "
              f"PASS/pon {pass_rep}/{REPS}={pass_rep/REPS:.3f} "
              f"Wilson [{plo:.3f}, {phi:.3f}]; "
              f"ekviv. {eq}/{REPS}, "
              f"spurious {sum(r[var]['spur_pick'] for r in reps)}/{REPS}; "
              f"evaluacija sr. "
              f"{statistics.mean(r[var]['actual_evals'] for r in reps):.0f}")
        out[var] = {'cf': cf_m, 'aa': aa_m, 'verdict': verdict,
                    'cov': cov, 'gen': gen, 'cfs': cfs,
                    'sd': cf_sd, 'var': cf_var, 'iqr': iqr,
                    'pass_rep': pass_rep, 'eq': eq}
    return out

def crossing(levels, vals, thresh):
    """Linearna interpolacija prvog pada kroz thresh."""
    if vals[0] < thresh:
        return f"<{levels[0]:.2f} (vec ispod na pocetku)"
    for i in range(len(levels) - 1):
        if vals[i] >= thresh and vals[i + 1] < thresh:
            if vals[i] == vals[i + 1]:
                return f"{levels[i]:.2f}"
            frac = (vals[i] - thresh) / (vals[i] - vals[i + 1])
            return f"{levels[i] + frac * (levels[i+1]-levels[i]):.2f}"
    return f">{levels[-1]:.2f} (nema prijelaza u rasponu)"

def main():
    quick = '--quick' in sys.argv
    print(f"Fini CORR sweep 6-8 korak 0.25 (A5 stability), {REPS} "
          f"ponavljanja po k, kriteriji zapisani prije pokretanja"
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
        for var, (exp_cov, exp_cf) in REPLICATION[k].items():
            got = results[k][var]
            ok = (got['cov'] == exp_cov
                  and round(got['cf'], 3) == exp_cf)
            print(f"  Replikacija {var} k={k}: coverage "
                  f"{got['cov']} (ocekivano {exp_cov}), CF "
                  f"{got['cf']:.3f} (ocekivano {exp_cf}) -> "
                  + ("OK" if ok else "ODSTUPANJE"))
            if not ok:
                sys.exit(1)
    if quick:
        return
    print("\nPresuda po kriteriju prije pokretanja:")
    for var in VARIANTS:
        print(f"{var}: " + "; ".join(
            f"k={k} {results[k][var]['verdict']} "
            f"CF {results[k][var]['cf']:.3f} SD {results[k][var]['sd']:.3f} "
            f"PASS/pon {results[k][var]['pass_rep']}/{REPS} survival "
            f"{results[k][var]['cov']}/{results[k][var]['gen']}"
            for k in (8, 16)))
    print("\nPrag, rasprsenje i oblik (CORR6.00..CORR8.00, korak 0.25):")
    explosion = False
    for k in (8, 16):
        cfs = [results[k][vname(p)]['cf'] for p in LEVELS]
        sds = [results[k][vname(p)]['sd'] for p in LEVELS]
        vars_ = [results[k][vname(p)]['var'] for p in LEVELS]
        covs = [results[k][vname(p)]['cov'] / REPS for p in LEVELS]
        eqs = [results[k][vname(p)]['eq'] / REPS for p in LEVELS]
        passr = [results[k][vname(p)]['pass_rep'] / REPS for p in LEVELS]
        verdicts = [results[k][vname(p)]['verdict'] for p in LEVELS]
        drops = [cfs[i] - cfs[i + 1] for i in range(len(LEVELS) - 1)]
        first_fail = next((LEVELS[i] for i, v in enumerate(verdicts)
                           if v == 'FAIL'), None)
        robust = [LEVELS[i] for i, v in enumerate(verdicts)
                  if v == 'PASS']
        peak_i = max(range(len(LEVELS)), key=lambda i: sds[i])
        sd_ratio = sds[peak_i] / sds[0] if sds[0] else float('inf')
        if sds[peak_i] >= 1.5 * sds[0] and peak_i > 0:
            explosion = True
        first_2x = next((LEVELS[i] for i in range(len(LEVELS))
                         if sds[i] >= 2 * sds[0]), None)
        early = (peak_i > 0 and (first_fail is None
                                 or LEVELS[peak_i] < first_fail))
        print(f"k={k}: CF " + " -> ".join(f"{c:.3f}" for c in cfs))
        print(f"  SD " + " -> ".join(f"{c:.3f}" for c in sds)
              + f"; var " + " -> ".join(f"{c:.4f}" for c in vars_))
        print(f"  PASS/pon " + " -> ".join(f"{c:.3f}" for c in passr)
              + f"; ekviv.udio " + " -> ".join(f"{c:.3f}" for c in eqs)
              + f"; coverage " + " -> ".join(f"{c:.3f}" for c in covs))
        print(f"  verdicti {verdicts}; prvi FAIL "
              f"{('CORR%.2f' % first_fail) if first_fail is not None else 'nema u rasponu'}; "
              f"najvisa PASS razina "
              f"{('CORR%.2f' % max(robust)) if robust else 'nema'}")
        print(f"  CORR*_CF80={crossing(LEVELS, cfs, 0.80)}; "
              f"CORR*_eq50={crossing(LEVELS, eqs, 0.50)}; "
              f"CORR*_PASS50={crossing(LEVELS, passr, 0.50)}")
        print(f"  vrh SD na CORR{LEVELS[peak_i]:.2f} SD={sds[peak_i]:.3f} "
              f"({sd_ratio:.2f}x SD na CORR6.00={sds[0]:.3f}); "
              f"prva razina SD>=2x: "
              f"{('CORR%.2f' % first_2x) if first_2x is not None else 'nema'}; "
              f"vrh prije prvog FAIL: {'DA' if early else 'NE'}")
        print(f"  padovi susjednih razina CF: "
              + ", ".join(f"{LEVELS[i]:.2f}->{LEVELS[i+1]:.2f} {d:+.3f}"
                          for i, d in enumerate(drops))
              + f"; max pad {max(drops):.3f}")
        for i in range(len(LEVELS) - 1):
            a = results[k][vname(LEVELS[i])]['cfs']
            b = results[k][vname(LEVELS[i + 1])]['cfs']
            diffs = [x - y for x, y in zip(a, b)]
            lo, hi = M.bootstrap_ci(diffs, random.Random(999))
            print(f"    pad CORR{LEVELS[i]:.2f}->CORR{LEVELS[i+1]:.2f} "
                  f"{statistics.mean(diffs):+.3f} "
                  f"upareni CI [{lo:+.3f}, {hi:+.3f}]")
    robust_both = [p for p in LEVELS
                   if all(results[k][vname(p)]['verdict'] == 'PASS'
                          for k in (8, 16))]
    print(f"\nNajvisa razina PASS na oba k: "
          f"{('CORR%.2f' % max(robust_both)) if robust_both else 'nema'}")
    cond_a = all(results[k]['CORR6.50']['verdict'] == 'PASS'
                 for k in (8, 16))
    cond_b = (any(results[k]['CORR8.00']['verdict'] == 'FAIL'
                  for k in (8, 16))
              or any(results[k]['CORR6.50']['cf']
                     - results[k]['CORR8.00']['cf'] >= 0.10
                     for k in (8, 16)))
    print(f"Hipoteza prijelazne zone: (a) PASS oba k na 6.50: "
          f"{'DA' if cond_a else 'NE'}; (b) FAIL na 8.00 ili pad "
          f"6.50->8.00 >=0.10: {'DA' if cond_b else 'NE'}; "
          f"(c) eksplozija varijance (max SD>=1.5x SD6): "
          f"{'DA' if explosion else 'NE'}")
    print("Hipoteza PODRZANA po kriteriju." if (cond_a and cond_b and explosion)
          else "Hipoteza NIJE PODRZANA u ovom obliku po kriteriju.")

if __name__ == '__main__':
    main()
