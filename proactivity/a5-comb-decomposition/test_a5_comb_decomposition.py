#!/usr/bin/env python3
"""
COMB Decomposition Test (A5 stability) — STVARNO,
PRIJEDLOG, nije kanon. 2026-12-14.

Weak-environment test pokazao je da COMB (n=40, mamci
75%, sum oznaka 15%, korupcija uzrocnih znacajki 10%)
katastrofalno lomi stability (CF 0.083/0.035), ali COMB
mijesa vise slabljenja odjednom, pa ne razdvaja koje je
ubilo signal. Ovaj test razdvaja komponente: svaka sama,
parovi komponenti, trojka pri mamcima 60% i COMB
replikacija. Pitanje: koja komponenta COMB-a lomi
stability, sama ili tek u interakciji.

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
  Varijante druge okoline (mamci 60% prate oznaku, osim
  gdje je navedeno; korupcija = svaka uzrocna znacajka
  okrenuta s danom vjerojatnoscu u promatranju, oznaka
  iz pravih vrijednosti):
    B60      replikacija izvorne okoline B
             (n=80, sum oznaka 5%)
    CORR5    samo korupcija 5%  (n=80, sum 5%)
    CORR10   samo korupcija 10% (n=80, sum 5%)
    NOISE15  samo sum oznaka 15% (n=80)
    NOISE25  samo sum oznaka 25% (n=80)
    N40      samo n=40 (sum 5%)
    N20      samo n=20 (sum 5%)
    C10_S15  korupcija 10% + sum 15% (n=80)
    C10_N40  korupcija 10% + n=40 (sum 5%)
    S15_N40  sum 15% + n=40
    TRIPLE60 korupcija 10% + sum 15% + n=40, mamci 60%
             (dijagnostika: COMB bez slabljenja mamaca;
             razlika TRIPLE60 vs COMB izolira mamce 75%)
    COMB     replikacija: n=40, mamci 75%, sum 15%,
             korupcija 10%
  Sve varijante osim B60 dijele iste bazne uniformne
  izvucaje (common random numbers, seed 20261226, isti
  kao weak-environment test; pragovi agree/noise/flip
  i n se mijenjaju, izvucaji ne). B60 je izvorna okolina
  iz gen_data (seed 20261225) radi replikacije.
  Stability score: (err_A + err_env)/2 + 0.008*velicina,
  err_env na n varijante. Zavrsni izbor tocan uz rezanje
  po donjoj ogradi err_A/2 + 0.008*velicina.
  Mjere po (k, varijanta): coverage, survival, rang
  ekvivalentnog u cistoj tie grupi, Acc before->after,
  CF, ekvivalentan/spurious izbor, stvarne tie/zavrsne
  evaluacije.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacije moraju biti tocne (3 decimale za CF):
    B60:  k=8 coverage 196/200, CF 0.990;
          k=16 coverage 197/200, CF 0.993.
    COMB: k=8 coverage 81/200, CF 0.083;
          k=16 coverage 2/200, CF 0.035.
    Odstupanje bilo koje = greska aparata, test staje.
  PASS po (k, varijanta): CF>=0.80 i Acc_after>=0.85.
  Klasifikacija pojedinacne komponente (CORR5, CORR10,
  NOISE15, NOISE25, N40, N20), svaka razina zasebno:
    FAIL na oba k      -> 'lomna sama'
    FAIL samo na k=16  -> 'djelomicna'
    PASS na oba k      -> 'nije lomna sama' (na toj razini)
    FAIL samo na k=8   -> 'nepravilna' (prijavi kakva je)
  Par (C10_S15, C10_N40, S15_N40) je sinergijski na
  danom k ako FAIL na tom k dok obje sastavne
  komponente na istoj razini PASS na tom k
  (C10_S15: CORR10+NOISE15; C10_N40: CORR10+N40;
  S15_N40: NOISE15+N40). Inace se interakcija opisuje
  deskriptivno iz CF/coverage, bez naknadnog kriterija.
  TRIPLE60 vs COMB deskriptivno izolira doprinos
  mamaca 75% povrh trojke; mamci 75% sami vec su
  testirani (W75 PASS oba k u weak-environment testu).
  Wilson 95% CI za coverage, bootstrap 95% CI za CF.

Ograda unaprijed: sve okoline i dalje dao dizajner;
test mjeri koja servirana degradacija okoline lomi
stability, ne otkriva li sustav okolinu sam. Gramatiku,
pravilo i mamce dao dizajner; beam i dalje skup; tocna
MDL izjednacenja artefakt diskretnog scorea, epsilon
tie-break nije testiran.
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
VARIANTS = ['B60', 'CORR5', 'CORR10', 'NOISE15', 'NOISE25',
            'N40', 'N20', 'C10_S15', 'C10_N40', 'S15_N40',
            'TRIPLE60', 'COMB']
SINGLES = ['CORR5', 'CORR10', 'NOISE15', 'NOISE25', 'N40', 'N20']
PAIRS = {'C10_S15': ('CORR10', 'NOISE15'),
         'C10_N40': ('CORR10', 'N40'),
         'S15_N40': ('NOISE15', 'N40')}
# replikacije: (coverage, CF na 3 decimale) po k
REPLICATION = {
    8: {'B60': (196, 0.990), 'COMB': (81, 0.083)},
    16: {'B60': (197, 0.993), 'COMB': (2, 0.035)},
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
        out.append({
            'CORR5': build(80, 0.60, M.LABEL_NOISE, flip=0.05),
            'CORR10': build(80, 0.60, M.LABEL_NOISE, flip=0.10),
            'NOISE15': build(80, 0.60, 0.15),
            'NOISE25': build(80, 0.60, 0.25),
            'N40': build(40, 0.60, M.LABEL_NOISE),
            'N20': build(20, 0.60, M.LABEL_NOISE),
            'C10_S15': build(80, 0.60, 0.15, flip=0.10),
            'C10_N40': build(40, 0.60, M.LABEL_NOISE, flip=0.10),
            'S15_N40': build(40, 0.60, 0.15),
            'TRIPLE60': build(40, 0.60, 0.15, flip=0.10),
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
        print(f"  {var:8s}: coverage {cov}/{REPS}={cov/REPS:.3f} "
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
    print(f"COMB dekompozicija (A5 stability), {REPS} "
          f"ponavljanja po k, "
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
            f"CF {results[k][var]['cf']:.3f} survival "
            f"{results[k][var]['cov']}/{results[k][var]['gen']}"
            for k in (8, 16)))
    print("\nKlasifikacija pojedinacnih komponenti:")
    for var in SINGLES:
        fails = [k for k in (8, 16)
                 if results[k][var]['verdict'] == 'FAIL']
        if fails == [8, 16]:
            cls = 'lomna sama'
        elif fails == [16]:
            cls = 'djelomicna (pada samo k=16)'
        elif fails == [8]:
            cls = 'nepravilna (pada samo k=8)'
        else:
            cls = 'nije lomna sama'
        print(f"{var}: {cls}")
    print("\nParovi (sinergija = par FAIL dok obje "
          "komponente PASS na istom k):")
    for var, (a, b) in PAIRS.items():
        parts = []
        for k in (8, 16):
            syn = (results[k][var]['verdict'] == 'FAIL'
                   and results[k][a]['verdict'] == 'PASS'
                   and results[k][b]['verdict'] == 'PASS')
            parts.append(f"k={k} {results[k][var]['verdict']} "
                         f"CF {results[k][var]['cf']:.3f} "
                         f"sinergijski={syn}")
        print(f"{var} ({a}+{b}): " + "; ".join(parts))
    print("\nTRIPLE60 vs COMB (doprinos mamaca 75% povrh "
          "trojke, deskriptivno):")
    for k in (8, 16):
        t, c = results[k]['TRIPLE60'], results[k]['COMB']
        print(f"k={k}: TRIPLE60 CF {t['cf']:.3f} coverage "
              f"{t['cov']}/{REPS}; COMB CF {c['cf']:.3f} "
              f"coverage {c['cov']}/{REPS}")

if __name__ == '__main__':
    main()
