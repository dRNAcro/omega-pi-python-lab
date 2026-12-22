#!/usr/bin/env python3
"""
2D karta W x CORR (A5 stability) - STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Copilotov prijedlog nakon presude sinergije
(zajednicki budzet invarijantnosti): mapirati granicu budzeta,
izolinije prolaza f(W,CORR)=const, glatka granica vs dva
neovisna faktora. W ovdje = agree mamaca u drugoj okolini
(60% izvorna B okolina; vise = slabija okolina), CORR =
korupcija uzrocnih znacajki u drugoj okolini (%).

OPERACIONALIZACIJA (zapisana prije pokretanja):
  Identican aparat kao W x CORR faktorski: S-os, Y=A XOR C,
  k=8 BEAM=128, k=16 BEAM=512, mamci 90% trening / 10%
  nakon flipa, n_train=160, 5% suma, n_test=500, ROUNDS=3,
  MDL, R1 pretraga, dedup slot po maski (MDL, stability-env,
  dolazak), m=1, bocni kanal, zavrsna selekcija min
  stability-env. 200 ponavljanja po k, ista arhiva za sve
  celije (uparena usporedba), CRN seed 20261226 (isti bazni
  izvucaji kao faktorski, pa su stare celije replikacije).
  Mreza druge okoline (n=80, sum oznaka 5%):
    agree 60,65,70,75,80,85 (%) x CORR 0,1,2,3,4,6 (%)
    = 36 celija + B60 replikacijsko sidro.
  Korupcija: svaka uzrocna znacajka okrenuta s p u
  promatranju, oznaka iz pravih vrijednosti.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacije tocne (coverage, CF 3 decimale) za sve celije
  iz faktorskog testa + B60, oba k (20 provjera):
    B60 196/0.990, 197/0.993; CORR0 196/0.990, 197/0.994;
    CORR4 196/0.977, 197/0.975; CORR6 196/0.975, 194/0.897;
    W75 196/0.983, 195/0.932; W75C4 163/0.488, 60/0.156;
    W75C6 129/0.242, 20/0.049; W85 181/0.744, 81/0.192;
    W85C4 74/0.071, 0/0.032; W85C6 67/0.038, 0/0.032.
    Odstupanje = test staje.
  PASS po celiji: CF>=0.80 i Acc_after>=0.85.
  GLATKA GRANICA (jedan budzet) ako na oba k:
    (a) nula staircase prekrsaja: nijedna PASS celija nema
        lakšu celiju (agree'<=agree, CORR'<=CORR, barem
        jedna stroga) koja je FAIL;
    (b) interpolirani CF=0.80 prag CORR*(agree) ne raste
        s agree (gdje je unutar mreze; cenzurirane tocke
        se prijavljuju kao takve);
    (c) CF monotono ne raste duz svake osi do tolerancije
        0.02 (prekrsaji >0.02 broje se i prijavljuju).
  Ako (a) padne: otoci/neosnovana granica. Ako (a) drzi
  ali (b)/(c) padnu: granica postoji, nije glatka.
  Uz to: CF/coverage/ekviv. karte, bootstrap 95% CI za CF,
  excess interakcija za agree 65/70/75 x CORR 2/4,
  usporedba granice k=8 vs k=16.
Ograda unaprijed: okolinu/mrezu dao dizajner, korupcija
simetricna, epsilon netestiran, beam skup; granica je
operativna za ovaj aparat (beam raste s k).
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
AGREES = [60, 65, 70, 75, 80, 85]
CORRS = [0, 1, 2, 3, 4, 6]
CELLS = [(a, p) for a in AGREES for p in CORRS]
def cell_name(a,p):
    if a==60: return f'CORR{p}'
    return f'W{a}' if p==0 else f'W{a}C{p}'
VARIANTS = ['B60'] + [cell_name(a,p) for a,p in CELLS]
REPLICATION = {
    8: {'B60': (196, 0.990), 'CORR0': (196, 0.990),
        'CORR4': (196, 0.977), 'CORR6': (196, 0.975),
        'W75': (196, 0.983), 'W75C4': (163, 0.488),
        'W75C6': (129, 0.242), 'W85': (181, 0.744),
        'W85C4': (74, 0.071), 'W85C6': (67, 0.038)},
    16: {'B60': (197, 0.993), 'CORR0': (197, 0.994),
         'CORR4': (197, 0.975), 'CORR6': (194, 0.897),
         'W75': (195, 0.932), 'W75C4': (60, 0.156),
         'W75C6': (20, 0.049), 'W85': (81, 0.192),
         'W85C4': (0, 0.032), 'W85C6': (0, 0.032)},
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
        out.append({cell_name(a,p): build(80, a/100,
                    M.LABEL_NOISE, flip=p/100)
                    for a,p in CELLS})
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
                    'cov': cov, 'gen': gen, 'cfs': cfs}
    return out

def main():
    quick = '--quick' in sys.argv
    print(f"2D karta W x CORR (A5 stability), {REPS} "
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
    def cell(k, a, p):
        return results[k][cell_name(a, p)]
    for k in (8, 16):
        print(f"\n=== k={k} CF karta (red agree, stupac CORR) ===")
        print("agree\\CORR " + " ".join(f"{p:>12d}" for p in CORRS))
        for a in AGREES:
            row = []
            for p in CORRS:
                r = cell(k, a, p)
                mark = 'P' if r['verdict'] == 'PASS' else '.'
                row.append(f"{r['cf']:.3f}{mark:>2s}     ")
            print(f"{a:>5d}      " + " ".join(row))
        print(f"--- k={k} coverage karta ---")
        for a in AGREES:
            print(f"{a:>5d}      " + " ".join(
                f"{cell(k,a,p)['cov']:>12d}" for p in CORRS))
        print(f"--- k={k} Acc_after karta ---")
        for a in AGREES:
            print(f"{a:>5d}      " + " ".join(
                f"{cell(k,a,p)['aa']:>12.3f}" for p in CORRS))
    # staircase prekrsaji + monotonost
    print("\nStaircase i monotonost (tolerancija 0.02):")
    smooth = True
    for k in (8, 16):
        viol = []
        for a in AGREES:
            for p in CORRS:
                if cell(k, a, p)['verdict'] != 'PASS':
                    continue
                for a2 in AGREES:
                    for p2 in CORRS:
                        if a2 <= a and p2 <= p and (a2, p2) != (a, p) \
                                and cell(k, a2, p2)['verdict'] != 'PASS':
                            viol.append((a, p, a2, p2))
        mono = []
        for a in AGREES:
            for p1, p2 in zip(CORRS, CORRS[1:]):
                d = cell(k, a, p2)['cf'] - cell(k, a, p1)['cf']
                if d > 0.02:
                    mono.append((f"agree{a} CORR{p1}->{p2}", d))
        for p in CORRS:
            for a1, a2 in zip(AGREES, AGREES[1:]):
                d = cell(k, a2, p)['cf'] - cell(k, a1, p)['cf']
                if d > 0.02:
                    mono.append((f"CORR{p} agree{a1}->{a2}", d))
        print(f"  k={k}: staircase prekrsaja {len(viol)} {viol}; "
              f"monotonost prekrsaja >0.02: {len(mono)} "
              + ", ".join(f"{n} +{d:.3f}" for n, d in mono))
        if viol or mono:
            smooth = False
    # interpolirani pragovi
    def cross(xs, ys, thr=0.80):
        """x gdje y pada kroz thr (linearna interpolacija);
        None ako je y>thr na cijeloj mrezi (desno cenzurirano),
        xs[0] ako je vec ispod na pocetku (lijevo)."""
        if ys[0] < thr:
            return ('<', xs[0])
        for x1, x2, y1, y2 in zip(xs, xs[1:], ys, ys[1:]):
            if y1 >= thr >= y2:
                if y1 == y2:
                    return ('=', x1)
                return ('=', x1 + (x2 - x1) * (y1 - thr) / (y1 - y2))
        return ('>', xs[-1])
    print("\nInterpolirani CF=0.80 prag CORR*(agree):")
    boundary = {}
    for k in (8, 16):
        vals = []
        for a in AGREES:
            ys = [cell(k, a, p)['cf'] for p in CORRS]
            tag, x = cross(CORRS, ys)
            vals.append((a, tag, x))
        boundary[k] = vals
        print(f"  k={k}: " + ", ".join(
            f"agree{a}: {tag}{x:.2f}" for a, tag, x in vals))
        # monotonost necenzuriranih + rubnih vrijednosti
        xs = [x for a, tag, x in vals]
        rises = [(AGREES[i], AGREES[i+1], xs[i+1]-xs[i])
                 for i in range(len(xs)-1) if xs[i+1] > xs[i] + 1e-9]
        print(f"  k={k}: rast granice s agree: {rises}")
        if rises:
            smooth = False
    print("\nInterpolirani CF=0.80 prag agree*(CORR):")
    for k in (8, 16):
        vals = []
        for p in CORRS:
            ys = [cell(k, a, p)['cf'] for a in AGREES]
            tag, x = cross(AGREES, ys)
            vals.append((p, tag, x))
        print(f"  k={k}: " + ", ".join(
            f"CORR{p}: {tag}{x:.1f}" for p, tag, x in vals))
    print("\nPASS celije po k:")
    for k in (8, 16):
        ps = [(a, p) for a in AGREES for p in CORRS
              if cell(k, a, p)['verdict'] == 'PASS']
        print(f"  k={k}: {len(ps)}/36 {ps}")
    print("\nInterakcija excess=(CF[A,0]-CF[A,p])-(CF[60,0]-CF[60,p]):")
    for k in (8, 16):
        for a in (65, 70, 75):
            for p in (2, 4):
                exc = [(x-y)-(u-v) for x, y, u, v in zip(
                    cell(k, a, 0)['cfs'], cell(k, a, p)['cfs'],
                    cell(k, 60, 0)['cfs'], cell(k, 60, p)['cfs'])]
                lo, hi = M.bootstrap_ci(exc, random.Random(999))
                print(f"  k={k} W{a}C{p}: excess "
                      f"{statistics.mean(exc):+.3f} upareni CI "
                      f"[{lo:+.3f}, {hi:+.3f}]")
    print("\nOblik: " + ("GLATKA GRANICA po kriteriju "
          "(nula staircase, granica ne raste, monotonost do 0.02)."
          if smooth else
          "NIJE GLATKA po kriteriju; vidi prekrsaje gore."))

if __name__ == '__main__':
    main()
