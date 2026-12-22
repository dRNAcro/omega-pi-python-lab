#!/usr/bin/env python3
"""
W x CORR faktorski test (A5 stability) - STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Copilotov prijedlog nakon CORR sweepta: W75/W85 + CORRx;
izvjestaj CORR sweepta predlozio je CORR4/CORR6 oko praga.
Pitanje: slabe li slabljenje okoline (mamci 75/85% umjesto 60%)
i korupcija uzrocnih znacajki (4/6%, ispod praga loma CORR8/10)
stability aditivno ili sinergijski?

OPERACIONALIZACIJA (zapisana prije pokretanja):
  Identican aparat kao CORR sweep: S-os, Y=A XOR C, k=8
  BEAM=128, k=16 BEAM=512, mamci 90% trening / 10% nakon
  flipa, n_train=160, 5% suma, n_test=500, ROUNDS=3, MDL,
  R1 pretraga, dedup slot po maski (MDL, stability-env,
  dolazak), m=1, bocni kanal, zavrsna selekcija min
  stability-env. 200 ponavljanja po k, ista arhiva za sve
  varijante (uparena usporedba), CRN seed 20261226.
  Varijante druge okoline (n=80, sum oznaka 5%):
    agree 60%: CORR0, CORR4, CORR6 (korupcija p=0/4/6%)
    agree 75%: W75, W75C4, W75C6
    agree 85%: W85, W85C4, W85C6
    B60: replikacijsko sidro izvorne okoline (envb).
  Korupcija: svaka uzrocna znacajka okrenuta s p u
  promatranju, oznaka iz pravih vrijednosti.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacije tocne (coverage, CF 3 decimale):
    B60 196/0.990, 197/0.993; W75 196/0.983, 195/0.932;
    W85 181/0.744, 81/0.192; CORR4 196/0.977, 197/0.975;
    CORR6 196/0.975, 194/0.897. Odstupanje = test staje.
  PASS po (k, varijanta): CF>=0.80 i Acc_after>=0.85.
  Interakcija excess(A,p) = (CF[A,0]-CF[A,p])
    - (CF[60,0]-CF[60,p]), upareni bootstrap 95% CI.
  SINERGIJA ako za W75 uz C4 ili C6 excess>=0.10 i donja
    granica CI>0 na barem jednom k (jedina kombinacija
    gdje obje komponente same PASS na oba k).
  ADITIVNO ako su svi |excess| za W75C4/W75C6 <0.05 oba k.
  Inace medjuoblik. W85 vec FAIL sam; W85Cx mjeri dubinu
    pada (podni efekt moguc), ne sinergiju.
Ograda unaprijed: okolinu/razine dao dizajner, korupcija
simetricna, epsilon netestiran, beam skup.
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
CELLS = [(60,0),(60,4),(60,6),(75,0),(75,4),(75,6),
         (85,0),(85,4),(85,6)]
def cell_name(a,p):
    if a==60: return f'CORR{p}'
    return f'W{a}' if p==0 else f'W{a}C{p}'
VARIANTS = ['B60'] + [cell_name(a,p) for a,p in CELLS]
REPLICATION = {
    8: {'B60': (196, 0.990), 'W75': (196, 0.983),
        'W85': (181, 0.744), 'CORR4': (196, 0.977),
        'CORR6': (196, 0.975)},
    16: {'B60': (197, 0.993), 'W75': (195, 0.932),
         'W85': (81, 0.192), 'CORR4': (197, 0.975),
         'CORR6': (194, 0.897)},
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
    print(f"W x CORR faktorski (A5 stability), {REPS} "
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
    print("\nFaktorska tablica CF (red agree, stupac CORR):")
    for k in (8,16):
        for a in (60,75,85):
            row=[]
            for p in (0,4,6):
                v=cell_name(a,p)
                row.append(f"{v} {results[k][v]['cf']:.3f} "
                           f"{results[k][v]['verdict']} "
                           f"cov{results[k][v]['cov']}")
            print(f"  k={k} agree{a}: " + " | ".join(row))
    print("\nInterakcija: visak pada excess = "
          "(CF[A,0]-CF[A,p])-(CF[60,0]-CF[60,p])")
    synergy=False; additive=True
    for k in (8,16):
        base=[x-y for x,y in zip(results[k]['CORR0']['cfs'],
                                 results[k]['CORR0']['cfs'])]
        for a in (75,85):
            for p in (4,6):
                cfsA0=results[k][cell_name(a,0)]['cfs']
                cfsAp=results[k][cell_name(a,p)]['cfs']
                cfs60=results[k]['CORR0']['cfs']
                cfs6p=results[k][cell_name(60,p)]['cfs']
                exc=[(x-y)-(u-v) for x,y,u,v in
                     zip(cfsA0,cfsAp,cfs60,cfs6p)]
                lo,hi=M.bootstrap_ci(exc, random.Random(999))
                m=statistics.mean(exc)
                print(f"  k={k} W{a}C{p}: excess {m:+.3f} "
                      f"upareni CI [{lo:+.3f}, {hi:+.3f}]")
                if a==75:
                    if m>=0.10 and lo>0: synergy=True
                    if abs(m)>=0.05: additive=False
    if synergy:
        print("Oblik: SINERGIJA po kriteriju (W75 excess>=0.10, CI>0).")
    elif additive:
        print("Oblik: ADITIVNO po kriteriju (svi |W75 excess|<0.05).")
    else:
        print("Oblik: MEDJUOBLIK po kriteriju; opisati kakav jest.")

if __name__ == '__main__':
    main()
