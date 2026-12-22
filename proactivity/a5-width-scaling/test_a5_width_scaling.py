#!/usr/bin/env python3
"""
Skaliranje prijelazne sirine Width(k) (A5 stability) -
STVARNO, PRIJEDLOG, nije kanon. 2026-12-15.
Copilotov prijedlog nakon retention-envelope presude
(post-hoc logisticka sirina s=2.72 identicna za k=8 i
k=16): provjeriti k=4,8,16,32 (k32 ako postoji),
procijeniti W90/W50/W10 (W pri 90/50/10% retencije) i
Width = W10 - W90 (Copilot je pisao W90-W10; predznak
je ispravljen jer retencija pada s W, pa je W90 < W10
i sirina je pozitivna razlika W10-W90). Pitanje: je li
Width(k) priblizno konstanta ili funkcija k?
200 ponavljanja po k, CORR=4, isti aparat/CRN kao
srednja celija/ablation/retention-envelope.

OPERACIONALIZACIJE ZAKLJUCANE PRIJE POKRETANJA:
  Beam po k prati CF(K) skaliranje: {4:32, 8:128,
    16:512, 32:512 capiran} (k32 cap zbog cijene, kao
    u CF(K) testu; beam je konfounder, raste s k).
  Primarna retencija je NEGATED (bez Q-gatea), da
    TQ* kalibracija po k ne konfundira sirinu:
    Delta_core(W) = CF(K3,W) - CF(K0),
    TR(W) = Delta_core(W)/Delta_core(W60).
    Referenca W60 je plato (k=8: Delta 0.818 naspram
    0.831 na W50; k=16: 0.922 naspram 0.941), za
    razliku od ranije reference W67.5 koja je za
    veci k vec u prijelazu. K0 = MDL izbor iz poola,
    K3 = stability argmin u drugoj okolini (kao
    ablation). Envelope je pokazao gated/negated TR
    gotovo identicne u prijelazu.
  Wp = linearna interpolacija TR krivulje (sredine po
    celijama) na razini p; Width = W10 - W90.
    Bootstrap preko ponavljanja (10000, po k
    neovisno; ponavljanja nisu uparena medu k):
    CI za W90/W50/W10/Width i udio bootstrapa u
    kojem su prijelazi unutar mreze.
  Sekundarno: logisticki fit TR=L/(1+exp((W-W50log)/s))
    na tockama mreze, s(k) + bootstrap CI (2000).
  Podaci: k=4 i k=32 izvode se STVARNO ovdje na
    mrezi W60..92 korak 2 (17 celija, jedan search
    po ponavljanju, cache_width_k{k}.json, resume).
    k=8/k=16 sastavljaju se iz postojecih cacheova
    istog CRN-a/aparata (srednja celija + dense
    envelope + ablation + W80): W50,60,62.5,65,67.5,
    68,70,72,72.5,74,75,76,77.5,78,80,82,82.5,84,85;
    preklapanja celija i K0 programski se provjeravaju
    identicnima po ponavljanju (odstupanje = stani).
  Tehnicka napomena: izvorni is_equiv ima lit=[0]*18
    i puca za varijable >=18 (k=32); ovdje se koristi
    dinamicka verzija iz CF(K) testa (ista logika,
    identicni rezultati za k<=16), monkeypatch na
    AB.is_equiv prije searcha.

KRITERIJI (prije pokretanja):
  Replikacija tocna (odstupanje = stani): generated
    k4=188, k8=196, k16=197, k32=0 (CF(K) test);
    k8/k16 K3 W70 CF/ekviv 0.810/159 i 0.414/79.
  Sirina MJERLJIVA za k ako: generated>=100/200 I
    Delta_core(W60)>0.10 s bootstrap CI iznad 0 I
    TR presijeca 0.90 i 0.10 unutar opazene mreze.
    Inace sirina nije definirana za taj k (npr. zid
    generacije) i ne ulazi u presudu o konstanti,
    ali ogranicava tvrdnju.
  KONSTANTNA sirina podrzana ako je raspon
    max-min Width medu mjerljivim k <= 2.0 boda
    (jedan korak mreze). ODBACENA ako je raspon
    > 4.0 i bootstrap P(raspon>2)>0.95. Inace
    NEODLUCENO. Trend Width prema log2(k) opisno.
Ograde unaprijed: beam raste s k (k32 capiran);
referenca W60 i negated TR mijenjaju razinu prema
envelopeu (gated, ref W67.5), pa se s ne mora
poklapati s post-hoc 2.72; mreza k8/k16 neuniformna
iz cachea; jedna os CORR=4; okolinu/gramatiku/mamce
dao dizajner; isti CRN seed kao raniji testovi
(nije svjeza potvrda na novim ponavljanjima).
"""
import json, math, os, random, statistics, sys
from functools import lru_cache
import numpy as np
from multiprocessing import Pool
from scipy.optimize import curve_fit
for _p in ('a5-ablation-w675-w85', 'a5-coverage-scaling',
           'a5-cf-multi', 'a5-adversarial', 'a5-q-gate',
           'a5-retention'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_ablation_w675_w85 as AB
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of
from test_a5_coverage_scaling import gen_data, masks_of

@lru_cache(maxsize=None)
def is_equiv_dyn(e):
    """Dinamicka verzija is_equiv iz CF(K) testa."""
    vs = sorted(vars_of(e) | {0, 1})
    pos = {v: i for i, v in enumerate(vs)}
    n_all = 1 << len(vs)
    full = (1 << n_all) - 1
    lit = [0] * (max(vs) + 1)
    for v in vs:
        block = 1 << pos[v]
        m = ((1 << block) - 1) << block
        shift = 2 * block
        while shift < n_all:
            m |= m << shift
            shift *= 2
        lit[v] = m
    return M.eval_mask(e, lit, full) == (lit[0] ^ lit[1])

AB.is_equiv = is_equiv_dyn

REPS = 200
KS = [4, 8, 16, 32]
BEAMS = {4: 32, 8: 128, 16: 512, 32: 512}
GRID_FRESH = list(range(60, 93, 2))          # k=4,32
GRID_CACHE = [50, 60, 62.5, 65, 67.5, 68, 70, 72, 72.5,
              74, 75, 76, 77.5, 78, 80, 82, 82.5, 84, 85]
REF_W = 60
HERE = os.path.dirname(os.path.abspath(__file__))
GEN_EXPECT = {4: 188, 8: 196, 16: 197, 32: 0}

def name(a):
    a = int(a) if float(a).is_integer() else a
    return f'W{a}C4'

def gen_envs_grid(k):
    """Isti bazni izvucaji/CRN kao ablation gen_envs."""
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
        def build(agree):
            X, y = [], []
            for a, c, lab, u_spur, u_noise, u_flip in base:
                x = [a, c] + [0] * k
                if u_flip[0] < 0.04:
                    x[0] = 1 - x[0]
                if u_flip[1] < 0.04:
                    x[1] = 1 - x[1]
                for idx, j in enumerate(spur):
                    x[j] = lab if u_spur[idx] < agree else 1 - lab
                yy = 1 - lab if u_noise < M.LABEL_NOISE else lab
                X.append(x); y.append(yy)
            lit, ym, full = masks_of(X, y, 2 + k)
            return (lit, ym, full, 80)
        out.append({name(a): build(a / 100) for a in GRID_FRESH})
    return out

def run_rep(args):
    k, rep, d, envs = args
    pool, state, generated, evaluated = AB.search_state(
        d, k, BEAMS[k])
    masks_sorted = sorted(
        ((mask, sz, (mask ^ d['ym']).bit_count() / M.N_TRAIN, mp)
         for mask, (sz, mp) in state.items()),
        key=lambda t: t[2] / 2 + AB.SIZE_PENALTY * t[1])
    base_e = min(pool.values(), key=lambda t: t[0])[1]
    res = {'generated': generated, 'K0': AB.metrics(base_e, d)}
    for a in GRID_FRESH:
        e3, q1, cov = AB.analyze_pick(k, d, state,
                                      masks_sorted, envs[name(a)])
        res[name(a)] = {'K3': AB.metrics(e3, d), 'Q1': q1,
                        'coverage': cov}
    return res

def rows_fresh(k):
    """Po ponavljanju: (generated, k0_cf, {W: (k3_cf, equiv)})."""
    cache = json.load(open(f'{HERE}/cache_width_k{k}.json'))
    assert len(cache) == REPS
    rows = []
    for r in cache:
        rows.append((r['generated'], r['K0']['cf'],
                     {a: (r[name(a)]['K3']['cf'],
                          r[name(a)]['K3']['equiv'])
                      for a in GRID_FRESH}))
    return rows, GRID_FRESH

def rows_cache(k):
    """k=8/16 iz postojecih cacheova; provjera preklapanja."""
    base = '/home/hatch/workspace/proactivity'
    abl = json.load(open(f'{base}/a5-ablation-w675-w85/cache_k{k}.json'))
    mid = json.load(open(f'{base}/a5-middle-cell/cache_k{k}.json'))
    dense = json.load(open(f'{base}/a5-retention-envelope/cache_dense_k{k}.json'))
    w80 = json.load(open(f'{base}/a5-transfer-retention/cache_w80_k{k}.json'))
    rows = []
    for i in range(REPS):
        k0 = abl[i]['W67.5C4']['K0']['cf']
        assert dense[i]['K0']['cf'] == k0
        assert w80[i]['K0']['cf'] == k0
        cells = {}
        def put(a, cf, equiv):
            if a in cells:
                assert cells[a] == (cf, equiv), (k, i, a, cells[a], cf)
            cells[a] = (cf, equiv)
        for cell, c in mid[i].items():
            if cell.startswith('W'):
                put(float(cell[1:-2]), c['cf'], c['equiv_pick'])
        for cell, c in abl[i].items():
            if cell.startswith('W'):
                put(float(cell[1:-2]), c['K3']['cf'], c['K3']['equiv'])
                assert c['K0']['cf'] == k0
        for cell, c in dense[i].items():
            if cell.startswith('W'):
                put(float(cell[1:-2]), c['K3']['cf'], c['K3']['equiv'])
        put(80.0, w80[i]['K3']['cf'], w80[i]['K3']['equiv'])
        assert sorted(cells) == [float(a) for a in GRID_CACHE], sorted(cells)
        rows.append((abl[i]['generated'], k0,
                     {a: cells[float(a)] for a in GRID_CACHE}))
    return rows, GRID_CACHE

def interp_cross(xs, ys, level):
    for i in range(len(xs) - 1):
        if (ys[i] - level) * (ys[i + 1] - level) <= 0 \
                and ys[i] != ys[i + 1]:
            return xs[i] + (level - ys[i]) * \
                (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
    return None

def analyze_k(k, rows, grid):
    gen = sum(r[0] for r in rows)
    assert gen == GEN_EXPECT[k], (k, gen, GEN_EXPECT[k])
    # Delta_core matrica: celije x ponavljanja
    mat = np.array([[r[2][a][0] - r[1] for r in rows]
                    for a in grid])
    ref_i = grid.index(REF_W)
    dmean = mat.mean(axis=1)
    tr = dmean / dmean[ref_i]
    equiv = [sum(r[2][a][1] for r in rows) for a in grid]
    cf_k3 = [statistics.mean(r[2][a][0] for r in rows)
             for a in grid]
    cf_k0 = statistics.mean(r[1] for r in rows)
    # bootstrap
    B = 10000
    rng = np.random.default_rng(20261220 + k)
    idx = rng.integers(0, REPS, size=(B, REPS))
    dboot = mat[:, idx].mean(axis=2)          # celije x B
    ref_boot = dboot[ref_i]
    with np.errstate(divide='ignore', invalid='ignore'):
        tr_boot = dboot / ref_boot
    wp = {p: interp_cross(grid, tr, p) for p in (0.9, 0.5, 0.1)}
    width = (wp[0.1] - wp[0.9]
             if wp[0.1] is not None and wp[0.9] is not None
             else None)
    boot_wp = {0.9: [], 0.5: [], 0.1: []}
    boot_width = []
    for j in range(B):
        if not np.all(np.isfinite(tr_boot[:, j])):
            continue
        c = {p: interp_cross(grid, tr_boot[:, j], p)
             for p in boot_wp}
        for p, v in c.items():
            if v is not None:
                boot_wp[p].append(v)
        if c[0.9] is not None and c[0.1] is not None:
            boot_width.append(c[0.1] - c[0.9])
    def ci(vals):
        if len(vals) < 100:
            return None
        return [float(np.percentile(vals, 2.5)),
                float(np.percentile(vals, 97.5))]
    ref_ci = ci(ref_boot.tolist())
    estimable = bool(gen >= 100 and dmean[ref_i] > 0.10
                     and ref_ci and ref_ci[0] > 0
                     and width is not None)
    # logisticki fit (sekundarno)
    def logi(w, L, w50, sc):
        return L / (1 + np.exp((w - w50) / sc))
    logistic = None
    if estimable:
        xs = np.array(grid, float)
        (L, w50, sc), _ = curve_fit(
            logi, xs, tr, p0=[1, wp[0.5] or 72, 3],
            bounds=([0, 50, 0.1], [2, 100, 20]), maxfev=20000)
        sse = float(np.sum((tr - logi(xs, L, w50, sc)) ** 2))
        s_boot = []
        rng2 = np.random.default_rng(20261230 + k)
        idx2 = rng2.integers(0, REPS, size=(2000, REPS))
        db2 = mat[:, idx2].mean(axis=2)
        trb2 = db2 / db2[ref_i]
        for j in range(2000):
            try:
                (_, _, sc_b), _ = curve_fit(
                    logi, xs, trb2[:, j], p0=[L, w50, sc],
                    bounds=([0, 50, 0.1], [2, 100, 20]),
                    maxfev=5000)
                s_boot.append(sc_b)
            except Exception:
                pass
        logistic = {'L': float(L), 'W50log': float(w50),
                    's': float(sc), 's_ci': ci(s_boot),
                    'rmse': math.sqrt(sse / len(xs)),
                    's_boot_n': len(s_boot)}
    return {
        'k': k, 'beam': BEAMS[k], 'generated': int(gen),
        'grid': grid, 'cf_k0': cf_k0, 'cf_k3': cf_k3,
        'd_core': dmean.tolist(), 'tr': tr.tolist(),
        'equiv': equiv,
        'd_ref': float(dmean[ref_i]), 'd_ref_ci': ref_ci,
        'W90': wp[0.9], 'W50': wp[0.5], 'W10': wp[0.1],
        'W90_ci': ci(boot_wp[0.9]), 'W50_ci': ci(boot_wp[0.5]),
        'W10_ci': ci(boot_wp[0.1]),
        'width': width, 'width_ci': ci(boot_width),
        'width_boot_valid_frac': len(boot_width) / B,
        'boot_width': boot_width,
        'estimable': estimable, 'logistic': logistic,
    }

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') else KS
    if mode in ('run', 'all'):
        for k in ks:
            if k not in (4, 32):
                continue
            cache_path = f'{HERE}/cache_width_k{k}.json'
            reps = (json.load(open(cache_path))
                    if os.path.exists(cache_path) else [])
            print(f'Width k={k} beam={BEAMS[k]}: '
                  f'cache {len(reps)}/{REPS}', flush=True)
            if len(reps) < REPS:
                data = gen_data(k)
                envs = gen_envs_grid(k)
                args = [(k, rep, data[rep], envs[rep])
                        for rep in range(REPS)]
                with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                    while len(reps) < REPS:
                        chunk = args[len(reps):len(reps) + 10]
                        reps.extend(p.map(run_rep, chunk))
                        json.dump(reps, open(cache_path, 'w'))
                        print(f'  napredak k={k}: '
                              f'{len(reps)}/{REPS}', flush=True)
    if mode == 'run':
        return
    print('Skaliranje prijelazne sirine Width(k)=W10-W90, '
          'negated TR ref W60, CORR4, 200 ponavljanja po k, '
          'kriteriji prije pokretanja')
    out = {}
    for k in KS:
        rows, grid = (rows_fresh(k) if k in (4, 32)
                      else rows_cache(k))
        if k in (8, 16):
            cf70 = statistics.mean(r[2][70][0] for r in rows)
            eq70 = sum(r[2][70][1] for r in rows)
            exp = {8: (0.810, 159), 16: (0.414, 79)}[k]
            assert round(cf70, 3) == exp[0] and eq70 == exp[1], \
                (k, cf70, eq70)
        res = analyze_k(k, rows, grid)
        out[k] = res
        print(f"\n=== k={k} BEAM={res['beam']} "
              f"generated {res['generated']}/{REPS} "
              f"CF(K0)={res['cf_k0']:.3f} "
              f"Delta_core(W60)={res['d_ref']:+.3f} "
              f"CI[{res['d_ref_ci'][0]:+.3f},"
              f"{res['d_ref_ci'][1]:+.3f}] ===")
        print(f"  {'W':>5s} {'CF_K3':>6s} {'dCore':>7s} "
              f"{'TR':>6s} {'ekviv':>6s}")
        for i, a in enumerate(grid):
            print(f"  {a:5g} {res['cf_k3'][i]:6.3f} "
                  f"{res['d_core'][i]:+7.3f} "
                  f"{res['tr'][i]:6.3f} {res['equiv'][i]:4d}")
        def fmt(v, c):
            if v is None:
                return 'nedef.'
            s = f'{v:.2f}'
            if c:
                s += f' CI[{c[0]:.2f},{c[1]:.2f}]'
            return s
        print(f"  W90={fmt(res['W90'], res['W90_ci'])} "
              f"W50={fmt(res['W50'], res['W50_ci'])} "
              f"W10={fmt(res['W10'], res['W10_ci'])}")
        print(f"  Width=W10-W90={fmt(res['width'], res['width_ci'])} "
              f"(bootstrap valjan "
              f"{res['width_boot_valid_frac']:.3f}) "
              f"mjerljiva={res['estimable']}")
        if res['logistic']:
            lg = res['logistic']
            print(f"  Logisticki: L={lg['L']:.3f} "
                  f"W50log={lg['W50log']:.2f} s={lg['s']:.2f} "
                  f"CI[{lg['s_ci'][0]:.2f},{lg['s_ci'][1]:.2f}] "
                  f"RMSE={lg['rmse']:.4f}")
    # presuda o konstanti
    est = [k for k in KS if out[k]['estimable']]
    widths = {k: out[k]['width'] for k in est}
    rng_width = (max(widths.values()) - min(widths.values())
                 if len(est) >= 2 else None)
    # bootstrap raspona: neovisni uzorci po k
    p_range_gt2 = None
    if len(est) >= 2:
        rng = np.random.default_rng(20261240)
        B = 10000
        samples = []
        for k in est:
            bw = np.array(out[k]['boot_width'])
            samples.append(bw[rng.integers(0, len(bw), size=B)])
        ranges = np.max(samples, axis=0) - np.min(samples, axis=0)
        p_range_gt2 = float(np.mean(ranges > 2.0))
        range_ci = [float(np.percentile(ranges, 2.5)),
                    float(np.percentile(ranges, 97.5))]
    else:
        range_ci = None
    if rng_width is not None and rng_width <= 2.0:
        verdict = 'KONSTANTNA sirina podrzana (medu mjerljivim k)'
    elif (rng_width is not None and rng_width > 4.0
          and p_range_gt2 is not None and p_range_gt2 > 0.95):
        verdict = 'KONSTANTNA sirina ODBACENA'
    else:
        verdict = 'NEODLUCENO'
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(f"  Mjerljivi k: {est}; sirine: "
          + ', '.join(f'k{k}={widths[k]:.2f}' for k in est))
    print(f"  Raspon sirina={rng_width if rng_width is None else round(rng_width, 2)} "
          f"bootstrap CI={range_ci} P(raspon>2)={p_range_gt2}")
    print(f'  {verdict}')
    for k in KS:
        out[k].pop('boot_width', None)
    json.dump({'per_k': out, 'estimable': est,
               'width_range': rng_width,
               'width_range_ci': range_ci,
               'p_range_gt2': p_range_gt2,
               'verdict': verdict},
              open(f'{HERE}/rezultati_width_scaling.json', 'w'),
              indent=1, default=str)

if __name__ == '__main__':
    main()
