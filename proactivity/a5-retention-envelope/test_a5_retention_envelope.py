#!/usr/bin/env python3
"""
Retention envelope: gusti W transekt + zakon degradacije
(A5 stability/Q-gate) - STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Copilotov prijedlog nakon transfer-retention
presude: guste tocke W68,70,72,74,76,78,80,82,84 (CORR=4),
fit TR(W) linearni pad nasuprot eksponencijalnom padu;
pitanje: koji je zakon degradacije? k=8 BEAM=128 /
k=16 BEAM=512, 200 ponavljanja po k, isti CRN seed
20261226 i isti aparat kao srednja celija/ablation/
transfer-retention.

OPERACIONALIZACIJE ZAKLJUCANE PRIJE POKRETANJA:
  TR(W) = Delta_core(W)/Delta_core(W67.5), Delta_core =
    CF(gated TQ*) - CF(K0), TQ*=24 (k=8) / 96 (k=16),
    fiksni iz TQ kalibracije, bez rekalibracije (isto kao
    transfer-retention). Referenca W67.5 zadrzana radi
    usporedivosti; fit je na gustim tockama W68..84.
  Podaci: W70 iz srednja-celija cachea, W80 iz
    transfer-retention cachea, referenca/K0 iz ablation
    cachea (isti CRN/aparat; K0 identican po ponavljanju
    jer pool ne ovisi o okolini). Nove celije
    W68/72/74/76/78/82/84 izvode se STVARNO ovdje:
    jedan search po ponavljanju, analyze_pick po celiji,
    cache_dense_k{k}.json (resume).
  Replikacija (odstupanje = stani): generated 196/197;
    K3 W70 CF/ekviv 0.810/159, 0.414/79; K3 W80 CF
    0.240/35 ekviv (k=8, iz transfer-retention tablice
    gated 0.240 je uz accept .305 pa K3 se provjerava
    preko cachea: equiv 35), k=16 equiv 3; K0 CF
    identican medju cacheovima po ponavljanju.

MODELI (fit na 9 gustih tocaka, x=W-68):
  Linearni:      TR = a + b*x            (2 parametra)
  Eksponencijalni: TR = A*exp(-x/tau)    (2 parametra,
                   nelinearni LS, tau>0)
  Usporedba: SSE/RMSE/R2, AIC = n*ln(SSE/n)+2p (isti p,
    pa je Delta_AIC = n*ln(SSE_lin/SSE_exp); pozitivan
    znaci eksponencijalni bolji), upareni bootstrap
    preko ponavljanja (10000): refit oba modela na
    bootstrap TR krivulji, CI za Delta_RMSE i
    P(eksponencijalni bolji).
KRITERIJ ODLUKE (prije pokretanja, po k):
  |Delta_AIC| < 2: neodluceno; 2..6: umjerena potpora
  boljem modelu; > 6: jaka potpora. Zakon se proglasava
  samo uz |Delta_AIC|>6 I bootstrap P(bolji)>0.95.
  Karakteristicna duljina: tau i polu-zivot tau*ln2
  (eksponencijalni); nula-prijelaz W0=68-a/b (linearni);
  polu-retencija iz oba fita i interpolirano iz podataka.
OSJETLJIVOSTI (opisno, ne mijenjaju presudu):
  fit bez podnih tocaka (TR<=0.10), fit na TR bez gatea,
  tezinski fit (1/SE_TR^2 iz bootstrapa), log-linearni
  fit na pozitivnim TR.

Ograde unaprijed: TQ* kalibriran na istim ponavljanjima/
dijelom istim celijama; 9 tocaka, modeli s 2 parametra
tesko se razdvajaju na kratkom intervalu; pod TR~0
favorizira eksponencijalni oblik mehanicki (ne moze
ispod nule) - zato osjetljivost bez poda; jedna os
CORR=4; okolinu/gramatiku/mamce dao dizajner; beam
raste s k.
"""
import json, math, os, random, statistics, sys
import numpy as np
from multiprocessing import Pool
from scipy.optimize import curve_fit
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ablation-w675-w85')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-q-gate')
import test_a5_ablation_w675_w85 as AB
from test_a5_coverage_scaling import gen_data, masks_of, wilson
from test_a5_q_gate import BEAMS

REPS = 200
DENSE = [68, 70, 72, 74, 76, 78, 80, 82, 84]
NEW = [68, 72, 74, 76, 78, 82, 84]
TQ = {8: 24, 16: 96}
HERE = os.path.dirname(os.path.abspath(__file__))
ABL = '/home/hatch/workspace/proactivity/a5-ablation-w675-w85'
MID = '/home/hatch/workspace/proactivity/a5-middle-cell'
TRD = '/home/hatch/workspace/proactivity/a5-transfer-retention'

def name(a):
    return f'W{a}C4'

def gen_envs_dense(k):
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
                yy = 1 - lab if u_noise < AB.M.LABEL_NOISE else lab
                X.append(x); y.append(yy)
            lit, ym, full = masks_of(X, y, 2 + k)
            return (lit, ym, full, 80)
        out.append({name(a): build(a / 100) for a in NEW})
    return out

def run_rep(args):
    k, rep, d, envs = args
    pool, state, generated, evaluated = AB.search_state(d, k, BEAMS[k])
    masks_sorted = sorted(
        ((mask, sz, (mask ^ d['ym']).bit_count() / AB.M.N_TRAIN, mp)
         for mask, (sz, mp) in state.items()),
        key=lambda t: t[2] / 2 + AB.SIZE_PENALTY * t[1])
    base_e = min(pool.values(), key=lambda t: t[0])[1]
    res = {'generated': generated, 'K0': AB.metrics(base_e, d)}
    for a in NEW:
        e3, q1, cov = AB.analyze_pick(k, d, state, masks_sorted, envs[name(a)])
        res[name(a)] = {'K3': AB.metrics(e3, d), 'Q1': q1, 'coverage': cov}
    return res

def load_rows(k):
    """Po ponavljanju: dict cell->(k0_cf,k3_cf,q1,equiv)
    za REF W67.5 + DENSE."""
    abl = json.load(open(f'{ABL}/cache_k{k}.json'))
    mid = json.load(open(f'{MID}/cache_k{k}.json'))
    w80 = json.load(open(f'{TRD}/cache_w80_k{k}.json'))
    dense = json.load(open(f'{HERE}/cache_dense_k{k}.json'))
    gen = sum(r['generated'] for r in abl)
    assert sum(r['generated'] for r in dense) == gen
    assert sum(r['generated'] for r in w80) == gen
    rows = []
    for i in range(REPS):
        k0 = abl[i]['W67.5C4']['K0']['cf']
        assert dense[i]['K0']['cf'] == k0
        assert w80[i]['K0']['cf'] == k0
        row = {'W67.5C4': (k0, abl[i]['W67.5C4']['K3']['cf'],
                           abl[i]['W67.5C4']['Q1'],
                           abl[i]['W67.5C4']['K3']['equiv'])}
        for a in DENSE:
            cell = name(a)
            if a in NEW:
                c = dense[i][cell]
                row[cell] = (k0, c['K3']['cf'], c['Q1'], c['K3']['equiv'])
            elif a == 70:
                c = mid[i][cell]
                row[cell] = (k0, c['cf'], c['Q'], c['equiv_pick'])
            else:  # 80
                c = w80[i]
                row[cell] = (k0, c['K3']['cf'], c['Q1'], c['K3']['equiv'])
        rows.append(row)
    return rows, gen

def deltas(rows, k, gated=True):
    """Delta_core po ponavljanju za REF + DENSE."""
    tq = TQ[k]
    out = {}
    for cell in ['W67.5C4'] + [name(a) for a in DENSE]:
        ds = []
        for r in rows:
            k0, k3, q, _ = r[cell]
            pick = k3 if (q <= tq or not gated) else k0
            ds.append(pick - k0)
        out[cell] = np.array(ds)
    return out

def fit_models(xs, ys, w=None):
    xs, ys = np.array(xs, float), np.array(ys, float)
    sw = np.sqrt(w) if w is not None else np.ones_like(xs)
    # linearni
    b, a = np.polyfit(xs, ys, 1, w=sw)
    pred_l = a + b * xs
    sse_l = float(np.sum((ys - pred_l) ** 2))
    # eksponencijalni
    def expo(x, A, tau):
        return A * np.exp(-x / tau)
    try:
        (A, tau), _ = curve_fit(expo, xs, ys, p0=[max(ys[0], 0.1), 5.0],
                                bounds=([0, 0.1], [5, 200]),
                                sigma=1 / sw, maxfev=20000)
        pred_e = expo(xs, A, tau)
        sse_e = float(np.sum((ys - pred_e) ** 2))
    except Exception:
        A, tau, pred_e, sse_e = float('nan'), float('nan'), pred_l, float('inf')
    n = len(xs)
    sst = float(np.sum((ys - ys.mean()) ** 2))
    return {
        'lin': {'a': float(a), 'b': float(b), 'sse': sse_l,
                'rmse': math.sqrt(sse_l / n), 'r2': 1 - sse_l / sst,
                'pred': pred_l.tolist(),
                'w_zero': float(68 - a / b) if b != 0 else None,
                'w_half': float(68 + (0.5 - a) / b) if b != 0 else None},
        'exp': {'A': float(A), 'tau': float(tau), 'sse': sse_e,
                'rmse': math.sqrt(sse_e / n), 'r2': 1 - sse_e / sst,
                'pred': pred_e.tolist(),
                'half_life': float(tau * math.log(2)),
                'w_half': float(68 + tau * math.log(A / 0.5)) if A > 0 else None},
        'delta_aic': float(n * math.log(sse_l / sse_e)) if sse_e > 0 else None,
        'n': n,
    }

def interp_cross(xs, ys, level):
    for i in range(len(xs) - 1):
        if (ys[i] - level) * (ys[i + 1] - level) <= 0 and ys[i] != ys[i + 1]:
            return xs[i] + (level - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
    return None

def boot_fits(dmap, seed=20261219, B=10000):
    """Bootstrap preko ponavljanja: TR krivulja + refit."""
    ref = dmap['W67.5C4']
    mat = np.array([dmap[name(a)] for a in DENSE])  # 9 x 200
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, REPS, size=(B, REPS))
    tr_boot = mat[:, idx].mean(axis=2) / ref[idx].mean(axis=1)  # 9 x B
    xs = np.array([a - 68 for a in DENSE], float)
    d_rmse, taus, bs = [], [], []
    for j in range(B):
        ys = tr_boot[:, j]
        if not np.all(np.isfinite(ys)):
            continue
        f = fit_models(xs, ys)
        d_rmse.append(f['lin']['rmse'] - f['exp']['rmse'])
        taus.append(f['exp']['tau']); bs.append(f['lin']['b'])
    d_rmse = np.array(d_rmse)
    return {
        'tr_se': tr_boot.std(axis=1).tolist(),
        'tr_ci': [[float(np.percentile(tr_boot[i], 2.5)),
                   float(np.percentile(tr_boot[i], 97.5))]
                  for i in range(len(DENSE))],
        'd_rmse_ci': [float(np.percentile(d_rmse, 2.5)),
                      float(np.percentile(d_rmse, 97.5))],
        'p_exp_better': float(np.mean(d_rmse > 0)),
        'tau_ci': [float(np.percentile(taus, 2.5)),
                   float(np.percentile(taus, 97.5))],
        'b_ci': [float(np.percentile(bs, 2.5)),
                 float(np.percentile(bs, 97.5))],
        'B_used': int(len(d_rmse)),
    }

REPL = {8: {'generated': 196, 'W70': (0.810, 159), 'W80equiv': 35},
        16: {'generated': 197, 'W70': (0.414, 79), 'W80equiv': 3}}

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') else [8, 16]
    if mode in ('dense', 'all'):
        for k in ks:
            cache = f'{HERE}/cache_dense_k{k}.json'
            reps = json.load(open(cache)) if os.path.exists(cache) else []
            print(f'Dense k={k}: cache {len(reps)}/{REPS}', flush=True)
            if len(reps) < REPS:
                data = gen_data(k)
                envs = gen_envs_dense(k)
                args = [(k, rep, data[rep], envs[rep]) for rep in range(REPS)]
                with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                    while len(reps) < REPS:
                        chunk = args[len(reps):len(reps) + 10]
                        reps.extend(p.map(run_rep, chunk))
                        json.dump(reps, open(cache, 'w'))
                        print(f'  Dense napredak k={k}: {len(reps)}/{REPS}',
                              flush=True)
    if mode == 'dense':
        return
    print('Retention envelope W68..84 korak 2, CORR4, fiksni TQ* '
          f'{TQ}, {REPS} ponavljanja po k, kriteriji prije pokretanja')
    out = {}
    for k in ks:
        rows, gen = load_rows(k)
        exp = REPL[k]
        assert gen == exp['generated'], (gen, exp)
        cf70 = statistics.mean(r['W70C4'][1] for r in rows)
        eq70 = sum(r['W70C4'][3] for r in rows)
        eq80 = sum(r['W80C4'][3] for r in rows)
        assert round(cf70, 3) == exp['W70'][0] and eq70 == exp['W70'][1]
        assert eq80 == exp['W80equiv'], eq80
        dmap = deltas(rows, k, gated=True)
        dmap_u = deltas(rows, k, gated=False)
        ref = dmap['W67.5C4'].mean()
        ref_u = dmap_u['W67.5C4'].mean()
        tr = [dmap[name(a)].mean() / ref for a in DENSE]
        tr_u = [dmap_u[name(a)].mean() / ref_u for a in DENSE]
        xs = [a - 68 for a in DENSE]
        boot = boot_fits(dmap)
        fit = fit_models(xs, tr)
        # osjetljivosti
        keep = [i for i, v in enumerate(tr) if v > 0.10]
        fit_nofloor = fit_models([xs[i] for i in keep], [tr[i] for i in keep])
        fit_ungated = fit_models(xs, tr_u)
        w = [1 / max(se, 1e-6) ** 2 for se in boot['tr_se']]
        fit_w = fit_models(xs, tr, w=w)
        pos = [(x, v) for x, v in zip(xs, tr) if v > 0]
        lb, la = np.polyfit([p[0] for p in pos],
                            [math.log(p[1]) for p in pos], 1)
        accept = [sum(1 for r in rows if r[name(a)][2] <= TQ[k]) for a in DENSE]
        equiv = [sum(r[name(a)][3] for r in rows) for a in DENSE]
        cf_g = [statistics.mean(r[name(a)][1] if r[name(a)][2] <= TQ[k]
                                else r[name(a)][0] for r in rows)
                for a in DENSE]
        print(f'\n=== k={k} BEAM={BEAMS[k]} TQ*={TQ[k]} generated {gen}/{REPS} ===')
        print(f'  Replikacije OK (generated, W70 K3 {cf70:.3f}/{eq70}, '
              f'W80 ekviv {eq80}, K0 identican)')
        print(f"  {'W':>4s} {'CFgate':>7s} {'dCore':>7s} {'TR':>6s} "
              f"{'TR CI':>17s} {'predLin':>8s} {'predExp':>8s} "
              f"{'Accept':>7s} {'ekviv':>6s}")
        for i, a in enumerate(DENSE):
            print(f"  {a:4d} {cf_g[i]:7.3f} {dmap[name(a)].mean():+7.3f} "
                  f"{tr[i]:6.3f} [{boot['tr_ci'][i][0]:.3f},{boot['tr_ci'][i][1]:.3f}] "
                  f"{fit['lin']['pred'][i]:8.3f} {fit['exp']['pred'][i]:8.3f} "
                  f"{accept[i]:4d}/200 {equiv[i]:4d}")
        print(f"  Linearni: a={fit['lin']['a']:.3f} b={fit['lin']['b']:.4f}/bod "
              f"RMSE={fit['lin']['rmse']:.4f} R2={fit['lin']['r2']:.4f} "
              f"W0={fit['lin']['w_zero']:.1f} W_half={fit['lin']['w_half']:.1f} "
              f"b CI[{boot['b_ci'][0]:.4f},{boot['b_ci'][1]:.4f}]")
        print(f"  Eksponencijalni: A={fit['exp']['A']:.3f} tau={fit['exp']['tau']:.2f} "
              f"CI[{boot['tau_ci'][0]:.2f},{boot['tau_ci'][1]:.2f}] "
              f"polu-zivot={fit['exp']['half_life']:.2f} "
              f"RMSE={fit['exp']['rmse']:.4f} R2={fit['exp']['r2']:.4f} "
              f"W_half={fit['exp']['w_half']:.1f}")
        print(f"  Delta_AIC(lin-exp)={fit['delta_aic']:+.2f} "
              f"(>0 exp bolji) dRMSE CI[{boot['d_rmse_ci'][0]:+.4f},"
              f"{boot['d_rmse_ci'][1]:+.4f}] P(exp bolji)={boot['p_exp_better']:.3f}")
        print(f"  Polu-retencija interpolirano W={interp_cross(DENSE, tr, 0.5):.2f}; "
              f"TR bez gatea: {'/'.join(f'{v:.3f}' for v in tr_u)}")
        for label, f in [('bez poda TR>0.10', fit_nofloor),
                         ('bez gatea', fit_ungated), ('tezinski', fit_w)]:
            print(f"  Osjetljivost {label}: n={f['n']} "
                  f"RMSE lin={f['lin']['rmse']:.4f} exp={f['exp']['rmse']:.4f} "
                  f"Delta_AIC={f['delta_aic']:+.2f} tau={f['exp']['tau']:.2f} "
                  f"b={f['lin']['b']:.4f}")
        print(f"  Log-linearni (pozitivni TR, n={len(pos)}): "
              f"tau={-1/lb:.2f} A={math.exp(la):.3f}")
        # POST-HOC opisno (nije u kriteriju): logisticna
        # sigmoidna krivulja, 3 parametra, AIC kaznjava +2.
        def logi(w, L, w50, sc):
            return L / (1 + np.exp((w - w50) / sc))
        (L, w50, sc), _ = curve_fit(logi, np.array(DENSE, float),
                                    np.array(tr), p0=[1, 74, 3],
                                    bounds=([0, 60, 0.1], [2, 90, 20]))
        sse_log = float(np.sum((np.array(tr) -
                                logi(np.array(DENSE, float), L, w50, sc)) ** 2))
        logistic = {'L': float(L), 'W50': float(w50), 's': float(sc),
                    'rmse': math.sqrt(sse_log / 9),
                    'aic': 9 * math.log(sse_log / 9) + 6}
        print(f"  POST-HOC logisticka: L={L:.3f} W50={w50:.2f} "
              f"s={sc:.2f} RMSE={logistic['rmse']:.4f} "
              f"AIC={logistic['aic']:.2f} (lin "
              f"{9*math.log(fit['lin']['sse']/9)+4:.2f}, exp "
              f"{9*math.log(fit['exp']['sse']/9)+4:.2f})")
        out[k] = {'W': DENSE, 'tr': tr, 'tr_ungated': tr_u,
                  'd_core': [float(dmap[name(a)].mean()) for a in DENSE],
                  'cf_gated': cf_g, 'accept': accept, 'equiv': equiv,
                  'fit': fit, 'boot': boot,
                  'fit_nofloor': fit_nofloor, 'fit_ungated': fit_ungated,
                  'fit_weighted': fit_w,
                  'half_interp': interp_cross(DENSE, tr, 0.5),
                  'logistic_posthoc': logistic}
    json.dump(out, open(f'{HERE}/rezultati_retention_envelope.json', 'w'),
              indent=1, default=str)
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    for k in ks:
        f, b = out[k]['fit'], out[k]['boot']
        da = f['delta_aic']
        strength = ('neodluceno' if abs(da) < 2 else
                    'umjerena' if abs(da) <= 6 else 'jaka')
        better = 'eksponencijalni' if da > 0 else 'linearni'
        law = (abs(da) > 6 and
               (b['p_exp_better'] > 0.95 if da > 0
                else b['p_exp_better'] < 0.05))
        print(f"  k={k}: Delta_AIC={da:+.2f} ({strength} potpora: {better}), "
              f"P(exp bolji)={b['p_exp_better']:.3f}, "
              f"zakon proglasen={law}, tau={f['exp']['tau']:.2f}, "
              f"b={f['lin']['b']:.4f}")

if __name__ == '__main__':
    main()
