#!/usr/bin/env python3
"""
Transfer-retention krivulja jezgre po W uz fiksni najbolji
TQ (A5 stability/Q-gate) - STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Copilotov prijedlog nakon QS survival + ablation
+ TQ kalibracije: W67.5, 70, 72.5, 75, 77.5, 80, 82.5, 85
(CORR=4), za svaki W mjeriti Delta_core(W), TR(W),
Accept(W), QS(W); cilj: tocka pocetka degradacije, brzina
degradacije, tocka funkcionalnog kolapsa. k=8 BEAM=128 /
k=16 BEAM=512, 200 ponavljanja po k, isti CRN seed 20261226
i isti aparat kao srednja celija / ablation.

OPERACIONALIZACIJE ZAKLJUCANE PRIJE POKRETANJA:
  Fiksni najbolji TQ iz TQ kalibracije (cross-fit/vrh
    krivulje na ablation transektu): TQ*=24 (k=8),
    TQ*=96 (k=16; cross-fit polovice dale 128/96, vrh
    in-sample krivulje ~96). TQ se NE rekalibrira po W.
  Gated(W) = K3 jezgra ako Q1<=TQ*, inace K0 fallback
    (ista definicija kao ablation K1, samo drugi prag).
  Delta_core(W) = CF(Gated(W)) - CF(K0), upareno po
    ponavljanju; TR(W) = Delta_core(W)/Delta_core(W67.5).
    Upareni bootstrap 95% CI (10000) za Delta_core i TR.
  Accept(W) = udio Q1<=TQ*, Wilson CI.
  QS(W): Copilot nije definirao; uzima se korigirani
    QSurv iz QS-survival izvjestaja: AUC_W = AUC(-Q1 ->
    ekvivalentan K3 izbor) unutar celije W,
    QS(W) = (AUC_W-0.5)/(AUC_ref-0.5), ref = W67.5.
    Nedefiniran ako u celiji nema ekvivalentnih ili nema
    neekvivalentnih izbora. (QS ovdje nije Jaccard
    stabilnost kvoruma iz testa stabilnosti kroz vrijeme.)
  Osjetljivost (opisno): TR uz TQ=2 i bez gatea (K3-K0).
  Podaci: 7 od 8 celija vec stvarno izvedeno u istom
    aparatu/CRN-u (ablation cache: 67.5/72.5/77.5/82.5/85
    s K0/K3/Q1; srednja celija cache: 70/75 s K3 CF/Q,
    K0 iz ablation cachea istog ponavljanja). Preklapanje
    67.5/72.5/85 medju cacheovima mora biti tocno
    identicno (CF, Q, ekviv) inace stani. W80 NIJE u
    cacheovima: izvodi se stvarno ovdje (isti search_state
    i analyze_pick kao ablation, novi search po
    ponavljanju), cache_w80_k{k}.json.

KRITERIJI (prije pokretanja, po k):
  Pocetak degradacije: prvi W>67.5 s TR(W)<0.90.
  Brzina: nagib linearne prilagodbe TR ~ W (po bodu W i
    po koraku 2.5) + najveci pad TR medju susjednim
    celijama i gdje se dogada.
  Funkcionalni kolaps: prvi W s TR(W)<=0.10 ILI CI
    Delta_core(W) sadrzi 0 (sto nastupi prije; prijaviti
    oba odvojeno).
  Polu-retencija: W gdje TR interpolirano prelazi 0.5.
  Replikacija tocna (odstupanje = stani): generated
    196/197; K3 CF/ekviv W70 0.810/159, W75 0.488/92
    (k=8), 0.414/79, 0.156/26 (k=16); gated TQ=2 srednji
    CF ablation transekta 0.337/0.118; gated TQ* srednji
    CF ablation transekta ~0.442/0.220 (in-sample vrh).

Ograde unaprijed: TQ* kalibriran je na istim
ponavljanjima/celijama (dijelom) pa TR krivulja nije
neovisna potvrda TQ*; K0 fallback dio je definicije;
QS(W) unutar-celije AUC pociva na manjinskoj klasi u
ekstremnim celijama; jedna os CORR=4; okolinu, gramatiku
i mamce dao dizajner; beam raste s k.
"""
import json, os, random, statistics, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ablation-w675-w85')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-q-gate')
import test_a5_ablation_w675_w85 as AB
from test_a5_coverage_scaling import gen_data, wilson
from test_a5_q_gate import BEAMS

REPS = 200
AGREES = [67.5, 70, 72.5, 75, 77.5, 80, 82.5, 85]
TQ = {8: 24, 16: 96}
HERE = os.path.dirname(os.path.abspath(__file__))
ABL = '/home/hatch/workspace/proactivity/a5-ablation-w675-w85'
MID = '/home/hatch/workspace/proactivity/a5-middle-cell'

def name(a):
    a = int(a) if float(a).is_integer() else a
    return f'W{a}C4'
NAMES = [name(a) for a in AGREES]
REF = NAMES[0]

def gen_env_w80(k):
    """Isti bazni izvucaji/CRN kao ablation gen_envs,
    samo W80C4 (agree 0.80, flip 0.04 = CORR4)."""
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
        X, y = [], []
        for a, c, lab, u_spur, u_noise, u_flip in base:
            x = [a, c] + [0] * k
            if u_flip[0] < 0.04:
                x[0] = 1 - x[0]
            if u_flip[1] < 0.04:
                x[1] = 1 - x[1]
            for idx, j in enumerate(spur):
                x[j] = lab if u_spur[idx] < 0.80 else 1 - lab
            yy = 1 - lab if u_noise < AB.M.LABEL_NOISE else lab
            X.append(x); y.append(yy)
        from test_a5_coverage_scaling import masks_of
        lit, ym, full = masks_of(X, y, 2 + k)
        out.append((lit, ym, full, 80))
    return out

def run_rep_w80(args):
    k, rep, d, env = args
    pool, state, generated, evaluated = AB.search_state(d, k, BEAMS[k])
    masks_sorted = sorted(
        ((mask, sz, (mask ^ d['ym']).bit_count() / AB.M.N_TRAIN, mp)
         for mask, (sz, mp) in state.items()),
        key=lambda t: t[2] / 2 + AB.SIZE_PENALTY * t[1])
    base_e = min(pool.values(), key=lambda t: t[0])[1]
    e3, q1, cov = AB.analyze_pick(k, d, state, masks_sorted, env)
    return {'generated': generated, 'K0': AB.metrics(base_e, d),
            'K3': AB.metrics(e3, d), 'Q1': q1, 'coverage': cov}

def load_cells(k):
    """Po ponavljanju: {cell: (k0_cf, k3_cf, q1, equiv)}."""
    abl = json.load(open(f'{ABL}/cache_k{k}.json'))
    mid = json.load(open(f'{MID}/cache_k{k}.json'))
    w80 = json.load(open(f'{HERE}/cache_w80_k{k}.json'))
    # provjera preklapanja cacheova
    for cell in ('W67.5C4', 'W72.5C4', 'W85C4'):
        for i in range(REPS):
            assert mid[i][cell]['cf'] == abl[i][cell]['K3']['cf']
            assert mid[i][cell]['Q'] == abl[i][cell]['Q1']
            assert mid[i][cell]['equiv_pick'] == abl[i][cell]['K3']['equiv']
    gen = sum(r['generated'] for r in abl)
    gen80 = sum(r['generated'] for r in w80)
    assert gen == gen80, (gen, gen80)
    # K0 W80 mora biti identican K0 iz ablationa (isti pool)
    for i in range(REPS):
        assert w80[i]['K0']['cf'] == abl[i][REF]['K0']['cf']
    rows = []
    for i in range(REPS):
        row = {}
        for a, cell in zip(AGREES, NAMES):
            if cell == 'W80C4':
                row[cell] = (w80[i]['K0']['cf'], w80[i]['K3']['cf'],
                             w80[i]['Q1'], w80[i]['K3']['equiv'])
            elif cell in abl[i]:
                c = abl[i][cell]
                row[cell] = (c['K0']['cf'], c['K3']['cf'],
                             c['Q1'], c['K3']['equiv'])
            else:  # W70/W75 iz srednje celije, K0 iz ablationa
                c = mid[i][cell]
                row[cell] = (abl[i][REF]['K0']['cf'], c['cf'],
                             c['Q'], c['equiv_pick'])
        rows.append(row)
    return rows, gen

def auc_neg_q(rows, cell):
    pos = [-r[cell][2] for r in rows if r[cell][3]]
    neg = [-r[cell][2] for r in rows if not r[cell][3]]
    if not pos or not neg:
        return None, len(pos)
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg)), len(pos)

def boot_ratio(num, den, seed=20261218, B=10000):
    num, den = np.array(num, float), np.array(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(B, len(num)))
    with np.errstate(divide='ignore', invalid='ignore'):
        r = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    r = r[np.isfinite(r)]
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))

def interp_cross(xs, ys, level):
    for i in range(len(xs) - 1):
        if (ys[i] - level) * (ys[i + 1] - level) <= 0 and ys[i] != ys[i + 1]:
            return xs[i] + (level - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
    return None

def summarize(rows, k):
    tq = TQ[k]
    stats = {}
    for cell in NAMES:
        gated = [r[cell][1] if r[cell][2] <= tq else r[cell][0] for r in rows]
        gated2 = [r[cell][1] if r[cell][2] <= 2 else r[cell][0] for r in rows]
        k0 = [r[cell][0] for r in rows]
        k3 = [r[cell][1] for r in rows]
        d = [g - b for g, b in zip(gated, k0)]
        accept = sum(1 for r in rows if r[cell][2] <= tq)
        auc, npos = auc_neg_q(rows, cell)
        stats[cell] = {
            'cf_gated': statistics.mean(gated),
            'cf_k0': statistics.mean(k0), 'cf_k3': statistics.mean(k3),
            'equiv': sum(r[cell][3] for r in rows),
            'd_core': statistics.mean(d), 'd': d,
            'd_ci': AB.boot_ci(d),
            'd_tq2': statistics.mean(gated2) - statistics.mean(k0),
            'd_ungated': statistics.mean(k3) - statistics.mean(k0),
            'accept': accept, 'ar': accept / REPS,
            'ar_ci': wilson(accept, REPS),
            'auc': auc, 'npos': npos,
            'q_med': statistics.median(r[cell][2] for r in rows),
        }
    ref_d = stats[REF]['d_core']
    ref_auc = stats[REF]['auc']
    for cell in NAMES:
        s = stats[cell]
        s['tr'] = s['d_core'] / ref_d
        s['tr_ci'] = boot_ratio(s['d'], stats[REF]['d'])
        s['tr_tq2'] = s['d_tq2'] / stats[REF]['d_tq2']
        s['tr_ungated'] = s['d_ungated'] / stats[REF]['d_ungated']
        s['qs'] = ((s['auc'] - 0.5) / (ref_auc - 0.5)
                   if s['auc'] is not None and ref_auc not in (None, 0.5)
                   else None)
    return stats

def verdict(stats):
    trs = [stats[c]['tr'] for c in NAMES]
    onset = next((a for a, c in zip(AGREES[1:], NAMES[1:])
                  if stats[c]['tr'] < 0.90), None)
    collapse_tr = next((a for a, c in zip(AGREES, NAMES)
                        if stats[c]['tr'] <= 0.10), None)
    collapse_ci = next((a for a, c in zip(AGREES[1:], NAMES[1:])
                        if stats[c]['d_ci'][0] <= 0 <= stats[c]['d_ci'][1]),
                       None)
    drops = [(trs[i] - trs[i + 1], AGREES[i], AGREES[i + 1])
             for i in range(len(trs) - 1)]
    slope = float(np.polyfit(AGREES, trs, 1)[0])
    return {'onset_tr90': onset, 'collapse_tr10': collapse_tr,
            'collapse_ci0': collapse_ci,
            'half_tr': interp_cross(AGREES, trs, 0.5),
            'slope_per_W': slope, 'slope_per_step': slope * 2.5,
            'max_drop': max(drops),
            'mono': all(trs[i + 1] <= trs[i] + 0.02
                        for i in range(len(trs) - 1))}

REPL = {8: {'generated': 196, 'W70C4': (0.810, 159), 'W75C4': (0.488, 92),
            'tq2_mean': 0.337, 'tqstar_mean': 0.442},
        16: {'generated': 197, 'W70C4': (0.414, 79), 'W75C4': (0.156, 26),
             'tq2_mean': 0.118, 'tqstar_mean': 0.220}}
ABL_CELLS = ['W67.5C4', 'W72.5C4', 'W77.5C4', 'W82.5C4', 'W85C4']

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') else [8, 16]
    if mode in ('w80', 'all'):
        for k in ks:
            cache = f'{HERE}/cache_w80_k{k}.json'
            reps = json.load(open(cache)) if os.path.exists(cache) else []
            print(f'W80 k={k}: cache {len(reps)}/{REPS}', flush=True)
            if len(reps) < REPS:
                data = gen_data(k)
                envs = gen_env_w80(k)
                args = [(k, rep, data[rep], envs[rep]) for rep in range(REPS)]
                with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                    while len(reps) < REPS:
                        chunk = args[len(reps):len(reps) + 10]
                        reps.extend(p.map(run_rep_w80, chunk))
                        json.dump(reps, open(cache, 'w'))
                        print(f'  W80 napredak k={k}: {len(reps)}/{REPS}',
                              flush=True)
    if mode == 'w80':
        return
    print('Transfer-retention W67.5->W85 CORR4, fiksni TQ* '
          f'{TQ}, {REPS} ponavljanja po k, kriteriji prije pokretanja')
    out = {}
    for k in ks:
        rows, gen = load_cells(k)
        stats = summarize(rows, k)
        exp = REPL[k]
        assert gen == exp['generated'], (gen, exp)
        for cell in ('W70C4', 'W75C4'):
            e_cf, e_eq = exp[cell]
            assert round(stats[cell]['cf_k3'], 3) == e_cf, cell
            assert stats[cell]['equiv'] == e_eq, cell
        tq2_mean = statistics.mean(
            stats[c]['cf_k0'] + stats[c]['d_tq2'] for c in ABL_CELLS)
        tqstar_mean = statistics.mean(
            stats[c]['cf_gated'] for c in ABL_CELLS)
        assert round(tq2_mean, 3) == exp['tq2_mean'], tq2_mean
        assert abs(tqstar_mean - exp['tqstar_mean']) < 0.002, tqstar_mean
        print(f'\n=== k={k} BEAM={BEAMS[k]} TQ*={TQ[k]} '
              f'generated {gen}/{REPS} ===')
        print(f'  Replikacije OK (generated, W70/W75 K3, '
              f'TQ2 mean {tq2_mean:.3f}, TQ* mean {tqstar_mean:.3f})')
        print(f"  {'celija':9s} {'CFgate':>7s} {'CFK0':>6s} {'CFK3':>6s} "
              f"{'dCore':>7s} {'TR':>6s} {'Accept':>13s} {'QS':>6s} "
              f"{'AUC':>6s} {'ekviv':>6s} {'Qmed':>5s}")
        for cell in NAMES:
            s = stats[cell]
            qs = f"{s['qs']:.3f}" if s['qs'] is not None else '  nedef'
            auc = f"{s['auc']:.3f}" if s['auc'] is not None else ' nedef'
            print(f"  {cell:9s} {s['cf_gated']:7.3f} {s['cf_k0']:6.3f} "
                  f"{s['cf_k3']:6.3f} {s['d_core']:+7.3f} {s['tr']:6.3f} "
                  f"{s['accept']:3d}/200 ({s['ar']:.3f}) {qs:>6s} "
                  f"{auc:>6s} {s['equiv']:4d} {s['q_med']:5.0f}")
        for cell in NAMES:
            s = stats[cell]
            print(f"  {cell}: dCore CI[{s['d_ci'][0]:+.3f},{s['d_ci'][1]:+.3f}] "
                  f"TR CI[{s['tr_ci'][0]:.3f},{s['tr_ci'][1]:.3f}] "
                  f"AR Wilson[{s['ar_ci'][0]:.3f},{s['ar_ci'][1]:.3f}] "
                  f"TR(TQ2) {s['tr_tq2']:.3f} TR(bez gatea) "
                  f"{s['tr_ungated']:.3f} npos {s['npos']}")
        v = verdict(stats)
        print(f'  Presuda k={k}: {v}')
        out[k] = {'stats': {c: {kk: vv for kk, vv in s.items() if kk != 'd'}
                            for c, s in stats.items()}, 'verdict': v}
    json.dump(out, open(f'{HERE}/rezultati_transfer_retention.json', 'w'),
              indent=1, default=str)
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    for k in ks:
        print(f"  k={k}: {out[k]['verdict']}")

if __name__ == '__main__':
    main()
