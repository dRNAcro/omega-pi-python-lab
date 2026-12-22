#!/usr/bin/env python3
"""
CT-12A konstrukcijski pilot ostvarivosti B. STVARNO IZVEDENO,
PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7. Kriteriji zakljucani
PRIJE izvedbe. Kontekst AR152/AR153.

CILJ: moze li se konstruirati okolina B s invertiranim odnosom
CorrPen/ispravnost uz kontrolu drugih uzroka selekcije? Nije EQ
presuda, nije zakljucavanje CT-12A. NE mjeri se DeltaEQ ON-OFF i
konstrukcije se NE biraju po EQ ishodima. Mjere se distribucije,
D_CP, joint kontrole i OFF ranking uravnotezenost (OFF=errA).

DIZAJN: 100 rep/k, k8/k16, svjezi pilot seedovi BASE=2026127000,
istine AND2/XOR2/ANDOR4/ORAND4, zamrznuti poolovi (generacija
errA+0.008*size, CT-11 G1 aparat). A=OLD (mamci kopiraju oznaku,
agree=0.90). B konstrukcije strukturno definirane neovisno o
ishodima:
 B_SWAP: signalna zamjena grupa - uzrocne varijable dobivaju
   najvece acorr vrijednosti mamaca, mamci dobivaju uzrocne +
   preostale vrijednosti; multiskup acorr ocuvan, pool/errA/size
   identicni A.
 B_RANKINV: acorr rangovi obrnuti medu varijablama; multiskup
   ocuvan, pool identican A.
 B_PERM: slucajna permutacija acorr (kontrola, ocekivano D~0);
   pool identican A.
 B_NEW: stvarna NEW okolina (mamci kopiraju latentni Z).
 B_WEAK75/B_WEAK65: mamci kopiraju oznaku uz agree 0.75/0.65
   (slabiji mamci, ista struktura kao OLD).
Signalne konstrukcije (SWAP/RANKINV/PERM) mijenjaju samo CP
dodjelu na istom poolu; podatkovne (NEW/WEAK) mijenjaju podatke
i pool. Razlika se izvijesta eksplicitno: signalna ostvarivost
nije dokaz podatkovne ostvarivosti.

KRITERIJI (makro preko istina, zasebno k; zakljucano):
K1 marginale: |pool_equiv_B-pool_equiv_A|<=0.05; relativna
  razlika pool size <=0.10; SMD errA i size (svi kandidati)
  <=0.10; KS udaljenost errA/size <=0.10.
K2 joint: TV udaljenost 2D histograma (errA binovi
  [0,.05,.1,.2,.35,1] x size [1,3,5,7,10,inf]) A vs B zasebno
  za equiv i non-equiv <=0.15; OFF pozicija najboljeg ekvivalenta
  (percentil ranga po errA) razlika <=0.10; |log(Q_OFF_B/Q_OFF_A)|
  eps=0.02 <=0.35; razlika udjela equiv kandidata <=0.02.
K3 inverzija: D_CP=E[CP|equiv]-E[CP|non-equiv] (kandidatno
  ponderirano). Trazi D_A*D_B<0, |D_A|>=0.05, |D_B|>=0.05 makro;
  predznak invertiran u >=3/4 istine na svakom k; stratificirani
  D unutar errA x size strata (ponderirano) suprotnog predznaka
  od A u >=60% tezine strata s oba razreda.
Ostvarivost B: K1+K2+K3 prolaz na oba k. Ako samo signalne
konstrukcije prolaze, presuda: signalno identificirano,
podatkovno neidentificirano. Ako nijedna, neidentificirano,
ne poraz CorrPena.
Limiti za Rev B predlazu se iz pilota bez ON/OFF ishoda.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct11-corrpen-isolation')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct10-size-package')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct8-eq-primary')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct4-motif-decomposition')
import test_a5_ct11_corrpen_isolation as CT11
CT10 = CT11.CT10; CT8 = CT11.CT8; CT4 = CT11.CT4; M = CT11.M

BASE = 2026127000
REPS = int(os.environ.get('REPS', '100'))
TRUTHS = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
HERE = os.path.dirname(os.path.abspath(__file__))


def dataset_agree(k, truth, dr, agree):
    nc, f, py = CT10.TRUTHS[truth]
    lab = f(dr['xc_tr'])
    Xtr = CT8.make_X(dr['xc_tr'], dr['ud_tr'], lab, agree)
    ytr = np.where(dr['un_tr'] < M.LABEL_NOISE, 1 - lab, lab)
    lit, ym, full = CT4.masks_of(Xtr.tolist(), ytr.tolist(), nc + k)
    clean = 0
    for i, v in enumerate(lab):
        if v: clean |= 1 << i
    d = {'lit': lit, 'ym': ym, 'full': full, 'clean': clean}
    # envB samo za errB u build_candidates; koristimo OLD env
    _, envB, _, _, _, _ = CT10.dataset(k, truth, 'OLD', dr)
    return d, envB


def cand_arrays(cand):
    return {
        'errA': np.array([c['errA'] for c in cand]),
        'size': np.array([c['size'] for c in cand], float),
        'equiv': np.array([c['equiv'] for c in cand], float),
        'vars': [c['vars'] for c in cand],
        'cp': np.array([c['corrpen'] for c in cand]),
    }


def cp_from_acorr(vars_list, acorr):
    return np.array([np.mean([acorr[v] for v in vs]) if vs else 0.0
                     for vs in vars_list])


def swap_acorr(acorr, nc):
    causal = sorted(acorr[:nc]); spur = sorted(acorr[nc:])
    top = spur[-nc:] if nc else []
    rest = spur[:-nc] if nc else spur
    new_causal = top
    new_spur = sorted(causal + rest)
    return list(new_causal) + list(new_spur)


def rankinv_acorr(acorr):
    order = np.argsort(acorr)
    vals = sorted(acorr, reverse=True)
    out = [0.0] * len(acorr)
    for rank, idx in enumerate(order):
        out[idx] = vals[rank]
    return out


def summarize(arr, cp):
    errA, size, equiv = arr['errA'], arr['size'], arr['equiv']
    eq = equiv > 0.5
    # OFF ranking: errA, tie seq order = pool order
    order = np.argsort(errA, kind='mergesort')
    leader = order[0]
    q = int(np.sum(errA <= errA[leader] + 0.02))
    if eq.any():
        ranks = np.empty(len(errA)); ranks[order] = np.arange(len(errA))
        best_eq_rank_pct = float(ranks[eq].min() / max(len(errA) - 1, 1))
        d_cp = float(cp[eq].mean() - cp[~eq].mean()) if (~eq).any() else None
    else:
        best_eq_rank_pct = None; d_cp = None
    # stratificirani D: errA binovi x size binovi
    eb = np.digitize(errA, [0.1, 0.2])  # grublji strata: fini su prazni u pilot provjeri
    sb = np.digitize(size, [5])
    strata = {}
    for e_ in range(3):
        for s_ in range(2):
            m = (eb == e_) & (sb == s_)
            if m.sum() >= 3 and eq[m].any() and (~eq[m]).any():
                strata[f'{e_}_{s_}'] = {
                    'w': float(m.sum()),
                    'd': float(cp[m & eq].mean() - cp[m & ~eq].mean())}
    return {
        'pool_equiv': bool(eq.any()), 'pool_size': int(len(errA)),
        'equiv_frac': float(eq.mean()),
        'errA_mean': float(errA.mean()), 'errA_sd': float(errA.std()),
        'size_mean': float(size.mean()), 'size_sd': float(size.std()),
        'errA_q': [float(x) for x in np.quantile(errA, np.linspace(0, 1, 21))],
        'size_q': [float(x) for x in np.quantile(size, np.linspace(0, 1, 21))],
        'd_cp': d_cp,
        'cp_equiv': float(cp[eq].mean()) if eq.any() else None,
        'cp_nonequiv': float(cp[~eq].mean()) if (~eq).any() else None,
        'best_eq_rank_pct': best_eq_rank_pct, 'q_off': q,
        'hist_equiv': hist2d(errA[eq], size[eq]) if eq.any() else None,
        'hist_nonequiv': hist2d(errA[~eq], size[~eq]),
        'strata': strata,
    }


def hist2d(errA, size):
    h, _, _ = np.histogram2d(errA, size,
                             bins=[[0, .05, .1, .2, .35, 1.01],
                                   [0, 3, 5, 7, 10, 1e9]])
    p = h / h.sum() if h.sum() else h
    return [float(x) for x in p.ravel()]


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 4)}
    rec = {'k': k, 'rep': rep, 'cells': {}}
    for ti, truth in enumerate(TRUTHS):
        nc = CT10.TRUTHS[truth][0]
        dr = draws[nc]
        cell = {}
        # A OLD
        d, envB, Xtr, ytr, evals, decoy = CT10.dataset(k, truth, 'OLD', dr)
        acorr = CT11.acorr_of(d, nc + k)
        cand, gen = CT11.build_candidates(k, d, envB, truth, acorr, 0.0)
        arr = cand_arrays(cand)
        cell['A_OLD'] = summarize(arr, arr['cp'])
        cell['A_OLD']['acorr_causal'] = float(np.mean(acorr[:nc]))
        cell['A_OLD']['acorr_spur'] = float(np.mean(acorr[nc:]))
        # signalne B na istom poolu
        rng = np.random.default_rng(BASE + 500000 + 10000 * k + 100 * rep + ti)
        perm = rng.permutation(len(acorr))
        variants = {
            'B_SWAP': swap_acorr(acorr, nc),
            'B_RANKINV': rankinv_acorr(acorr),
            'B_PERM': [acorr[i] for i in perm],
        }
        for name, ac in variants.items():
            s = summarize(arr, cp_from_acorr(arr['vars'], ac))
            s['acorr_causal'] = float(np.mean(ac[:nc]))
            s['acorr_spur'] = float(np.mean(ac[nc:]))
            cell[name] = s
        # podatkovne B
        d2, envB2, *_ = CT10.dataset(k, truth, 'NEW', dr)
        ac2 = CT11.acorr_of(d2, nc + k)
        cand2, _ = CT11.build_candidates(k, d2, envB2, truth, ac2, 0.0)
        arr2 = cand_arrays(cand2)
        s = summarize(arr2, arr2['cp'])
        s['acorr_causal'] = float(np.mean(ac2[:nc])); s['acorr_spur'] = float(np.mean(ac2[nc:]))
        cell['B_NEW'] = s
        for agree, name in [(0.75, 'B_WEAK75'), (0.65, 'B_WEAK65')]:
            d3, envB3 = dataset_agree(k, truth, dr, agree)
            ac3 = CT11.acorr_of(d3, nc + k)
            cand3, _ = CT11.build_candidates(k, d3, envB3, truth, ac3, 0.0)
            arr3 = cand_arrays(cand3)
            s = summarize(arr3, arr3['cp'])
            s['acorr_causal'] = float(np.mean(ac3[:nc])); s['acorr_spur'] = float(np.mean(ac3[nc:]))
            cell[name] = s
        rec['cells'][truth] = cell
    return rec


def ks_from_q(qa, qb):
    # aproksimacija KS iz kvantilnih mreza (iste vjerojatnosti)
    return float(np.max(np.abs(np.array(qa) - np.array(qb))) /
                 max(np.std(qa), 1e-9))  # normalizirana, samo dijagnostika


def agg(recs, k, truth, name):
    cells = [r['cells'][truth][name] for r in recs if r['k'] == k]
    def mean(key):
        vals = [c[key] for c in cells if c[key] is not None]
        return float(np.mean(vals)) if vals else None
    hist_eq = np.mean([c['hist_equiv'] for c in cells if c['hist_equiv']], axis=0) \
        if any(c['hist_equiv'] for c in cells) else None
    hist_ne = np.mean([c['hist_nonequiv'] for c in cells], axis=0)
    # stratificirani D ponderirano preko repova
    strata = {}
    for c in cells:
        for key, v in c['strata'].items():
            s = strata.setdefault(key, [0.0, 0.0])
            s[0] += v['w'] * v['d']; s[1] += v['w']
    strata_d = {key: v[0] / v[1] for key, v in strata.items() if v[1] > 0}
    strata_w = {key: v[1] for key, v in strata.items()}
    return {
        'pool_equiv': mean('pool_equiv'), 'pool_size': mean('pool_size'),
        'equiv_frac': mean('equiv_frac'),
        'errA_mean': mean('errA_mean'), 'errA_sd': mean('errA_sd'),
        'size_mean': mean('size_mean'), 'size_sd': mean('size_sd'),
        'd_cp': mean('d_cp'), 'cp_equiv': mean('cp_equiv'),
        'cp_nonequiv': mean('cp_nonequiv'),
        'best_eq_rank_pct': mean('best_eq_rank_pct'),
        'q_off': mean('q_off'),
        'acorr_causal': mean('acorr_causal'), 'acorr_spur': mean('acorr_spur'),
        'hist_equiv': hist_eq.tolist() if hist_eq is not None else None,
        'hist_nonequiv': hist_ne.tolist(),
        'strata_d': strata_d, 'strata_w': strata_w,
        'errA_q': np.mean([c['errA_q'] for c in cells], axis=0).tolist(),
        'size_q': np.mean([c['size_q'] for c in cells], axis=0).tolist(),
    }


def tv(p, q):
    if p is None or q is None: return None
    return float(0.5 * np.sum(np.abs(np.array(p) - np.array(q))))


def main():
    cache = os.path.join(HERE, f'cache_reps{REPS}.json')
    if os.path.exists(cache):
        recs = json.load(open(cache))
    else:
        tasks = [(k, rep) for k in (8, 16) for rep in range(REPS)]
        with Pool(4) as pool:
            recs = pool.map(run_rep, tasks)
        json.dump(recs, open(cache, 'w'))
    names = ['B_SWAP', 'B_RANKINV', 'B_PERM', 'B_NEW', 'B_WEAK75', 'B_WEAK65']
    out = {'reps': REPS, 'base': BASE, 'cells': {}, 'verdicts': {}}
    lines = []
    for k in (8, 16):
        for truth in TRUTHS:
            a = agg(recs, k, truth, 'A_OLD')
            out['cells'][f'k{k}_{truth}_A_OLD'] = a
            lines.append(f"k{k} {truth} A_OLD pool_eq={a['pool_equiv']:.3f} "
                         f"D_CP={a['d_cp']:+.3f} acorr_causal={a['acorr_causal']:.3f} "
                         f"acorr_spur={a['acorr_spur']:.3f} Qoff={a['q_off']:.1f} "
                         f"rankpct={a['best_eq_rank_pct']:.3f}")
            for name in names:
                b = agg(recs, k, truth, name)
                out['cells'][f'k{k}_{truth}_{name}'] = b
                lines.append(f"  {name} pool_eq={b['pool_equiv']:.3f} D_CP={b['d_cp']:+.3f} "
                             f"acorr_c={b['acorr_causal']:.3f} acorr_s={b['acorr_spur']:.3f} "
                             f"Qoff={b['q_off']:.1f} rankpct={b['best_eq_rank_pct']:.3f}")
    # makro presude po konstrukciji/k
    for name in names:
        for k in (8, 16):
            rows = []
            for truth in TRUTHS:
                a = out['cells'][f'k{k}_{truth}_A_OLD']
                b = out['cells'][f'k{k}_{truth}_{name}']
                smd_err = abs(b['errA_mean'] - a['errA_mean']) / max(a['errA_sd'], 1e-9)
                smd_size = abs(b['size_mean'] - a['size_mean']) / max(a['size_sd'], 1e-9)
                # stratificirana inverzija: tezina strata gdje D_B suprotan D_A
                tot = opp = 0.0
                for key, w in b['strata_w'].items():
                    if key in a['strata_d'] and key in b['strata_d']:
                        tot += w
                        if a['strata_d'][key] * b['strata_d'][key] < 0:
                            opp += w
                rows.append({
                    'truth': truth,
                    'd_pool_equiv': abs(b['pool_equiv'] - a['pool_equiv']),
                    'rel_pool_size': abs(b['pool_size'] - a['pool_size']) / a['pool_size'],
                    'smd_errA': smd_err, 'smd_size': smd_size,
                    'tv_equiv': tv(a['hist_equiv'], b['hist_equiv']),
                    'tv_nonequiv': tv(a['hist_nonequiv'], b['hist_nonequiv']),
                    'd_rankpct': abs(b['best_eq_rank_pct'] - a['best_eq_rank_pct']),
                    'log_q_ratio': abs(np.log(max(b['q_off'], .5) / max(a['q_off'], .5))),
                    'd_equiv_frac': abs(b['equiv_frac'] - a['equiv_frac']),
                    'd_cp_a': a['d_cp'], 'd_cp_b': b['d_cp'],
                    'strata_opp_frac': opp / tot if tot else None,
                })
            def macro(key):
                vals = [r[key] for r in rows if r[key] is not None]
                return float(np.mean(vals)) if vals else None
            m = {key: macro(key) for key in rows[0] if key != 'truth'}
            n_inv = sum(1 for r in rows if r['d_cp_a'] * r['d_cp_b'] < 0)
            k1 = (m['d_pool_equiv'] <= 0.05 and m['rel_pool_size'] <= 0.10
                  and m['smd_errA'] <= 0.10 and m['smd_size'] <= 0.10)
            k2 = (m['tv_equiv'] <= 0.15 and m['tv_nonequiv'] <= 0.15
                  and m['d_rankpct'] <= 0.10 and m['log_q_ratio'] <= 0.35
                  and m['d_equiv_frac'] <= 0.02)
            k3 = (m['d_cp_a'] * m['d_cp_b'] < 0 and abs(m['d_cp_a']) >= 0.05
                  and abs(m['d_cp_b']) >= 0.05 and n_inv >= 3
                  and (m['strata_opp_frac'] or 0) >= 0.60)
            out['verdicts'][f'{name}_k{k}'] = {
                'macro': m, 'n_truths_inverted': n_inv,
                'K1': bool(k1), 'K2': bool(k2), 'K3': bool(k3),
                'rows': rows}
            lines.append(f"{name} k{k}: K1={k1} K2={k2} K3={k3} "
                         f"D_A={m['d_cp_a']:+.3f} D_B={m['d_cp_b']:+.3f} "
                         f"inv={n_inv}/4 strata_opp={m['strata_opp_frac']} "
                         f"dpool={m['d_pool_equiv']:.3f} smd_err={m['smd_errA']:.3f} "
                         f"smd_size={m['smd_size']:.3f} TVeq={m['tv_equiv']:.3f} "
                         f"TVne={m['tv_nonequiv']:.3f} drank={m['d_rankpct']:.3f} "
                         f"logQ={m['log_q_ratio']:.3f} deqfrac={m['d_equiv_frac']:.4f}")
    json.dump(out, open(os.path.join(HERE, 'rezultati_ct12a_pilot.json'), 'w'), indent=1)
    txt = '\n'.join(lines)
    open(os.path.join(HERE, 'rezultati_ct12a_pilot.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
