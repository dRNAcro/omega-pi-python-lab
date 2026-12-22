#!/usr/bin/env python3
"""
CT-9 adaptivni eps-gate protiv fiksnog gatea. STVARNO IZVEDENO,
PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7.
Kriteriji i formule gateova zapisani PRIJE pune izvedbe.
Quick = provjera koda na 2 para, nije rezultat.

PITANJE (AR143): moze li adaptivni eps-gate bez znanja istine i
bez eksplicitne procjene OLD/NEW okoline postici NEW~=eps0.05
ponasanje bez OLD katastrofe sireg eps? Ne dokazivati Vups, ne
spasavati RIDI, ne potvrdjivati jezgru; brutalni test.

PILOT (prijavljen): pilot_signali.py, 24 rep/k, pilot
BASE=2026123000, samo interni signali + dijagnostika. Pilot je
pokazao: AND2 OLD leader size 3, min-size u kvorumu 3 vec pri
eps0.01; AND2 NEW leader size 13/15, min-size@0.02=9, @0.05=3,
gap najmanjih kandidata medijan 0.032/0.037; gap-histogrami
OLD/NEW slicnog oblika (vrh ~0.02). Parametri floor/cap
(0.01/0.06) prior su iz CT-8 (OLD optimum ~0.01, NEW ~0.05).
Test BASE=2026124000, svjez, bez preklapanja s pilotom/CT-8/
CT-8b. Parametri NISU tuningani na test seedovima.

DIZAJN: 200 rep/k, k8 BEAM128/k16 BEAM512, upareni CRN preko
gateova/okolina (isti draws po rep). OLD x NEW, AND2 primarno,
XOR2 sekundarno. Isti aparat kao CT-8/CT-8b: CorrPen score
errA+0.10*corrpen, lider argmin (tie seq), kvorum
score<=lider+eps, proxy RA (0.30/0.25/wups/0.30, veto, penalty
kao CT-7/8), mamci agree=0.90, eval BEFORE/AFTER 0.90/0.10.
RA_FULL primarni selektor; VU_ONLY/RA_NOVU/OFF dijagnosticki.

GATEOVI (samo interni signali; zabranjeno EQ/CF-prema-istini/
equiv status/Z status/OLD-NEW oznaka/klasifikacija okoline):
 F001/F002/F005/F010: fiksni eps 0.01/0.02/0.05/0.10 kontrole.
 VALLEY (PRIMARNI, cisti gap density-valley): histogram gapova
   sirina 0.005 na [0,0.15), zagladjenje [1,2,1]/4 (rubovi
   replicirani), vrh p=argmax zagladjenog u binovima 0..11
   (eps<=0.06, tie najmanji), dolina v=prvi bin i>p, i<=19
   (eps<=0.10) sa zagladjenim <=0.5*vrh; eps=(v+1)*0.005,
   clip [0.01,0.10]; ako doline nema, fallback eps=0.02.
 SIZE (sekundarni, size-access): eps=clip(min gap medju
   kandidatima size<=pool_min_size+2, 0.01, 0.06).
 QTARGET (sekundarni): eps=clip(gap target-tog najmanjeg gapa,
   target=max(20,ceil(0.10*pool_size)), 0.01, 0.10).
 PARETO (sekundarni): Pareto-fronta (gap,size) minimizacija;
   eps=clip(gap front-kandidata najmanjeg sizea (tie min gap),
   0.01, 0.06).
 COMB (sekundarni): eps=min(VALLEY eps, SIZE eps).
Kontrole falsifikacije:
 SHUF-VALLEY: VALLEY eps partner-repa (parovi repova 2i/2i+1,
   ista celija) - marginala sacuvana, uparivanje slomljeno.
 SHUF-SIZE: SIZE formula s permutiranim sizeovima (deterministicki
   RNG po rep/celiji) - joint gap-size slomljen.
 RAND-EPS: eps iid iz pilot-marginale VALLEY epsa (poolano po k,
   aproksimacija iz pilot histograma; vidi RAND_MARGINAL).
 ORACLE-ENV (samo dijagnosticka gornja granica, koristi oznaku
   okoline, NIJE kandidat): eps=0.05 NEW / 0.01 OLD.
 Oracle-best fiksni eps po celiji: post-hoc dijagnostika u analizi.

ENDPOINTI: primarno EQ (equiv RA_FULL picka). Sekundarno
uses_spur, equiv_in_quorum, odabrani eps, Q, size, CF,
acc_AFTER. Dijagnostika curenja: AUC(odabrani eps -> NEW vs OLD)
po k/istini za VALLEY/SIZE/COMB; visok AUC sam nije curenje ako
eps dolazi samo iz internih signala, ali se izvjestava.

KRITERIJI PROLAZA (strogi, zapisani prije izvedbe): primarni
VALLEY prolazi SAMO ako na AND2, na OBA k istodobno:
 (1) NEW EQ >= EQ(F005)-0.05 i NEW EQ >= 0.90;
 (2) OLD EQ >= max(EQ(F001),EQ(F002))-0.05 i
     OLD uses_spur <= uses_spur(F002)+0.10;
 (3) NEW EQ(VALLEY)-EQ(F002) >= 0.20 uz donju 95% CI>0 i
     OLD EQ(VALLEY)-EQ(F002) >= -0.05.
XOR2 sekundarno, ne spasava AND2 pad. Sekundarni gateovi
ocjenjuju se istim kriterijima ali su EKSPLORATORNI: ako
primarni padne, njihov prolaz nije prolaz CT-9, nego signal
koja komponenta nosi. Upareni bootstrap 10000.
Primarna Holm obitelj 8: po k (8/16) x {NEW dEQ VALLEY-F002,
OLD dEQ VALLEY-F002, NEW dEQ VALLEY-F005, OLD dSpur VALLEY-F002}.
Sat se ne izvodi u CT-9 (staticki test; opseg se ne siri post-hoc).
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct8-eq-primary')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct4-motif-decomposition')
import test_a5_ct8_eq_primary as CT8
import test_a5_ct4_motif_decomposition as CT4

CT8.BASE_SEED = 2026124000
REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
GATES = ['F001', 'F002', 'F005', 'F010', 'VALLEY', 'SIZE', 'QTARGET',
         'PARETO', 'COMB', 'SHUF-VALLEY', 'SHUF-SIZE', 'RAND-EPS',
         'ORACLE-ENV']
ARMS = ['OFF', 'VU_ONLY', 'RA_NOVU', 'RA_FULL']
# Pilot-marginala VALLEY epsa, poolano po k (pilot histograma,
# 24 rep/k x 4 celije); samo za RAND-EPS kontrolu.
RAND_MARGINAL = {
    8: ([0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05,
         0.055, 0.06, 0.065, 0.07, 0.075, 0.085, 0.1],
        [0.031, 0.010, 0.125, 0.021, 0.031, 0.062, 0.083, 0.198,
         0.146, 0.062, 0.104, 0.062, 0.021, 0.021, 0.010, 0.010]),
    16: ([0.01, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055,
          0.06, 0.065, 0.075, 0.08, 0.09, 0.095, 0.1],
         [0.021, 0.135, 0.073, 0.083, 0.167, 0.073, 0.104, 0.146,
          0.073, 0.042, 0.021, 0.010, 0.010, 0.010, 0.010, 0.021]),
}


def valley_eps(gaps):
    h = 0.005
    counts = np.array([((gaps >= i * h) & (gaps < (i + 1) * h)).sum()
                       for i in range(30)], dtype=float)
    s = np.array([(counts[max(i - 1, 0)] + 2 * counts[i]
                   + counts[min(i + 1, 29)]) / 4 for i in range(30)])
    p = int(np.argmax(s[:12]))
    for i in range(p + 1, 20):
        if s[i] <= 0.5 * s[p]:
            return float(np.clip((i + 1) * h, 0.01, 0.10))
    return 0.02


def size_eps(gaps, sizes):
    small = sizes <= sizes.min() + 2
    return float(np.clip(gaps[small].min(), 0.01, 0.06))


def qtarget_eps(gaps):
    target = max(20, int(math.ceil(0.10 * len(gaps))))
    target = min(target, len(gaps))
    return float(np.clip(np.sort(gaps)[target - 1], 0.01, 0.10))


def pareto_eps(gaps, sizes):
    order = np.lexsort((sizes, gaps))
    front, best_size = [], np.inf
    for idx in order:
        if sizes[idx] < best_size:
            front.append(idx)
            best_size = sizes[idx]
    front = np.array(front)
    j = front[np.lexsort((gaps[front], sizes[front]))[0]]
    return float(np.clip(gaps[j], 0.01, 0.06))


def cell_compute(k, rep, truth, env, dr):
    d, envB, Xtr, ytr, evals, decoy_corr = CT8.dataset(k, truth, env, dr)
    cand, generated = CT4.build_candidates(k, d, envB, truth)
    pool = CT8.BitPool(cand, 2 + k)
    def acc(ph):
        X, y = evals[ph]
        err, _, _ = pool.err_corr(X, y)
        return 1 - err
    ab, aa = acc('before'), acc('after')
    cf = aa / np.where(ab > 0, ab, np.nan)
    score = pool.errA0 + 0.10 * pool.corrpen0
    order = pool.seq_order[np.argsort(score[pool.seq_order], kind='mergesort')]
    leader = int(order[0])
    gaps = score - score[leader]
    equiv_idx = np.where(pool.equiv > 0.5)[0]
    rng = np.random.default_rng(CT8.BASE_SEED + 500000 + 1000 * k + rep
                                + 10 * list(CT8.TRUTHS).index(truth)
                                + CT8.ENVS.index(env))
    perm_sizes = rng.permutation(pool.size)
    vals, probs = RAND_MARGINAL[k]
    probs = np.array(probs, float); probs = probs / probs.sum()
    eps_map = {
        'F001': 0.01, 'F002': 0.02, 'F005': 0.05, 'F010': 0.10,
        'VALLEY': valley_eps(gaps),
        'SIZE': size_eps(gaps, pool.size),
        'QTARGET': qtarget_eps(gaps),
        'PARETO': pareto_eps(gaps, pool.size),
        'SHUF-SIZE': size_eps(gaps, perm_sizes),
        'RAND-EPS': float(rng.choice(vals, p=probs)),
        'ORACLE-ENV': 0.05 if env == 'NEW' else 0.01,
    }
    eps_map['COMB'] = min(eps_map['VALLEY'], eps_map['SIZE'])
    return {'pool': pool, 'score': score, 'gaps': gaps, 'leader': leader,
            'cf': cf, 'aa': aa, 'pred_w': pool.pred_words(Xtr), 'ytr': ytr,
            'eps_map': eps_map, 'cache': {},
            'diag': {'generated': bool(generated),
                     'pool_equiv': bool(len(equiv_idx) > 0),
                     'pool_size': int(len(cand)),
                     'decoy_label_corr': float(decoy_corr),
                     'leader_size': float(pool.size[leader]),
                     'leader_score': float(score[leader]),
                     'gap_equiv_min': float(gaps[equiv_idx].min())
                     if len(equiv_idx) else None}}


def evaluate(cell, eps):
    key = round(float(eps), 10)
    if key in cell['cache']:
        return cell['cache'][key]
    pool, score, leader = cell['pool'], cell['score'], cell['leader']
    qidx = pool.seq_order[score[pool.seq_order] <= score[leader] + eps]
    comp = CT8.ra_components(cell['pred_w'][qidx], cell['ytr'],
                             pool.size[qidx], float(pool.size.min()),
                             float(pool.size.max()))
    seq_q = pool.seq[qidx]
    veto = comp['VConPsi'] < CT8.VETO_MIN
    base = 0.30 * comp['VErr'] + 0.25 * comp['VTransfer'] + 0.30 * comp['VConPsi']
    picks = {'OFF': leader,
             'VU_ONLY': int(qidx[CT8.pick_argmax(comp['Vups'], seq_q)])}
    for arm, w in (('RA_NOVU', 0.0), ('RA_FULL', 0.15)):
        p = CT8.pick_argmax(base + w * comp['Vups'] - comp['penalty'], seq_q, veto)
        picks[arm] = leader if p is None else int(qidx[p])
    out = {'eps': float(eps), 'Q': int(len(qidx)),
           'equiv_in': bool(pool.equiv[qidx].max() > 0.5),
           'veto_rate': float(veto.mean()), 'arms': {}}
    for arm, jj in picks.items():
        out['arms'][arm] = {'equiv': float(pool.equiv[jj]),
                            'cf': float(cell['cf'][jj]),
                            'acc_after': float(cell['aa'][jj]),
                            'size': float(pool.size[jj]),
                            'uses_spur': float(pool.uses_spur[jj])}
    cell['cache'][key] = out
    return out


def run_pair(args):
    k, pair = args
    reps = [2 * pair, 2 * pair + 1]
    computed = {}
    for rep in reps:
        dr = CT8.base_draws(k, rep)
        computed[rep] = {truth: {env: cell_compute(k, rep, truth, env, dr)
                                 for env in CT8.ENVS}
                         for truth in CT8.TRUTHS}
    out = []
    for rep in reps:
        partner = reps[1] if rep == reps[0] else reps[0]
        rec = {'k': k, 'rep': rep, 'cells': {}}
        for truth in CT8.TRUTHS:
            rec['cells'][truth] = {}
            for env in CT8.ENVS:
                cell = computed[rep][truth][env]
                eps_map = dict(cell['eps_map'])
                eps_map['SHUF-VALLEY'] = computed[partner][truth][env]['eps_map']['VALLEY']
                rec['cells'][truth][env] = {
                    'diag': cell['diag'],
                    'gates': {g: evaluate(cell, eps_map[g]) for g in GATES}}
        out.append(rec)
    return out


def arr(cells, gate, field, arm='RA_FULL'):
    if arm is None:
        return np.array([c['gates'][gate][field] for c in cells], dtype=float)
    return np.array([c['gates'][gate]['arms'][arm][field] for c in cells],
                    dtype=float)


def analyze(k, reps, rng):
    out = {}
    for truth in CT8.TRUTHS:
        out[truth] = {}
        for env in CT8.ENVS:
            cells = [r['cells'][truth][env] for r in reps]
            co = {'pool_equiv_rate': float(np.mean([c['diag']['pool_equiv']
                                                    for c in cells])),
                  'pool_size_mean': float(np.mean([c['diag']['pool_size']
                                                   for c in cells])),
                  'decoy_label_corr': float(np.mean(
                      [c['diag']['decoy_label_corr'] for c in cells])),
                  'gates': {}, 'diffs': {}}
            for g in GATES:
                eps = arr(cells, g, 'eps', arm=None)
                eq = arr(cells, g, 'equiv')
                co['gates'][g] = {
                    'eps_median': float(np.median(eps)),
                    'eps_q25': float(np.quantile(eps, 0.25)),
                    'eps_q75': float(np.quantile(eps, 0.75)),
                    'Q_median': float(np.median(arr(cells, g, 'Q', arm=None))),
                    'equiv_in_rate': float(arr(cells, g, 'equiv_in',
                                               arm=None).mean()),
                    'arms': {}}
                for arm in ARMS:
                    co['gates'][g]['arms'][arm] = {
                        f: float(arr(cells, g, f, arm).mean())
                        for f in ('equiv', 'uses_spur', 'cf', 'acc_after', 'size')}
                co['gates'][g]['arms']['RA_FULL']['equiv_n'] = int(eq.sum())
            for g in GATES:
                if g == 'F002':
                    continue
                for field in ('equiv', 'uses_spur'):
                    co['diffs'][f'{g}-F002_{field}'] = CT8.boot_diff(
                        arr(cells, g, field), arr(cells, 'F002', field), rng)
            co['diffs']['VALLEY-F005_equiv'] = CT8.boot_diff(
                arr(cells, 'VALLEY', 'equiv'), arr(cells, 'F005', 'equiv'), rng)
            out[truth][env] = co
    # leakage diagnostic: AUC eps -> NEW(1) vs OLD(0)
    leak = {}
    for truth in CT8.TRUTHS:
        leak[truth] = {}
        for g in ('VALLEY', 'SIZE', 'COMB', 'QTARGET', 'PARETO'):
            eps_new = arr([r['cells'][truth]['NEW'] for r in reps], g, 'eps', arm=None)
            eps_old = arr([r['cells'][truth]['OLD'] for r in reps], g, 'eps', arm=None)
            y = np.r_[np.ones(len(eps_new)), np.zeros(len(eps_old))]
            leak[truth][g] = float(CT8.auc_score(y, np.r_[eps_new, eps_old]))
    out['_leakage_auc_eps_to_NEW'] = leak
    return out


def gate_criteria(results, gate):
    """AND2 strogi kriteriji po k; vraca dict k->(pass, detalji)."""
    out = {}
    for k in (8, 16):
        new = results[k]['AND2']['NEW']['gates']
        old = results[k]['AND2']['OLD']['gates']
        eq_new = new[gate]['arms']['RA_FULL']['equiv']
        eq_old = old[gate]['arms']['RA_FULL']['equiv']
        spur_old = old[gate]['arms']['RA_FULL']['uses_spur']
        d_new = results[k]['AND2']['NEW']['diffs'][f'{gate}-F002_equiv']
        c1 = bool(eq_new >= new['F005']['arms']['RA_FULL']['equiv'] - 0.05
                  and eq_new >= 0.90)
        c2 = bool(eq_old >= max(old['F001']['arms']['RA_FULL']['equiv'],
                                old['F002']['arms']['RA_FULL']['equiv']) - 0.05
                  and spur_old <= old['F002']['arms']['RA_FULL']['uses_spur'] + 0.10)
        c3 = bool(d_new['d'] >= 0.20 and d_new['ci'][0] > 0
                  and eq_old - old['F002']['arms']['RA_FULL']['equiv'] >= -0.05)
        out[k] = {'pass': bool(c1 and c2 and c3), 'c1_new': c1, 'c2_old': c2,
                  'c3_gain': c3, 'eq_new': eq_new, 'eq_old': eq_old,
                  'spur_old': spur_old}
    out['pass_both_k'] = bool(out[8]['pass'] and out[16]['pass'])
    return out


def main():
    quick = '--quick' in sys.argv
    print('CT-9 adaptivni gate, stvarno, prijedlog nije kanon'
          + (' [QUICK]' if quick else ''), flush=True)
    if quick:
        for rec in run_pair((8, 0)):
            print(rec['rep'], {t: {e: {g: (round(rec['cells'][t][e]['gates'][g]['eps'], 3),
                                            rec['cells'][t][e]['gates'][g]['arms']['RA_FULL']['equiv'])
                                        for g in ('F002', 'VALLEY', 'SIZE', 'COMB')}
                                   for e in CT8.ENVS} for t in CT8.TRUTHS})
        return
    results = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'
        if os.path.exists(cache):
            reps = json.load(open(cache))
            print(f'k={k} cache {len(reps)}', flush=True)
        else:
            reps = []
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                for start in range(0, REPS // 2, 10):
                    chunk = p.map(run_pair, [(k, pr)
                                             for pr in range(start, start + 10)])
                    for pair_recs in chunk:
                        reps.extend(pair_recs)
                    reps.sort(key=lambda r: r['rep'])
                    json.dump(CT8.sanitize(reps), open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{REPS}', flush=True)
        rng = np.random.default_rng(CT8.BASE_SEED + 700000 + k)
        results[k] = analyze(k, reps, rng)
        for truth in CT8.TRUTHS:
            for env in CT8.ENVS:
                co = results[k][truth][env]
                print(k, truth, env, 'pool_eq', round(co['pool_equiv_rate'], 3),
                      {g: (round(co['gates'][g]['eps_median'], 3),
                           round(co['gates'][g]['arms']['RA_FULL']['equiv'], 3),
                           round(co['gates'][g]['arms']['RA_FULL']['uses_spur'], 3))
                       for g in ('F001', 'F002', 'F005', 'F010', 'VALLEY',
                                 'SIZE', 'QTARGET', 'PARETO', 'COMB',
                                 'SHUF-VALLEY', 'RAND-EPS', 'ORACLE-ENV')},
                      flush=True)
    # primarna Holm obitelj 8
    labels, ps = [], []
    for k in (8, 16):
        for env, key in (('NEW', 'VALLEY-F002_equiv'),
                         ('OLD', 'VALLEY-F002_equiv'),
                         ('NEW', 'VALLEY-F005_equiv'),
                         ('OLD', 'VALLEY-F002_uses_spur')):
            labels.append(f'k{k}_AND2_{env}_{key}')
            ps.append(results[k]['AND2'][env]['diffs'][key]['p'])
    verdict = {'holm_primary_8': dict(zip(labels, CT8.holm(ps))),
               'primary_VALLEY': gate_criteria(results, 'VALLEY'),
               'secondary_exploratory': {g: gate_criteria(results, g)
                                         for g in ('SIZE', 'QTARGET', 'PARETO',
                                                   'COMB', 'SHUF-VALLEY',
                                                   'SHUF-SIZE', 'RAND-EPS',
                                                   'ORACLE-ENV')}}
    print('=== CT-9 PRESUDA ===')
    print(json.dumps(CT8.sanitize(verdict), indent=1))
    json.dump(CT8.sanitize({'results': {str(k): v for k, v in results.items()},
                            'verdict': verdict}),
              open(f'{HERE}/rezultati_ct9.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
