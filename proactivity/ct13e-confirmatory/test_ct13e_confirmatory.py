#!/usr/bin/env python3
"""
CT-13E POTVRDNI test po odobrenoj preregistraciji AR179.
STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7.
CT-13-H13 zatvoren; razdvojivost mehanizama NE presudjuje se.
ONE-SELECTOR ostaje protuprimjer interpretaciji.

DIZAJN ZAKLJUCAN PRIJE IZVEDBE (AR173/AR174/AR178/AR179,
bez izmjene pragova):
200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026147000 (razliciti od pilota 2026146000),
AND2/XOR2/ANDOR4/ORAND4, OLD/NEW, identicni zamrznuti
poolovi za sve celije istog (k,rep,env,truth).
P=CP primarno, OFF sekundarno. Q0 eps0.02 po P-scoreu oko
lidera; Q1 tie_frac0.05 P0REF (prag errA na poziciji
ceil(0.05*pool) OFF rankinga, svi errA<=prag, isti Q1 za
CP/OFF). S0 argmin(errA,size,seq) u Q; S1 proxy RA
score-blind (CT-8: 0.30VErr+0.25VTransfer+0.15Vups+
0.30VConPsi-penalty, veto VConPsi<0.50, fallback pri
punom vetu argmin(errA,seq)).
PRIMARNI ESTIMAND po poolu, P=CP:
I_QS=[EQ(Q1,S1)-EQ(Q1,S0)]-[EQ(Q0,S1)-EQ(Q0,S0)].
Makro jednake tezine 16 stratuma k x okolina x istina.
VLADAJUCI CI: joint-rep percentilni cluster bootstrap
(isti rep indeks unutar k preko stratuma), B=20000,
fiksan seed BASE+777000. Nezavisni-stratum CI samo
osjetljivost; joint presuduje pri razilazenju.
Nominalno lažno odbacivanje ~5.1% zapisano (AR178,
rekalibracija 5.13% [4.83,5.44]), bez tvrdnje <=5.00%.
KRITERIJI ODVOJENO (AR173): detekcija CI95 iskljucuje 0;
materijalnost |est|>=0.05 i CI95 iskljucuje 0; stroga
cijeli CI95 >+0.05 ili <-0.05; ekvivalencija TOST 90% CI
unutar (-0.02,+0.02); ostalo neidentificirano.
BILJEZENJE PO POOLU: identitet odabira (indeks+seq)
S0/S1 za svaki P,Q; ONE-SELECTOR tau=0.01 primarno
(0.005/0.02 sekundarno) identitet+EQ na CP Q0/Q1;
stopa promjene odabira S1 vs S0 i ONE vs S0; veto udio
i fallback S1; |Q0|,|Q1|, presjek Q0/Q1 i Jaccard po P;
equiv_in_Q0/Q1/pool. Deskriptivne sredine po stratumu,
okolini, k i istini. Makro slijep na predznak po okolini;
interakcija nije dokaz dvaju mehanizama ni homogenosti.
Deterministicka provjera rep0 k8; nezavisni preracun
makro I_QS iz cachea.
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct13-m1mf-pilot')
import test_ct13_m1mf_pilot as M
M.BASE = 2026147000
M.CT13.BASE = M.BASE
BASE = M.BASE; REPS = 200; B_BOOT = 20000
TRUTHS, ENVS = M.TRUTHS, M.ENVS
CT10, CT11, CT13, PILOT = M.CT10, M.CT11, M.CT13, M.PILOT
CT8 = M.CT8
HERE = os.path.dirname(os.path.abspath(__file__))
TAUS = (0.005, 0.01, 0.02)


def select_s1(qidx, errA, size, seq, pred_w, ytr):
    comp = CT8.ra_components(pred_w[qidx], ytr, size[qidx],
                             float(size.min()), float(size.max()))
    veto = comp['VConPsi'] < CT8.VETO_MIN
    vals = (0.30 * comp['VErr'] + 0.25 * comp['VTransfer']
            + 0.15 * comp['Vups'] + 0.30 * comp['VConPsi']
            - comp['penalty'])
    p = CT8.pick_argmax(vals, seq[qidx], veto)
    fallback = p is None
    if fallback:
        jj = int(qidx[np.lexsort((seq[qidx], errA[qidx]))[0]])
    else:
        jj = int(qidx[p])
    return jj, float(veto.mean()), bool(fallback)


def run_cell(k, rep, truth, env, draws):
    nc = CT10.TRUTHS[truth][0]
    d, envB, Xtr, ytr, evals, decoy = CT10.dataset(k, truth, env, draws)
    acorr = CT11.acorr_of(d, nc + k)
    cand, gen = CT13.build_candidates_beam(k, d, envB, truth, acorr,
                                           CT13.BEAMS[k])
    arr = PILOT.cand_arrays(cand)
    errA, cp, size = arr['errA'], arr['cp'], arr['size']
    equiv = arr['equiv'] > 0.5
    seq = np.array([c['seq'] for c in cand])
    pool = CT8.BitPool(cand, nc + k)
    pred_w = pool.pred_words(Xtr)
    scores = {'OFF': errA.copy(), 'CP': errA + 0.10 * cp}
    n = len(cand)
    order_off = np.lexsort((seq, errA))
    m0 = max(1, int(math.ceil(0.05 * n)))
    thresh = errA[order_off[m0 - 1]]
    q1 = np.where(errA <= thresh)[0]
    out = {'pool_n': int(n), 'Q1size': int(len(q1)),
           'pool_equiv': float(equiv.any()),
           'equiv_in_Q1': float(equiv[q1].any())}
    q_by_p = {}
    for P in ('OFF', 'CP'):
        sc = scores[P]
        leader = int(np.lexsort((seq, sc))[0])
        q0 = np.where(sc <= sc[leader] + 0.02)[0]
        q_by_p[P] = q0
        inter = len(set(q0.tolist()) & set(q1.tolist()))
        union = len(set(q0.tolist()) | set(q1.tolist()))
        out[f'{P}_Q0size'] = int(len(q0))
        out[f'{P}_Q0Q1_inter'] = int(inter)
        out[f'{P}_Q0Q1_jaccard'] = float(inter / union) if union else 1.0
        out[f'{P}_equiv_in_Q0'] = float(equiv[q0].any())
        for Q, qidx in (('Q0', q0), ('Q1', q1)):
            jj0 = int(qidx[np.lexsort((seq[qidx], size[qidx],
                                       errA[qidx]))[0]])
            jj1, veto_frac, fallback = select_s1(
                qidx, errA, size, seq, pred_w, ytr)
            out[f'{P}_{Q}_S0'] = float(equiv[jj0])
            out[f'{P}_{Q}_S1'] = float(equiv[jj1])
            out[f'{P}_{Q}_S0_idx'] = jj0
            out[f'{P}_{Q}_S0_seq'] = int(seq[jj0])
            out[f'{P}_{Q}_S1_idx'] = jj1
            out[f'{P}_{Q}_S1_seq'] = int(seq[jj1])
            out[f'{P}_{Q}_S1_veto_frac'] = veto_frac
            out[f'{P}_{Q}_S1_fallback'] = float(fallback)
            out[f'{P}_{Q}_S1_change'] = float(jj1 != jj0)
    # ONE-SELECTOR na CP kvorumima, jedna utiliteta errA+tau*size
    for Q, qidx in (('Q0', q_by_p['CP']), ('Q1', q1)):
        for tau in TAUS:
            u = errA + tau * size
            jj = int(qidx[np.lexsort((seq[qidx], size[qidx],
                                      u[qidx]))[0]])
            out[f'ONE{tau}_{Q}'] = float(equiv[jj])
            out[f'ONE{tau}_{Q}_idx'] = jj
            out[f'ONE{tau}_{Q}_seq'] = int(seq[jj])
            out[f'ONE{tau}_{Q}_change'] = float(
                jj != out[f'CP_{Q}_S0_idx'])
    return out


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 4)}
    return {'k': k, 'rep': rep,
            'cells': {e: {t: run_cell(k, rep, t, e,
                                       draws[CT10.TRUTHS[t][0]])
                          for t in TRUTHS} for e in ENVS}}


def i_qs(c, P):
    return ((c[f'{P}_Q1_S1'] - c[f'{P}_Q1_S0'])
            - (c[f'{P}_Q0_S1'] - c[f'{P}_Q0_S0']))


NAMES = (['I_CP', 'I_OFF'] + [f'I_ONE{tau}' for tau in TAUS] +
         ['dS_Q0_CP', 'dS_Q1_CP', 'pool_equiv', 'Q1frac',
          'Q0frac_CP', 'Q0frac_OFF', 'equiv_in_Q1',
          'CP_equiv_in_Q0', 'OFF_equiv_in_Q0',
          'CP_jaccard', 'OFF_jaccard', 'CP_inter_frac_Q1',
          'CP_S1_change_Q0', 'CP_S1_change_Q1',
          'OFF_S1_change_Q0', 'OFF_S1_change_Q1',
          'CP_S1_veto_Q0', 'CP_S1_veto_Q1',
          'CP_S1_fallback_Q0', 'CP_S1_fallback_Q1',
          'ONE0.01_change_Q0', 'ONE0.01_change_Q1'])


def strata_arrays(reps_by_k):
    keys = []
    data = {nm: [] for nm in NAMES}
    for k in (8, 16):
        for e in ENVS:
            for t in TRUTHS:
                keys.append(f'k{k}_{e}_{t}')
                rows = {nm: [] for nm in NAMES}
                for r in reps_by_k[k]:
                    c = r['cells'][e][t]
                    rows['I_CP'].append(i_qs(c, 'CP'))
                    rows['I_OFF'].append(i_qs(c, 'OFF'))
                    for tau in TAUS:
                        rows[f'I_ONE{tau}'].append(
                            (c[f'ONE{tau}_Q1'] - c['CP_Q1_S0'])
                            - (c[f'ONE{tau}_Q0'] - c['CP_Q0_S0']))
                    rows['dS_Q0_CP'].append(c['CP_Q0_S1'] - c['CP_Q0_S0'])
                    rows['dS_Q1_CP'].append(c['CP_Q1_S1'] - c['CP_Q1_S0'])
                    rows['pool_equiv'].append(c['pool_equiv'])
                    rows['Q1frac'].append(c['Q1size'] / c['pool_n'])
                    rows['Q0frac_CP'].append(c['CP_Q0size'] / c['pool_n'])
                    rows['Q0frac_OFF'].append(c['OFF_Q0size'] / c['pool_n'])
                    rows['equiv_in_Q1'].append(c['equiv_in_Q1'])
                    rows['CP_equiv_in_Q0'].append(c['CP_equiv_in_Q0'])
                    rows['OFF_equiv_in_Q0'].append(c['OFF_equiv_in_Q0'])
                    rows['CP_jaccard'].append(c['CP_Q0Q1_jaccard'])
                    rows['OFF_jaccard'].append(c['OFF_Q0Q1_jaccard'])
                    rows['CP_inter_frac_Q1'].append(
                        c['CP_Q0Q1_inter'] / c['Q1size'])
                    rows['CP_S1_change_Q0'].append(c['CP_Q0_S1_change'])
                    rows['CP_S1_change_Q1'].append(c['CP_Q1_S1_change'])
                    rows['OFF_S1_change_Q0'].append(c['OFF_Q0_S1_change'])
                    rows['OFF_S1_change_Q1'].append(c['OFF_Q1_S1_change'])
                    rows['CP_S1_veto_Q0'].append(c['CP_Q0_S1_veto_frac'])
                    rows['CP_S1_veto_Q1'].append(c['CP_Q1_S1_veto_frac'])
                    rows['CP_S1_fallback_Q0'].append(c['CP_Q0_S1_fallback'])
                    rows['CP_S1_fallback_Q1'].append(c['CP_Q1_S1_fallback'])
                    rows['ONE0.01_change_Q0'].append(c['ONE0.01_Q0_change'])
                    rows['ONE0.01_change_Q1'].append(c['ONE0.01_Q1_change'])
                for nm in NAMES:
                    data[nm].append(rows[nm])
    return keys, {nm: np.array(v, float) for nm, v in data.items()}


def verdict(est, ci95, ci90):
    lo, hi = ci95
    det = lo > 0 or hi < 0
    return {'detekcija': bool(det),
            'materijalnost': bool(abs(est) >= 0.05 and det),
            'stroga_materijalnost': bool(lo > 0.05 or hi < -0.05),
            'ekvivalencija': bool(ci90[0] > -0.02 and ci90[1] < 0.02)}


def boot_macro(X, B, rng, joint_rep):
    S, n = X.shape
    if joint_rep:
        # rep vrijednost po k = sredina 8 stratuma istog repa
        y8 = X[:8].mean(axis=0); y16 = X[8:].mean(axis=0)
        i8 = rng.integers(0, n, size=(B, n))
        i16 = rng.integers(0, n, size=(B, n))
        return 0.5 * (y8[i8].mean(axis=1) + y16[i16].mean(axis=1))
    idx = rng.integers(0, n, size=(B, S, n))
    boot = np.zeros(B)
    for s in range(S):
        boot += X[s][idx[:, s, :]].mean(axis=1) / S
    return boot


def summarize(X, B, rng, joint_rep=True):
    est = float(X.mean(axis=1).mean())
    boot = boot_macro(X, B, rng, joint_rep)
    ci95 = [float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5))]
    ci90 = [float(np.percentile(boot, 5)), float(np.percentile(boot, 95))]
    return {'est': est, 'ci95': ci95, 'ci90': ci90,
            'boot_sd': float(boot.std(ddof=1)),
            'verdict': verdict(est, ci95, ci90)}


def main():
    quick = '--quick' in sys.argv
    reps_n = 4 if quick else REPS
    B = 200 if quick else B_BOOT
    print('CT-13E potvrdni test AR179, stvarno, prijedlog nije '
          'kanon' + (' [QUICK]' if quick else ''), flush=True)
    reps_by_k = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'; reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache))
            print(f'k={k} cache {len(reps)}', flush=True)
        done = {r['rep'] for r in reps}
        todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                step = 2 if quick else 10
                for s in range(0, len(todo), step):
                    reps.extend(p.map(run_rep,
                                      [(k, r) for r in todo[s:s + step]]))
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(reps, open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps_by_k[k] = [r for r in reps if r['rep'] < reps_n]
    chk = run_rep((8, 0))
    det_ok = chk['cells'] == reps_by_k[8][0]['cells']
    keys, data = strata_arrays(reps_by_k)
    rng = np.random.default_rng(BASE + 777000)
    res = {'design': {'reps_per_k': reps_n, 'base': BASE,
                      'pilot_base': 2026146000, 'B_boot': B,
                      'governing_ci': 'joint-rep percentilni',
                      'nominal_false_rejection': 0.051,
                      'taus_one_selector': list(TAUS), 'strata': keys},
           'determinism_check_rep0_k8': bool(det_ok)}
    for nm in NAMES:
        if nm.startswith('I_') or nm.startswith('dS_'):
            continue
        res[nm + '_makro'] = float(data[nm].mean())
    for nm in ['I_CP', 'I_OFF'] + [f'I_ONE{tau}' for tau in TAUS] + \
              ['dS_Q0_CP', 'dS_Q1_CP']:
        res[nm + '_joint'] = summarize(data[nm], B, rng, True)
        r = res[nm + '_joint']
        print(f"{nm} JOINT est={r['est']:+.4f} "
              f"CI95=[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] "
              f"CI90=[{r['ci90'][0]:+.4f},{r['ci90'][1]:+.4f}] "
              f"sd={r['boot_sd']:.4f} verdict={r['verdict']}",
              flush=True)
    res['I_CP_indep_sensitivity'] = summarize(data['I_CP'], B, rng, False)
    r = res['I_CP_indep_sensitivity']
    print(f"I_CP INDEP-sens est={r['est']:+.4f} "
          f"CI95=[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] "
          f"verdict={r['verdict']}", flush=True)
    # deskriptivno: stratumi, okolina, k, istina (I_CP)
    X = data['I_CP']
    res['I_CP_by_stratum'] = {
        keys[s]: {'est': float(X[s].mean()),
                  'se': float(X[s].std(ddof=1) / math.sqrt(reps_n))}
        for s in range(len(keys))}
    for sname, v in res['I_CP_by_stratum'].items():
        print(f"  {sname} I_CP={v['est']:+.4f} SE={v['se']:.4f}",
              flush=True)
    res['I_CP_by_env'] = {}
    for ei, e in enumerate(ENVS):
        idx = [s for s, kn in enumerate(keys) if f'_{e}_' in kn]
        res['I_CP_by_env'][e] = float(X[idx].mean())
    res['I_CP_by_k'] = {'k8': float(X[:8].mean()),
                        'k16': float(X[8:].mean())}
    res['I_CP_by_truth'] = {}
    for t in TRUTHS:
        idx = [s for s, kn in enumerate(keys) if kn.endswith('_' + t)]
        res['I_CP_by_truth'][t] = float(X[idx].mean())
    print('by_env', res['I_CP_by_env'], 'by_k', res['I_CP_by_k'],
          'by_truth', res['I_CP_by_truth'], flush=True)
    for nm in NAMES:
        if nm + '_makro' in res:
            print(f"{nm}_makro={res[nm + '_makro']:.4f}", flush=True)
    # nezavisni preracun makro I_CP iz cachea (svjezi prolaz)
    vals = []
    for k in (8, 16):
        for e in ENVS:
            for t in TRUTHS:
                vals.append(np.mean([i_qs(r['cells'][e][t], 'CP')
                                     for r in reps_by_k[k]]))
    res['I_CP_recompute_from_cache'] = float(np.mean(vals))
    print('recompute I_CP', res['I_CP_recompute_from_cache'],
          'determinism', det_ok, flush=True)
    if not quick:
        json.dump(res, open(
            f'{HERE}/rezultati_ct13e_confirmatory.json', 'w'), indent=1)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
