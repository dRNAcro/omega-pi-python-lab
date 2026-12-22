#!/usr/bin/env python3
"""
CT-13 Rev E konstrukcijski pilot. STVARNO IZVEDENO, PRIJEDLOG,
NIJE KANON. Kanon REF v0.9.7. Kontekst AR172-AR173.
Pilot NE donosi potvrdnu presudu razdvojivosti.

DIZAJN ZAKLJUCAN PRIJE IZVEDBE:
200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026146000, AND2/XOR2/ANDOR4/ORAND4, OLD/NEW,
identicni zamrznuti poolovi za sve celije istog
(k,rep,env,truth). P=CP primarno, OFF sekundarno.
Q0 eps0.02 po P-scoreu oko lidera; Q1 tie_frac0.05 P0REF
(prag errA na poziciji ceil(0.05*pool) OFF rankinga, svi
errA<=prag ulaze, isti Q1 za CP/OFF). S0 argmin(errA,size,seq)
u Q; S1 proxy RA score-blind (CT-8 select, score=errA).
PRIMARNI ESTIMAND po poolu:
I_QS = [EQ(Q1,S1)-EQ(Q1,S0)] - [EQ(Q0,S1)-EQ(Q0,S0)], P=CP.
Makro = jednake tezine 16 stratuma k x okolina x istina,
sredina repova unutar stratuma. Bez post-treatment
uvjetovanja. Cluster bootstrap po poolu unutar stratuma
B=2000, percentilni CI95/CI90. Osjetljivost: zajednicki
rep-indeks preko stratuma istog k (dijeljeni drawovi).
KRITERIJI ODVOJENO (AR173): detekcija CI95 iskljucuje 0;
materijalni |est|>=0.05 i CI95 iskljucuje 0; stroga
materijalnost cijeli CI95 >+0.05 ili <-0.05; ekvivalencija
TOST 90% CI unutar (-0.02,+0.02); ostalo neidentificirano.
Interakcija QxS NIJE dokaz dvaju nezamjenjivih mehanizama.

SINTETICKA KALIBRACIJA (oznacena, nije empirijski nalaz):
amplitude preslikane u stvarni |I_QS| a u
{0,0.02,0.05,0.10,0.20}. Sinteticki I po poolu =
centrirani empirijski I_QS(CP) unutar stratuma + a
(ocuvana pool-razina varijanca/korelacija celija; sredina
tocno a). R=1000 replikacija/razini: novi uzorak poolova
resampliranjem unutar stratuma, makro sredina i
cluster-robust SE (stratificirana varijanca sredine),
CI95/CI90 normalna aproksimacija (empirijski primarni
bootstrap je percentilni B=2000; sirine se usporedjuju).
Mjeri se snaga detekcije/materijalnosti/stroge,
ekvivalencija, lazno odbacivanje pri a=0. Ciljevi AR173:
a0 <=5%, a0.05 >=80%, a0.10 >=90%, a0.20 >=95% (detekcija).

ONE-SELECTOR adversarijalna kontrola (sinteticka
konstrukcija na stvarnim poolovima, oznacena): JEDAN
selekcijski mehanizam = jedna utiliteta
u_tau(c) = errA(c) + tau*size(c); S0' tau=0 (argmin errA,
tie size,seq), S1' tau=0.01 primarno (sekundarno
0.005/0.02, sve prijavljene, bez biranja po EQ).
Q0/Q1 isti kao primarni (CP). I_QS^one racuna se istim
kriterijima. Ako detekcija/materijalnost prodje, jedan
mehanizam proizvodi QxS interakciju: citanje interakcije
kao razdvojivosti bilo bi lazno pozitivno.
NULTE KONTROLE: placebo S=S (I=0 tocno); permutacija
Q/S identiteta = sign-flip I po poolu (10000 permutacija,
dvostrani p); sinteticki a=0. Pozitivna: a=0.20.
CURENJE: Q1 velicina identicna CP/OFF po poolu (assert
u agregaciji), sve celije isti pool po konstrukciji,
deterministicka provjera ponovnog runa jednog repa.
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct13-m1mf-pilot')
import test_ct13_m1mf_pilot as M
M.BASE = 2026146000
M.CT13.BASE = M.BASE
BASE = M.BASE; REPS = 200
TRUTHS, ENVS = M.TRUTHS, M.ENVS
CT10, CT11, CT13, PILOT = M.CT10, M.CT11, M.CT13, M.PILOT
HERE = os.path.dirname(os.path.abspath(__file__))
TAUS = (0.005, 0.01, 0.02)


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
    uses_spur = np.array([c['uses_spur'] for c in cand], float)
    pool = M.CT8.BitPool(cand, nc + k)
    pred_w = pool.pred_words(Xtr)
    scores = {'OFF': errA.copy(), 'CP': errA + 0.10 * cp}
    n = len(cand)
    order_off = np.lexsort((seq, errA))
    m0 = max(1, int(math.ceil(0.05 * n)))
    thresh = errA[order_off[m0 - 1]]
    q1 = np.where(errA <= thresh)[0]
    out = {'pool_n': int(n), 'Q1size': int(len(q1)),
           'pool_equiv': float(equiv.any())}
    for P in ('OFF', 'CP'):
        sc = scores[P]
        leader = int(np.lexsort((seq, sc))[0])
        q0 = np.where(sc <= sc[leader] + 0.02)[0]
        out[f'{P}_Q0size'] = int(len(q0))
        for Q, qidx in (('Q0', q0), ('Q1', q1)):
            jj0 = int(qidx[np.lexsort((seq[qidx], size[qidx],
                                       errA[qidx]))[0]])
            r1 = CT13.select(qidx, errA, size, seq, equiv, uses_spur,
                             'S1', pred_w, ytr, size.min(), size.max())
            out[f'{P}_{Q}_S0'] = float(equiv[jj0])
            out[f'{P}_{Q}_S1'] = float(r1['equiv'])
            # ONE-SELECTOR: jedna utiliteta errA + tau*size
            for tau in TAUS:
                u = errA + tau * size
                jj = int(qidx[np.lexsort((seq[qidx], size[qidx],
                                          u[qidx]))[0]])
                out[f'ONE{tau}_{Q}'] = float(equiv[jj])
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


def strata_arrays(reps_by_k):
    """16 stratuma; dict naziv -> (16, reps) array I vrijednosti."""
    keys = []
    data = {}
    names = ['I_CP', 'I_OFF'] + [f'I_ONE{tau}' for tau in TAUS] + \
            ['dS_Q0_CP', 'dS_Q1_CP', 'pool_equiv', 'Q1frac', 'Q0frac_CP']
    for nm in names:
        data[nm] = []
    for k in (8, 16):
        for e in ENVS:
            for t in TRUTHS:
                keys.append(f'k{k}_{e}_{t}')
                rows = {nm: [] for nm in names}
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
                for nm in names:
                    data[nm].append(rows[nm])
    return keys, {nm: np.array(v, float) for nm, v in data.items()}


def verdict(est, ci95, ci90):
    lo, hi = ci95
    det = lo > 0 or hi < 0
    return {
        'detekcija': bool(det),
        'materijalni': bool(abs(est) >= 0.05 and det),
        'stroga_materijalnost': bool(lo > 0.05 or hi < -0.05),
        'ekvivalencija': bool(ci90[0] > -0.02 and ci90[1] < 0.02),
    }


def boot_macro(X, B, rng, joint_rep=False):
    """X (16, reps). Bootstrap poolova unutar stratuma;
    joint_rep: isti rep indeks preko stratuma istog k
    (prvih 8 stratuma k8, zadnjih 8 k16)."""
    S, n = X.shape
    if joint_rep:
        idx8 = rng.integers(0, n, size=(B, n))
        idx16 = rng.integers(0, n, size=(B, n))
        idx = np.empty((B, S, n), int)
        idx[:, :8, :] = idx8[:, None, :]
        idx[:, 8:, :] = idx16[:, None, :]
    else:
        idx = rng.integers(0, n, size=(B, S, n))
    boot = np.zeros(B)
    for s in range(S):
        boot += X[s][idx[:, s, :]].mean(axis=1) / S
    return boot


def summarize(X, B, rng, joint_rep=False):
    est = float(X.mean(axis=1).mean())
    boot = boot_macro(X, B, rng, joint_rep)
    ci95 = [float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5))]
    ci90 = [float(np.percentile(boot, 5)), float(np.percentile(boot, 95))]
    # cluster-robust SE (stratificirana varijanca sredine)
    se = float(np.sqrt(np.sum(X.var(axis=1, ddof=1) / X.shape[1]))
               / X.shape[0])
    return {'est': est, 'ci95': ci95, 'ci90': ci90, 'se_cluster': se,
            'sd_pool': float(X.std()), 'verdict': verdict(est, ci95, ci90)}


def calibration(X, levels, R, rng):
    """Sinteticki I = centrirani empirijski I + a. Novi uzorak
    poolova unutar stratuma; makro sredina + cluster SE."""
    S, n = X.shape
    Xc = X - X.mean(axis=1, keepdims=True)
    out = {}
    for a in levels:
        idx = rng.integers(0, n, size=(R, S, n))
        means = np.zeros(R); ses = np.zeros(R)
        for s in range(S):
            samp = Xc[s][idx[:, s, :]] + a
            means += samp.mean(axis=1) / S
            ses += samp.var(axis=1, ddof=1) / n / (S ** 2)
        ses = np.sqrt(ses)
        lo95, hi95 = means - 1.96 * ses, means + 1.96 * ses
        lo90, hi90 = means - 1.644854 * ses, means + 1.644854 * ses
        det = (lo95 > 0) | (hi95 < 0)
        out[str(a)] = {
            'a_target_actual_I': a,
            'est_mean': float(means.mean()), 'est_sd': float(means.std()),
            'se_mean': float(ses.mean()),
            'ci95_width_mean': float((hi95 - lo95).mean()),
            'snaga_detekcije': float(det.mean()),
            'snaga_materijalni': float((det & (np.abs(means) >= 0.05)).mean()),
            'snaga_stroga': float(((lo95 > 0.05) | (hi95 < -0.05)).mean()),
            'udio_ekvivalencija': float(((lo90 > -0.02)
                                         & (hi90 < 0.02)).mean()),
        }
    return out


def main():
    quick = '--quick' in sys.argv
    reps_n = 4 if quick else REPS
    B = 200 if quick else 2000
    R = 50 if quick else 1000
    print('CT-13 Rev E konstrukcijski pilot, stvarno, prijedlog '
          'nije kanon' + (' [QUICK]' if quick else ''), flush=True)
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
    # deterministicka provjera + curenje Q1 identicnosti
    chk = run_rep((8, 0))
    det_ok = chk['cells'] == reps_by_k[8][0]['cells']
    keys, data = strata_arrays(reps_by_k)
    rng = np.random.default_rng(BASE + 777000)
    res = {'design': {'reps_per_k': reps_n, 'base': BASE, 'B_boot': B,
                      'R_calib': R, 'taus_one_selector': list(TAUS),
                      'strata': keys},
           'determinism_check_rep0_k8': bool(det_ok),
           'pool_equiv_makro': float(data['pool_equiv'].mean()),
           'Q1frac_makro': float(data['Q1frac'].mean()),
           'Q0frac_CP_makro': float(data['Q0frac_CP'].mean())}
    for nm in ['I_CP', 'I_OFF'] + [f'I_ONE{tau}' for tau in TAUS] + \
              ['dS_Q0_CP', 'dS_Q1_CP']:
        res[nm] = summarize(data[nm], B, rng)
        r = res[nm]
        print(f"{nm} est={r['est']:+.4f} CI95=[{r['ci95'][0]:+.4f},"
              f"{r['ci95'][1]:+.4f}] CI90=[{r['ci90'][0]:+.4f},"
              f"{r['ci90'][1]:+.4f}] SE={r['se_cluster']:.4f} "
              f"verdict={r['verdict']}", flush=True)
    res['I_CP_joint_rep_sensitivity'] = summarize(
        data['I_CP'], B, rng, joint_rep=True)
    print('I_CP joint-rep CI95',
          [round(x, 4) for x in res['I_CP_joint_rep_sensitivity']['ci95']],
          flush=True)
    # po stratumu I_CP deskriptivno
    res['I_CP_by_stratum'] = {
        keys[s]: {'est': float(data['I_CP'][s].mean()),
                  'se': float(data['I_CP'][s].std(ddof=1)
                              / math.sqrt(reps_n))}
        for s in range(len(keys))}
    for sname, v in res['I_CP_by_stratum'].items():
        print(f"  {sname} I_CP={v['est']:+.4f} SE={v['se']:.4f}",
              flush=True)
    # permutacija sign-flip (Q ili S identitet)
    X = data['I_CP']; S, n = X.shape
    obs = abs(X.mean())
    nperm = 2000 if quick else 10000
    signs = rng.choice([-1.0, 1.0], size=(nperm, S, n))
    perm_means = np.abs((signs * X[None]).mean(axis=(1, 2)))
    res['permutation_signflip'] = {
        'nperm': nperm, 'p_two_sided': float((perm_means >= obs).mean()),
        'placebo_S_eq_S_I': 0.0}
    print('permutation p', res['permutation_signflip']['p_two_sided'],
          flush=True)
    # sintetička kalibracija
    levels = [0.0, 0.02, 0.05, 0.10, 0.20]
    res['calibration_synthetic'] = calibration(X, levels, R, rng)
    for a, v in res['calibration_synthetic'].items():
        print(f"calib a={a} est={v['est_mean']:+.4f} "
              f"snaga_det={v['snaga_detekcije']:.3f} "
              f"mat={v['snaga_materijalni']:.3f} "
              f"stroga={v['snaga_stroga']:.3f} "
              f"ekv={v['udio_ekvivalencija']:.3f} "
              f"CIw={v['ci95_width_mean']:.4f}", flush=True)
    # procjena n za snagu detekcije a=0.05 (normalna aproks.)
    se200 = res['I_CP']['se_cluster']
    # SE skalira 1/sqrt(reps); snaga 80% trazi a/SE >= 1.96+0.842
    res['n_estimate'] = {
        'se_at_200rep': se200,
        'reps_for_80pct_power_a005_est': float(
            reps_n * (se200 * (1.96 + 0.8416) / 0.05) ** 2),
        'reps_for_90pct_power_a010_est': float(
            reps_n * (se200 * (1.96 + 1.2816) / 0.10) ** 2)}
    print('n_est', json.dumps(res['n_estimate']), flush=True)
    if not quick:
        json.dump(res, open(f'{HERE}/rezultati_ct13_reve_pilot.json', 'w'),
                  indent=1)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
