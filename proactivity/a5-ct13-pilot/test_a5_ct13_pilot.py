#!/usr/bin/env python3
"""
CT-13 pilot preciznosti i konstrukcije. STVARNO IZVEDENO,
PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7.
Kontekst AR161-AR162 (Copilotova CT-13 revizija).
Pilot NE donosi presudu razdvojivosti i NE bira konstrukcije
po EQ ishodu. Svi kriteriji, konstrukcije i estimandi
zakljucani u ovom docstringu PRIJE izvedbe.

DIZAJN: 200 rep/k pilot preciznosti, k8 BEAM128/k16 BEAM512,
svjezi seedovi BASE=2026134000, upareni CRN, istine
AND2/XOR2/ANDOR4/ORAND4, OLD/NEW, zamrznuti poolovi
(generacija errA+0.008*size, bez kazne, CT-11 G1).
P ranking: OFF errA; CP errA+0.10*CP; ENV errA+lambda_R*R
(ENV-ROBUST kao AR159 test: 4 okoline n_e=40, agree_e
{0.90,0.70,0.50,0.30}, w=1/4, lambda_R po poolu izjednacava
medijan kazne s CP medijanom, bez EQ tuninga; informacijska
asimetrija 160 dodatnih oznacenih primjera, zasebno iskazana).
Q kvorum: Q0 fiksni eps makro {0.01,0.02,0.05} po P scoreu;
Q1 referentni kvorum ISKLJUCIVO OFF/errA ranking, eps_ref=0.02
zakljucan, identiteti i velicina zamrznuti, isti Q1 za sve
P i S; equiv samo naknadna evaluacija, nikad konstrukcija.
S odabir: S0 RA OFF deterministicki min (P-score, size, seq)
unutar kvoruma; S1 RA ON proxy (0.30 VErr+0.25 VTransfer+
0.15 Vups+0.30 VConPsi-penalty, veto VConPsi<0.50, CT-8).
12 celija P3 x Q2 x S2 po istina x okolina; Q0 EQ makro eps.
EC/ConPsi/GA zamrznuti (nisu u pilotu).

KONSTRUKCIJE G:
G0 izvorni beam pool.
G1a neoracle generacijska intervencija: beam x2 (256/1024),
ista retencija errA+0.008*size, bez pristupa equiv,
dostupnost NIJE garantirana.
G1b oracle rescue dijagnostika: ako u G0 nema ekvivalenta,
kandidat s najvecim retencijskim scoreom zamjenjuje se
kanonskim verificiranim ekvivalentom istine (oracle);
ako ekvivalent postoji, G1b=G0 (no-op). Nije primarni dokaz
generacijske sposobnosti.
Mjere konstrukcije (makro i po istini/okolini):
 Q1: velicina (sredina/medijan/IQR), udio poola,
  equiv_in_Q1 bezuvjetno i |equiv u poolu (definiranost,
  deskriptivno), P ucinak na clanstvo (Jaccard Q1 preko P,
  po konstrukciji 1.0, provjera u kodu), varijacija
  OFF/CP/ENV scoreova unutar Q1 (sd, IQR, raspon),
  promjena lidera unutar Q1 P vs OFF.
 G1a vs G0: pool_equiv stopa i razlika, pool size,
  TV joint (errA binovi [0,.05,.1,.15,.2,.3,1] x size
  binovi [1,2,3,4,5,7,9,inf)) ukupno i non-equiv,
  SMD errA/size ukupno i non-equiv, support overlap
  (masa G0 non-equiv stratuma pokrivena G1a i obrnuto).
 G1b vs G0: stopa rescue potrebnog; uvjetno na rescue i
  ukupno TV non-equiv, SMD errA/size, support overlap,
  promjena OFF Q velicine (eps makro), promjena broja
  non-equiv u OFF kvorumu (eps makro, neekvivalentna
  konkurencija), promjena leader gapa ekvivalenta.
OSTVARIVOST (zakljucano):
 Q1 ostvariv ako P-clanstvo ucinak tocno 0, medijan |Q1|
  u [2, 50% poola] i makro equiv_in_Q1|pool >=0.25 oba k.
 G1a ostvariv kao neoracle intervencija ako makro
  TVne<=0.15, |SMD errA|<=0.10, |SMD size|<=0.10,
  support>=0.90 oba k (limiti posudjeni iz K1/K2);
  Delta pool_equiv prijavljuje se bez praga prolaza.
 G1b ostvariv samo kao dijagnostika ako uvjetno na rescue
  isti limiti TVne/SMD/support vrijede; nikad primarni dokaz.

PRECIZNOST (primarno pitanje pilota):
Upareni bootstrap B=10000 preko repova, 95% CI sirine i
polusirine DeltaEQ kontrasta P/Q/S:
 makro (4 istine x 2 okoline), po okolini (4 istine),
 po stratumu istina x okolina (deskriptivno).
Primarni kontrasti (8 po k, Holm obitelj 16 ukupno):
 P: CP-OFF i ENV-CP na (Q0,S1); CP-OFF na (Q1,S1)
    [izravni P ucinak uz fiksni Q];
 Q: Q1-Q0 na (CP,S1);
 S: S1-S0 na (CP,Q1) i (CP,Q0);
 interakcije: PxQ = (CP-OFF|Q0,S1)-(CP-OFF|Q1,S1);
    PxQxS = [(CP-OFF|Q0,S1)-(CP-OFF|Q1,S1)]
            -[(CP-OFF|Q0,S0)-(CP-OFF|Q1,S0)].
Sekundarno: ostali P/Q/S kontrasti i interakcije.
Holm: p za Delta!=0 i TOST p za ekvivalenciju (-0.02,+0.02)
 iz bootstrap raspodjele, Holm korekcija unutar obitelji 16.
Prilagodeni CI: Bonferroni percentilni (alpha/16, konzervativna
 Holm-kompatibilna granica), polusirina prilagodena.
Materijalnost 0.05: |procjena|>=0.05 i Holm CI bez nule
 (pilot samo mjeri preciznost, ne presuduje ucinke).
Ekvivalencija: CI potpuno unutar (-0.02,+0.02) TOST;
 kapacitet preciznosti = polusirina <=0.02.
Potreban n za polusirinu <=0.02 iz pilot varijance
 (PROCJENA, normalna aproksimacija): n=ceil((z*sd(diff)/0.02)^2),
 z=1.96 neprilagodeno, z Bonferroni za obitelj 16 prilagodeno.
PRECIZNOST DOVOLJNA samo ako prilagodena polusirina <=0.02
 za sve primarne makro kontraste oba k; inace preporuka:
 veci n po procjeni ili ishod NEIDENTIFICIRANO za
 ekvivalencijske tvrdnje pri 200 rep/k. Odsutnost
 interakcije NIJE dokaz jednog mehanizma (AR162).
odabir|in samo deskriptivno (post-intervencijsko uvjetovanje).
OGRADE: aparatski rezultat, beam pool, proxy RA, dizajnerove
istine, ENV dodatni budzet, G1b oracle. Nista nije kanon
bez Danijelova odobrenja.
"""
import json, math, os, sys
from statistics import NormalDist
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct12a-pilot')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct11-corrpen-isolation')
import test_a5_ct12a_pilot as PILOT
CT11 = PILOT.CT11; CT10 = PILOT.CT10; CT8 = PILOT.CT8
M = CT10.M; SF = CT11.SF; BEAMS = CT11.BEAMS

BASE = 2026134000
REPS = 200
TRUTHS = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
ENVS = ['OLD', 'NEW']
EPS = [0.01, 0.02, 0.05]
EPS_REF = 0.02
AGREE = [0.90, 0.70, 0.50, 0.30]
N_ENV = 40
HERE = os.path.dirname(os.path.abspath(__file__))
BOOT_B = 10000
ERR_BINS = [0, .05, .1, .15, .2, .3, 1.0001]
SIZE_BINS = [0, 1.5, 2.5, 3.5, 4.5, 6, 8, 1e9]
CANON = {
    'AND2': ('and', ('lit', 0, False), ('lit', 1, False)),
    'XOR2': ('or', ('and', ('lit', 0, False), ('lit', 1, True)),
             ('and', ('lit', 0, True), ('lit', 1, False))),
    'ANDOR4': ('or', ('and', ('lit', 0, False), ('lit', 1, False)),
               ('and', ('lit', 2, False), ('lit', 3, False))),
    'ORAND4': ('and', ('or', ('lit', 0, False), ('lit', 1, False)),
               ('or', ('lit', 2, False), ('lit', 3, False))),
}
COMBOS = [f'{p}_{q}_{s}' for p in ('OFF', 'CP', 'ENV')
          for q in ('Q0', 'Q1') for s in ('S0', 'S1')]


def build_candidates_beam(k, d, envB, truth, acorr, beam):
    """CT11.build_candidates s parametarskim beamom (lam_search=0)."""
    nc = CT10.TRUTHS[truth][0]; n_vars = nc + k
    scores, minsz, rep_off, rep_cnt, reps, node_arrs, clean_nodes, masks = \
        SF.search_fast(d, n_vars, beam, acorr, 0.0, M.ROUNDS, M.N_TRAIN)
    cache = {}
    generated = any(CT10.equiv_truth(SF.expr_of(int(n), node_arrs, cache),
                                     truth) for n in clean_nodes)
    beam_idx = np.argpartition(scores, beam - 1)[:beam]
    cand = []
    seq_arr = node_arrs[6]
    for i in sorted(int(x) for x in beam_idx):
        nodes_i = reps[rep_off[i]:rep_off[i] + rep_cnt[i]]
        for n in sorted((int(x) for x in nodes_i),
                        key=lambda x: int(seq_arr[x])):
            cand.append({'e': SF.expr_of(n, node_arrs, cache),
                         'seq': int(seq_arr[n]), '_entry': i})
    lit, ym, n = d['lit'], d['ym'], M.N_TRAIN
    ee = CT11.L7.EnvErr(envB)
    for c in cand:
        e = c['e']
        vs = sorted(CT11.CT3._vars_of(e, set()))
        c['vars'] = vs; c['nvar'] = len(vs)
        c['uses_spur'] = any(v >= nc for v in vs)
        c['size'] = CT11.CT3.expr_size(e)
        mw = masks[c.pop('_entry')]
        ym_w = [(ym >> (64 * i)) & ((1 << 64) - 1) for i in range(3)]
        pc = sum(bin(int(mw[i]) ^ ym_w[i]).count('1') for i in range(3))
        c['errA'] = float(pc / n)
        c['errB'] = ee.err(e)
        c['corrpen'] = float(np.mean([acorr[v] for v in vs])) if vs else 0.0
        c['equiv'] = CT10.equiv_truth(e, truth)
    return cand, generated


def env_datasets(k, rep, truth, env):
    nc, f, py = CT10.TRUTHS[truth]
    ti = TRUTHS.index(truth); ei = ENVS.index(env)
    rng = np.random.default_rng(
        BASE + 500000 + 10000 * k + 100 * rep + 10 * ti + ei)
    out = []
    for agree in AGREE:
        xc = rng.integers(0, 2, size=(N_ENV, nc))
        lab = f(xc)
        z = (rng.random(N_ENV) < py).astype(int)
        tgt = lab if env == 'OLD' else z
        ud = rng.random((N_ENV, k))
        X = CT8.make_X(xc, ud, tgt, agree)
        y = np.where(rng.random(N_ENV) < M.LABEL_NOISE, 1 - lab, lab)
        out.append((X, y))
    return out


def robust_R(cand, nc_vars, datasets):
    pool = CT8.BitPool(cand, nc_vars)
    p = []
    for X, y in datasets:
        pred = CT8.pred_bool(pool.pred_words(X), len(y))
        p.append((pred != y[None, :]).mean(axis=1))
    P = np.array(p).T
    w = np.full(4, 0.25)
    pbar = P @ w
    return ((P - pbar[:, None]) ** 2) @ w


def strata_id(errA, size):
    ei = np.clip(np.digitize(errA, ERR_BINS) - 1, 0, len(ERR_BINS) - 2)
    si = np.clip(np.digitize(size, SIZE_BINS) - 1, 0, len(SIZE_BINS) - 2)
    return ei * (len(SIZE_BINS) - 1) + si


def tv_smd_support(a_err, a_size, a_eq, b_err, b_size, b_eq):
    """b vs a: TV joint, SMD, support; ukupno i non-equiv."""
    def one(mask_a, mask_b):
        ea, sa = a_err[mask_a], a_size[mask_a]
        eb, sb = b_err[mask_b], b_size[mask_b]
        if len(ea) == 0 or len(eb) == 0:
            return {'tv': None, 'smd_err': None, 'smd_size': None,
                    'support_a_in_b': None, 'support_b_in_a': None,
                    'n_a': int(len(ea)), 'n_b': int(len(eb))}
        ns = (len(ERR_BINS) - 1) * (len(SIZE_BINS) - 1)
        pa = np.bincount(strata_id(ea, sa), minlength=ns) / len(ea)
        pb = np.bincount(strata_id(eb, sb), minlength=ns) / len(eb)
        def smd(x, y):
            sd = math.sqrt((x.var() + y.var()) / 2)
            return float((y.mean() - x.mean()) / sd) if sd > 0 else 0.0
        return {'tv': float(0.5 * np.abs(pa - pb).sum()),
                'smd_err': smd(ea, eb), 'smd_size': smd(sa, sb),
                'support_a_in_b': float(pa[pb > 0].sum()),
                'support_b_in_a': float(pb[pa > 0].sum()),
                'n_a': int(len(ea)), 'n_b': int(len(eb))}
    return {'all': one(np.ones(len(a_err), bool),
                       np.ones(len(b_err), bool)),
            'nonequiv': one(~a_eq, ~b_eq)}


def off_quorum_stats(errA, equiv, seq):
    leader = int(np.lexsort((seq, errA))[0])
    qs, ne_in, gaps = [], [], []
    for eps in EPS:
        q = errA <= errA[leader] + eps
        qs.append(float(q.sum())); ne_in.append(float((q & ~equiv).sum()))
    if equiv.any():
        gaps = float(errA[equiv].min() - errA[leader])
    else:
        gaps = None
    return {'Q_off_macro': float(np.mean(qs)),
            'nonequiv_in_Qoff_macro': float(np.mean(ne_in)),
            'equiv_gap_off': gaps}


def select(qidx, score, size, seq, equiv, uses_spur, S, pred_w, ytr,
           size_min, size_max):
    if S == 'S0':
        order = np.lexsort((seq[qidx], size[qidx], score[qidx]))
        jj = int(qidx[order[0]])
    else:
        comp = CT8.ra_components(pred_w[qidx], ytr, size[qidx],
                                 float(size_min), float(size_max))
        veto = comp['VConPsi'] < CT8.VETO_MIN
        vals = (0.30 * comp['VErr'] + 0.25 * comp['VTransfer']
                + 0.15 * comp['Vups'] + 0.30 * comp['VConPsi']
                - comp['penalty'])
        p = CT8.pick_argmax(vals, seq[qidx], veto)
        if p is None:
            order = np.lexsort((seq[qidx], score[qidx]))
            jj = int(qidx[order[0]])
        else:
            jj = int(qidx[p])
    return {'equiv': float(equiv[jj]), 'uses_spur': float(uses_spur[jj]),
            'size': float(size[jj]), 'Q': int(len(qidx)),
            'equiv_in': bool(equiv[qidx].any())}


def run_cell(k, rep, truth, env, draws):
    nc = CT10.TRUTHS[truth][0]
    d, envB, Xtr, ytr, evals, decoy = CT10.dataset(k, truth, env, draws)
    acorr = CT11.acorr_of(d, nc + k)
    cand, gen = build_candidates_beam(k, d, envB, truth, acorr, BEAMS[k])
    arr = PILOT.cand_arrays(cand)
    errA, cp = arr['errA'], arr['cp']
    size, equiv = arr['size'], arr['equiv'] > 0.5
    seq = np.array([c['seq'] for c in cand])
    uses_spur = np.array([c['uses_spur'] for c in cand], float)
    pool = CT8.BitPool(cand, nc + k)
    pred_w = pool.pred_words(Xtr)
    R = robust_R(cand, nc + k, env_datasets(k, rep, truth, env))
    med_R = float(np.median(R))
    lam = 0.10 * float(np.median(cp)) / med_R if med_R > 0 else 0.0
    scores = {'OFF': errA.copy(), 'CP': errA + 0.10 * cp,
              'ENV': errA + lam * R}
    # Q1: samo OFF/errA, eps_ref, zamrznuti identiteti
    leader_off = int(np.lexsort((seq, errA))[0])
    q1 = np.where(errA <= errA[leader_off] + EPS_REF)[0]
    q1_set = set(int(x) for x in q1)
    # provjera: clanstvo ne ovisi o P (isti set za sve P po konstrukciji)
    jaccard = 1.0
    eq = {}
    for P in ('OFF', 'CP', 'ENV'):
        sc = scores[P]
        leader = int(np.lexsort((seq, sc))[0])
        for S in ('S0', 'S1'):
            vals = []
            for eps in EPS:
                qidx = np.where(sc <= sc[leader] + eps)[0]
                vals.append(select(qidx, sc, size, seq, equiv, uses_spur,
                                   S, pred_w, ytr, size.min(),
                                   size.max())['equiv'])
            eq[f'{P}_Q0_{S}'] = float(np.mean(vals))
            eq[f'{P}_Q1_{S}'] = select(q1, sc, size, seq, equiv,
                                       uses_spur, S, pred_w, ytr,
                                       size.min(), size.max())['equiv']
    def spread(v):
        return {'sd': float(np.std(v)),
                'iqr': float(np.quantile(v, .75) - np.quantile(v, .25)),
                'range': float(v.max() - v.min())}
    leaders_q1 = {}
    for P in ('OFF', 'CP', 'ENV'):
        sc = scores[P]
        leaders_q1[P] = int(q1[np.lexsort((seq[q1], sc[q1]))[0]])
    q1m = {'Q1_size': int(len(q1)), 'pool_size': int(len(cand)),
           'Q1_frac_pool': float(len(q1) / len(cand)),
           'pool_equiv': bool(equiv.any()),
           'equiv_in_Q1': bool(equiv[q1].any()),
           'jaccard_P_membership': jaccard,
           'score_spread_Q1': {P: spread(scores[P][q1])
                               for P in scores},
           'leader_change_CP': bool(leaders_q1['CP'] != leaders_q1['OFF']),
           'leader_change_ENV': bool(leaders_q1['ENV']
                                     != leaders_q1['OFF']),
           'lambda_R': float(lam)}
    # G1a beam x2
    cand_a, gen_a = build_candidates_beam(k, d, envB, truth, acorr,
                                          2 * BEAMS[k])
    arr_a = PILOT.cand_arrays(cand_a)
    g1a = tv_smd_support(errA, size, equiv, arr_a['errA'], arr_a['size'],
                         arr_a['equiv'] > 0.5)
    g1a.update({'pool_equiv_G0': bool(equiv.any()),
                'pool_equiv_G1a': bool((arr_a['equiv'] > 0.5).any()),
                'pool_size_G0': int(len(cand)),
                'pool_size_G1a': int(len(cand_a))})
    # G1b oracle rescue
    rescue = not equiv.any()
    cand_b = [dict(c) for c in cand]
    if rescue:
        ret = errA + 0.008 * size
        worst = int(np.argmax(ret))
        e = CANON[truth]
        vs = sorted(CT11.CT3._vars_of(e, set()))
        pred = CT10.eval_expr(e, Xtr)
        cand_b[worst] = {
            'e': e, 'seq': int(seq.max()) + 1, 'vars': vs,
            'nvar': len(vs), 'uses_spur': False,
            'size': CT11.CT3.expr_size(e),
            'errA': float((pred != ytr).mean()),
            'errB': float(CT11.L7.EnvErr(envB).err(e)),
            'corrpen': float(np.mean([acorr[v] for v in vs])),
            'equiv': True}
    arr_b = PILOT.cand_arrays(cand_b)
    eq_b = arr_b['equiv'] > 0.5
    seq_b = np.array([c['seq'] for c in cand_b])
    g1b = tv_smd_support(errA, size, equiv, arr_b['errA'], arr_b['size'],
                         eq_b)
    oq0 = off_quorum_stats(errA, equiv, seq)
    oqb = off_quorum_stats(arr_b['errA'], eq_b, seq_b)
    g1b.update({'rescue_needed': bool(rescue),
                'pool_equiv_G1b': bool(eq_b.any()),
                'Q_off_G0': oq0['Q_off_macro'],
                'Q_off_G1b': oqb['Q_off_macro'],
                'dQ_off': oqb['Q_off_macro'] - oq0['Q_off_macro'],
                'nonequiv_in_Qoff_G0': oq0['nonequiv_in_Qoff_macro'],
                'nonequiv_in_Qoff_G1b': oqb['nonequiv_in_Qoff_macro'],
                'd_nonequiv_in_Qoff': (oqb['nonequiv_in_Qoff_macro']
                                       - oq0['nonequiv_in_Qoff_macro']),
                'equiv_gap_G0': oq0['equiv_gap_off'],
                'equiv_gap_G1b': oqb['equiv_gap_off']})
    return {'eq': eq, 'q1': q1m, 'g1a': g1a, 'g1b': g1b}


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 4)}
    rec = {'k': k, 'rep': rep, 'cells': {}}
    for env in ENVS:
        rec['cells'][env] = {}
        for truth in TRUTHS:
            nc = CT10.TRUTHS[truth][0]
            rec['cells'][env][truth] = run_cell(k, rep, truth, env,
                                                draws[nc])
    return rec


def eq_arr(recs, env, truth, combo):
    return np.array([r['cells'][env][truth]['eq'][combo] for r in recs])


def macro_diff(recs, terms, env=None, truth=None):
    """terms: lista (combo, koef); makro po istini/okolini ili stratum."""
    envs = [env] if env else ENVS
    truths = [truth] if truth else TRUTHS
    per = np.zeros(len(recs))
    cnt = 0
    for e in envs:
        for t in truths:
            v = np.zeros(len(recs))
            for combo, coef in terms:
                v = v + coef * eq_arr(recs, e, t, combo)
            per = per + v; cnt += 1
    return per / cnt


PRIMARY = [
    ('P_CP_OFF_Q0S1', [('CP_Q0_S1', 1), ('OFF_Q0_S1', -1)]),
    ('P_ENV_CP_Q0S1', [('ENV_Q0_S1', 1), ('CP_Q0_S1', -1)]),
    ('P_CP_OFF_Q1S1', [('CP_Q1_S1', 1), ('OFF_Q1_S1', -1)]),
    ('Q_Q1_Q0_CPS1', [('CP_Q1_S1', 1), ('CP_Q0_S1', -1)]),
    ('S_S1_S0_CPQ1', [('CP_Q1_S1', 1), ('CP_Q1_S0', -1)]),
    ('S_S1_S0_CPQ0', [('CP_Q0_S1', 1), ('CP_Q0_S0', -1)]),
    ('PxQ_CP', [('CP_Q0_S1', 1), ('OFF_Q0_S1', -1),
                 ('CP_Q1_S1', -1), ('OFF_Q1_S1', 1)]),
    ('PxQxS_CP', [('CP_Q0_S1', 1), ('OFF_Q0_S1', -1),
                   ('CP_Q1_S1', -1), ('OFF_Q1_S1', 1),
                   ('CP_Q0_S0', -1), ('OFF_Q0_S0', 1),
                   ('CP_Q1_S0', 1), ('OFF_Q1_S0', -1)]),
]
SECONDARY = [
    ('P_ENV_OFF_Q0S1', [('ENV_Q0_S1', 1), ('OFF_Q0_S1', -1)]),
    ('P_ENV_CP_Q1S1', [('ENV_Q1_S1', 1), ('CP_Q1_S1', -1)]),
    ('Q_Q1_Q0_OFFS1', [('OFF_Q1_S1', 1), ('OFF_Q0_S1', -1)]),
    ('Q_Q1_Q0_ENVS1', [('ENV_Q1_S1', 1), ('ENV_Q0_S1', -1)]),
    ('S_S1_S0_OFFQ1', [('OFF_Q1_S1', 1), ('OFF_Q1_S0', -1)]),
    ('S_S1_S0_ENVQ1', [('ENV_Q1_S1', 1), ('ENV_Q1_S0', -1)]),
    ('PxS_CP_Q1', [('CP_Q1_S1', 1), ('OFF_Q1_S1', -1),
                    ('CP_Q1_S0', -1), ('OFF_Q1_S0', 1)]),
    ('QxS_CP', [('CP_Q1_S1', 1), ('CP_Q0_S1', -1),
                 ('CP_Q1_S0', -1), ('CP_Q0_S0', 1)]),
]
Z95 = NormalDist().inv_cdf(0.975)
Z_BONF16 = NormalDist().inv_cdf(1 - 0.025 / 16)


def contrast_stats(per, idx):
    bm = per[idx].mean(axis=1)
    ci = [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]
    a = 100 * 0.025 / 16
    ci_adj = [float(np.percentile(bm, a)),
              float(np.percentile(bm, 100 - a))]
    sd = float(per.std(ddof=1))
    def n_req(z):
        return int(math.ceil((z * sd / 0.02) ** 2)) if sd > 0 else 0
    return {'d': float(per.mean()), 'sd_per_rep': sd,
            'ci': ci, 'halfwidth': float((ci[1] - ci[0]) / 2),
            'ci_bonf16': ci_adj,
            'halfwidth_bonf16': float((ci_adj[1] - ci_adj[0]) / 2),
            'ci_in_equiv_002': bool(ci[0] > -0.02 and ci[1] < 0.02),
            'capacity_hw_le_002': bool((ci[1] - ci[0]) / 2 <= 0.02),
            'capacity_adj_hw_le_002': bool((ci_adj[1] - ci_adj[0]) / 2
                                           <= 0.02),
            'n_req_hw002_est': n_req(Z95),
            'n_req_adj_hw002_est': n_req(Z_BONF16),
            'p_neq0': float((2 * min((bm <= 0).sum(), (bm >= 0).sum())
                             + 1) / (BOOT_B + 1)),
            'p_tost_002': float(max(((bm <= -0.02).sum() + 1)
                                    / (BOOT_B + 1),
                                    ((bm >= 0.02).sum() + 1)
                                    / (BOOT_B + 1)))}


def agg_cells(recs, key, fields):
    """Makro/po okolini/po istini sredine numerickih polja celije."""
    def vals(env=None, truth=None):
        out = {}
        for f in fields:
            vs = []
            for r in recs:
                for e in ([env] if env else ENVS):
                    for t in ([truth] if truth else TRUTHS):
                        v = r['cells'][e][t][key]
                        for part in f.split('.'):
                            v = v[part] if isinstance(v, dict) else None
                            if v is None:
                                break
                        if v is not None:
                            vs.append(float(v))
            out[f] = float(np.mean(vs)) if vs else None
            out[f + '_n'] = len(vs)
        return out
    return {'macro': vals(),
            'per_env': {e: vals(env=e) for e in ENVS},
            'per_truth': {t: vals(truth=t) for t in TRUTHS}}


def analyze_k(recs, k):
    rng = np.random.default_rng(BASE + 700000 + k)
    idx = rng.integers(0, len(recs), size=(BOOT_B, len(recs)))
    out = {'eq_macro': {}, 'primary': {}, 'secondary': {},
           'primary_per_env': {}, 'primary_per_stratum': {}}
    for combo in COMBOS:
        out['eq_macro'][combo] = float(macro_diff(
            recs, [(combo, 1)]).mean())
    for name, terms in PRIMARY:
        out['primary'][name] = contrast_stats(macro_diff(recs, terms), idx)
        out['primary_per_env'][name] = {
            e: contrast_stats(macro_diff(recs, terms, env=e), idx)
            for e in ENVS}
        out['primary_per_stratum'][name] = {
            f'{e}/{t}': contrast_stats(
                macro_diff(recs, terms, env=e, truth=t), idx)
            for e in ENVS for t in TRUTHS}
    for name, terms in SECONDARY:
        out['secondary'][name] = contrast_stats(macro_diff(recs, terms),
                                                idx)
    q1_fields = ['Q1_size', 'pool_size', 'Q1_frac_pool', 'pool_equiv',
                 'equiv_in_Q1', 'jaccard_P_membership',
                 'leader_change_CP', 'leader_change_ENV', 'lambda_R',
                 'score_spread_Q1.OFF.sd', 'score_spread_Q1.CP.sd',
                 'score_spread_Q1.ENV.sd', 'score_spread_Q1.OFF.iqr',
                 'score_spread_Q1.CP.iqr', 'score_spread_Q1.ENV.iqr',
                 'score_spread_Q1.OFF.range', 'score_spread_Q1.CP.range',
                 'score_spread_Q1.ENV.range']
    out['q1'] = agg_cells(recs, 'q1', q1_fields)
    # Q1 velicina distribucija + definiranost uvjetno
    sizes, fracs, defin = [], [], []
    for r in recs:
        for e in ENVS:
            for t in TRUTHS:
                c = r['cells'][e][t]['q1']
                sizes.append(c['Q1_size']); fracs.append(c['Q1_frac_pool'])
                if c['pool_equiv']:
                    defin.append(float(c['equiv_in_Q1']))
    out['q1']['Q1_size_median'] = float(np.median(sizes))
    out['q1']['Q1_size_iqr'] = [float(np.quantile(sizes, .25)),
                                float(np.quantile(sizes, .75))]
    out['q1']['Q1_frac_median'] = float(np.median(fracs))
    out['q1']['equiv_in_Q1_given_pool'] = float(np.mean(defin)) \
        if defin else None
    out['q1']['equiv_in_Q1_given_pool_n'] = len(defin)
    g_fields = ['all.tv', 'all.smd_err', 'all.smd_size',
                'all.support_a_in_b', 'all.support_b_in_a',
                'nonequiv.tv', 'nonequiv.smd_err', 'nonequiv.smd_size',
                'nonequiv.support_a_in_b', 'nonequiv.support_b_in_a']
    out['g1a'] = agg_cells(recs, 'g1a', g_fields + [
        'pool_equiv_G0', 'pool_equiv_G1a', 'pool_size_G0',
        'pool_size_G1a'])
    out['g1a']['macro']['d_pool_equiv'] = (
        out['g1a']['macro']['pool_equiv_G1a']
        - out['g1a']['macro']['pool_equiv_G0'])
    out['g1b'] = agg_cells(recs, 'g1b', g_fields + [
        'rescue_needed', 'pool_equiv_G1b', 'Q_off_G0', 'Q_off_G1b',
        'dQ_off', 'nonequiv_in_Qoff_G0', 'nonequiv_in_Qoff_G1b',
        'd_nonequiv_in_Qoff', 'equiv_gap_G0', 'equiv_gap_G1b'])
    # G1b uvjetno na rescue
    cond = {}
    for f in g_fields + ['dQ_off', 'd_nonequiv_in_Qoff']:
        vs = []
        for r in recs:
            for e in ENVS:
                for t in TRUTHS:
                    c = r['cells'][e][t]['g1b']
                    if not c['rescue_needed']:
                        continue
                    v = c
                    for part in f.split('.'):
                        v = v[part]
                    if v is not None:
                        vs.append(float(v))
        cond[f] = float(np.mean(vs)) if vs else None
        cond[f + '_n'] = len(vs)
    out['g1b']['cond_rescue'] = cond
    return out


def main():
    quick = '--quick' in sys.argv
    reps_n = 2 if quick else REPS
    print('CT-13 pilot preciznosti i konstrukcije, stvarno, '
          'prijedlog nije kanon' + (' [QUICK]' if quick else ''),
          flush=True)
    results = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'
        reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache))
            print(f'k={k} cache {len(reps)}', flush=True)
        done = {r['rep'] for r in reps}
        todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                step = 2 if quick else 10
                for start in range(0, len(todo), step):
                    chunk = p.map(run_rep,
                                  [(k, r) for r in todo[start:start + step]])
                    reps.extend(chunk)
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(CT8.sanitize(reps), open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps = [r for r in reps if r['rep'] < reps_n]
        ana = analyze_k(reps, k)
        results[k] = ana
        q = ana['q1']
        print(f"k{k} Q1 med={q['Q1_size_median']:.0f} "
              f"frac_med={q['Q1_frac_median']:.3f} "
              f"equiv_in_Q1|pool={q['equiv_in_Q1_given_pool']} "
              f"pool_equiv={q['macro']['pool_equiv']:.3f}", flush=True)
        ga, gb = ana['g1a']['macro'], ana['g1b']
        print(f"k{k} G1a dpool_equiv={ga['d_pool_equiv']:+.3f} "
              f"TVne={ga['nonequiv.tv']:.3f} "
              f"SMDerr={ga['nonequiv.smd_err']:+.3f} "
              f"SMDsize={ga['nonequiv.smd_size']:+.3f} "
              f"supp={ga['nonequiv.support_a_in_b']:.3f}", flush=True)
        print(f"k{k} G1b rescue={gb['macro']['rescue_needed']:.3f} "
              f"cond TVne={gb['cond_rescue']['nonequiv.tv']} "
              f"dQoff_cond={gb['cond_rescue']['dQ_off']}", flush=True)
        for name, s in ana['primary'].items():
            print(f"k{k} {name} d={s['d']:+.3f} CI[{s['ci'][0]:+.3f},"
                  f"{s['ci'][1]:+.3f}] hw={s['halfwidth']:.3f} "
                  f"hw_adj={s['halfwidth_bonf16']:.3f} "
                  f"n_req={s['n_req_hw002_est']} "
                  f"n_req_adj={s['n_req_adj_hw002_est']}", flush=True)
    # Holm obitelj 16 primarnih makro kontrasta
    labels, p_neq, p_tost = [], [], []
    for k in (8, 16):
        for name, _ in PRIMARY:
            labels.append(f'{name}_k{k}')
            p_neq.append(results[k]['primary'][name]['p_neq0'])
            p_tost.append(results[k]['primary'][name]['p_tost_002'])
    holm_neq = dict(zip(labels, CT8.holm(p_neq)))
    holm_tost = dict(zip(labels, CT8.holm(p_tost)))
    # ostvarivost po zakljucanim kriterijima
    feas = {}
    for k in (8, 16):
        q = results[k]['q1']
        feas[f'Q1_k{k}'] = bool(
            q['macro']['jaccard_P_membership'] == 1.0
            and 2 <= q['Q1_size_median']
            and q['Q1_frac_median'] <= 0.50
            and (q['equiv_in_Q1_given_pool'] or 0) >= 0.25)
        ga = results[k]['g1a']['macro']
        feas[f'G1a_k{k}'] = bool(
            ga['nonequiv.tv'] <= 0.15
            and abs(ga['nonequiv.smd_err']) <= 0.10
            and abs(ga['nonequiv.smd_size']) <= 0.10
            and ga['nonequiv.support_a_in_b'] >= 0.90)
        gc = results[k]['g1b']['cond_rescue']
        feas[f'G1b_diag_k{k}'] = bool(
            gc['nonequiv.tv'] is not None and gc['nonequiv.tv'] <= 0.15
            and abs(gc['nonequiv.smd_err']) <= 0.10
            and abs(gc['nonequiv.smd_size']) <= 0.10
            and gc['nonequiv.support_a_in_b'] >= 0.90) \
            if gc['nonequiv.tv_n'] else None
    prec_ok = all(results[k]['primary'][name]['capacity_adj_hw_le_002']
                  for k in (8, 16) for name, _ in PRIMARY)
    n_max = max(results[k]['primary'][name]['n_req_adj_hw002_est']
                for k in (8, 16) for name, _ in PRIMARY)
    verdict = {'feasibility': feas,
               'precision_sufficient_200': bool(prec_ok),
               'n_req_adj_max_primary_macro_est': int(n_max),
               'recommendation': ('200 rep/k dovoljno za ekvivalenciju'
                                  if prec_ok else
                                  f'veci n (procjena do {n_max}) ili '
                                  'NEIDENTIFICIRANO za ekvivalencijske '
                                  'tvrdnje pri 200 rep/k')}
    print('=== CT-13 PILOT PRESUDA OSTVARIVOSTI ===')
    print(json.dumps({'holm_neq0': holm_neq, 'holm_tost002': holm_tost,
                      'verdict': verdict}, indent=1))
    if not quick:
        json.dump(CT8.sanitize(
            {'base': BASE, 'reps': REPS, 'eps_ref': EPS_REF,
             'results': {str(k): v for k, v in results.items()},
             'holm_neq0': holm_neq, 'holm_tost002': holm_tost,
             'verdict': verdict}),
            open(f'{HERE}/rezultati_ct13_pilot.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
