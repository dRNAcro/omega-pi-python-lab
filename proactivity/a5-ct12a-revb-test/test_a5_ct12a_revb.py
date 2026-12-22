#!/usr/bin/env python3
"""
CT-12A Rev B Correlation Inversion (signalna intervencija).
STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7.
Svi kriteriji zakljucani u ovom docstringu PRIJE izvedbe.
Kontekst AR152-AR154, CT-12A pilot, D_quorum revizija.

OGRANICENA TVRDNJA: B_SWAP je ORACLE signalna intervencija na
dodjelu CorrPen signala na istom zamrznutom poolu (kod zna uzrocne
varijable), NE podatkovna okolina. Inverzija D_CP ugradena je
konstrukcijom i nije nalaz. Test smije nositi samo tvrdnju:
korisnost CorrPena funkcija je informativnosti signala o
ispravnosti. Ne smije nositi: CorrPen pada u okolini koja okrece
korelacijsku strukturu. Podatkovna B ostaje neidentificirana.

DIZAJN: 200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026128000 (ne pilot 2026127000, ne CT-11 2026126000),
upareni CRN (isti draws po rep/nc preko istina; isti pool preko
konstrukcija/uvjeta/eps). Istine AND2/XOR2/ANDOR4/ORAND4.
Aparat CT-11 G1: OLD podaci (mamci agree=0.90 kopiraju oznaku),
zamrznuti pool generacija errA+0.008*size bez CorrPena, proxy RA
selektor kao CT-8/CT-10/CT-11. Konstrukcije na istom poolu:
 A=A_OLD izvorni acorr; B=B_SWAP primarna (uzrocne varijable
 dobivaju najvece acorr mamaca, multiskup acorr ocuvan);
 B_RANKINV robusnost (obrnuti acorr rangovi); B_PERM kontrola
 (slucajna permutacija acorr, zakljucan rng po rep/istini).
Uvjeti (ranking score): ON errA+0.10*CP_konstrukcije;
 OFF errA (lambda=0, bez renormalizacije, identican svim
 konstrukcijama); PLACEBO errA+0.10*CP_perm (numericki identican
 ON pod B_PERM, izvijesta se kao placebo provjera prema OFF);
 INV_A/INV_B errA-0.10*CP dijagnostika za A i B_SWAP.
Eps makro {0.01,0.02,0.05} jednake tezine za EQ estimand;
D_quorum gate samo eps=0.01.

KONSTRUKCIJSKI GATE PRIJE FUNKCIONALNE PRESUDE (po k, B_SWAP):
 K1 po istini (pilot limiti): |pool_equiv_B-pool_equiv_A|<=0.05,
   rel. razlika pool size<=0.10, SMD errA<=0.10, SMD size<=0.10.
 K2 po istini: TV joint histograma (errA x size) equiv i
   non-equiv <=0.15, |razlika OFF rank percentila najboljeg
   ekvivalenta|<=0.10, |log(Q_OFF_B/Q_OFF_A)| eps0.02<=0.35,
   |razlika udjela equiv kandidata|<=0.02.
 K3: D_CP=E[CP|equiv]-E[CP|non-equiv] cijeli pool, sredina preko
   definiranih repova po istini, makro sredina preko istina:
   D_A_makro*D_B_makro<0, |D_B_makro|>=0.10, predznak invertiran
   (D_A<0<D_B) u >=3/4 istine.
 MD-1 po (k,istina,eps=0.01): n_def>=50 i p_def>=0.25 od 200,
   n_def = repovi s >=1 equiv i >=1 non-equiv u OFF kvorumu
   errA<=min(errA)+0.01; D_Q sredina preko definiranih repova.
   MD-1 trazi se za sve 4 istine.
 MD-2 po istini: |p_def^A-p_def^B|<=0.05 i 100% identicni
   identifikatori (rep indeksi) definiranih ponavljanja A/B_SWAP.
 MD-3 po istini: D_Q^A<0<D_Q^B uz |D_Q^B|>=0.05; prolaz >=3/4
   istine po k; cetvrta prijavljena, ne izbacuje se iz
   funkcionalnog makroestimanda.
 MD-4: bilo koji obvezni gate pad (K1/K2 bilo koja istina, K3,
   MD-1 bilo koja istina, MD-2 bilo koja istina, MD-3 <3/4) =>
   CONSTRUCTION_GATE_FAIL, neidentificirano za taj k, bez zamjene
   seeda/povecanja repova/sirenja eps/promjene B_SWAP/snizavanja
   praga. EQ brojevi tada samo deskriptivni, bez presude za taj k.
 Strata suprotnost (errA binovi [0,.1,.2] x size [5], tezina
   strata s |D_B_stratum|>=0.05 i suprotnim predznakom od A)
   deskriptivna, nije gate.
 Omjer doza |D_B/D_A| (pool i D_quorum eps0.01) obvezno uz Delta_B.

PRIMARNI ESTIMAND bezuvjetno preko svih 200 repova, zasebno k:
 Delta_A = makro EQ(ON_A)-EQ(OFF), Delta_B = makro
 EQ(ON_B_SWAP)-EQ(OFF), I = Delta_A-Delta_B; makro jednake tezine
 preko 4 istine x 3 eps (12 celija), per-rep makro pa sredina.
 Upareni bootstrap preko repova B=10000, fiksan seed, percentilni
 95% CI. Holm obitelj 4 primarna kontrasta: jednostrani
 bootstrap p za Delta_B<0 (p=P(boot Delta_B>=0)) i I>0.20
 (p=P(boot I<=0.20)) na k8 i k16; p s +1 korekcijom.
 Delta_A>0 pozitivna kontrola: tocka>0 i donja 95% CI>0 (izvan
 Holm obitelji, per AR153).
PRESUDA po k (samo ako gate prolazi), razine AR153:
 POTVRDJENA INVERZIJA: Delta_A>0 uz L_CI>0, Delta_B<0 uz
   Holm p<0.05, I>0.20 uz Holm p<0.05 (test granice 0.20).
 SNAZNA INVERZIJA: potvrdena + Delta_B<=-0.10 (uz omjer doza).
 ROBUSNOST: L_CI(Delta_B)>-0.02 i U_CI(I)<0.10.
 Inace MJESOVITO/NEODLUCENO. Ukupna presuda razine trazi isti
 zakljucak na oba k; ako se k razilaze, ukupno MJESOVITO po k.
 Bez sekundarnih potvrdjujucih hipoteza; sve sekundarno
 deskriptivno s CI (bootstrap, bez Holm): Delta po istini/eps,
 B_RANKINV Delta, B_PERM/PLACEBO Delta prema OFF, INV Delta,
 dekompozicija.

DEKOMPOZICIJA obvezna deskriptivno po konstrukciji (A, B_SWAP,
 B_RANKINV, B_PERM) x ON/OFF x istina x eps: dostupnost
 P(equiv in pool), pristup P(equiv in quorum) bezuvjetno i
 P(equiv in quorum|equiv in pool) s nazivnikom, odabir
 P(selected equiv|equiv in quorum) s nazivnikom, uses_spur,
 Q medijan, size sredina, CF sredina. Makro dekompozicija
 A/B_SWAP ON/OFF preko istina x eps deskriptivno.
OGRADE: aparatski rezultat, beam pool, proxy RA, dizajnerove
 istine/reprezentacije, oracle signalna B, doza asimetricna,
 D_quorum uvjetovan na definiranost; bezuvjetnu presudu donosi
 EQ preko svih 200 repova. Nista nije kanon bez Danijelova
 odobrenja.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct12a-pilot')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct11-corrpen-isolation')
import test_a5_ct12a_pilot as PILOT
CT11 = PILOT.CT11; CT10 = PILOT.CT10; CT8 = PILOT.CT8

BASE = 2026128000
REPS = 200
TRUTHS = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
EPS = [0.01, 0.02, 0.05]
CONSTR = ['A_OLD', 'B_SWAP', 'B_RANKINV', 'B_PERM']
# score kljucevi u evaluate_pool; ON_<konstrukcija>, OFF zajednicki
SCORES = ['OFF', 'ON_A_OLD', 'ON_B_SWAP', 'ON_B_RANKINV', 'ON_B_PERM',
          'INV_A_OLD', 'INV_B_SWAP']
HERE = os.path.dirname(os.path.abspath(__file__))
BOOT_B = 10000


def d_quorum01(arr, cp):
    errA, eq = arr['errA'], arr['equiv'] > 0.5
    m = errA <= errA.min() + 0.01
    if (m & eq).any() and (m & ~eq).any():
        return float(cp[m & eq].mean() - cp[m & ~eq].mean())
    return None


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 4)}
    rec = {'k': k, 'rep': rep, 'cells': {}}
    for ti, truth in enumerate(TRUTHS):
        nc = CT10.TRUTHS[truth][0]
        d, envB, Xtr, ytr, evals, decoy = CT10.dataset(
            k, truth, 'OLD', draws[nc])
        acorr = CT11.acorr_of(d, nc + k)
        cand, gen = CT11.build_candidates(k, d, envB, truth, acorr, 0.0)
        arr = PILOT.cand_arrays(cand)
        rng = np.random.default_rng(BASE + 500000 + 10000 * k + 100 * rep + ti)
        perm = rng.permutation(len(acorr))
        variants = {'A_OLD': None,
                    'B_SWAP': PILOT.swap_acorr(acorr, nc),
                    'B_RANKINV': PILOT.rankinv_acorr(acorr),
                    'B_PERM': [acorr[i] for i in perm]}
        cps, gate = {}, {}
        for name, ac in variants.items():
            cp = arr['cp'] if ac is None else PILOT.cp_from_acorr(arr['vars'], ac)
            cps[name] = cp
            s = PILOT.summarize(arr, cp)
            s['d_quorum01'] = d_quorum01(arr, cp)
            s['acorr_causal'] = float(np.mean((acorr if ac is None else ac)[:nc]))
            s['acorr_spur'] = float(np.mean((acorr if ac is None else ac)[nc:]))
            gate[name] = s
        errA = arr['errA']
        scores = {'OFF': errA.copy()}
        for name in CONSTR:
            scores[f'ON_{name}'] = errA + 0.10 * cps[name]
        scores['INV_A_OLD'] = errA - 0.10 * cps['A_OLD']
        scores['INV_B_SWAP'] = errA - 0.10 * cps['B_SWAP']
        diag, out = CT11.evaluate_pool(k, cand, truth, Xtr, ytr, evals, scores)
        diag['generated'] = bool(gen)
        rec['cells'][truth] = {'diag': diag, 'gate': gate, 'conds': out}
    return rec


def agg_gate(recs, truth, name):
    cells = [r['cells'][truth]['gate'][name] for r in recs]
    def mean(key):
        vals = [c[key] for c in cells if c[key] is not None]
        return float(np.mean(vals)) if vals else None
    hist_eq = np.mean([c['hist_equiv'] for c in cells if c['hist_equiv']], axis=0) \
        if any(c['hist_equiv'] for c in cells) else None
    hist_ne = np.mean([c['hist_nonequiv'] for c in cells], axis=0)
    strata = {}
    for c in cells:
        for key, v in c['strata'].items():
            s = strata.setdefault(key, [0.0, 0.0])
            s[0] += v['w'] * v['d']; s[1] += v['w']
    dq = [c['d_quorum01'] for c in cells]
    defined_ids = [i for i, v in enumerate(dq) if v is not None]
    return {
        'pool_equiv': mean('pool_equiv'), 'pool_size': mean('pool_size'),
        'equiv_frac': mean('equiv_frac'),
        'errA_mean': mean('errA_mean'), 'errA_sd': mean('errA_sd'),
        'size_mean': mean('size_mean'), 'size_sd': mean('size_sd'),
        'd_cp': mean('d_cp'), 'best_eq_rank_pct': mean('best_eq_rank_pct'),
        'q_off': mean('q_off'),
        'acorr_causal': mean('acorr_causal'), 'acorr_spur': mean('acorr_spur'),
        'hist_equiv': hist_eq.tolist() if hist_eq is not None else None,
        'hist_nonequiv': hist_ne.tolist(),
        'strata_d': {key: v[0] / v[1] for key, v in strata.items() if v[1] > 0},
        'strata_w': {key: v[1] for key, v in strata.items()},
        'd_quorum01': float(np.mean([dq[i] for i in defined_ids]))
                       if defined_ids else None,
        'n_def': len(defined_ids), 'p_def': len(defined_ids) / len(cells),
        'defined_ids': defined_ids,
    }


def tv(p, q):
    if p is None or q is None:
        return None
    return float(0.5 * np.sum(np.abs(np.array(p) - np.array(q))))


def gate_k(recs):
    """Konstrukcijski gate za B_SWAP (primarna); RANKINV/PERM deskriptivno."""
    agg = {(t, n): agg_gate(recs, t, n) for t in TRUTHS for n in CONSTR}
    out = {'agg': {f'{t}_{n}': {kk: vv for kk, vv in agg[(t, n)].items()
                                if kk != 'defined_ids'}
                   for t in TRUTHS for n in CONSTR},
           'per_truth': {}, 'constructions': {}}
    for name in ('B_SWAP', 'B_RANKINV', 'B_PERM'):
        rows = {}
        for t in TRUTHS:
            a, b = agg[(t, 'A_OLD')], agg[(t, name)]
            # strata suprotnost s pragom velicine, deskriptivno
            tot = opp = 0.0
            for key, w in b['strata_w'].items():
                if key in a['strata_d'] and key in b['strata_d'] \
                        and abs(b['strata_d'][key]) >= 0.05:
                    tot += w
                    if a['strata_d'][key] * b['strata_d'][key] < 0:
                        opp += w
            rows[t] = {
                'd_pool_equiv': abs(b['pool_equiv'] - a['pool_equiv']),
                'rel_pool_size': abs(b['pool_size'] - a['pool_size']) / a['pool_size'],
                'smd_errA': abs(b['errA_mean'] - a['errA_mean']) / max(a['errA_sd'], 1e-9),
                'smd_size': abs(b['size_mean'] - a['size_mean']) / max(a['size_sd'], 1e-9),
                'tv_equiv': tv(a['hist_equiv'], b['hist_equiv']),
                'tv_nonequiv': tv(a['hist_nonequiv'], b['hist_nonequiv']),
                'd_rankpct': abs(b['best_eq_rank_pct'] - a['best_eq_rank_pct']),
                'log_q_ratio': abs(float(np.log(max(b['q_off'], .5) / max(a['q_off'], .5)))),
                'd_equiv_frac': abs(b['equiv_frac'] - a['equiv_frac']),
                'd_cp_a': a['d_cp'], 'd_cp_b': b['d_cp'],
                'd_q_a': a['d_quorum01'], 'd_q_b': b['d_quorum01'],
                'n_def_a': a['n_def'], 'n_def_b': b['n_def'],
                'p_def_a': a['p_def'], 'p_def_b': b['p_def'],
                'ids_identical': a['defined_ids'] == b['defined_ids'],
                'strata_opp_frac_mag': opp / tot if tot else None,
                'n_strata': len(b['strata_d']),
            }
            r = rows[t]
            r['K1'] = bool(r['d_pool_equiv'] <= 0.05 and r['rel_pool_size'] <= 0.10
                           and r['smd_errA'] <= 0.10 and r['smd_size'] <= 0.10)
            r['K2'] = bool(r['tv_equiv'] <= 0.15 and r['tv_nonequiv'] <= 0.15
                           and r['d_rankpct'] <= 0.10 and r['log_q_ratio'] <= 0.35
                           and r['d_equiv_frac'] <= 0.02)
            r['MD1'] = bool(r['n_def_b'] >= 50 and r['p_def_b'] >= 0.25
                            and r['n_def_a'] >= 50 and r['p_def_a'] >= 0.25)
            r['MD2'] = bool(abs(r['p_def_a'] - r['p_def_b']) <= 0.05
                            and r['ids_identical'])
            r['MD3'] = bool(r['d_q_a'] is not None and r['d_q_b'] is not None
                            and r['d_q_a'] < 0 < r['d_q_b']
                            and abs(r['d_q_b']) >= 0.05)
            r['inv_truth'] = bool(r['d_cp_a'] < 0 < r['d_cp_b'])
        d_a = float(np.mean([rows[t]['d_cp_a'] for t in TRUTHS]))
        d_b = float(np.mean([rows[t]['d_cp_b'] for t in TRUTHS]))
        def _m(key):
            vals = [rows[t][key] for t in TRUTHS if rows[t][key] is not None]
            return float(np.mean(vals)) if vals else None
        dq_a = _m('d_q_a'); dq_b = _m('d_q_b')
        k3 = bool(d_a * d_b < 0 and abs(d_b) >= 0.10
                  and sum(rows[t]['inv_truth'] for t in TRUTHS) >= 3)
        gate_pass = bool(all(rows[t]['K1'] and rows[t]['K2'] and rows[t]['MD1']
                             and rows[t]['MD2'] for t in TRUTHS)
                         and k3
                         and sum(rows[t]['MD3'] for t in TRUTHS) >= 3)
        out['constructions'][name] = {
            'rows': rows, 'd_cp_a_macro': d_a, 'd_cp_b_macro': d_b,
            'd_q_a_macro': dq_a, 'd_q_b_macro': dq_b,
            'dose_ratio_pool': abs(d_b / d_a) if d_a else None,
            'dose_ratio_quorum': abs(dq_b / dq_a) if dq_a and dq_b is not None else None,
            'K3': k3, 'n_inv_truths': int(sum(rows[t]['inv_truth'] for t in TRUTHS)),
            'n_md3_truths': int(sum(rows[t]['MD3'] for t in TRUTHS)),
            'gate_pass': gate_pass}
    out['gate_pass'] = out['constructions']['B_SWAP']['gate_pass']
    return out


def eq_arr(recs, score):
    """(rep, truth, eps) EQ."""
    X = np.zeros((len(recs), len(TRUTHS), len(EPS)))
    for i, r in enumerate(recs):
        for ti, t in enumerate(TRUTHS):
            for ei, eps in enumerate(EPS):
                X[i, ti, ei] = r['cells'][t]['conds'][score][f'{eps:g}']['equiv']
    return X


def boot_stats(per_rep, idx):
    bm = per_rep[idx].mean(axis=1)
    return {'d': float(per_rep.mean()),
            'ci': [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
            'boot': bm}


def analyze_k(recs, k):
    rng = np.random.default_rng(BASE + 700000 + k)
    idx = rng.integers(0, len(recs), size=(BOOT_B, len(recs)))
    eq = {s: eq_arr(recs, s) for s in SCORES}
    off = eq['OFF'].reshape(len(recs), -1).mean(axis=1)
    def delta(score):
        return boot_stats(eq[score].reshape(len(recs), -1).mean(axis=1) - off, idx)
    d_a, d_b = delta('ON_A_OLD'), delta('ON_B_SWAP')
    inter = boot_stats((eq['ON_A_OLD'] - eq['ON_B_SWAP'])
                       .reshape(len(recs), -1).mean(axis=1), idx)
    # jednostrani bootstrap p (primarni kontrasti)
    p_db = float(((d_b['boot'] >= 0).sum() + 1) / (BOOT_B + 1))
    p_i = float(((inter['boot'] <= 0.20).sum() + 1) / (BOOT_B + 1))
    out = {'eq_off_macro': float(off.mean()),
           'eq_on_a_macro': float(eq['ON_A_OLD'].mean()),
           'eq_on_b_macro': float(eq['ON_B_SWAP'].mean()),
           'delta_a': {kk: vv for kk, vv in d_a.items() if kk != 'boot'},
           'delta_b': {kk: vv for kk, vv in d_b.items() if kk != 'boot'},
           'interaction': {kk: vv for kk, vv in inter.items() if kk != 'boot'},
           'p_delta_b_one_sided': p_db, 'p_interaction_one_sided': p_i,
           'secondary': {}, 'decomp': {}, 'decomp_macro': {}}
    # sekundarno deskriptivno: po istini/eps Delta A/B, ostale konstrukcije/uvjeti
    for ti, t in enumerate(TRUTHS):
        for label, score in (('A', 'ON_A_OLD'), ('B', 'ON_B_SWAP')):
            per = (eq[score][:, ti, :] - eq['OFF'][:, ti, :]).mean(axis=1)
            s = boot_stats(per, idx)
            out['secondary'][f'delta_{label}_{t}'] = {
                kk: vv for kk, vv in s.items() if kk != 'boot'}
    for ei, eps in enumerate(EPS):
        for label, score in (('A', 'ON_A_OLD'), ('B', 'ON_B_SWAP')):
            per = (eq[score][:, :, ei] - eq['OFF'][:, :, ei]).mean(axis=1)
            s = boot_stats(per, idx)
            out['secondary'][f'delta_{label}_eps{eps:g}'] = {
                kk: vv for kk, vv in s.items() if kk != 'boot'}
    for label, score in (('RANKINV', 'ON_B_RANKINV'), ('PERM_PLACEBO', 'ON_B_PERM'),
                         ('INV_A', 'INV_A_OLD'), ('INV_B', 'INV_B_SWAP')):
        s = delta(score)
        out['secondary'][f'delta_{label}'] = {
            kk: vv for kk, vv in s.items() if kk != 'boot'}
        out['secondary'][f'eq_{label}'] = float(eq[score].mean())
    # dekompozicija
    for name in CONSTR:
        for cond, score in (('ON', f'ON_{name}'), ('OFF', 'OFF')):
            macro_rows = []
            for t in TRUTHS:
                diags = [r['cells'][t]['diag'] for r in recs]
                pe = np.array([d['pool_equiv'] for d in diags])
                for eps in EPS:
                    rr = [r['cells'][t]['conds'][score][f'{eps:g}'] for r in recs]
                    eqv = np.array([x['equiv'] for x in rr])
                    ein = np.array([x['equiv_in'] for x in rr])
                    entry = {
                        'pool_equiv_rate': float(pe.mean()),
                        'access_uncond': float(ein.mean()),
                        'access_given_pool': float(ein[pe].mean()) if pe.any() else None,
                        'access_n': int(pe.sum()),
                        'select_given_in': float(eqv[ein].mean()) if ein.any() else None,
                        'select_n': int(ein.sum()),
                        'eq': float(eqv.mean()),
                        'Q_median': float(np.median([x['Q'] for x in rr])),
                        'uses_spur': float(np.mean([x['uses_spur'] for x in rr])),
                        'size': float(np.mean([x['size'] for x in rr])),
                        'cf': float(np.nanmean([x['cf'] for x in rr]))}
                    out['decomp'][f'{name}_{cond}_{t}_eps{eps:g}'] = entry
                    macro_rows.append(entry)
            def m(key):
                vals = [e[key] for e in macro_rows if e[key] is not None]
                return float(np.mean(vals)) if vals else None
            out['decomp_macro'][f'{name}_{cond}'] = {
                key: m(key) for key in macro_rows[0] if not key.endswith('_n')}
            out['decomp_macro'][f'{name}_{cond}']['access_n_total'] = int(
                sum(e['access_n'] for e in macro_rows))
            out['decomp_macro'][f'{name}_{cond}']['select_n_total'] = int(
                sum(e['select_n'] for e in macro_rows))
    return out


def verdict_k(gate, ana, holm_db, holm_i):
    if not gate['gate_pass']:
        return 'CONSTRUCTION_GATE_FAIL_NEIDENTIFICIRANO'
    da, db, inter = ana['delta_a'], ana['delta_b'], ana['interaction']
    confirmed = bool(da['d'] > 0 and da['ci'][0] > 0
                     and db['d'] < 0 and holm_db < 0.05
                     and inter['d'] > 0.20 and holm_i < 0.05)
    if confirmed and db['d'] <= -0.10:
        return 'SNAZNA_INVERZIJA'
    if confirmed:
        return 'POTVRDJENA_INVERZIJA'
    if db['ci'][0] > -0.02 and inter['ci'][1] < 0.10:
        return 'ROBUSNOST_PODRZANA'
    return 'MJESOVITO_NEODLUCENO'


def main():
    quick = '--quick' in sys.argv
    reps_n = 2 if quick else REPS
    print('CT-12A Rev B, stvarno, prijedlog nije kanon'
          + (' [QUICK]' if quick else ''), flush=True)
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
                    chunk = p.map(run_rep, [(k, r) for r in todo[start:start + step]])
                    reps.extend(chunk)
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(CT8.sanitize(reps), open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps = [r for r in reps if r['rep'] < reps_n]
        gate = gate_k(reps)
        ana = analyze_k(reps, k)
        results[k] = {'gate': gate, 'analysis': ana}
        g = gate['constructions']['B_SWAP']
        print(f"k{k} GATE pass={gate['gate_pass']} D_A={g['d_cp_a_macro']:+.3f} "
              f"D_B={g['d_cp_b_macro']:+.3f} doza={g['dose_ratio_pool']:.3f} "
              f"DQ_A={g['d_q_a_macro']} DQ_B={g['d_q_b_macro']} "
              f"K3={g['K3']} MD3={g['n_md3_truths']}/4", flush=True)
        for t in TRUTHS:
            r = g['rows'][t]
            print(f"  {t} K1={r['K1']} K2={r['K2']} MD1={r['MD1']} "
                  f"(n_def {r['n_def_a']}/{r['n_def_b']}) MD2={r['MD2']} "
                  f"MD3={r['MD3']} D_Q {r['d_q_a']}->{r['d_q_b']}",
                  flush=True)
        print(f"k{k} EQ OFF={ana['eq_off_macro']:.3f} ON_A={ana['eq_on_a_macro']:.3f} "
              f"ON_B={ana['eq_on_b_macro']:.3f} "
              f"dA={ana['delta_a']['d']:+.3f} CI{ana['delta_a']['ci']} "
              f"dB={ana['delta_b']['d']:+.3f} CI{ana['delta_b']['ci']} "
              f"I={ana['interaction']['d']:+.3f} CI{ana['interaction']['ci']}",
              flush=True)
    # Holm 4 primarna kontrasta: dB k8, I k8, dB k16, I k16
    labels = ['delta_b_k8', 'interaction_k8', 'delta_b_k16', 'interaction_k16']
    ps = [results[8]['analysis']['p_delta_b_one_sided'],
          results[8]['analysis']['p_interaction_one_sided'],
          results[16]['analysis']['p_delta_b_one_sided'],
          results[16]['analysis']['p_interaction_one_sided']]
    holm = dict(zip(labels, CT8.holm(ps)))
    verdicts = {}
    for k in (8, 16):
        verdicts[f'k{k}'] = verdict_k(results[k]['gate'], results[k]['analysis'],
                                      holm[f'delta_b_k{k}'],
                                      holm[f'interaction_k{k}'])
    if verdicts['k8'] == verdicts['k16']:
        overall = verdicts['k8']
    elif 'CONSTRUCTION_GATE_FAIL_NEIDENTIFICIRANO' in verdicts.values():
        overall = 'NEIDENTIFICIRANO_ZA_JEDAN_K_MJESOVITO'
    else:
        overall = 'MJESOVITO_PO_K'
    print('=== CT-12A Rev B PRESUDA ===')
    print(json.dumps({'holm_primary': holm, 'p_raw': dict(zip(labels, ps)),
                      'verdicts': verdicts, 'overall': overall}, indent=1))
    if not quick:
        json.dump(CT8.sanitize(
            {'base': BASE, 'reps': REPS,
             'results': {str(k): v for k, v in results.items()},
             'holm_primary': holm, 'p_raw': dict(zip(labels, ps)),
             'verdicts': verdicts, 'overall': overall}),
            open(f'{HERE}/rezultati_ct12a_revb.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
