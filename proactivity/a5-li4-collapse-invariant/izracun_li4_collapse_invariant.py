#!/usr/bin/env python3
"""
LI-4 Collapse Invariant Test - STVARNO izvedene odluke,
PRIJEDLOG, nije kanon. 2026-12-15.
Copilotova presuda AR118: LI-3 je kolaps A->D (95.5%/100%),
sljedeci test ne prati putanje nego invarijante kroz kolaps:
postoji li X takav da X(A) ~= X(D) iako I(A) != I(D)?
Mjeriti Omega-core strukturu, ConPsi obrasce, kvorumske
clanove, TQ preferencije. Kriterij Copilota: invariant
retention > 0 na oba k.

OPERACIONALIZACIJA (zakljucana prije pokretanja ovog izracuna;
podaci su stvarno izvedene odluke testa identiteta, 200
ponavljanja po k, k=8 BEAM=128 / k=16 BEAM=512, CORR=4,
bez novog searcha, ista data/CRN, nije svjeza potvrda):
  A-stanje = W50 referenca (vodja = referentni izraz).
  D-stanje = W85, ograniceno na ponavljanja gdje je vodja
  klasa D (neekvivalentan, nije obje uzrocne; LI-3 klase).
  Null = W85_perm (permutirane oznake druge okoline, isti
  rep) - kontrola aparata/gramatike: X koji je jednak u A,
  D i perm invarijanta je aparata, ne ocuvana jezgra.
  Primarni kandidati X (po ponavljanju, iz cachea):
   vodja: both_causal, causal_distinct/2, spur_distinct,
          leader_size (#literala), var_jaccard vs ref
   kvorum (razliciti izrazi eps-kvoruma): frac_both_causal,
          causal_literal_share, mean_member_size,
          frac_any_causal, frac_pure_spur
   ConPsi/referenca: RCmask (poznati artefakt maske),
          RCexpr (ref izraz u kvorumu), delta_ref<=eps
   TQ/score: logQ, accept_TQstar (24/96), leader_score
   kontrola performanse: cf, equiv
  Invariant retention (normalizirano null-om):
    R = (mean_D - mean_perm) / (mean_A - mean_perm)
  R=1: D zadrzava A-vrijednost u odnosu na null;
  R=0: D je na null razini; R<0: D je prosao null.
  Identificirano samo ako |mean_A-mean_perm| >= 0.05
  (inace A i null se ne razlikuju pa R nije mjera jezgre;
  takav X uz |mean_D-mean_A| malen = invarijanta aparata).
  Bootstrap upareni preko ponavljanja (A,D,perm isti rep),
  10000, fiksni seed; Holm korekcija za D-vs-perm razlike
  primarnih kandidata unutar k.

KRITERIJI (prije pokretanja, po k):
  JAKA invarijanta: identificiran X s R>=0.50 i donja
  granica CI95(R)>0.25.
  DJELOMICNA retencija: R>0.20 i donja granica CI95>0
  (pojacani Copilotov retention>0).
  LI-4 PODRZAN ako postoji barem jedan (ne-artefakt,
  tj. ne RCmask i ne kontrola performanse) X s djelomicnom
  retencijom na OBA k; JAKO podrzan ako jaka invarijanta
  na oba k. Inace: potpuna reorganizacija / samo aparat.
  Replikacija: generated 196/197, ekviv W85 6/0, CF W85
  0.071/0.032, accept Q<=2 W85 2/0 (odstupanje = stani).
Ograde: A=W50 vodja je referenca po konstrukciji; D
podskup uvjetovan ishodom; perm null mijenja okolinu ne
samo identitet; kvorum clanovi = razliciti izrazi iz
cachea; jedna os CORR=4; beam raste s k; okolinu dao
dizajner. X kandidati izbor su dizajnera.
"""
import ast, json, math, os
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = '/home/hatch/workspace/proactivity/a5-identity-rc'
TQSTAR = {8: 24, 16: 96}
EPS = 0.02
REPLICATION = {8: (196, 6, 0.071, 2), 16: (197, 0, 0.032, 0)}

def expr_vars(e, out=None):
    if out is None: out = []
    if e[0] == 'lit': out.append(e[1])
    elif e[0] == 'not': expr_vars(e[1], out)
    else: expr_vars(e[1], out); expr_vars(e[2], out)
    return out

def features(rec, ref_leader):
    leader = ast.literal_eval(rec['leader'])
    lv = expr_vars(leader)
    members = [ast.literal_eval(s) for s in rec['qexpr']]
    mvars = [expr_vars(m) for m in members]
    all_lits = [v for vs in mvars for v in vs]
    f = {
        'both_causal': float(rec['both_causal']),
        'causal_distinct': len({v for v in lv if v < 2}) / 2,
        'spur_distinct': float(len({v for v in lv if v >= 2})),
        'leader_size': float(len(lv)),
        'var_jaccard': float(rec['var_jaccard']),
        'frac_both_causal': float(np.mean(
            [{0, 1} <= set(vs) for vs in mvars])) if mvars else 0.0,
        'frac_any_causal': float(np.mean(
            [bool({0, 1} & set(vs)) for vs in mvars])) if mvars else 0.0,
        'frac_pure_spur': float(np.mean(
            [not ({0, 1} & set(vs)) for vs in mvars])) if mvars else 0.0,
        'causal_literal_share': (float(np.mean([v < 2 for v in all_lits]))
                                 if all_lits else 0.0),
        'mean_member_size': float(np.mean([len(vs) for vs in mvars]))
                            if mvars else 0.0,
        'RCmask': float(rec['RC']),
        'RCexpr': float(ref_leader in rec['qexpr']),
        'delta_ref_le_eps': float(rec['delta_ref'] <= EPS),
        'logQ': math.log1p(rec['Q']),
        'leader_score': float(rec['leader_score']),
        'cf': float(rec['cf']),
        'equiv': float(rec['equiv']),
    }
    return f

CANDIDATES = ['both_causal', 'causal_distinct', 'spur_distinct',
              'leader_size', 'var_jaccard', 'frac_both_causal',
              'frac_any_causal', 'frac_pure_spur',
              'causal_literal_share', 'mean_member_size',
              'RCmask', 'RCexpr', 'delta_ref_le_eps', 'logQ',
              'accept_TQstar', 'leader_score', 'cf', 'equiv']
EXCLUDE_FROM_VERDICT = {'RCmask', 'cf', 'equiv'}

def holm(pvals):
    m = len(pvals); order = np.argsort(pvals); adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj

def analyze(k):
    reps = json.load(open(f'{SRC}/cache_identity_k{k}.json'))
    assert len(reps) == 200
    gen = sum(r['generated'] for r in reps)
    eq85 = sum(r['W85C4']['equiv'] for r in reps)
    cf85 = float(np.mean([r['W85C4']['cf'] for r in reps]))
    acc85 = sum(r['W85C4']['Q'] <= 2 for r in reps)
    exp = REPLICATION[k]
    ok = (gen, eq85, round(cf85, 3), acc85) == exp
    print(f"Replikacija k={k}: generated {gen}/{exp[0]}, ekvivW85 "
          f"{eq85}/{exp[1]}, CFW85 {cf85:.3f}/{exp[2]}, "
          f"acceptW85 {acc85}/{exp[3]} -> {'OK' if ok else 'ODSTUPANJE'}")
    assert ok
    rows = []
    for r in reps:
        d = r['W85C4']
        is_d = (not d['equiv']) and (not d['both_causal'])
        if not is_d:
            continue
        ref_leader = r['W50C4']['leader']
        fa = features(r['W50C4'], ref_leader)
        fd = features(d, ref_leader)
        fp = features(r['W85C4_perm'], ref_leader)
        for f, rec in ((fa, r['W50C4']), (fd, d), (fp, r['W85C4_perm'])):
            f['accept_TQstar'] = float(rec['Q'] <= TQSTAR[k])
        rows.append((fa, fd, fp))
    n = len(rows)
    print(f"k={k}: D-ponavljanja na W85: {n}/200")
    rng = np.random.default_rng(20261215 + k)
    B = 10000
    idx = rng.integers(0, n, size=(B, n))
    out = {}
    pvals = []
    for x in CANDIDATES:
        A = np.array([r[0][x] for r in rows])
        D = np.array([r[1][x] for r in rows])
        P = np.array([r[2][x] for r in rows])
        ma, md, mp = A.mean(), D.mean(), P.mean()
        denom = ma - mp
        identified = abs(denom) >= 0.05
        R = (md - mp) / denom if identified else None
        bm_a = A[idx].mean(axis=1); bm_d = D[idx].mean(axis=1)
        bm_p = P[idx].mean(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            bm_r = (bm_d - bm_p) / (bm_a - bm_p)
        bm_r = bm_r[np.isfinite(bm_r)]
        r_ci = [float(np.percentile(bm_r, 2.5)),
                float(np.percentile(bm_r, 97.5))] if identified else None
        diff_dp = bm_d - bm_p
        p = 2 * min(float(np.mean(diff_dp <= 0)),
                    float(np.mean(diff_dp >= 0)))
        p = max(p, 1.0 / B)
        pvals.append(p)
        dz = float((D - A).mean() / (D - A).std(ddof=1)) \
            if (D - A).std(ddof=1) > 0 else 0.0
        if not identified:
            cls = ('invarijanta aparata' if abs(md - ma) < 0.05
                   else 'neidentificirano (A~perm)')
        elif R >= 0.50 and r_ci[0] > 0.25:
            cls = 'JAKA invarijanta'
        elif R > 0.20 and r_ci[0] > 0:
            cls = 'djelomicna retencija'
        else:
            cls = 'kolabiralo'
        out[x] = {'mean_A': float(ma), 'mean_D': float(md),
                  'mean_perm': float(mp), 'R': R, 'R_ci': r_ci,
                  'identified': bool(identified), 'class': cls,
                  'dz_D_minus_A': dz, 'p_D_vs_perm': p,
                  'D_minus_perm_ci': [float(np.percentile(diff_dp, 2.5)),
                                      float(np.percentile(diff_dp, 97.5))]}
    adj = holm(np.array(pvals))
    for x, pa in zip(CANDIDATES, adj):
        out[x]['p_holm'] = float(pa)
    print(f"{'X':22s} {'A':>7s} {'D':>7s} {'perm':>7s} {'R':>7s} "
          f"{'CI95(R)':>18s} {'pHolm':>7s}  klasa")
    for x in CANDIDATES:
        o = out[x]
        rs = f"{o['R']:.3f}" if o['R'] is not None else '  n/a'
        cis = (f"[{o['R_ci'][0]:.3f},{o['R_ci'][1]:.3f}]"
               if o['R_ci'] else 'n/a')
        print(f"{x:22s} {o['mean_A']:7.3f} {o['mean_D']:7.3f} "
              f"{o['mean_perm']:7.3f} {rs:>7s} {cis:>18s} "
              f"{o['p_holm']:7.4f}  {o['class']}"
              + (' [izuzeto iz presude]' if x in EXCLUDE_FROM_VERDICT else ''))
    return {'k': k, 'n_D': n, 'candidates': out}

def main():
    print('LI-4 collapse invariant, 200 ponavljanja po k, '
          'kriteriji prije pokretanja, prijedlog nije kanon')
    res = {k: analyze(k) for k in (8, 16)}
    partial_both, strong_both = [], []
    for x in CANDIDATES:
        if x in EXCLUDE_FROM_VERDICT:
            continue
        cls = [res[k]['candidates'][x]['class'] for k in (8, 16)]
        if all(c in ('JAKA invarijanta', 'djelomicna retencija')
               for c in cls):
            partial_both.append(x)
        if all(c == 'JAKA invarijanta' for c in cls):
            strong_both.append(x)
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(f"Djelomicna retencija na oba k (bez artefakta/kontrole): "
          f"{partial_both}")
    print(f"Jaka invarijanta na oba k: {strong_both}")
    verdict = ('JAKO PODRZAN' if strong_both else
               'PODRZAN (djelomicno)' if partial_both else
               'NIJE PODRZAN - potpuna reorganizacija / samo aparat')
    print(f"LI-4: {verdict}")
    json.dump({'results': res, 'partial_both': partial_both,
               'strong_both': strong_both, 'verdict': verdict},
              open(f'{HERE}/rezultati_li4_collapse_invariant.json', 'w'),
              indent=1, default=str)

if __name__ == '__main__':
    main()
