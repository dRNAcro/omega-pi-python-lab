#!/usr/bin/env python3
"""
LI-11 VAR-gate / VAR-flow test - STVARNO, PRIJEDLOG,
nije kanon. 2026-12-15. Copilot AR126: LI-10 nasao
meki REL smjer, bez dominantnog krutog ConPsi moda,
VAR gradijent dominira lokalnu stabilnost. LI-11
pitanje: VAR = dijagnostika ili organizacijski
kontrolni parametar?
Operacionalizacija zakljucana PRIJE pokretanja
(protokol nije definirao aparatne detalje):
  Aparat/CRN isti kao LI-3..LI-10: 200 ponavljanja
  po k, k=8 BEAM=128 / k=16 BEAM=512, CORR=4.
  Koriste se stvarno izvedene odluke LI-10 cachea
  (search stvarno izveden u LI-10, bez novog searcha
  ovdje); ista data/CRN, nije svjeza potvrda.
  Primarno W67.5, sekundarno W75. S0 = argmin errB/2
  medju beam maskama (= LI-7 S0_STRICT, REL_B+ConPsi).
  VAR intervencija: score += d*0.01*(nvar-4),
  d=1 <=> gamma 0.01 po varijabli (LI-10 VAR os).
  QS nema smisla bez kvoruma u S0; analog AUC
  (-errB vodje -> ekviv) kao u LI-9/LI-10.
  A. Doza-odgovor: d u -2..4 (gamma -0.02..0.04).
  B. Zamrznut VAR: d=0 (=S0) i selekcija unutar
     nvar strata (=2,=3,=4, <=2, <=3) argmin errB.
  C. Specificnost: permutirani VAR (globalno i
     unutar sz-strata, 20 permutacija/ponavljanje,
     ista marginalna raspodjela i gamma) pri d=1;
     predznak obrnut d=-1.
  D. Mehanizam: VAR-only (argmin nvar, tie seq /
     slucajan tie ocekivanje); tvrdi gate nvar<=2
     + argmin errB; eps tie-break (unutar eps od
     argmin errB birati min nvar); dekompozicija
     linearnog VAR na hinge penalizaciju nvar>3 i
     bonus nvar<3 (zbroj = linearan do konstante).
  E. Faktorijal: VAR d in {0,1} x CON b in {-1,0,1,2}
     (b*0.01*(sz-7)), x REL a in {0,1} (a*0.05*errA),
     x SUB c in {0,1} (errB na 64/80 bitova);
     interakcijski kontrasti razlika-u-razlikama.
  F. Prijenos gamma: split-half (d* iz finog grida
     0..2 korak 0.125 na jednoj polovici, evaluacija
     na drugoj), cross-k i cross-W primjena d*.
  Metrike: CF, ekviv/200, TR prema FULL, I_vodja,
  AUC analog, raspodjela nvar vodje. Bootstrap
  10000 upareno za primarne razlike, Holm na
  primarnoj obitelji (C1/C2/C3 razlike, 6 testova/k
  -> obitelj 12).
KRITERIJI (prije pokretanja), primarno W67.5:
  Replikacija tocna (odstupanje=stani): generated
  196/197; FULL 0.872/172/141 i 0.656/129/60 (W75
  0.488/92/38 i 0.156/26/1); S0 0.846/167 i
  0.651/128 (W75 0.396/72 i 0.116/18); K0
  0.159/0.053; VAR d=1 CF 0.953/0.860, d=-1 CF
  0.619/0.253 (LI-10 aksijalno).
  VAR je KONTROLNI PARAMETAR (unutar aparata) ako:
  C1 dvosmjerna doza: CF(d=1)-CF(d=0) >= 0.05 s
     CI donjom > 0 i CF(d=0)-CF(d=-1) >= 0.05 s
     CI donjom > 0, na oba k.
  C2 specificnost: dobitak sz-stratificiranog
     permutiranog VAR-a pri d=1 <= 25% stvarnog
     dobitka, na oba k.
  C3 perzistencija uz ConPsi perturbaciju:
     dobitak VAR-a pri CON b=1 >= 50% dobitka pri
     b=0 i CI donja > 0, na oba k.
  C4 prijenos: split-half zadrzani dobitak pri d*
     >= 80% dobitka d=1 na zadrzanoj polovici
     (prosjek foldova), na oba k.
  Dijagnosticke zastavice (ne ulaze u C1-C4):
  VAR-only TR < 0.50 (VAR sam nije dostatan);
  tvrdi gate nvar<=2 oporavlja >= 90% mekog
  dobitka (mehanizam = gate); eps=0.0125 tie-break
  oporavlja >= 50% (mehanizam = razrjesavanje
  bliskih minimuma).
  Presuda: KONTROLNI PARAMETAR ako C1-C4 svi;
  DJELOMICNO ako C1+C2 ali ne C3/C4; DIJAGNOSTIKA/
  PRIOR ako C1 ili C2 padne.
Ograde unaprijed: ekvivalentni vodje svi imaju
nvar=2 (istina zadatka 2 uzrocne varijable), pa je
VAR prior uskladjen s istinom i tvrdi gate nvar<=2
oracle-adjacent; intervencija na score term uvijek
kauzalno mijenja selekciju, pa C1 sam ne dokazuje
organizacijsku invarijantu jezgre; perturbacije
selekcijske; ista data/CRN; CORR=4; beam raste s k.
"""
import json, os
import numpy as np

REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = '/home/hatch/workspace/proactivity/a5-li10-eigendirections'
REPL = {8: {'gen': 196, 'k0': 0.159,
            67.5: (0.872, 172, 141), 75: (0.488, 92, 38),
            's0': {67.5: (0.846, 167), 75: (0.396, 72)},
            'var1': 0.953, 'varm1': 0.619},
        16: {'gen': 197, 'k0': 0.053,
             67.5: (0.656, 129, 60), 75: (0.156, 26, 1),
             's0': {67.5: (0.651, 128), 75: (0.116, 18)},
             'var1': 0.860, 'varm1': 0.253}}
DOSES = [-2, -1, -0.5, -0.25, 0, 0.25, 0.5, 0.75,
         1, 1.5, 2, 3, 4]
FINE = [round(0.125 * i, 3) for i in range(17)]  # 0..2


def load(k, w):
    reps = json.load(open(f'{CACHE}/cache_li10_k{k}.json'))
    assert len(reps) == REPS
    data = []
    for r in reps:
        rows = r[f'W{w}_rows']
        F = np.array([x['F'] for x in rows])
        data.append({
            's0': np.array([x['s0'] for x in rows]),
            'F': F,
            'seq': np.array([x['seq'] for x in rows]),
            'cf': np.array([x['cf'] for x in rows]),
            'equiv': np.array([x['equiv'] for x in rows]),
            'I': np.array([x['I_leader'] for x in rows]),
            'errb': np.array([x['leader_errb'] for x in rows]),
            'nvar': np.round(F[:, 3] / 0.01 + 4).astype(int),
            'sz': np.round(F[:, 1] / 0.01 + 7).astype(int),
            'full_cf': r[f'W{w}_FULL']['cf'],
            'full_eq': r[f'W{w}_FULL']['equiv'],
            'full_Q': r[f'W{w}_FULL']['Q'],
            'k0': r['K0_cf'], 'gen': r['generated'],
        })
    return data


def pick(rep, score, mask=None):
    idx = np.arange(len(score)) if mask is None \
        else np.where(mask)[0]
    j = idx[np.lexsort((rep['seq'][idx], score[idx]))[0]]
    return j


def leader(rep, score, mask=None):
    j = pick(rep, score, mask)
    return {'cf': float(rep['cf'][j]),
            'equiv': bool(rep['equiv'][j]),
            'I': bool(rep['I'][j]),
            'errb': float(rep['errb'][j]),
            'nvar': int(rep['nvar'][j])}


def run_variant(data, fn):
    return [fn(rep) for rep in data]


def score_var(rep, d=0.0, a=0.0, b=0.0, c=0.0, varfeat=None):
    vf = rep['F'][:, 3] if varfeat is None else varfeat
    return (rep['s0'] + a * rep['F'][:, 0]
            + b * rep['F'][:, 1] + c * rep['F'][:, 2]
            + d * vf)


def auc_neg_errb(leaders):
    x = np.array([-l['errb'] for l in leaders])
    y = np.array([l['equiv'] for l in leaders])
    if y.all() or (~y).all():
        return None
    order = np.argsort(x)
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(1, len(x) + 1)
    # prosjecni rangovi za veze
    xs = x[order]
    i = 0
    r_sorted = ranks[order]
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r_sorted[i:j + 1] = r_sorted[i:j + 1].mean()
        i = j + 1
    ranks[order] = r_sorted
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2)
                 / (n1 * n0))


def summarize(leaders, data):
    cf = np.array([l['cf'] for l in leaders])
    full = np.array([r['full_cf'] for r in data])
    k0 = np.array([r['k0'] for r in data])
    nv = [l['nvar'] for l in leaders]
    return {
        'cf': float(cf.mean()),
        'cf_arr': cf,
        'equiv_n': int(sum(l['equiv'] for l in leaders)),
        'tr': float((cf - k0).mean() / (full - k0).mean()),
        'I': float(np.mean([l['I'] for l in leaders])),
        'auc': auc_neg_errb(leaders),
        'nvar_dist': {str(v): int(nv.count(v))
                      for v in sorted(set(nv))},
    }


def boot_diff(x, y, rng, B=10000):
    """CI za mean(x-y), upareno."""
    d = np.asarray(x) - np.asarray(y)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    m = d[idx].mean(axis=1)
    # dvostrani bootstrap p za mean=0 (centrirano)
    p = float(np.mean(np.abs(m - d.mean()) >= abs(d.mean())))
    return {'diff': float(d.mean()),
            'ci': [float(np.percentile(m, 2.5)),
                   float(np.percentile(m, 97.5))],
            'p': max(p, 1.0 / B)}


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(pvals) - rank) * pvals[i])
        adj[i] = min(run, 1.0)
    return adj.tolist()


def permuted_gain(data, stratified, rng, nperm=20):
    """Prosjecan CF po ponavljanju uz permutiran VAR, d=1."""
    out = []
    for rep in data:
        vf = rep['F'][:, 3]
        cfs = []
        for _ in range(nperm):
            if stratified:
                pv = vf.copy()
                for s in np.unique(rep['sz']):
                    m = rep['sz'] == s
                    pv[m] = rng.permutation(vf[m])
            else:
                pv = rng.permutation(vf)
            cfs.append(leader(rep, score_var(rep, d=1.0,
                                             varfeat=pv))['cf'])
        out.append(float(np.mean(cfs)))
    return np.array(out)


def analyze(k, w, rng):
    data = load(k, w)
    gen = sum(r['gen'] for r in data)
    full_cf = float(np.mean([r['full_cf'] for r in data]))
    full_eq = sum(r['full_eq'] for r in data)
    acc = sum(r['full_Q'] <= 2 for r in data)
    k0 = float(np.mean([r['k0'] for r in data]))
    print(f"\n=== k={k} W{w} generated {gen} FULL "
          f"{full_cf:.3f}/{full_eq}/{acc} K0 {k0:.3f} ===")
    if w == 67.5:
        assert gen == REPL[k]['gen']
    assert (round(full_cf, 3), full_eq, acc) == REPL[k][w]
    assert round(k0, 3) == REPL[k]['k0']

    variants = {}

    def add(name, fn):
        variants[name] = summarize(run_variant(data, fn), data)
        v = variants[name]
        print(f"{name:28s} CF {v['cf']:.3f} ekviv "
              f"{v['equiv_n']:3d} TR {v['tr']:.3f} "
              f"I {v['I']:.3f} nvar {v['nvar_dist']}")
        return v

    # A. doza-odgovor
    for d in DOSES:
        add(f'VAR_d{d}', lambda rep, d=d:
            leader(rep, score_var(rep, d=d)))
    s0 = variants['VAR_d0']
    assert (round(s0['cf'], 3), s0['equiv_n']) == \
        REPL[k]['s0'][w], 'S0 replikacija'
    if w == 67.5:
        assert round(variants['VAR_d1']['cf'], 3) == \
            REPL[k]['var1'], 'VAR d=1 replikacija'
        assert round(variants['VAR_d-1']['cf'], 3) == \
            REPL[k]['varm1'], 'VAR d=-1 replikacija'
    print('Replikacije OK')

    # B. zamrznut VAR: strata; prazan stratum/gate
    # (nema kandidata te forme) abstinira -> S0 vodja
    def masked(rep, cond):
        m = cond(rep['nvar'])
        if not m.any():
            return leader(rep, rep['s0'])
        return leader(rep, rep['s0'], mask=m)
    for name, cond in [('STRATA_nvar_eq2', lambda nv: nv == 2),
                       ('STRATA_nvar_eq3', lambda nv: nv == 3),
                       ('STRATA_nvar_eq4', lambda nv: nv == 4),
                       ('GATE_nvar_le2', lambda nv: nv <= 2),
                       ('GATE_nvar_le3', lambda nv: nv <= 3)]:
        add(name, lambda rep, cond=cond: masked(rep, cond))

    # D. mehanizam
    add('VAR_ONLY_seq', lambda rep: leader(
        rep, rep['nvar'].astype(float)))
    # VAR-only slucajan tie: ocekivanje medju min-nvar
    vo_rand = []
    for rep in data:
        m = rep['nvar'] == rep['nvar'].min()
        vo_rand.append({'cf': float(rep['cf'][m].mean()),
                        'equiv': bool(rep['equiv'][m].mean() > 0.5),
                        'I': False,
                        'errb': float(rep['errb'][m].mean()),
                        'nvar': int(rep['nvar'].min())})
    variants['VAR_ONLY_randtie'] = summarize(vo_rand, data)
    v = variants['VAR_ONLY_randtie']
    print(f"{'VAR_ONLY_randtie':28s} CF {v['cf']:.3f} "
          f"TR {v['tr']:.3f} (ocekivanje)")
    for eps in (0.0, 0.00625, 0.0125, 0.025, 0.05):
        def eps_fn(rep, eps=eps):
            cand = rep['s0'] <= rep['s0'].min() + eps
            # min nvar, pa min s0, pa seq
            idx = np.where(cand)[0]
            j = idx[np.lexsort((rep['seq'][idx],
                                rep['s0'][idx],
                                rep['nvar'][idx]))[0]]
            return {'cf': float(rep['cf'][j]),
                    'equiv': bool(rep['equiv'][j]),
                    'I': bool(rep['I'][j]),
                    'errb': float(rep['errb'][j]),
                    'nvar': int(rep['nvar'][j])}
        add(f'EPS_TIE_{eps}', eps_fn)
    add('HINGE_pen_gt3', lambda rep: leader(
        rep, rep['s0'] + 0.01 * np.maximum(0, rep['nvar'] - 3)))
    add('BONUS_low_lt3', lambda rep: leader(
        rep, rep['s0'] - 0.01 * np.maximum(0, 3 - rep['nvar'])))

    # C. permutirani VAR
    perm = {}
    for name, strat in [('PERM_global', False),
                        ('PERM_szstrat', True)]:
        cf_arr = permuted_gain(data, strat, rng)
        full = np.array([r['full_cf'] for r in data])
        k0a = np.array([r['k0'] for r in data])
        perm[name] = {'cf': float(cf_arr.mean()),
                      'cf_arr': cf_arr,
                      'tr': float((cf_arr - k0a).mean()
                                  / (full - k0a).mean())}
        print(f"{name:28s} CF {perm[name]['cf']:.3f} "
              f"TR {perm[name]['tr']:.3f} (20 perm/rep)")

    # E. faktorijal
    fact = {}
    for b in (-1, 0, 1, 2):
        for d in (0, 1):
            name = f'CON_b{b}_VAR_d{d}'
            fact[name] = add(name, lambda rep, b=b, d=d:
                             leader(rep, score_var(rep, d=d, b=b)))
    for a in (1,):
        for d in (0, 1):
            name = f'REL_a{a}_VAR_d{d}'
            fact[name] = add(name, lambda rep, a=a, d=d:
                             leader(rep, score_var(rep, d=d, a=a)))
    for c in (1,):
        for d in (0, 1):
            name = f'SUB_c{c}_VAR_d{d}'
            fact[name] = add(name, lambda rep, c=c, d=d:
                             leader(rep, score_var(rep, d=d, c=c)))

    # F. fini grid za prijenos
    fine_cf = {}
    for d in FINE:
        leaders = run_variant(data, lambda rep, d=d:
                              leader(rep, score_var(rep, d=d)))
        fine_cf[d] = np.array([l['cf'] for l in leaders])

    # primarne razlike
    diffs = {}
    diffs['gain_d1'] = boot_diff(variants['VAR_d1']['cf_arr'],
                                 s0['cf_arr'], rng)
    diffs['drop_dm1'] = boot_diff(s0['cf_arr'],
                                  variants['VAR_d-1']['cf_arr'], rng)
    diffs['gain_perm_sz'] = boot_diff(perm['PERM_szstrat']['cf_arr'],
                                      s0['cf_arr'], rng)
    diffs['gain_perm_global'] = boot_diff(
        perm['PERM_global']['cf_arr'], s0['cf_arr'], rng)
    diffs['gain_var_at_con1'] = boot_diff(
        fact['CON_b1_VAR_d1']['cf_arr'],
        fact['CON_b1_VAR_d0']['cf_arr'], rng)
    diffs['gain_var_at_conm1'] = boot_diff(
        fact['CON_b-1_VAR_d1']['cf_arr'],
        fact['CON_b-1_VAR_d0']['cf_arr'], rng)
    diffs['gain_var_at_con2'] = boot_diff(
        fact['CON_b2_VAR_d1']['cf_arr'],
        fact['CON_b2_VAR_d0']['cf_arr'], rng)
    diffs['gain_con_at_var1'] = boot_diff(
        fact['CON_b1_VAR_d1']['cf_arr'],
        variants['VAR_d1']['cf_arr'], rng)
    diffs['gain_con_at_var0'] = boot_diff(
        fact['CON_b1_VAR_d0']['cf_arr'], s0['cf_arr'], rng)
    diffs['interact_var_con'] = boot_diff(
        fact['CON_b1_VAR_d1']['cf_arr']
        - fact['CON_b1_VAR_d0']['cf_arr'],
        variants['VAR_d1']['cf_arr'] - s0['cf_arr'], rng)
    diffs['gain_var_at_rel1'] = boot_diff(
        fact['REL_a1_VAR_d1']['cf_arr'],
        fact['REL_a1_VAR_d0']['cf_arr'], rng)
    diffs['gain_var_at_sub1'] = boot_diff(
        fact['SUB_c1_VAR_d1']['cf_arr'],
        fact['SUB_c1_VAR_d0']['cf_arr'], rng)
    diffs['gate_vs_soft'] = boot_diff(
        variants['GATE_nvar_le2']['cf_arr'],
        variants['VAR_d1']['cf_arr'], rng)
    for name, dd in diffs.items():
        print(f"diff {name:22s} {dd['diff']:+.3f} "
              f"CI[{dd['ci'][0]:+.3f},{dd['ci'][1]:+.3f}] "
              f"p {dd['p']:.4f}")

    # split-half prijenos d*
    folds = []
    for fold in (0, 1):
        tr = [i for i in range(REPS) if i % 2 == fold]
        te = [i for i in range(REPS) if i % 2 != fold]
        d_star = max(FINE, key=lambda d: fine_cf[d][tr].mean())
        gain_te = float(fine_cf[d_star][te].mean()
                        - fine_cf[0.0][te].mean())
        gain_d1_te = float(fine_cf[1.0][te].mean()
                           - fine_cf[0.0][te].mean())
        folds.append({'fold': fold, 'd_star': d_star,
                      'gain_heldout': gain_te,
                      'gain_d1_heldout': gain_d1_te,
                      'retention': gain_te / gain_d1_te
                      if gain_d1_te else None})
        print(f"split-half fold{fold} d*={d_star} "
              f"zadrzani dobitak {gain_te:+.3f} vs d1 "
              f"{gain_d1_te:+.3f} retencija "
              f"{folds[-1]['retention']:.3f}")
    d_star_all = max(FINE, key=lambda d: fine_cf[d].mean())

    out = {'k': k, 'w': w, 'generated': gen,
           'full_cf': full_cf, 'k0_cf': k0,
           'variants': {n: {kk: vv for kk, vv in v.items()
                            if kk != 'cf_arr'}
                        for n, v in variants.items()},
           'perm': {n: {kk: vv for kk, vv in v.items()
                        if kk != 'cf_arr'}
                    for n, v in perm.items()},
           'diffs': diffs, 'folds': folds,
           'd_star_all': d_star_all,
           'fine_cf_mean': {str(d): float(fine_cf[d].mean())
                            for d in FINE}}
    return out, fine_cf


def main():
    print('LI-11 VAR-gate, 200 ponavljanja po k, '
          'kriteriji prije pokretanja, prijedlog nije '
          'kanon', flush=True)
    rng = np.random.default_rng(20261900)
    results, fines = {}, {}
    for k in (8, 16):
        for w in (67.5, 75):
            results[(k, w)], fines[(k, w)] = analyze(k, w, rng)

    # cross-k / cross-W primjena d* (primarno W67.5)
    cross = {}
    for (k_from, w_from), (k_to, w_to) in [
            ((8, 67.5), (16, 67.5)), ((16, 67.5), (8, 67.5)),
            ((8, 67.5), (8, 75)), ((16, 67.5), (16, 75))]:
        d_star = results[(k_from, w_from)]['d_star_all']
        gain = float(fines[(k_to, w_to)][d_star].mean()
                     - fines[(k_to, w_to)][0.0].mean())
        gain_d1 = float(fines[(k_to, w_to)][1.0].mean()
                        - fines[(k_to, w_to)][0.0].mean())
        cross[f'k{k_from}W{w_from}->k{k_to}W{w_to}'] = {
            'd_star': d_star, 'gain': gain,
            'gain_d1': gain_d1,
            'retention_vs_d1': gain / gain_d1 if gain_d1 else None}
        print(f"cross k{k_from}W{w_from} d*={d_star} -> "
              f"k{k_to}W{w_to} dobitak {gain:+.3f} "
              f"(d1 {gain_d1:+.3f})")

    # Holm na primarnoj obitelji W67.5: gain, drop,
    # perm_sz, gain@con1 po k = 8 testova
    fam = []
    for k in (8, 16):
        dd = results[(k, 67.5)]['diffs']
        fam += [dd['gain_d1']['p'], dd['drop_dm1']['p'],
                dd['gain_perm_sz']['p'],
                dd['gain_var_at_con1']['p']]
    adj = holm(fam)
    print('Holm primarna obitelj (8):',
          [round(x, 4) for x in adj])

    # presuda C1-C4 na W67.5
    crit = {}
    for k in (8, 16):
        r = results[(k, 67.5)]
        dd = r['diffs']
        gain = dd['gain_d1']['diff']
        crit[k] = {
            'C1': bool(gain >= 0.05
                       and dd['gain_d1']['ci'][0] > 0
                       and dd['drop_dm1']['diff'] >= 0.05
                       and dd['drop_dm1']['ci'][0] > 0),
            'C2': bool(dd['gain_perm_sz']['diff']
                       <= 0.25 * gain),
            'C3': bool(dd['gain_var_at_con1']['diff']
                       >= 0.5 * gain
                       and dd['gain_var_at_con1']['ci'][0] > 0),
            'C4': bool(np.mean([f['retention']
                                for f in r['folds']]) >= 0.80),
            'gain': gain,
            'perm_frac': dd['gain_perm_sz']['diff'] / gain,
            'con1_frac': dd['gain_var_at_con1']['diff'] / gain,
            'split_retention': float(np.mean(
                [f['retention'] for f in r['folds']])),
            'var_only_tr': r['variants']['VAR_ONLY_randtie']['tr'],
            'gate_recovery': float(
                (r['variants']['GATE_nvar_le2']['cf']
                 - r['variants']['VAR_d0']['cf']) / gain),
            'eps_recovery': float(
                (r['variants']['EPS_TIE_0.0125']['cf']
                 - r['variants']['VAR_d0']['cf']) / gain),
        }
        print(f"k={k} kriteriji {crit[k]}")
    all_c = all(all(crit[k][c] for c in
                    ('C1', 'C2', 'C3', 'C4')) for k in (8, 16))
    c12 = all(crit[k]['C1'] and crit[k]['C2'] for k in (8, 16))
    if all_c:
        verdict = ('LI-11 VAR = KONTROLNI PARAMETAR '
                   '(unutar aparata): C1-C4 na oba k')
    elif c12:
        verdict = ('LI-11 DJELOMICNO: C1+C2 da, C3/C4 '
                   'ne na barem jednom k')
    else:
        verdict = ('LI-11 VAR = DIJAGNOSTIKA/PRIOR: '
                   'C1 ili C2 pao')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(verdict)

    json.dump({'results': {f'k{k}_W{w}': v for (k, w), v
                           in results.items()},
               'cross': cross, 'holm_primary': adj,
               'criteria': {str(k): v for k, v in crit.items()},
               'verdict': verdict},
              open(f'{HERE}/rezultati_li11_var_gate.json', 'w'),
              indent=1, default=str)


if __name__ == '__main__':
    main()
