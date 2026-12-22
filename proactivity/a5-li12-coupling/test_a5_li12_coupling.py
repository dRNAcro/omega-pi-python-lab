#!/usr/bin/env python3
"""
LI-12 ConPsi-VAR coupling test - STVARNO, PRIJEDLOG,
nije kanon. 2026-12-15. Copilot AR127: VAR je
sparsity gate vezan uz ConPsi, ne nezavisna os.
LI-12 pitanje: kolika je i kakvog predznaka sprega
C(ConPsi,VAR) - je li zajednicki efekt veci
(synergy > 0), jednak (aditivno) ili manji
(antagonizam/supstitucija) od zbroja pojedinacnih?
Operacionalizacija zakljucana PRIJE pokretanja
(protokol nije definirao aparatne detalje):
  Aparat/CRN isti kao LI-3..LI-11: 200 ponavljanja
  po k, k=8 BEAM=128 / k=16 BEAM=512, CORR=4, na
  stvarno izvedenim odlukama LI-10 cachea (search
  izveden u LI-10, bez novog searcha ovdje). Ista
  data/CRN, nije svjeza potvrda. Primarno W67.5,
  sekundarno W75.
  S0 = argmin errB/2 medju beam maskama (LI-7
  S0_STRICT). CON perturbacija b: score +=
  b*0.01*(sz-7) (ConPsi size penalty, LI-10 os).
  VAR perturbacija d: score += d*0.01*(nvar-4).
  A. Fiksni ConPsi (b=0), VAR doza d.
  B. Fiksni VAR (d=0), ConPsi doza b.
  C. Zajednicka mreza b x d, b u
     {-2,-1,-0.5,0,0.5,1,1.5,2}, d u
     {-1,-0.5,0,0.5,1,1.5,2} (56 celija).
  Sinergija (nelinearni visak) po ponavljanju:
     S(b,d) = CF(b,d)-CF(b,0)-CF(0,d)+CF(0,0)
  Normalizirana sprega:
     C(b,d) = S / (|E_CON|+|E_VAR|),
     E_CON=CF(b,0)-CF(0,0), E_VAR=CF(0,d)-CF(0,0).
  Uvjetni efekti: dobitak VAR-a kao funkcija b;
  efekt CON-a kao funkcija d.
  Supstitucija: skup gotovo-optimalnih celija
  (CF >= max-0.02), rasponi b/d u skupu, najbolji
  d za svaki b i najbolji b za svaki d.
  Specificnost: permutirani VAR (sz-stratificiran)
  i permutirani CON (nvar-stratificiran), 20
  permutacija/ponavljanje, sinergija S_perm(1,1)
  pod razbijenim mapiranjem.
  Stropna provjera: S(1,1) odvojeno na
  ponavljanjima gdje S0 vodja jest/nije
  ekvivalentan (headroom), i na ekviv-stopi.
  Preklapanje vodja: udio istih vodja
  VAR-only vs CON-only vs zajednicko.
  Bootstrap 10000 upareno, Holm na primarnoj
  obitelji (S na 6 tocaka x 2 k = 12).
KRITERIJI (prije pokretanja), primarno W67.5:
  Replikacija tocna (odstupanje=stani): generated
  196/197; FULL 0.872/172/141 i 0.656/129/60 (W75
  0.488/92/38 i 0.156/26/1); S0 0.846/167 i
  0.651/128 (W75 0.396/72 i 0.116/18); K0
  0.159/0.053; VAR d=1 0.953/0.860; interakcija
  S(1,1) = -0.076/-0.078 (LI-11).
  Klasifikacija sprege na primarnoj tocki (1,1):
  SINERGIJSKA ako S >= +0.02 i CI donja > 0 na
  oba k; ANTAGONISTICKA/SUPSTITUCIJSKA ako
  S <= -0.02 i CI gornja < 0 na oba k; ADITIVNA
  ako |S| < 0.02 na oba k; inace MIJESANA.
  Robusnost: isti predznak S u >= 70% celija
  mreze s |b|>=0.5 i |d|>=0.5 (oba k) i isti
  predznak medijana S na W75.
  Specificnost: |S_perm| <= 50% |S| za oba
  permutirana nulla na oba k (sprega vezana uz
  pravo mapiranje, ne genericka geometrija scorea).
  Presuda: SPREGA POTVRDJENA (s predznakom) ako
  klasifikacija nije aditivna/mijesana + robusnost;
  specificnost zasebno DA/NE. Ako aditivna:
  NEMA SPREGE. Inace DJELOMICNO.
Ograde unaprijed: CON os je size-penalty medju
maskama, ne pravi meki ConPsi retrieval (netestiran);
VAR prior uskladjen s istinom zadatka (nvar=2);
CF je ogranicen odozgo pa dio subaditivnosti moze
biti strop/saturacija (zato headroom analiza);
perturbacije selekcijske; ista data/CRN; CORR=4;
beam raste s k; primarna tocka (1,1) poznata iz
LI-11, nova informacija je mreza, nullovi i strop.
"""
import json, os
import numpy as np

REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = '/home/hatch/workspace/proactivity/a5-li10-eigendirections'
REPL = {8: {'gen': 196, 'k0': 0.159,
            67.5: (0.872, 172, 141), 75: (0.488, 92, 38),
            's0': {67.5: (0.846, 167), 75: (0.396, 72)},
            'var1': 0.953, 'S11': -0.076},
        16: {'gen': 197, 'k0': 0.053,
             67.5: (0.656, 129, 60), 75: (0.156, 26, 1),
             's0': {67.5: (0.651, 128), 75: (0.116, 18)},
             'var1': 0.860, 'S11': -0.078}}
BS = [-2, -1, -0.5, 0, 0.5, 1, 1.5, 2]
DS = [-1, -0.5, 0, 0.5, 1, 1.5, 2]
PRIMARY_PTS = [(1, 1), (0.5, 1), (1, 0.5), (2, 1),
               (1, 2), (-1, 1)]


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
            'nvar': np.round(F[:, 3] / 0.01 + 4).astype(int),
            'sz': np.round(F[:, 1] / 0.01 + 7).astype(int),
            'full_cf': r[f'W{w}_FULL']['cf'],
            'full_eq': r[f'W{w}_FULL']['equiv'],
            'full_Q': r[f'W{w}_FULL']['Q'],
            'k0': r['K0_cf'], 'gen': r['generated'],
        })
    return data


def pick_idx(rep, score):
    return int(np.lexsort((rep['seq'], score))[0])


def cell(data, b, d, confeat=None, varfeat=None):
    """CF/ekviv/I/nvar/sz/idx vodje po ponavljanju."""
    out = {'cf': [], 'equiv': [], 'I': [], 'nvar': [],
           'sz': [], 'idx': []}
    for rep in data:
        cf_ = rep['F'][:, 1] if confeat is None else confeat(rep)
        vf_ = rep['F'][:, 3] if varfeat is None else varfeat(rep)
        j = pick_idx(rep, rep['s0'] + b * cf_ + d * vf_)
        out['cf'].append(rep['cf'][j])
        out['equiv'].append(bool(rep['equiv'][j]))
        out['I'].append(bool(rep['I'][j]))
        out['nvar'].append(int(rep['nvar'][j]))
        out['sz'].append(int(rep['sz'][j]))
        out['idx'].append(j)
    return {kk: np.array(vv) for kk, vv in out.items()}


def boot_mean(x, rng, B=10000):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    p = float(np.mean(np.abs(m - x.mean()) >= abs(x.mean())))
    return {'mean': float(x.mean()),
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


def synergy(cells, b, d):
    return (cells[(b, d)]['cf'] - cells[(b, 0)]['cf']
            - cells[(0, d)]['cf'] + cells[(0, 0)]['cf'])


def perm_synergy(data, which, rng, nperm=20):
    """S(1,1) pod permutiranim mapiranjem jedne osi."""
    per_rep = []
    for rep in data:
        vals = []
        for _ in range(nperm):
            if which == 'var':
                vf = rep['F'][:, 3].copy()
                for s in np.unique(rep['sz']):
                    m = rep['sz'] == s
                    vf[m] = rng.permutation(vf[m])
                cf_ = rep['F'][:, 1]
            else:
                cf_ = rep['F'][:, 1].copy()
                for s in np.unique(rep['nvar']):
                    m = rep['nvar'] == s
                    cf_[m] = rng.permutation(cf_[m])
                vf = rep['F'][:, 3]
            def cf_at(b, d):
                j = pick_idx(rep, rep['s0'] + b * cf_ + d * vf)
                return rep['cf'][j]
            vals.append(cf_at(1, 1) - cf_at(1, 0)
                        - cf_at(0, 1) + cf_at(0, 0))
        per_rep.append(float(np.mean(vals)))
    return np.array(per_rep)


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

    cells = {(b, d): cell(data, b, d) for b in BS for d in DS}
    s0 = cells[(0, 0)]
    assert (round(float(s0['cf'].mean()), 3),
            int(s0['equiv'].sum())) == REPL[k]['s0'][w]
    if w == 67.5:
        assert round(float(cells[(0, 1)]['cf'].mean()), 3) \
            == REPL[k]['var1']
        s11 = float(synergy(cells, 1, 1).mean())
        assert round(s11, 3) == REPL[k]['S11'], s11
    print('Replikacije OK')

    # povrsina CF
    print('CF(b,d) redovi b, stupci d', DS)
    surf = {}
    for b in BS:
        row = [float(cells[(b, d)]['cf'].mean()) for d in DS]
        surf[str(b)] = row
        print(f"b={b:+.1f} " + ' '.join(f'{x:.3f}' for x in row))
    print('ekviv/200')
    for b in BS:
        print(f"b={b:+.1f} " + ' '.join(
            f"{int(cells[(b, d)]['equiv'].sum()):3d}"
            for d in DS))

    # sinergija mreza
    syn = {}
    print('S(b,d)')
    for b in BS:
        row = []
        for d in DS:
            s = float(synergy(cells, b, d).mean())
            syn[f'{b},{d}'] = s
            row.append(s)
        print(f"b={b:+.1f} " + ' '.join(f'{x:+.3f}' for x in row))

    # primarne tocke bootstrap
    prim = {}
    for (b, d) in PRIMARY_PTS:
        s_arr = synergy(cells, b, d)
        bm = boot_mean(s_arr, rng)
        e_con = float(cells[(b, 0)]['cf'].mean()
                      - s0['cf'].mean())
        e_var = float(cells[(0, d)]['cf'].mean()
                      - s0['cf'].mean())
        joint = float(cells[(b, d)]['cf'].mean()
                      - s0['cf'].mean())
        prim[f'{b},{d}'] = {
            **bm, 'e_con': e_con, 'e_var': e_var,
            'joint': joint,
            'C_norm': bm['mean'] / (abs(e_con) + abs(e_var))
            if (abs(e_con) + abs(e_var)) > 0 else None,
            'joint_over_sum': joint / (e_con + e_var)
            if (e_con + e_var) != 0 else None}
        print(f"S({b},{d}) {bm['mean']:+.3f} "
              f"CI[{bm['ci'][0]:+.3f},{bm['ci'][1]:+.3f}] "
              f"p {bm['p']:.4f} E_CON {e_con:+.3f} "
              f"E_VAR {e_var:+.3f} joint {joint:+.3f} "
              f"C {prim[f'{b},{d}']['C_norm']:+.3f}")

    # uvjetni efekti
    var_gain_by_b = {str(b): float(
        cells[(b, 1)]['cf'].mean() - cells[(b, 0)]['cf'].mean())
        for b in BS}
    con_eff_by_d = {str(d): float(
        cells[(1, d)]['cf'].mean() - cells[(0, d)]['cf'].mean())
        for d in DS}
    print('VAR dobitak d=1 po b:', {kk: round(vv, 3)
                                    for kk, vv in
                                    var_gain_by_b.items()})
    print('CON efekt b=1 po d:', {kk: round(vv, 3)
                                  for kk, vv in
                                  con_eff_by_d.items()})

    # robusnost predznaka
    grid_pts = [(b, d) for b in BS for d in DS
                if abs(b) >= 0.5 and abs(d) >= 0.5]
    signs = [np.sign(syn[f'{b},{d}']) for b, d in grid_pts]
    med = float(np.median([syn[f'{b},{d}']
                           for b, d in grid_pts]))
    frac_neg = float(np.mean([s < 0 for s in signs]))
    frac_pos = float(np.mean([s > 0 for s in signs]))
    print(f"mreza |b|,|d|>=0.5: n={len(grid_pts)} "
          f"medijan S {med:+.3f} udio neg {frac_neg:.2f} "
          f"poz {frac_pos:.2f}")

    # supstitucija: gotovo-optimalne celije
    all_cf = {(b, d): float(cells[(b, d)]['cf'].mean())
              for b in BS for d in DS}
    mx = max(all_cf.values())
    near = [(b, d) for (b, d), v in all_cf.items()
            if v >= mx - 0.02]
    best_d_for_b = {str(b): max(DS, key=lambda d: all_cf[(b, d)])
                    for b in BS}
    best_b_for_d = {str(d): max(BS, key=lambda b: all_cf[(b, d)])
                    for d in DS}
    print(f"max CF {mx:.3f} gotovo-optimalne "
          f"(>=max-0.02): {near}")
    print('najbolji d za b:', best_d_for_b)
    print('najbolji b za d:', best_b_for_d)

    # vodje: forma i preklapanje
    form = {}
    for (b, d) in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 2),
                   (-1, 1)]:
        c = cells[(b, d)]
        form[f'{b},{d}'] = {
            'cf': float(c['cf'].mean()),
            'equiv_n': int(c['equiv'].sum()),
            'I': float(c['I'].mean()),
            'nvar_mean': float(c['nvar'].mean()),
            'sz_mean': float(c['sz'].mean())}
        print(f"forma ({b},{d}) CF {form[f'{b},{d}']['cf']:.3f} "
              f"ekviv {form[f'{b},{d}']['equiv_n']} "
              f"I {form[f'{b},{d}']['I']:.3f} "
              f"nvar {form[f'{b},{d}']['nvar_mean']:.2f} "
              f"sz {form[f'{b},{d}']['sz_mean']:.2f}")
    overlap = {
        'var_vs_con': float(np.mean(
            cells[(0, 1)]['idx'] == cells[(1, 0)]['idx'])),
        'joint_vs_var': float(np.mean(
            cells[(1, 1)]['idx'] == cells[(0, 1)]['idx'])),
        'joint_vs_con': float(np.mean(
            cells[(1, 1)]['idx'] == cells[(1, 0)]['idx'])),
        'joint_vs_s0': float(np.mean(
            cells[(1, 1)]['idx'] == s0['idx']))}
    print('preklapanje vodja:', {kk: round(vv, 3)
                                 for kk, vv in overlap.items()})

    # stropna provjera
    s11_arr = synergy(cells, 1, 1)
    head = {}
    for name, mask in [('s0_equiv', s0['equiv']),
                       ('s0_nonequiv', ~s0['equiv'])]:
        head[name] = {'n': int(mask.sum()),
                      'S11': float(s11_arr[mask].mean())
                      if mask.any() else None,
                      'cf_s0': float(s0['cf'][mask].mean())
                      if mask.any() else None,
                      'cf_var': float(cells[(0, 1)]['cf'][mask]
                                      .mean()) if mask.any()
                      else None,
                      'cf_joint': float(cells[(1, 1)]['cf'][mask]
                                        .mean()) if mask.any()
                      else None}
        print(f"headroom {name}: {head[name]}")
    # sinergija na ekviv stopi
    s_eq = float(cells[(1, 1)]['equiv'].mean()
                 - cells[(1, 0)]['equiv'].mean()
                 - cells[(0, 1)]['equiv'].mean()
                 + s0['equiv'].mean())
    print(f"S ekviv-stopa (1,1): {s_eq:+.3f}")

    # permutirani nullovi (samo primarno W67.5 radi vremena,
    # ali jeftino pa oba)
    perms = {}
    for which in ('var', 'con'):
        arr = perm_synergy(data, which, rng)
        bm = boot_mean(arr, rng)
        perms[which] = bm
        print(f"S_perm_{which}(1,1) {bm['mean']:+.3f} "
              f"CI[{bm['ci'][0]:+.3f},{bm['ci'][1]:+.3f}]")

    return {'k': k, 'w': w, 'generated': gen,
            'full_cf': full_cf, 'k0_cf': k0,
            'surface_cf': surf, 'synergy_grid': syn,
            'primary': prim,
            'var_gain_by_b': var_gain_by_b,
            'con_eff_by_d': con_eff_by_d,
            'grid_median_S': med, 'frac_neg': frac_neg,
            'frac_pos': frac_pos,
            'max_cf': mx, 'near_optimal': [list(x) for x in near],
            'best_d_for_b': best_d_for_b,
            'best_b_for_d': best_b_for_d,
            'form': form, 'overlap': overlap,
            'headroom': head, 'S_equiv_rate': s_eq,
            'perm_synergy': perms}


def main():
    print('LI-12 ConPsi-VAR coupling, 200 ponavljanja '
          'po k, kriteriji prije pokretanja, prijedlog '
          'nije kanon', flush=True)
    rng = np.random.default_rng(20262000)
    results = {}
    for k in (8, 16):
        for w in (67.5, 75):
            results[(k, w)] = analyze(k, w, rng)

    fam = []
    for k in (8, 16):
        for (b, d) in PRIMARY_PTS:
            fam.append(results[(k, 67.5)]['primary']
                       [f'{b},{d}']['p'])
    adj = holm(fam)
    print('Holm primarna obitelj (12):',
          [round(x, 4) for x in adj])

    crit = {}
    for k in (8, 16):
        r = results[(k, 67.5)]
        p11 = r['primary']['1,1']
        if p11['mean'] >= 0.02 and p11['ci'][0] > 0:
            cls = 'sinergijska'
        elif p11['mean'] <= -0.02 and p11['ci'][1] < 0:
            cls = 'antagonisticka'
        elif abs(p11['mean']) < 0.02:
            cls = 'aditivna'
        else:
            cls = 'mijesana'
        sign = np.sign(p11['mean'])
        frac_same = r['frac_neg'] if sign < 0 else r['frac_pos']
        robust = bool(frac_same >= 0.70
                      and np.sign(results[(k, 75)]
                                  ['grid_median_S']) == sign)
        spec = bool(all(
            abs(r['perm_synergy'][which]['mean'])
            <= 0.5 * abs(p11['mean'])
            for which in ('var', 'con')))
        crit[k] = {'class': cls, 'S11': p11['mean'],
                   'C_norm': p11['C_norm'],
                   'frac_same_sign': frac_same,
                   'robust': robust, 'specific': spec,
                   'perm_var': r['perm_synergy']['var']['mean'],
                   'perm_con': r['perm_synergy']['con']['mean']}
        print(f"k={k} kriteriji {crit[k]}")
    classes = {crit[k]['class'] for k in (8, 16)}
    if len(classes) == 1 and 'aditivna' not in classes \
            and 'mijesana' not in classes \
            and all(crit[k]['robust'] for k in (8, 16)):
        verdict = (f"LI-12 SPREGA POTVRDJENA: "
                   f"{classes.pop()} na oba k, robusna; "
                   f"specificnost "
                   f"{'DA' if all(crit[k]['specific'] for k in (8,16)) else 'NE'}")
    elif classes == {'aditivna'}:
        verdict = 'LI-12 NEMA SPREGE: aditivna na oba k'
    else:
        verdict = 'LI-12 DJELOMICNO: klasifikacija/robusnost ne na oba k'
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(verdict)

    json.dump({'results': {f'k{k}_W{w}': v for (k, w), v
                           in results.items()},
               'holm_primary': adj,
               'criteria': {str(k): v for k, v in crit.items()},
               'verdict': verdict},
              open(f'{HERE}/rezultati_li12_coupling.json', 'w'),
              indent=1, default=str)


if __name__ == '__main__':
    main()
