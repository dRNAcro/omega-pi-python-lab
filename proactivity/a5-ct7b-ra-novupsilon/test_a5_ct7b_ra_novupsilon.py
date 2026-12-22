#!/usr/bin/env python3
"""
CT-7b RA bez Vupsilon - ablacija mehanizma AND2 dobitka.
STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON. 2026-12-16.
Proaktivna priprema: Danijel jos nije poslao CT-7 Copilotu;
oznaka CT-7b (ne CT-8) da se ne preemptira Copilotovo
numeriranje. CT-7 izvjestaj predlozio je sljedeci test:
RA bez Vupsilon komponente u AND2.

KONTEKST (CT-7, stvarno izvedeno, prijedlog):
 bez RA prezivljavanje na oba k; RA steti na XOR2
 (DeltaCF OFF-RA +0.011/+0.028), ali pomaze na AND2 stresu
 (DeltaCF RA-OFF +0.050/+0.162), uz tvrdnju da je mehanizam
 Vupsilon kompresijski prior (Vupsilon izbora 0.656->0.800 /
 0.474->0.796 naspram vodje, NOTR zadrzava dobitak), ne
 arbitraza. CT-7b to izravno ablatira.

OPSEG, ZAKLJUCAN PRIJE POKRETANJA:
 Samo staticki: XOR2 W67.5 + AND2 W67.5. Sat NIJE ukljucen
 jer je pitanje staticki AND2 mehanizam; CT-7 sat nalaz
 (RA steti tau) ovdje se ne retestira.
 Aparat CT-7/CT-4: import CT-7 modula (ra_components,
 leader, EPSQ=0.02, VETO_MIN=0.50, PEN_SCALE, W_RV) i CT-4
 data (gen_data_n/gen_env_n/build_candidates), ista
 data/CRN, 200 ponavljanja po k=8/16, CORR=4, eps-kvorum
 0.02 oko CP vodje (CP=errA+0.10*corrpen), tie-break seq.
 Ista data/CRN NIJE svjeza potvrda.
 Proxy RA ograde iz CT-7 vrijede u cijelosti: RA u
 CT-5/CT-6 aparatu nije postojao; ovo je proxy
 operacionalizacija kanonske RA (REF v0.9.6), kandidat
 nije relacija, split-half VErr/VTransfer nije
 cross-context transfer, VConPsi konsenzus kvoruma nije
 ConPsi retrieval index, ConPsi_rel_min/RCRmin/skala kazne
 dizajnerovi (kanonske numericke vrijednosti nemamo),
 mamci kopiraju oznaku, beam raste s k.

ARMS (sve unutar istog CP eps-kvoruma, tie-break seq):
 CP_OFF              bazni CP vodja (replikacijsko sidro)
 CP_RA               puni proxy RA: RV=0.30*VErr+
                     0.25*VTransfer+0.15*Vupsilon+
                     0.30*VConPsi-penalty, veto
                     VConPsi<0.50 (replikacijsko sidro)
 CP_RA_NOVU          RV bez Vupsilon clana, ostale tezine
                     nepromijenjene (0.30/0.25/0/0.30),
                     isti penalty i veto
 CP_RA_NOVU_RENORM   tezine renormalizirane /0.85
                     ((0.30/0.85,0.25/0.85,0,0.30/0.85)),
                     isti penalty/veto (osjetljivost na
                     relativnu skalu kazne)
 CP_VU_ONLY          argmax Vupsilon sam, bez veta i bez
                     penaltyja. NAPOMENA: Vupsilon je
                     monotono padajuca linearna funkcija
                     sizea (pool-normalizirana), pa je ovo
                     doslovno min-size izbor u kvorumu,
                     tie-break seq medju jednakim sizeom.
 CP_VU_ONLY_VETO     argmax Vupsilon uz isti VConPsi veto
                     (svi veto -> bazni vodja); osjetljivost
 CP_RA_NOTR          sidro iz CT-7: VTransfer:=VErr, ostalo
                     kao CP_RA (jeftino, ukljuceno)

REPLIKACIJSKA SIDRA (moraju tocno pogoditi CT-7; ako bilo
koje padne, STANI i prijavi, ne tumaci nove arms):
 XOR2 CP_OFF CF/ekviv 0.990/196 (k8) i 0.994/197 (k16)
 AND2 CP_OFF ekviv 162 (k8) / 111 (k16)
 AND2 CP_RA CF 0.963/0.917 i ekviv 184/166
 XOR2 CP_RA CF/ekviv k8 0.980/193, k16 0.965/187
 (CF zaokruzen na 3 decimale kao u CT-7 izvjestaju;
  ekviv = broj od 200)
 Dodatno sidro CP_RA_NOTR AND2 CF 0.965/0.928,
 ekviv 183/169 (CT-7 JSON).

STATISTIKA, ZAKLJUCANA PRIJE POKRETANJA:
 Upareni bootstrap 10000 (resample ponavljanja, isti
 indeks za sve arms), CI za sve headline razlike.
 Primarna Holm-Bonferroni obitelj (8), definirana prije:
 AND2 DeltaCF: RA_NOVU-OFF, VU_ONLY-OFF, RA-VU_ONLY,
 RA-RA_NOVU; x k=8/16.
 Retention omjeri na AND2 po k: gain(arm)/gain(RA),
 gain=DeltaCF(arm-OFF), za arm u {RA_NOVU,
 RA_NOVU_RENORM, VU_ONLY, VU_ONLY_VETO, RA_NOTR};
 bootstrap CI omjera (isti resample); prijavi i sirove
 razlike i udio bootstrap uzoraka s gain(RA)<=0
 (nazivnik blizu nule).

KRITERIJI PRIJE POKRETANJA:
 MEHANIZAM=Vupsilon POTVRDJEN ako na OBA k:
   VU_ONLY zadrzava >=80% RA dobitka na AND2
   I RA_NOVU zadrzava <=20% RA dobitka
     (ili DeltaCF(RA_NOVU-OFF) CI ukljucuje 0,
      ili DeltaCF(RA_NOVU-OFF) < 0.02).
 MEHANIZAM=Vupsilon FALSIFICIRAN ako na OBA k:
   RA_NOVU zadrzava >=50% RA dobitka uz CI donju
   granicu DeltaCF(RA_NOVU-OFF) > 0,
   ILI VU_ONLY zadrzava <50% RA dobitka.
 Inace MJEŠOVITO/NEODLUCENO, po k zasebno
 (per-k klasifikacija istim pragovima).
 Sekundarno XOR2 (opisno, bez gatea): steti li VU_ONLY
 kao RA, i steti li RA_NOVU manje/vise od RA (je li
 kompresijski nagib krivac za XOR2 stetu ili ostale
 komponente).
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/'
                   'a5-ct7-ra-switchoff')
sys.path.insert(0, '/home/hatch/workspace/proactivity/'
                   'a5-ct5-corrpen-clock')
sys.path.insert(0, '/home/hatch/workspace/proactivity/'
                   'a5-ct4-motif-decomposition')
import test_a5_ct7_ra_switchoff as CT7
import test_a5_ct4_motif_decomposition as CT4
import test_a5_adversarial_izvan_xor as M

REPS = 200
EPSQ = CT7.EPSQ          # 0.02
VETO_MIN = CT7.VETO_MIN  # 0.50
HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ['CP_OFF', 'CP_RA', 'CP_RA_NOVU', 'CP_RA_NOVU_RENORM',
        'CP_VU_ONLY', 'CP_VU_ONLY_VETO', 'CP_RA_NOTR']
# Replikacijska sidra iz CT-7 (CF zaokruzen 3 dec., ekviv broj/200)
ANCHORS = {
    8: {('XOR2', 'CP_OFF'): (0.990, 196),
        ('XOR2', 'CP_RA'): (0.980, 193),
        ('AND2', 'CP_OFF'): (None, 162),
        ('AND2', 'CP_RA'): (0.963, 184),
        ('AND2', 'CP_RA_NOTR'): (0.965, 183)},
    16: {('XOR2', 'CP_OFF'): (0.994, 197),
         ('XOR2', 'CP_RA'): (0.965, 187),
         ('AND2', 'CP_OFF'): (None, 111),
         ('AND2', 'CP_RA'): (0.917, 166),
         ('AND2', 'CP_RA_NOTR'): (0.928, 169)},
}


def pick_argmax(values, seq_q, veto_mask=None):
    """Indeks unutar kvoruma, tie-break seq; veto_mask True =
    eliminiran. Svi veto -> None (bazni vodja)."""
    v = np.asarray(values, dtype=float).copy()
    if veto_mask is not None:
        if veto_mask.all():
            return None
        v = np.where(veto_mask, -np.inf, v)
    return int(np.lexsort((seq_q, -v))[0])


def static_cell(score_cp, seq, cf_cand, equiv, pred_all, y,
                size):
    j = CT7.leader(score_cp, seq)
    qidx = np.where(score_cp <= score_cp[j] + EPSQ)[0]
    pred_q = pred_all(qidx)
    comp = CT7.ra_components(pred_q, y, size[qidx],
                             float(size.min()),
                             float(size.max()))
    comp_notr = CT7.ra_components(pred_q, y, size[qidx],
                                  float(size.min()),
                                  float(size.max()),
                                  notr=True)
    seq_q = seq[qidx]
    veto = comp['VConPsi'] < VETO_MIN
    # RV varijante iz istih komponenti
    rv_novu = (0.30 * comp['VErr'] + 0.25 * comp['VTransfer']
               + 0.30 * comp['VConPsi'] - comp['penalty'])
    rv_novu_renorm = ((0.30 * comp['VErr']
                       + 0.25 * comp['VTransfer']
                       + 0.30 * comp['VConPsi']) / 0.85
                      - comp['penalty'])
    picks = {
        'CP_OFF': None,
        'CP_RA': pick_argmax(comp['RA'], seq_q, veto),
        'CP_RA_NOVU': pick_argmax(rv_novu, seq_q, veto),
        'CP_RA_NOVU_RENORM': pick_argmax(rv_novu_renorm,
                                         seq_q, veto),
        'CP_VU_ONLY': pick_argmax(comp['Vups'], seq_q),
        'CP_VU_ONLY_VETO': pick_argmax(comp['Vups'], seq_q,
                                       veto),
        'CP_RA_NOTR': pick_argmax(comp_notr['RA'], seq_q,
                                  veto),
    }
    out = {'Q': int(len(qidx)),
           'veto_rate': float(veto.mean()),
           'all_veto': float(veto.all())}
    jl = int(np.where(qidx == j)[0][0])
    out['comp_leader'] = {kk: float(comp[kk][jl])
                          for kk in ('VErr', 'VTransfer',
                                     'Vups', 'VConPsi',
                                     'penalty', 'RA')}
    out['size_leader'] = float(size[j])
    for arm, p in picks.items():
        jj = j if p is None else int(qidx[p])
        out[arm] = {
            'cf': float(cf_cand[jj]),
            'equiv': float(equiv[jj]),
            'flip': float(jj != j),
            'size': float(size[jj]),
            'Vups': float(comp['Vups'][jl if p is None
                                       else p]),
            'flip_kind': ('none' if jj == j else
                          f"{int(equiv[j] > 0.5)}->"
                          f"{int(equiv[jj] > 0.5)}"),
        }
    return out


def run_cell(k, d, env, truth):
    cand, generated = CT4.build_candidates(k, d, env, truth)
    seq = np.array([c['seq'] for c in cand])
    equiv = np.array([c['equiv'] for c in cand], dtype=float)
    size = np.array([c['size'] for c in cand], dtype=float)
    errA = np.array([c['errA'] for c in cand])
    corrpen = np.array([c['corrpen'] for c in cand])
    score_cp = errA + 0.10 * corrpen
    lit, ym, full = d['lit'], d['ym'], d['full']
    y_train = np.array([(ym >> i) & 1
                        for i in range(M.N_TRAIN)], dtype=bool)
    def pred_all(idx):
        rows = []
        for i in idx:
            pm = M.eval_mask(cand[i]['e'], lit, full)
            rows.append([(pm >> t) & 1
                         for t in range(M.N_TRAIN)])
        return np.array(rows, dtype=bool)
    lb, yb, fb = d['before']; la, ya, fa = d['after']
    cf_cand = np.empty(len(cand))
    for i, c in enumerate(cand):
        pb = M.eval_mask(c['e'], lb, fb)
        pa = M.eval_mask(c['e'], la, fa)
        ab = 1 - (pb ^ yb).bit_count() / M.N_TEST
        aa = 1 - (pa ^ ya).bit_count() / M.N_TEST
        cf_cand[i] = aa / ab if ab else np.nan
    cell = static_cell(score_cp, seq, cf_cand, equiv,
                       pred_all, y_train, size)
    cell['generated'] = bool(generated)
    return cell


def run_rep(args):
    k, rep, d, env675, d_and, env_and = args
    return {'XOR2': run_cell(k, d, env675, 'XOR2'),
            'AND2': run_cell(k, d_and, env_and, 'AND2')}


def boot_idx(rng, n, B=10000):
    return rng.integers(0, n, size=(B, n))


def diff_stats(a, b, idx):
    a = np.array(a, dtype=float); b = np.array(b, dtype=float)
    diff = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return {'d': float(a.mean() - b.mean()),
            'ci': [float(np.percentile(diff, 2.5)),
                   float(np.percentile(diff, 97.5))],
            'p': float(min(1.0, 2 * min((diff <= 0).mean(),
                                        (diff >= 0).mean())))}


def analyze(k, reps, rng):
    # --- replikacijska sidra: pad = stani, ne tumaci ---
    anchor_out = {}
    for (cell_name, arm), (cf_exp, eq_exp) in \
            ANCHORS[k].items():
        rows = [r[cell_name][arm] for r in reps]
        cf_got = round(float(np.mean([x['cf'] for x in rows])), 3)
        eq_got = int(sum(x['equiv'] for x in rows))
        ok = (eq_got == eq_exp
              and (cf_exp is None or cf_got == cf_exp))
        anchor_out[f'{cell_name}/{arm}'] = {
            'cf_got': cf_got, 'cf_exp': cf_exp,
            'equiv_got': eq_got, 'equiv_exp': eq_exp,
            'ok': bool(ok)}
        print(f"SIDRO k={k} {cell_name} {arm}: CF {cf_got} "
              f"(ocekivano {cf_exp}) ekviv {eq_got} "
              f"(ocekivano {eq_exp}) -> "
              f"{'OK' if ok else 'PAD'}", flush=True)
        assert ok, ('SIDRO PALO', k, cell_name, arm,
                    cf_got, eq_got)
    out = {'k': k, 'anchors': anchor_out, 'cells': {}}
    for cell_name in ('XOR2', 'AND2'):
        cells = [r[cell_name] for r in reps]
        idx = boot_idx(rng, len(cells))
        co = {'groups': {}, 'diffs': {}}
        print(f"\n-- k={k} staticki {cell_name} --")
        for arm in ARMS:
            rows = [c[arm] for c in cells]
            cf = np.array([x['cf'] for x in rows])
            bm = cf[idx].mean(axis=1)
            kinds = {}
            for x in rows:
                kinds[x['flip_kind']] = kinds.get(
                    x['flip_kind'], 0) + 1
            summ = {
                'cf': float(cf.mean()),
                'cf_ci': [float(np.percentile(bm, 2.5)),
                          float(np.percentile(bm, 97.5))],
                'equiv': float(np.mean([x['equiv']
                                        for x in rows])),
                'equiv_n': int(sum(x['equiv'] for x in rows)),
                'flip': float(np.mean([x['flip']
                                       for x in rows])),
                'size_mean': float(np.mean([x['size']
                                            for x in rows])),
                'Vups_mean': float(np.mean([x['Vups']
                                            for x in rows])),
                'flip_kinds': kinds}
            co['groups'][arm] = summ
            print(f"{arm:<20} CF {summ['cf']:.3f} "
                  f"CI[{summ['cf_ci'][0]:.3f},"
                  f"{summ['cf_ci'][1]:.3f}] "
                  f"ekviv {summ['equiv']:.3f} "
                  f"({summ['equiv_n']}/200) "
                  f"flip {summ['flip']:.3f} "
                  f"size {summ['size_mean']:.2f} "
                  f"Vups {summ['Vups_mean']:.3f} "
                  f"flipovi {kinds}")
        co['Q_median'] = float(np.median([c['Q']
                                          for c in cells]))
        co['Q_mean'] = float(np.mean([c['Q'] for c in cells]))
        co['veto_rate'] = float(np.mean([c['veto_rate']
                                         for c in cells]))
        co['all_veto'] = float(np.mean([c['all_veto']
                                        for c in cells]))
        co['comp_leader'] = {
            kk: float(np.mean([c['comp_leader'][kk]
                               for c in cells]))
            for kk in cells[0]['comp_leader']}
        print(f"Q medijan {co['Q_median']:.0f} srednji "
              f"{co['Q_mean']:.1f} veto_rate "
              f"{co['veto_rate']:.3f} all_veto "
              f"{co['all_veto']:.3f}")
        print("komponente vodja:",
              {kk: round(v, 3)
               for kk, v in co['comp_leader'].items()})
        pairs = []
        for arm in ARMS[1:]:
            pairs.append((arm, 'CP_OFF'))
            if arm != 'CP_RA':
                pairs.append(('CP_RA', arm))
        pairs += [('CP_RA_NOVU_RENORM', 'CP_RA_NOVU'),
                  ('CP_VU_ONLY_VETO', 'CP_VU_ONLY'),
                  ('CP_RA_NOVU', 'CP_RA')]
        seen = set()
        for a, b in pairs:
            if (a, b) in seen:
                continue
            seen.add((a, b))
            st = diff_stats([c[a]['cf'] for c in cells],
                            [c[b]['cf'] for c in cells], idx)
            co['diffs'][f'{a}-{b}'] = st
            print(f"  DeltaCF {a}-{b} {st['d']:+.3f} "
                  f"CI[{st['ci'][0]:+.3f},{st['ci'][1]:+.3f}] "
                  f"p {st['p']:.4f}")
        out['cells'][cell_name] = co
    # --- retention omjeri AND2 ---
    cells = [r['AND2'] for r in reps]
    idx = boot_idx(rng, len(cells))
    off = np.array([c['CP_OFF']['cf'] for c in cells])
    ra = np.array([c['CP_RA']['cf'] for c in cells])
    gain_ra_b = ra[idx].mean(axis=1) - off[idx].mean(axis=1)
    ret = {'gain_RA': float(ra.mean() - off.mean()),
           'boot_gain_RA_le0_frac': float(
               (gain_ra_b <= 0).mean()),
           'arms': {}}
    print(f"\n-- k={k} AND2 retention (gain RA "
          f"{ret['gain_RA']:+.3f}, bootstrap udio "
          f"gainRA<=0: {ret['boot_gain_RA_le0_frac']:.4f}) --")
    for arm in ('CP_RA_NOVU', 'CP_RA_NOVU_RENORM',
                'CP_VU_ONLY', 'CP_VU_ONLY_VETO',
                'CP_RA_NOTR'):
        a = np.array([c[arm]['cf'] for c in cells])
        gain_b = a[idx].mean(axis=1) - off[idx].mean(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio_b = gain_b / gain_ra_b
        finite = ratio_b[np.isfinite(ratio_b)]
        entry = {
            'gain': float(a.mean() - off.mean()),
            'retention': float((a.mean() - off.mean())
                               / (ra.mean() - off.mean())),
            'retention_ci': [float(np.percentile(finite, 2.5)),
                             float(np.percentile(finite, 97.5))],
            'boot_finite_frac': float(len(finite) / len(ratio_b))}
        ret['arms'][arm] = entry
        print(f"  {arm:<20} gain {entry['gain']:+.3f} "
              f"retention {entry['retention']:.3f} "
              f"CI[{entry['retention_ci'][0]:.3f},"
              f"{entry['retention_ci'][1]:.3f}]")
    out['retention_AND2'] = ret
    return out


def verdict(results):
    per_k = {}
    for k in (8, 16):
        ret = results[k]['retention_AND2']['arms']
        d_novu = results[k]['cells']['AND2']['diffs'][
            'CP_RA_NOVU-CP_OFF']
        vu_ret = ret['CP_VU_ONLY']['retention']
        novu_ret = ret['CP_RA_NOVU']['retention']
        confirmed_k = (vu_ret >= 0.80 and
                       (novu_ret <= 0.20
                        or d_novu['ci'][0] <= 0 <= d_novu['ci'][1]
                        or d_novu['d'] < 0.02))
        falsified_k = ((novu_ret >= 0.50
                        and d_novu['ci'][0] > 0)
                       or vu_ret < 0.50)
        per_k[k] = {
            'vu_retention': vu_ret, 'novu_retention': novu_ret,
            'novu_delta': d_novu,
            'confirmed_k': bool(confirmed_k),
            'falsified_k': bool(falsified_k)}
    confirmed = all(per_k[k]['confirmed_k'] for k in (8, 16))
    falsified = all(per_k[k]['falsified_k'] for k in (8, 16))
    if confirmed and not falsified:
        label = 'MEHANIZAM=Vupsilon POTVRDJEN'
    elif falsified and not confirmed:
        label = 'MEHANIZAM=Vupsilon FALSIFICIRAN'
    else:
        label = 'MJESOVITO/NEODLUCENO'
    return label, per_k


def main():
    quick = '--quick' in sys.argv
    print('CT-7b RA bez Vupsilon, staticki XOR2+AND2, '
          '200 ponavljanja po k, kriteriji prije pokretanja, '
          'prijedlog nije kanon'
          + (' [QUICK]' if quick else ''), flush=True)
    results = {}
    for k in (8, 16):
        data = CT4.gen_data_n(k, 'XOR2')
        env675 = CT4.gen_env_n(k, 'XOR2')
        data_and = CT4.gen_data_n(k, 'AND2')
        env_and = CT4.gen_env_n(k, 'AND2')
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], env675[rep],
                 data_and[rep], env_and[rep])
                for rep in range(n)]
        if quick:
            with Pool(2) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, {c: {a: r[c][a] for a in ARMS}
                          for c in r})
            continue
        cache = f'{HERE}/cache_ct7b_k{k}.json'
        reps = json.load(open(cache)) if os.path.exists(cache) \
            else []
        print(f'Cache k={k}: {len(reps)}/{REPS}', flush=True)
        with Pool(int(os.environ.get('POOL_N', '4'))) as p:
            while len(reps) < REPS:
                chunk = args[len(reps):len(reps) + 10]
                reps.extend(p.map(run_rep, chunk))
                json.dump(reps, open(cache, 'w'))
                print(f'Napredak k={k}: {len(reps)}/{REPS}',
                      flush=True)
        rng = np.random.default_rng(20861717 + k)
        results[k] = analyze(k, reps, rng)
    if quick or len(results) < 2:
        return
    # Holm primarna obitelj 8 (definirana prije pokretanja)
    fam = []
    for k in (8, 16):
        for key in ('CP_RA_NOVU-CP_OFF', 'CP_VU_ONLY-CP_OFF',
                    'CP_RA-CP_VU_ONLY', 'CP_RA-CP_RA_NOVU'):
            fam.append((k, key, results[k]['cells']['AND2']
                        ['diffs'][key]['p']))
    padj = CT4.holm([p for _, _, p in fam])
    holm_out = {f'k{k}/AND2/{key}': pa
                for (k, key, _), pa in zip(fam, padj)}
    print('\nHolm primarna obitelj (8):',
          {kk: round(v, 4) for kk, v in holm_out.items()})
    label, per_k = verdict(results)
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    for k in (8, 16):
        pk = per_k[k]
        print(f"k={k}: VU_ONLY retention "
              f"{pk['vu_retention']:.3f}, RA_NOVU retention "
              f"{pk['novu_retention']:.3f}, "
              f"DeltaCF RA_NOVU-OFF {pk['novu_delta']['d']:+.3f} "
              f"CI[{pk['novu_delta']['ci'][0]:+.3f},"
              f"{pk['novu_delta']['ci'][1]:+.3f}]; "
              f"potvrdjeno_k={pk['confirmed_k']} "
              f"falsificirano_k={pk['falsified_k']}")
    print('PRESUDA:', label)
    json.dump({'results': results, 'holm': holm_out,
               'verdict': label,
               'per_k': {str(k): v for k, v in per_k.items()}},
              open(f'{HERE}/rezultati_ct7b_ra_novupsilon.json',
                   'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
