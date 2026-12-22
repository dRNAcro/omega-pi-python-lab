#!/usr/bin/env python3
"""
CT-7c Vupsilon tezina sweep u proxy RA aparatu.
STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON (kanon REF v0.9.7).
2026-12-16. Sljedeci test predlozen u CT-7/CT-7b poruci
Copilotu: je li prijelaz anti-selekcije u dobitak litica
ili gradijent kad w_ups raste od 0 do kanonskih 0.15 i iznad.

KONTEKST (CT-7b, stvarno izvedeno, prijedlog): bez Vupsilon
proxy RA na AND2 aktivno unistava (DeltaCF RA_NOVU-OFF
-0.413/-0.531, ekviv 21/1), puni RA (w_ups=0.15) pomaze
(+0.050/+0.162, CF 0.963/0.917, ekviv 184/166), cisti
min-size (VU_ONLY) nosi vecinu dobitka (retention
0.631/0.937). XOR2 steta nije Vupsilon-specificna.

APARAT, ZAKLJUCAN PRIJE POKRETANJA:
 Isti CT-7/CT-7b/CT-4 aparat: import CT-7 modula
 (ra_components, leader, EPSQ=0.02, VETO_MIN=0.50) i CT-4
 data (gen_data_n/gen_env_n/build_candidates), ista
 data/CRN kao CT-4..CT-7b, 200 ponavljanja po k=8/16
 (BEAM=128/512 u build_candidates), CORR=4, W67.5,
 eps-kvorum 0.02 oko CP vodje (CP=errA+0.10*corrpen),
 tie-break seq. Primarna celija AND2, sekundarna XOR2.
 Ista data/CRN NIJE svjeza potvrda.
 Proxy RA ograde: RA u CT-5/CT-6 aparatu nije postojala;
 proxy operacionalizacija kanonske RA (REF v0.9.6),
 kandidat nije relacija, komponente A-strana (split-half
 VErr/VTransfer nije cross-context transfer, VConPsi
 konsenzus kvoruma nije ConPsi retrieval index), pragovi
 veto/kazne dizajnerovi, mamci kopiraju oznaku pa veliki
 kandidati izgledaju dobro na ostalim komponentama, beam
 raste s k.

ARMS (sve unutar istog CP eps-kvoruma, tie-break seq,
isti veto VConPsi<0.50 i penalty gdje nije drugacije):
 OFF        bazni CP vodja (sidro)
 VU_ONLY    argmax Vupsilon sam, bez veta/penaltyja
            (= doslovno min-size u kvorumu; sidro)
 W<w>       PRIMARNO: RV=0.30*VErr+0.25*VTransfer
            +w*Vupsilon+0.30*VConPsi-penalty, ostale
            tezine fiksne, BEZ renormalizacije,
            w u {0,0.01,0.02,0.03,0.04,0.05,0.075,
            0.10,0.15,0.20,0.30}
 WR<w>      SEKUNDARNO: renormalizirana varijanta, tezine
            skalirane da Sigma=1, tj.
            RV=(0.30*VErr+0.25*VTransfer+w*Vupsilon
            +0.30*VConPsi)/(0.85+w)-penalty
            (penalty neskaliran, kao CT-7b RENORM),
            isti grid.

REPLIKACIJSKA SIDRA (moraju tocno pogoditi; ako bilo koje
padne, STANI i prijavi, ne tumaci sweep):
 w=0  == RA_NOVU: AND2 DeltaCF vs OFF -0.413 (k8) /
      -0.531 (k16) zaokruzeno 3 dec., ekviv 21/1
 w=0.15 == puni RA: AND2 CF 0.963/0.917, ekviv 184/166
 OFF XOR2 CF/ekviv 0.990/196 (k8), 0.994/197 (k16)
 OFF AND2 ekviv 162/111
 Dodatno sidro VU_ONLY AND2 ekviv 175/162 (CT-7b).

DEFINICIJE I KRITERIJI PRIJE POKRETANJA:
 retention(w) = (CF(w)-CF(OFF))/(CF(0.15)-CF(OFF))
   na AND2, po k (primarni, nerenormalizirani arms).
   retention(0.15)=1 po konstrukciji; retention(0) je
   velik negativan (CT-7b: -8.18/-3.28), pa je ukupni
   raspon R = retention(0.15)-retention(0) velik.
 LITICA: postoji susjedni par grid tocaka s razmakom
   <=0.05, obje ispod/na kanonskih 0.15 (tj. unutar
   [0,0.15]), ciji skok retentiona >= 0.50*R, na OBA k
   (ne mora isti par na oba k; prijavi par po k).
 GRADIJENT: najveci susjedni skok unutar [0,0.15]
   <= 0.25*R na OBA k I retention monotono raste
   (dopustena odstupanja unutar CI: krsenje monotonosti
   je samo susjedni pad DeltaCF(w_next-w)<0 ciji
   upareni bootstrap 95% CI cijeli lezi ispod 0).
 Inace MJESOVITO/NEODLUCENO (k se razilaze, ili najveci
   skok izmedju 0.25R i 0.50R, ili nemonotonost).
 Prijavi po k: w80 = prvi grid w s retention>=0.80;
   w0cross = prvi grid w s retention>=0 (prijelaz iz
   anti-selekcije u neutralno/pozitivno). To su grid
   procjene na istoj data/CRN (post-hoc kalibracija,
   ne potvrdjena vrijednost).
 Grid i pragovi litice/gradijenta dizajnerov su izbor
   zapisan prije pokretanja.

STATISTIKA, ZAKLJUCANA PRIJE POKRETANJA:
 Upareni bootstrap 10000 (resample ponavljanja, isti
 indeks za sve arms unutar celije/k), 95% CI za headline
 DeltaCF vs OFF po w, retention CI omjera.
 Holm-Bonferroni unutar obitelji grid tocaka po k/celiji:
 primarna obitelj AND2 W-grid (11) po k; sekundarne
 obitelji XOR2 W-grid (11) po k i AND2/XOR2 WR-grid (11)
 po k, jasno oznacene sekundarnima. OFF/VU_ONLY razlike
 izvan grid obitelji (sirovi p).
 Ekvivalencija x/200, srednji size izbora, flipovi
 1->0 / 0->1 / 0->0 / 1->1 vs OFF po arm.
 XOR2 sekundarno: steta na stropu kao funkcija w
 (raste li s w ili je svaki flip jednako stetan).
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
EPSQ = CT7.EPSQ
VETO_MIN = CT7.VETO_MIN
HERE = os.path.dirname(os.path.abspath(__file__))
GRID = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10,
        0.15, 0.20, 0.30]


def wname(prefix, w):
    return f'{prefix}{w:g}'


ARMS = (['OFF', 'VU_ONLY']
        + [wname('W', w) for w in GRID]
        + [wname('WR', w) for w in GRID])


def pick_argmax(values, seq_q, veto_mask=None):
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
    seq_q = seq[qidx]
    veto = comp['VConPsi'] < VETO_MIN
    base = (0.30 * comp['VErr'] + 0.25 * comp['VTransfer']
            + 0.30 * comp['VConPsi'])  # bez Vups, bez penalty
    picks = {'OFF': None,
             'VU_ONLY': pick_argmax(comp['Vups'], seq_q)}
    for w in GRID:
        picks[wname('W', w)] = pick_argmax(
            base + w * comp['Vups'] - comp['penalty'],
            seq_q, veto)
        picks[wname('WR', w)] = pick_argmax(
            (base + w * comp['Vups']) / (0.85 + w)
            - comp['penalty'], seq_q, veto)
    out = {'Q': int(len(qidx)),
           'veto_rate': float(veto.mean()),
           'all_veto': float(veto.all())}
    jl = int(np.where(qidx == j)[0][0])
    out['size_leader'] = float(size[j])
    for arm, p in picks.items():
        jj = j if p is None else int(qidx[p])
        out[arm] = {
            'cf': float(cf_cand[jj]),
            'equiv': float(equiv[jj]),
            'flip': float(jj != j),
            'size': float(size[jj]),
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


def cf_arr(cells, arm):
    return np.array([c[arm]['cf'] for c in cells])


def check_anchors(k, reps):
    """Sidra prije tumacenja; pad = assert (stani)."""
    def mean_cf(cell, arm):
        return float(np.mean([r[cell][arm]['cf']
                              for r in reps]))
    def equiv_n(cell, arm):
        return int(sum(r[cell][arm]['equiv'] for r in reps))
    exp = {8: {'d_w0': -0.413, 'eq_w0': 21, 'cf_w015': 0.963,
               'eq_w015': 184, 'cf_off_xor': 0.990,
               'eq_off_xor': 196, 'eq_off_and': 162,
               'eq_vu_and': 175},
           16: {'d_w0': -0.531, 'eq_w0': 1, 'cf_w015': 0.917,
                'eq_w015': 166, 'cf_off_xor': 0.994,
                'eq_off_xor': 197, 'eq_off_and': 111,
                'eq_vu_and': 162}}[k]
    got = {
        'd_w0': round(mean_cf('AND2', 'W0')
                      - mean_cf('AND2', 'OFF'), 3),
        'eq_w0': equiv_n('AND2', 'W0'),
        'cf_w015': round(mean_cf('AND2', 'W0.15'), 3),
        'eq_w015': equiv_n('AND2', 'W0.15'),
        'cf_off_xor': round(mean_cf('XOR2', 'OFF'), 3),
        'eq_off_xor': equiv_n('XOR2', 'OFF'),
        'eq_off_and': equiv_n('AND2', 'OFF'),
        'eq_vu_and': equiv_n('AND2', 'VU_ONLY'),
    }
    ok = got == exp
    print(f'SIDRA k={k}: got={got} exp={exp} -> '
          f'{"OK" if ok else "PAD"}', flush=True)
    assert ok, ('SIDRO PALO', k, got, exp)
    return {'got': got, 'exp': exp, 'ok': True}


def analyze(k, reps, rng):
    anchors = check_anchors(k, reps)
    out = {'k': k, 'anchors': anchors, 'cells': {}}
    for cell_name in ('AND2', 'XOR2'):
        cells = [r[cell_name] for r in reps]
        idx = boot_idx(rng, len(cells))
        co = {'groups': {}, 'diffs_vs_off': {},
              'adjacent_diffs': {}}
        print(f'\n-- k={k} staticki {cell_name} --')
        for arm in ARMS:
            rows = [c[arm] for c in cells]
            cf = cf_arr(cells, arm)
            bm = cf[idx].mean(axis=1)
            kinds = {}
            for x in rows:
                kinds[x['flip_kind']] = kinds.get(
                    x['flip_kind'], 0) + 1
            summ = {
                'cf': float(cf.mean()),
                'cf_ci': [float(np.percentile(bm, 2.5)),
                          float(np.percentile(bm, 97.5))],
                'equiv_n': int(sum(x['equiv'] for x in rows)),
                'flip': float(np.mean([x['flip']
                                       for x in rows])),
                'size_mean': float(np.mean([x['size']
                                            for x in rows])),
                'flip_kinds': kinds}
            co['groups'][arm] = summ
            print(f"{arm:<8} CF {summ['cf']:.3f} "
                  f"CI[{summ['cf_ci'][0]:.3f},"
                  f"{summ['cf_ci'][1]:.3f}] "
                  f"ekviv {summ['equiv_n']}/200 "
                  f"flip {summ['flip']:.3f} "
                  f"size {summ['size_mean']:.2f} "
                  f"flipovi {kinds}")
        co['Q_median'] = float(np.median([c['Q']
                                          for c in cells]))
        co['veto_rate'] = float(np.mean([c['veto_rate']
                                         for c in cells]))
        print(f"Q medijan {co['Q_median']:.0f} veto_rate "
              f"{co['veto_rate']:.3f}")
        off = cf_arr(cells, 'OFF')
        for arm in ARMS[1:]:
            st = diff_stats(cf_arr(cells, arm), off, idx)
            co['diffs_vs_off'][arm] = st
            print(f"  DeltaCF {arm}-OFF {st['d']:+.3f} "
                  f"CI[{st['ci'][0]:+.3f},{st['ci'][1]:+.3f}] "
                  f"p {st['p']:.4f}")
        # susjedne razlike primarnog grida (monotonost)
        for w0, w1 in zip(GRID, GRID[1:]):
            st = diff_stats(cf_arr(cells, wname('W', w1)),
                            cf_arr(cells, wname('W', w0)), idx)
            co['adjacent_diffs'][f'{w0:g}->{w1:g}'] = st
        # Holm obitelji grid tocaka po celiji (W primarna,
        # WR sekundarna), svaka 11
        for prefix in ('W', 'WR'):
            fam = [co['diffs_vs_off'][wname(prefix, w)]['p']
                   for w in GRID]
            padj = CT4.holm(fam)
            for w, pa in zip(GRID, padj):
                co['diffs_vs_off'][wname(prefix, w)][
                    'p_holm_family11'] = float(pa)
            print(f"  Holm {cell_name} {prefix}-grid: " +
                  ', '.join(f'{w:g}:{pa:.4f}'
                            for w, pa in zip(GRID, padj)))
        out['cells'][cell_name] = co
    # --- retention AND2, primarni W grid ---
    cells = [r['AND2'] for r in reps]
    idx = boot_idx(rng, len(cells))
    off = cf_arr(cells, 'OFF')
    ref = cf_arr(cells, 'W0.15')
    denom_b = ref[idx].mean(axis=1) - off[idx].mean(axis=1)
    ret = {'denom_gain_w015': float(ref.mean() - off.mean()),
           'boot_denom_le0_frac': float((denom_b <= 0).mean()),
           'arms': {}}
    print(f"\n-- k={k} AND2 retention (nazivnik gain(0.15) "
          f"{ret['denom_gain_w015']:+.3f}) --")
    for prefix in ('W', 'WR'):
        for w in GRID:
            arm = wname(prefix, w)
            a = cf_arr(cells, arm)
            gain_b = a[idx].mean(axis=1) - off[idx].mean(axis=1)
            with np.errstate(divide='ignore',
                             invalid='ignore'):
                ratio_b = gain_b / denom_b
            finite = ratio_b[np.isfinite(ratio_b)]
            entry = {
                'w': w,
                'gain': float(a.mean() - off.mean()),
                'retention': float((a.mean() - off.mean())
                                   / (ref.mean()
                                      - off.mean())),
                'retention_ci': [
                    float(np.percentile(finite, 2.5)),
                    float(np.percentile(finite, 97.5))]}
            ret['arms'][arm] = entry
            if prefix == 'W':
                print(f"  w={w:<6g} gain {entry['gain']:+.3f} "
                      f"retention {entry['retention']:+.3f} "
                      f"CI[{entry['retention_ci'][0]:+.3f},"
                      f"{entry['retention_ci'][1]:+.3f}]")
    out['retention_AND2'] = ret
    return out


def verdict(results):
    per_k = {}
    for k in (8, 16):
        ret = results[k]['retention_AND2']['arms']
        r = {w: ret[wname('W', w)]['retention'] for w in GRID}
        rng_total = r[0.15] - r[0.0]
        jumps = []
        for w0, w1 in zip(GRID, GRID[1:]):
            if w1 <= 0.15 and (w1 - w0) <= 0.05 + 1e-12:
                jumps.append({'pair': f'{w0:g}->{w1:g}',
                              'jump_ret': r[w1] - r[w0],
                              'jump_frac_of_range':
                                  (r[w1] - r[w0]) / rng_total})
        max_jump = max(jumps,
                       key=lambda x: x['jump_frac_of_range'])
        adj = results[k]['cells']['AND2']['adjacent_diffs']
        mono_viol = []
        for w0, w1 in zip(GRID, GRID[1:]):
            if w1 > 0.15:
                continue
            st = adj[f'{w0:g}->{w1:g}']
            if st['d'] < 0 and st['ci'][1] < 0:
                mono_viol.append(f'{w0:g}->{w1:g}')
        w80 = next((w for w in GRID if r[w] >= 0.80), None)
        w0cross = next((w for w in GRID if r[w] >= 0.0), None)
        cliff_k = max_jump['jump_frac_of_range'] >= 0.50
        grad_k = (max_jump['jump_frac_of_range'] <= 0.25
                  and not mono_viol)
        per_k[k] = {
            'retention': {f'{w:g}': r[w] for w in GRID},
            'range_retention_0_to_015': rng_total,
            'jumps': jumps, 'max_jump': max_jump,
            'mono_violations': mono_viol,
            'w80': w80, 'w0cross': w0cross,
            'cliff_k': bool(cliff_k), 'grad_k': bool(grad_k)}
    if all(per_k[k]['cliff_k'] for k in (8, 16)):
        label = 'LITICA'
    elif all(per_k[k]['grad_k'] for k in (8, 16)):
        label = 'GRADIJENT'
    else:
        label = 'MJESOVITO/NEODLUCENO'
    return label, per_k


def main():
    quick = '--quick' in sys.argv
    print('CT-7c Vupsilon tezina sweep, staticki AND2+XOR2, '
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
                print(k, {c: {a: r[c][a]['cf'] for a in ARMS}
                          for c in r})
            continue
        cache = f'{HERE}/cache_ct7c_k{k}.json'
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
        rng = np.random.default_rng(20861717 + 700 + k)
        results[k] = analyze(k, reps, rng)
    if quick or len(results) < 2:
        return
    label, per_k = verdict(results)
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    for k in (8, 16):
        pk = per_k[k]
        print(f"k={k}: raspon retentiona "
              f"{pk['range_retention_0_to_015']:.3f}, "
              f"najveci skok {pk['max_jump']['pair']} "
              f"{pk['max_jump']['jump_ret']:+.3f} = "
              f"{pk['max_jump']['jump_frac_of_range']:.3f} "
              f"raspona; w80={pk['w80']} "
              f"w0cross={pk['w0cross']} "
              f"mono_viol={pk['mono_violations']} "
              f"litica_k={pk['cliff_k']} "
              f"gradijent_k={pk['grad_k']}")
        print('  skokovi: ' + ', '.join(
            f"{j['pair']}:{j['jump_frac_of_range']:+.3f}"
            for j in pk['jumps']))
    print('PRESUDA:', label)
    json.dump({'results': {str(k): v for k, v in
                           results.items()},
               'verdict': label,
               'per_k': {str(k): v for k, v in per_k.items()}},
              open(f'{HERE}/rezultati_ct7c_vupsilon_sweep.json',
                   'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
