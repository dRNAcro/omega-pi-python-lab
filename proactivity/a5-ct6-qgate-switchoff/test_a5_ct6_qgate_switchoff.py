#!/usr/bin/env python3
"""
CT-6 Q-gate switch-off - STVARNO, PRIJEDLOG, nije kanon.
2026-12-16. Copilot AR137: CorrPen ostaje, Q-gate uklonjen,
sve ostalo identicno. Ako sustav kolabira, CorrPen i Q-gate
minimalni su reproduktivni par; ako prezivi, CorrPen je
blize primarnom mehanizmu.

NAPOMENA O TRIVIJALNOSTI, ZAKLJUCANA PRIJE POKRETANJA:
 u CT-5 sustavu (X7 selektor) Q-gatea nije bilo i S0 je
 prezivio sat (cenzuriran). Doslovni switch-off zato se
 ovdje operacionalizira kao usporedba punog sustava
 CorrPen+Q-gate naspram CorrPen bez gatea, uz kontrole da
 gate stvarno djeluje (accept rate, strozi TQ=1, stres
 celije AND2 i jaci drift, REL_B pozitivna kontrola gdje
 je gate efekt poznat iz ablacije/TQ kalibracije) i uz
 switch-off usred zivota (gate ON g<50, OFF g>=50).

OPERACIONALIZACIJA ZAKLJUCANA PRIJE POKRETANJA:
 Aparat CT-4/CT-5: 200 ponavljanja po k, k=8 BEAM=128 /
 k=16 BEAM=512, CORR=4, ista data/CRN (seedovi
 20261224/20261226), nije svjeza potvrda.
 Selektori na istom beam poolu (min-size reprezentanti):
  CP  = errA + 0.10*corrpen (X7_CORRPEN)
  REL = errB/2 (REL_B, errB iz okoline W)
  K0 fallback = errA + 0.008*size (MDL, SIZE_PENALTY iz
      retention ablacije; izbor dizajnera)
 Q-gate: Q = velicina eps-kvoruma selektorskog scorea
  (eps=0.02 oko minimuma, kao kvorum/Q-gate aparat);
  prihvati vodju ako Q<=TQ, inace sustav pada na K0
  vodju. TQ=2 povijesni prag (laka celija); TQ=1 strozi;
  TQ_CAL=24 (k8) / 96 (k16) kalibrirani pragovi iz TQ
  kalibracije (kalibrirani za REL skalu, ovdje preneseni
  bez rekalibracije - prijavljeno).
 STATICKI dio: XOR2 W67.5 (primarno), W75, W85 (env
  agree parametar, isti CRN izvori kao gen_env_n) i AND2
  W67.5 (stres: X7 ekviv 162/111 u CT-4). Grupe:
  CP_OFF, CP_G2, CP_G1, CP_GCAL, CP_INV2 (prihvati Q>2),
  REL_OFF, REL_G2, REL_GCAL; RAND gate post-hoc:
  Q permutiran preko ponavljanja unutar celije (isti broj
  prihvacanja, slucajno koga), za CP_G2 i REL_G2.
  Mjere: CF sustava (s fallbackom), ekviv, accept rate,
  CF prihvacenih (semantika izvornog Q-gatea).
 SAT dio (XOR2, kao CT-5): G=100 generacija svjezih
  train uzoraka (n=160), fiksni pool, CP score i K0
  ponovno racunani po generaciji; ruke DRIFT agree
  0.90->0.99 (primarna, CT-5 CRN) i DRIFT2 0.90->0.999
  (jaci stres, ista izvlačenja). Grupe: CP_OFF, CP_G2,
  CP_G1, CP_SWITCH50 (G2 do g=49, OFF od g=50),
  CP_RAND (accept permutiran preko generacija unutar
  rep, isti broj prihvacanja), CP_INV2.
  tau_sys = min(tau_CF [CF<0.95], tau_ID [vodja !=
  vlastiti g=0]), cenzurirano na G; tau_Q (udio ekviv u
  eps-kvorumu <0.5, razina selektora, isti svim grupama)
  prijavljuje se za usporedbu s CT-5, ne ulazi u tau_sys.
  Primarno sata: mean CF/ekviv preko generacija i
  tau_sys restricted mean.
 Statistika: upareni bootstrap 10000, Holm primarna
  obitelj 6: DeltaCF(CP_OFF-CP_G2) staticki XOR2 W67.5,
  AND2 W67.5, sat DRIFT meanCF; x2 k.
KRITERIJI PRIJE POKRETANJA:
 Replikacija tocna ili stani: generated 196/197;
  CP_OFF XOR2 W67.5 CF/ekviv 0.990/196 i 0.994/197;
  REL_OFF 0.846/167 i 0.651/128; AND2 CP ekviv 162/111,
  REL ekviv 96/51.
 KOLAPS (par nužan): CP_OFF naspram CP_G2 tau_sys omjer
  <=0.5 ILI staticki DeltaCF <=-0.10, na oba k.
 PREZIVLJAVANJE (CorrPen primaran): CP_OFF CF>=0.90 u
  primarnoj celiji i neinferioran gateu: donja granica
  CI DeltaCF(CP_OFF-CP_G2) > -0.02 staticki XOR2 i sat
  DRIFT meanCF, na oba k.
 GATE POMAŽE (negdje): DeltaCF(CP_G2-CP_OFF) >=0.02 uz
  CI donju >0 na oba k u barem jednoj unaprijed
  proglasenoj stres celiji (AND2 staticki, DRIFT2 meanCF).
 SPECIFICNOST: gdje gate pomaze, CP_G2 > CP_RAND i
  > CP_INV2 za >=0.02.
 POZITIVNA KONTROLA aparata: |DeltaCF(REL_G2-REL_OFF)|
  >=0.02 u W75 ili W85 barem na jednom k (gate efekt
  mjerljiv kad selektor slab).
 ENGAGEMENT: accept rate CP_G2 prijavljuje se; ako
  >0.99 u primarnoj celiji, gate je tamo no-op i presuda
  se oslanja na stres celije/sat (prijavljeno, ne skriveno).
Ograde unaprijed: fallback i TQ izbori dizajnera; Q skala
 ovisi o selektoru; pool fiksan u satu; mamci kopiraju
 oznaku; ista data/CRN; beam raste s k.
"""
import json, os, random, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/'
                   'a5-ct5-corrpen-clock')
sys.path.insert(0, '/home/hatch/workspace/proactivity/'
                   'a5-ct4-motif-decomposition')
import test_a5_ct5_corrpen_clock as CT5
import test_a5_ct4_motif_decomposition as CT4
import test_a5_adversarial_izvan_xor as M
from test_a5_coverage_scaling import masks_of

REPS, G, EPSQ = 200, 100, 0.02
HERE = os.path.dirname(os.path.abspath(__file__))
TQ_CAL = {8: 24, 16: 96}
STATIC_GROUPS = ['CP_OFF', 'CP_G2', 'CP_G1', 'CP_GCAL',
                 'CP_INV2', 'REL_OFF', 'REL_G2', 'REL_GCAL']
CLOCK_GROUPS = ['CP_OFF', 'CP_G2', 'CP_G1', 'CP_SWITCH50',
                'CP_RAND', 'CP_INV2']
ARMS = ['DRIFT', 'DRIFT2']
REPL = {8: {'gen': 196, 'CP': (0.990, 196),
            'REL': (0.846, 167), 'AND2_CP': 162,
            'AND2_REL': 96},
        16: {'gen': 197, 'CP': (0.994, 197),
             'REL': (0.651, 128), 'AND2_CP': 111,
             'AND2_REL': 51}}


def gen_env_agree(k, agree):
    """Kopija CT4.gen_env_n (XOR2) s parametrom agree;
    isti seed i redoslijed izvlačenja, agree=0.675 daje
    identične okoline kao CT-4/CT-5."""
    rng = random.Random(20261226)
    spur = list(range(2, 2 + k))
    out = []
    for _ in range(REPS):
        base = []
        for _ in range(80):
            xc = [rng.randrange(2), rng.randrange(2)]
            lab = xc[0] ^ xc[1]
            u_spur = [rng.random() for _ in spur]
            u_noise = rng.random()
            u_flip = [rng.random() for _ in range(2)]
            base.append((xc, lab, u_spur, u_noise, u_flip))
        X, y = [], []
        for xc, lab, u_spur, u_noise, u_flip in base:
            x = list(xc) + [0] * k
            for j in range(2):
                if u_flip[j] < 0.04:
                    x[j] = 1 - x[j]
            for idx, j in enumerate(spur):
                x[j] = lab if u_spur[idx] < agree else 1 - lab
            yy = 1 - lab if u_noise < M.LABEL_NOISE else lab
            X.append(x); y.append(yy)
        lit, ym, full = masks_of(X, y, 2 + k)
        out.append((lit, ym, full, 80))
    return out


def leader(score, seq):
    return int(np.lexsort((seq, score))[0])


def q_size(score, j):
    return int((score <= score[j] + EPSQ).sum())


def static_cell(cand, cf_cand, score_sel, score_k0, seq,
                equiv, tq_cal):
    """Sve staticke grupe za jedan selektor."""
    j = leader(score_sel, seq)
    jk = leader(score_k0, seq)
    q = q_size(score_sel, j)
    out = {'Q': q, 'leader': j, 'k0': jk}
    def sys_row(accept):
        jj = j if accept else jk
        return {'cf': float(cf_cand[jj]),
                'equiv': float(equiv[jj]),
                'accept': float(accept),
                'cf_acc': float(cf_cand[j]) if accept
                else None}
    out['OFF'] = sys_row(True)
    out['G2'] = sys_row(q <= 2)
    out['G1'] = sys_row(q <= 1)
    out['GCAL'] = sys_row(q <= tq_cal)
    out['INV2'] = sys_row(q > 2)
    return out


def run_rep(args):
    k, rep, d, env675, env75, env85, d_and, env_and = args
    cand, generated = CT4.build_candidates(k, d, env675,
                                           'XOR2')
    pe = CT5.PoolEval(cand, 2 + k)
    seq = np.array([c['seq'] for c in cand])
    equiv = pe.equiv
    size = np.array([c['size'] for c in cand], dtype=float)
    errA = np.array([c['errA'] for c in cand])
    corrpen = np.array([c['corrpen'] for c in cand])
    score_cp = errA + 0.10 * corrpen
    score_k0 = errA + 0.008 * size
    lit_b, ym_b, full_b = d['before']
    lit_a, ym_a, full_a = d['after']
    cf_cand = np.empty(len(cand))
    for i, c in enumerate(cand):
        pb = M.eval_mask(c['e'], lit_b, full_b)
        pa = M.eval_mask(c['e'], lit_a, full_a)
        ab = 1 - (pb ^ ym_b).bit_count() / M.N_TEST
        aa = 1 - (pa ^ ym_a).bit_count() / M.N_TEST
        cf_cand[i] = aa / ab if ab else np.nan
    out = {'generated': bool(generated),
           'pool_equiv': bool(equiv.max() > 0.5),
           'static': {}, 'clock': {}}
    # staticki XOR2 po W (REL score ovisi o okolini)
    for wname, env in (('W67.5', env675), ('W75', env75),
                       ('W85', env85)):
        ee = CT4.L7.EnvErr(env)
        errB = np.array([ee.err(c['e']) for c in cand])
        cp = static_cell(cand, cf_cand, score_cp, score_k0,
                         seq, equiv, TQ_CAL[k])
        rel = static_cell(cand, cf_cand, errB / 2, score_k0,
                          seq, equiv, TQ_CAL[k])
        cell = {}
        for gname, src in (('CP_OFF', cp['OFF']),
                           ('CP_G2', cp['G2']),
                           ('CP_G1', cp['G1']),
                           ('CP_GCAL', cp['GCAL']),
                           ('CP_INV2', cp['INV2']),
                           ('REL_OFF', rel['OFF']),
                           ('REL_G2', rel['G2']),
                           ('REL_GCAL', rel['GCAL'])):
            cell[gname] = src
        cell['Q_CP'] = cp['Q']; cell['Q_REL'] = rel['Q']
        cell['k0_cf'] = float(cf_cand[cp['k0']])
        cell['k0_equiv'] = float(equiv[cp['k0']])
        cell['cp_leader_cf'] = float(cf_cand[cp['leader']])
        cell['rel_leader_cf'] = float(cf_cand[rel['leader']])
        out['static'][wname] = cell
    # staticki AND2 stres
    cand_a, gen_a = CT4.build_candidates(k, d_and, env_and,
                                         'AND2')
    seq_a = np.array([c['seq'] for c in cand_a])
    equiv_a = np.array([c['equiv'] for c in cand_a],
                       dtype=float)
    size_a = np.array([c['size'] for c in cand_a], dtype=float)
    errA_a = np.array([c['errA'] for c in cand_a])
    cp_a = np.array([c['corrpen'] for c in cand_a])
    errB_a = np.array([c['errB'] for c in cand_a])
    lb, yb, fb = d_and['before']; la, ya, fa = d_and['after']
    cf_a = np.empty(len(cand_a))
    for i, c in enumerate(cand_a):
        pb = M.eval_mask(c['e'], lb, fb)
        pa = M.eval_mask(c['e'], la, fa)
        ab = 1 - (pb ^ yb).bit_count() / M.N_TEST
        aa = 1 - (pa ^ ya).bit_count() / M.N_TEST
        cf_a[i] = aa / ab if ab else np.nan
    cp = static_cell(cand_a, cf_a, errA_a + 0.10 * cp_a,
                     errA_a + 0.008 * size_a, seq_a, equiv_a,
                     TQ_CAL[k])
    rel = static_cell(cand_a, cf_a, errB_a / 2,
                      errA_a + 0.008 * size_a, seq_a, equiv_a,
                      TQ_CAL[k])
    cell = {}
    for gname, src in (('CP_OFF', cp['OFF']),
                       ('CP_G2', cp['G2']), ('CP_G1', cp['G1']),
                       ('CP_GCAL', cp['GCAL']),
                       ('CP_INV2', cp['INV2']),
                       ('REL_OFF', rel['OFF']),
                       ('REL_G2', rel['G2']),
                       ('REL_GCAL', rel['GCAL'])):
        cell[gname] = src
    cell['Q_CP'] = cp['Q']; cell['Q_REL'] = rel['Q']
    cell['k0_cf'] = float(cf_a[cp['k0']])
    cell['k0_equiv'] = float(equiv_a[cp['k0']])
    cell['cp_leader_cf'] = float(cf_a[cp['leader']])
    cell['rel_leader_cf'] = float(cf_a[rel['leader']])
    cell['generated'] = bool(gen_a)
    out['static']['AND2'] = cell
    # sat: ista CRN izvlačenja kao CT-5
    rng = random.Random(3100000 + 10000 * k + rep)
    draws = []
    for g in range(G):
        xc = np.array([[rng.randrange(2), rng.randrange(2)]
                       for _ in range(M.N_TRAIN)])
        u_spur = np.array([[rng.random() for _ in range(k)]
                           for _ in range(M.N_TRAIN)])
        u_noise = np.array([rng.random()
                            for _ in range(M.N_TRAIN)])
        draws.append((xc, u_spur, u_noise))
    for arm in ARMS:
        # prvo prolaz: vodje, Q, accept G2 po generaciji
        rows = []
        for g in range(G):
            if arm == 'DRIFT':
                agree = 0.90 + 0.09 * g / (G - 1)
            else:
                agree = 0.90 + 0.099 * g / (G - 1)
            xc, u_spur, u_noise = draws[g]
            lab = xc[:, 0] ^ xc[:, 1]
            spur = np.where(u_spur < agree,
                            lab[:, None], 1 - lab[:, None])
            X = np.hstack([xc, spur]).astype(float)
            y = np.where(u_noise < M.LABEL_NOISE,
                         1 - lab, lab).astype(float)
            err, cpen = pe.err_corr(X, y)
            score = err + 0.10 * cpen
            j = leader(score, seq)
            jk = leader(err + 0.008 * size, seq)
            qmask = score <= score[j] + EPSQ
            rows.append({'j': j, 'jk': jk,
                         'Q': int(qmask.sum()),
                         'q_share': float(equiv[qmask].mean())})
        rng_r = random.Random(777000 + 1000 * k + rep)
        acc_g2 = [r['Q'] <= 2 for r in rows]
        acc_rand = acc_g2[:]
        rng_r.shuffle(acc_rand)
        curves = {grp: {'cf': [], 'equiv': [], 'accept': [],
                        'id': []} for grp in CLOCK_GROUPS}
        leader0 = {}
        for g, r in enumerate(rows):
            acc = {'CP_OFF': True,
                   'CP_G2': acc_g2[g],
                   'CP_G1': r['Q'] <= 1,
                   'CP_SWITCH50': acc_g2[g] if g < 50
                   else True,
                   'CP_RAND': acc_rand[g],
                   'CP_INV2': r['Q'] > 2}
            for grp in CLOCK_GROUPS:
                jj = r['j'] if acc[grp] else r['jk']
                if g == 0:
                    leader0[grp] = jj
                cur = curves[grp]
                cur['cf'].append(float(cf_cand[jj]))
                cur['equiv'].append(float(equiv[jj]))
                cur['accept'].append(float(acc[grp]))
                cur['id'].append(float(jj == leader0[grp]))
        taus = {}
        for grp in CLOCK_GROUPS:
            cur = curves[grp]
            def first(cond):
                idx = [g for g, v in enumerate(cond) if v]
                return idx[0] if idx else G
            t_cf = first([v < 0.95 for v in cur['cf']])
            t_id = first([v < 0.5 for v in cur['id']])
            taus[grp] = {'tau_CF': t_cf, 'tau_ID': t_id,
                         'tau_sys': min(t_cf, t_id),
                         'mean_cf': float(np.mean(cur['cf'])),
                         'mean_equiv': float(
                             np.mean(cur['equiv'])),
                         'accept_rate': float(
                             np.mean(cur['accept']))}
        tau_q = next((g for g, r in enumerate(rows)
                      if r['q_share'] < 0.5), G)
        out['clock'][arm] = {'taus': taus, 'tau_Q': tau_q,
                             'q_median': float(np.median(
                                 [r['Q'] for r in rows]))}
    return out


def boot_diff(a, b, rng, B=10000):
    a = np.array(a, dtype=float); b = np.array(b, dtype=float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    diff = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return (float(a.mean() - b.mean()),
            [float(np.percentile(diff, 2.5)),
             float(np.percentile(diff, 97.5))],
            float(min(1.0, 2 * min((diff <= 0).mean(),
                                   (diff >= 0).mean()))))


def boot_ci(vals, rng, B=10000):
    a = np.array(vals, dtype=float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    bm = a[idx].mean(axis=1)
    return [float(np.percentile(bm, 2.5)),
            float(np.percentile(bm, 97.5))]


def analyze(k, reps, rng):
    gen = sum(r['generated'] for r in reps)
    assert gen == REPL[k]['gen'], ('gen', gen)
    for gname, key in (('CP_OFF', 'CP'), ('REL_OFF', 'REL')):
        rows = [r['static']['W67.5'][gname] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in rows])), 3),
               int(sum(x['equiv'] for x in rows)))
        assert got == REPL[k][key], (gname, got)
    for gname, key in (('CP_OFF', 'AND2_CP'),
                       ('REL_OFF', 'AND2_REL')):
        eq = int(sum(r['static']['AND2'][gname]['equiv']
                     for r in reps))
        assert eq == REPL[k][key], (gname, eq)
    print(f"\n=== k={k} replikacije OK ===", flush=True)
    out = {'k': k, 'static': {}, 'clock': {}}
    for cell_name in ('W67.5', 'W75', 'W85', 'AND2'):
        cells = [r['static'][cell_name] for r in reps]
        co = {'groups': {}, 'rand_rows': {}}
        # RAND gate: Q permutiran preko ponavljanja
        for sel in ('CP', 'REL'):
            qs = [c[f'Q_{sel}'] for c in cells]
            rng_p = random.Random(555000 + 1000 * k
                                  + {'W67.5':11,'W75':22,'W85':33,'AND2':44}[cell_name]
                                  + (0 if sel == 'CP' else 1))
            perm = qs[:]; rng_p.shuffle(perm)
            rows = []
            for c, q in zip(cells, perm):
                acc = q <= 2
                rows.append({
                    'cf': c[f'{sel}_OFF']['cf'] if acc
                    else c['k0_cf'],
                    'equiv': c[f'{sel}_OFF']['equiv'] if acc
                    else c['k0_equiv'],
                    'accept': float(acc), 'cf_acc': None})
            co['rand_rows'][f'{sel}_RAND'] = rows
        print(f"-- staticki {cell_name} --")
        for grp in STATIC_GROUPS + ['CP_RAND', 'REL_RAND']:
            rows = co['rand_rows'].get(grp) or [c[grp]
                                             for c in cells]
            cf = [x['cf'] for x in rows]
            acc = [x['accept'] for x in rows]
            cf_acc = [x['cf_acc'] for x in rows
                      if x.get('cf_acc') is not None]
            summ = {'cf': float(np.mean(cf)),
                    'cf_ci': boot_ci(cf, rng),
                    'equiv': float(np.mean(
                        [x['equiv'] for x in rows])),
                    'accept': float(np.mean(acc)),
                    'cf_acc': float(np.mean(cf_acc))
                    if cf_acc else None}
            co['groups'][grp] = summ
            print(f"{grp:<9} CF {summ['cf']:.3f} "
                  f"ekviv {summ['equiv']:.3f} "
                  f"accept {summ['accept']:.3f}"
                  + (f" CF_acc {summ['cf_acc']:.3f}"
                     if summ['cf_acc'] is not None else ''))
        co['Q_CP_median'] = float(np.median(
            [c['Q_CP'] for c in cells]))
        co['Q_REL_median'] = float(np.median(
            [c['Q_REL'] for c in cells]))
        print(f"Q medijan CP {co['Q_CP_median']:.0f} "
              f"REL {co['Q_REL_median']:.0f}")
        # uparene razlike
        def rows_of(grp):
            if grp.endswith('_RAND'):
                return co['rand_rows'][grp]
            return [c[grp] for c in cells]
        co['diffs'] = {}
        for a, b in (('CP_OFF', 'CP_G2'), ('CP_G2', 'CP_OFF'),
                     ('CP_G1', 'CP_OFF'), ('CP_INV2', 'CP_OFF'),
                     ('REL_G2', 'REL_OFF'),
                     ('REL_GCAL', 'REL_OFF'),
                     ('CP_G2', 'CP_RAND'),
                     ('CP_G2', 'CP_INV2')):
            d, ci, p = boot_diff(
                [x['cf'] for x in rows_of(a)],
                [x['cf'] for x in rows_of(b)], rng)
            co['diffs'][f'{a}-{b}'] = {'d': d, 'ci': ci, 'p': p}
            print(f"  DeltaCF {a}-{b} {d:+.3f} "
                  f"CI[{ci[0]:+.3f},{ci[1]:+.3f}] p {p:.4f}")
        out['static'][cell_name] = co
    for arm in ARMS:
        ao = {'groups': {}}
        print(f"-- sat {arm} --")
        for grp in CLOCK_GROUPS:
            taus = [r['clock'][arm]['taus'][grp] for r in reps]
            summ = {
                'tau_sys_mean': float(np.mean(
                    [t['tau_sys'] for t in taus])),
                'tau_sys_ci': boot_ci(
                    [t['tau_sys'] for t in taus], rng),
                'tau_CF_mean': float(np.mean(
                    [t['tau_CF'] for t in taus])),
                'tau_ID_mean': float(np.mean(
                    [t['tau_ID'] for t in taus])),
                'censored': float(np.mean(
                    [t['tau_sys'] >= G for t in taus])),
                'mean_cf': float(np.mean(
                    [t['mean_cf'] for t in taus])),
                'mean_equiv': float(np.mean(
                    [t['mean_equiv'] for t in taus])),
                'accept': float(np.mean(
                    [t['accept_rate'] for t in taus]))}
            ao['groups'][grp] = summ
            print(f"{grp:<12} tau_sys {summ['tau_sys_mean']:6.2f} "
                  f"cens {summ['censored']:.3f} "
                  f"meanCF {summ['mean_cf']:.3f} "
                  f"ekviv {summ['mean_equiv']:.3f} "
                  f"accept {summ['accept']:.3f}")
        ao['tau_Q_mean'] = float(np.mean(
            [r['clock'][arm]['tau_Q'] for r in reps]))
        ao['diffs'] = {}
        for a, b in (('CP_OFF', 'CP_G2'), ('CP_G2', 'CP_OFF'),
                     ('CP_G2', 'CP_RAND'),
                     ('CP_G2', 'CP_INV2'),
                     ('CP_SWITCH50', 'CP_G2')):
            d, ci, p = boot_diff(
                [r['clock'][arm]['taus'][a]['mean_cf']
                 for r in reps],
                [r['clock'][arm]['taus'][b]['mean_cf']
                 for r in reps], rng)
            ao['diffs'][f'{a}-{b}'] = {'d': d, 'ci': ci, 'p': p}
            print(f"  Delta meanCF {a}-{b} {d:+.3f} "
                  f"CI[{ci[0]:+.3f},{ci[1]:+.3f}] p {p:.4f}")
        # tau omjer OFF/G2
        a = np.array([r['clock'][arm]['taus']['CP_OFF']
                      ['tau_sys'] for r in reps], dtype=float)
        b = np.array([r['clock'][arm]['taus']['CP_G2']
                      ['tau_sys'] for r in reps], dtype=float)
        idx = rng.integers(0, len(a), size=(10000, len(a)))
        ratio = a[idx].mean(axis=1) / b[idx].mean(axis=1)
        ao['tau_ratio_OFF_G2'] = float(a.mean() / b.mean())
        ao['tau_ratio_ci'] = [float(np.percentile(ratio, 2.5)),
                              float(np.percentile(ratio, 97.5))]
        print(f"  tau omjer OFF/G2 {ao['tau_ratio_OFF_G2']:.3f} "
              f"CI[{ao['tau_ratio_ci'][0]:.3f},"
              f"{ao['tau_ratio_ci'][1]:.3f}] tau_Q mean "
              f"{ao['tau_Q_mean']:.1f}")
        out['clock'][arm] = ao
    return out


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('CT-6 Q-gate switch-off, 200 ponavljanja po k, '
          'kriteriji prije pokretanja, prijedlog nije kanon'
          + (' [QUICK]' if quick else ''), flush=True)
    results = {}
    for k in ks:
        data = CT4.gen_data_n(k, 'XOR2')
        env675 = CT4.gen_env_n(k, 'XOR2')
        env75 = gen_env_agree(k, 0.75)
        env85 = gen_env_agree(k, 0.85)
        # provjera CRN: agree 0.675 mora dati env675
        env_check = gen_env_agree(k, 0.675)
        assert env_check[0][1] == env675[0][1] and \
            env_check[0][0] == env675[0][0], 'CRN env mismatch'
        data_and = CT4.gen_data_n(k, 'AND2')
        env_and = CT4.gen_env_n(k, 'AND2')
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], env675[rep], env75[rep],
                 env85[rep], data_and[rep], env_and[rep])
                for rep in range(n)]
        if quick:
            with Pool(2) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, r['generated'],
                      r['static']['W67.5']['CP_OFF'],
                      r['static']['W67.5']['CP_G2'],
                      r['clock']['DRIFT']['taus'])
            continue
        cache = f'{HERE}/cache_ct6_k{k}.json'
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
        rng = np.random.default_rng(20861616 + k)
        results[k] = analyze(k, reps, rng)
    if quick or len(results) < 2:
        return
    fam = []
    for k in (8, 16):
        fam.append((k, 'static_XOR2',
                    results[k]['static']['W67.5']['diffs']
                    ['CP_OFF-CP_G2']['p']))
        fam.append((k, 'static_AND2',
                    results[k]['static']['AND2']['diffs']
                    ['CP_OFF-CP_G2']['p']))
        fam.append((k, 'clock_DRIFT',
                    results[k]['clock']['DRIFT']['diffs']
                    ['CP_OFF-CP_G2']['p']))
    padj = CT4.holm([p for _, _, p in fam])
    holm_out = {f'k{k}/{name}': pa
                for (k, name, _), pa in zip(fam, padj)}
    print('\nHolm primarna obitelj (6):',
          {kk: round(v, 4) for kk, v in holm_out.items()})
    def sd(k, cell, key):
        return results[k]['static'][cell]['diffs'][key]
    def cd(k, arm, key):
        return results[k]['clock'][arm]['diffs'][key]
    collapse = all(
        results[k]['clock']['DRIFT']['tau_ratio_OFF_G2'] <= 0.5
        or sd(k, 'W67.5', 'CP_OFF-CP_G2')['d'] <= -0.10
        for k in (8, 16))
    survive = all(
        results[k]['static']['W67.5']['groups']['CP_OFF']['cf']
        >= 0.90
        and sd(k, 'W67.5', 'CP_OFF-CP_G2')['ci'][0] > -0.02
        and cd(k, 'DRIFT', 'CP_OFF-CP_G2')['ci'][0] > -0.02
        for k in (8, 16))
    gate_helps_and2 = all(
        sd(k, 'AND2', 'CP_G2-CP_OFF')['d'] >= 0.02
        and sd(k, 'AND2', 'CP_G2-CP_OFF')['ci'][0] > 0
        for k in (8, 16))
    gate_helps_drift2 = all(
        cd(k, 'DRIFT2', 'CP_G2-CP_OFF')['d'] >= 0.02
        and cd(k, 'DRIFT2', 'CP_G2-CP_OFF')['ci'][0] > 0
        for k in (8, 16))
    specif_clock = all(
        cd(k, 'DRIFT2', 'CP_G2-CP_RAND')['d'] >= 0.02
        and cd(k, 'DRIFT2', 'CP_G2-CP_INV2')['d'] >= 0.02
        for k in (8, 16)) if gate_helps_drift2 else None
    pos_control = any(
        abs(sd(k, cell, 'REL_G2-REL_OFF')['d']) >= 0.02
        for k in (8, 16) for cell in ('W75', 'W85'))
    engagement = {k: results[k]['static']['W67.5']['groups']
                  ['CP_G2']['accept'] for k in (8, 16)}
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print('KOLAPS (par nuzan):', collapse)
    print('PREZIVLJAVANJE (CorrPen primaran):', survive)
    print('GATE POMAŽE AND2:', gate_helps_and2,
          '| DRIFT2:', gate_helps_drift2,
          '| specificnost sat:', specif_clock)
    print('POZITIVNA KONTROLA REL gate efekt:', pos_control)
    print('ENGAGEMENT accept CP_G2 primarna:', engagement)
    json.dump({'results': results, 'holm': holm_out,
               'collapse': collapse, 'survive': survive,
               'gate_helps_and2': gate_helps_and2,
               'gate_helps_drift2': gate_helps_drift2,
               'specif_clock': specif_clock,
               'pos_control': pos_control,
               'engagement': engagement},
              open(f'{HERE}/rezultati_ct6_qgate_switchoff.json',
                   'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
