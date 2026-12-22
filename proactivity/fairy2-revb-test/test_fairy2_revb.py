#!/usr/bin/env python3
"""
FAIRY-2 Rev B FAKTORSKI TEST. STVARNO IZVEDENO, PRIJEDLOG,
NIJE KANON. Kanon REF v0.9.7. AR194 odobren protokol,
kontekst AR192/AR193.

DIZAJN ZAKLJUCAN U KODU PRIJE PUNE IZVEDBE:
200 rep/k FIKSNI, k8 BEAM128/k16 BEAM512, svjezi upareni
seedovi BASE=2026154000, primarne AND2/XOR2/ANDOR4/ORAND4 +
zidne AND3/AND4/MAJ3/ANDOR3, OLD/NEW, beam1x/2x. FULL aparat:
pool top-beam minsz reps, CP errA+0.10cp, Q eps0.02, S1 RA.
Kolaps (interni signal, bez EQ): |Q_CP|>=20. Intervencija
samo na kolapsu; inace svi krakovi = V0 pick.
Generator (odlucuje samo po kolapsu, budzet 40 cistih oznaka
po intervenciji) / izvrsitelj (keep+selektor) / evaluator
(equiv tek nakon pickova) odvojeni u kodu.
FAKTORI 2x3x2=12 + V0:
 A opseg: Q (univerzum=Q_CP) / POOL (cijeli pool).
 B selektor unutar keepa: S1 (proxy RA) / ARGMIN (argmin
   err_fairy, tie seq; neutralni krak: slucajan pick iz
   keepa, bez informacije) / ONE (argmin errA+0.01size).
 C izvor: FAIRY keep={c u univerzumu: err_fairy<=min+0.025}
   (40 cistih oznaka) / NEUTRAL slucajan keep ISTE velicine
   iz istog univerzuma (isti alocirani budzet 40, ne rabi
   oznake; kontrolira filtriranje/velicinu, ne sadrzaj).
 Prazan keep: nemoguc po konstrukciji (min postoji); ako
 nastane, fallback V0 i broji se (STOP-2 provjera).
 Jednakost budzeta/velicine keepa assert po celiji.
PRIMARNI KRAK: POOL/S1 (replikacija V1 dobre vile).
HIJERARHIJA zatvoreni redoslijed H1->H2->H3, prag 0.02:
 H1 stimulacija DS=SEL(POOL,S1,FAIRY)-SEL(POOL,S1,NEUTRAL)
   makro; prolaz DS>0.02 i Holm p<0.05 (obitelj H1: 6
   FAIRY-NEUTRAL kontrasta A x B, Holm; prilagodjeni CI
   razina 1-0.05/6). Sekundarno vs V0.
 H2 obstojnost: slijed beam1, iste istine, isti S1 baseline.
   Faza S: ciklus 8 istina, primarni krak FAIRY vs NEUTRAL
   vs V0; mehanizam trajne promjene = prototip vmask picka
   pri intervenciji (prepisuje se). Faze W1,W2: vila
   UKLONJENA, stanje zamrznuto, pick S1 u Q s bonusom
   0.02*Jaccard(vmask,prototip) na RA vals; kontrola isti
   postupak s neutralnim prototipom. DR=SEL_W2(FAIRY)-
   SEL_W2(NEUTRAL); prolaz donja prilagodjena CI>0.02
   (obitelj H2: W1,W2; Holm, CI razina 1-0.05/2).
 H3 autonomna obnova: novi poremecaj = okolina se okrece
   OLD<->NEW (isti poolovi druge okoline), faze R1,R2 bez
   vile/oznaka; sustav smije autonomno azurirati prototip
   vlastitim pickom na kolapsu (interni signal), kontrola
   identicno. DA=SEL_R(FAIRY)-SEL_R(NEUTRAL) obje tocke;
   prolaz donja prilagodjena CI>0.02 u R1 i R2 (Holm 2).
 R=DR/DS opisno. Obstojnost ucinka != obstojnost
 organizacije; identitet izvan opsega.
Faktorski ucinki (sekundarno): C glavni (FAIRY-NEUTRAL
prosjek A x B), A glavni medju FAIRY, B parovi medju FAIRY,
interakcije A x C, B x C, A x B, A x B x C iz sredina celija.
Joint-rep bootstrap B=10000 (rep jedinica, makro jednake
tezine stratuma k x env x istina). Procjena preciznosti
prije izvedbe iz cachea dobre vile (V1-V0 uparena SD).
STOP-1 curenje (konstrukcija+determinizam), STOP-2 kontrola
(keep velicine/budzet/prazan), STOP-3 neidentificiran
kontrast (prijavljuje se), STOP-4 guardrail stratum
DeltaSEL primarni-V0 >= -0.02 (k x env x grupa x beam,
opazeno + CI), STOP-5 retencijski neuspjeh zaustavlja
pozitivan zakljucak razine. Bez sekvencijalnog povecanja.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct16-revb-pilot')
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct15c-pilot')
import test_ct16_revb_pilot as C16
BASE = 2026154000
C16.BASE = BASE; C16.C15.BASE = BASE
C16.C15.M.BASE = BASE; C16.C15.M.CT13.BASE = BASE
CT10, CT11, CT13, C15 = C16.CT10, C16.CT11, C16.CT13, C16.C15
CT8 = C15.CT8
REPS = 200; B_BOOT = 10000; Q_COLLAPSE = 20; FAIRY_N = 40
DELTA = 0.02; GUARD = -0.02; BONUS = 0.02
PRIMARY, WALL, TRUTHS, ENVS, BEAMS = (C16.PRIMARY, C16.WALL,
                                      C16.TRUTHS, C16.ENVS, C16.BEAMS)
HERE = os.path.dirname(os.path.abspath(__file__))
SCOPES = ['Q', 'POOL']; SELS = ['S1', 'ARGMIN', 'ONE']
SOURCES = ['FAIRY', 'NEUTRAL']
ARMS = [f'{a}_{b}_{c}' for a in SCOPES for b in SELS for c in SOURCES]


def fairy_err(P, cand, clean_y, idx):
    masks = P['masks'][cand]
    words = masks[:, idx // 64]
    bits = ((words >> (idx % 64).astype(np.uint64)) & 1).astype(int)
    return np.abs(bits - clean_y[idx][None, :]).mean(axis=1)


def s1_vals(P, cand, ytr):
    comp = CT8.ra_components(P['masks'][cand], ytr, P['size'][cand],
                             float(P['size'].min()),
                             float(P['size'].max()))
    vals = (0.30 * comp['VErr'] + 0.25 * comp['VTransfer']
            + 0.15 * comp['Vups'] + 0.30 * comp['VConPsi']
            - comp['penalty'])
    veto = comp['VConPsi'] < CT8.VETO_MIN
    return vals, veto


def pick_argmax(vals, seq, veto):
    p = CT8.pick_argmax(vals, seq, veto)
    return p


def eval_cell(k, rep, truth, env, bm, P, ytr, clean_y):
    errA, size, seq, cp = P['errA'], P['size'], P['seq'], P['cp']
    sc = errA + 0.10 * cp
    q = C16.q_of(sc, seq)
    vals_q, veto_q = s1_vals(P, q, ytr)
    p0 = pick_argmax(vals_q, seq[q], veto_q)
    pick0 = int(q[p0]) if p0 is not None else \
        int(q[np.lexsort((seq[q], errA[q]))[0]])
    collapse = float(len(q) >= Q_COLLAPSE)
    rng = np.random.default_rng(
        BASE + rep * 100003 + k * 1009 + bm * 101 +
        TRUTHS.index(truth) * 17 + ENVS.index(env))
    idx = np.sort(rng.choice(len(clean_y), FAIRY_N, replace=False))
    pool = np.arange(len(errA))
    fe_pool = fairy_err(P, pool, clean_y, idx)
    out = {'collapse': collapse, 'Qsize': float(len(q)),
           'pool_n': float(len(pool)), 'empty_keep': 0.0,
           'keep_mismatch': 0.0}
    G, A, _ = C16.metrics(P, pick0, q)
    out['G'] = G; out['A'] = A
    out['V0_SEL'] = float(P['equiv'][pick0])
    picks = {}
    for scope in SCOPES:
        univ = q if scope == 'Q' else pool
        fe = fe_pool[univ]
        keep_f = univ[fe <= fe.min() + 0.025]
        if len(keep_f) == 0:
            out['empty_keep'] = 1.0; keep_f = univ[:1]
        keep_n = np.sort(rng.choice(univ, size=len(keep_f),
                                     replace=False))
        if len(keep_n) != len(keep_f):
            out['keep_mismatch'] = 1.0
        out[f'keep_{scope}'] = float(len(keep_f))
        for source, keep in (('FAIRY', keep_f), ('NEUTRAL', keep_n)):
            # S1
            if scope == 'Q' and source == 'FAIRY':
                pass
            vals, veto = s1_vals(P, keep, ytr)
            p = pick_argmax(vals, seq[keep], veto)
            pick_s1 = int(keep[p]) if p is not None else \
                int(keep[np.lexsort((seq[keep], errA[keep]))[0]])
            # ARGMIN
            if source == 'FAIRY':
                pick_am = int(keep[np.lexsort(
                    (seq[keep], fe_pool[keep]))[0]])
            else:
                pick_am = int(rng.choice(keep))
            # ONE
            pick_one = int(keep[np.lexsort(
                (seq[keep], errA[keep] + 0.01 * size[keep]))[0]])
            for sel, pk in (('S1', pick_s1), ('ARGMIN', pick_am),
                            ('ONE', pick_one)):
                arm = f'{scope}_{sel}_{source}'
                final = pk if collapse else pick0
                picks[arm] = final
                out[arm + '_SEL'] = float(P['equiv'][final])
                out[arm + '_interv'] = collapse
    st = dict(P=P, q=q, vals_q=vals_q, veto_q=veto_q, pick0=pick0,
              collapse=collapse, picks=picks)
    return out, st


def seq_pick(st, prototype):
    P, q = st['P'], st['q']
    if prototype == 0:
        bonus = np.zeros(len(q))
    else:
        inter = C16.pop32(P['vms'][q] & np.uint32(prototype)).astype(float)
        union = C16.pop32(P['vms'][q] | np.uint32(prototype)).astype(float)
        bonus = BONUS * np.where(union > 0,
                                 inter / np.maximum(union, 1), 0)
    p = pick_argmax(st['vals_q'] + bonus, P['seq'][q], st['veto_q'])
    if p is None:
        return int(q[np.lexsort((P['seq'][q], P['errA'][q]))[0]])
    return int(q[p])


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 3, 4)}
    cells = {e: {} for e in ENVS}
    store = {}
    for env in ENVS:
        for truth in TRUTHS:
            nc = CT10.TRUTHS[truth][0]
            d, envB, Xtr, ytr, evals, decoy = CT10.dataset(
                k, truth, env, draws[nc])
            acorr = CT11.acorr_of(d, nc + k)
            TT = np.array(CT10.TT[truth])
            cidx = sum(Xtr[:, v].astype(int) << v for v in range(nc))
            clean_y = TT[cidx].astype(int)
            cell = {}
            for bm in BEAMS:
                beam = CT13.BEAMS[k] * bm
                S = C15.search_mode(d, nc + k, beam, acorr, 0,
                                    expanded=False, nc=nc)
                P = C16.pool_arrays(k, truth, d, acorr, beam, S)
                out, st = eval_cell(k, rep, truth, env, bm, P, ytr,
                                    clean_y)
                for f, val in out.items():
                    cell[f'b{bm}_{f}'] = val
                if bm == 1:
                    store[(env, truth)] = st
            cells[env][truth] = cell
    # slijed: S stimulacija, W1/W2 uklanjanje, R1/R2 poremecaj
    # (okolina okrenuta) + autonomna obnova. Primarni krak.
    for env in ENVS:
        other = 'NEW' if env == 'OLD' else 'OLD'
        for arm, src in (('SEQ_FAIRY', 'POOL_S1_FAIRY'),
                         ('SEQ_NEUTRAL', 'POOL_S1_NEUTRAL'),
                         ('SEQ_V0', None)):
            prototype = np.uint32(0)
            phases = [('S', env, 'stim'), ('W1', env, 'frozen'),
                      ('W2', env, 'frozen'), ('R1', other, 'auto'),
                      ('R2', other, 'auto')]
            for phase, penv, mode in phases:
                for truth in TRUTHS:
                    st = store[(penv, truth)]; P = st['P']
                    interv = 0.0
                    if mode == 'stim' and src is not None \
                            and st['collapse']:
                        pick = st['picks'][src]
                        prototype = np.uint32(P['vms'][pick])
                        interv = 1.0
                    else:
                        pick = seq_pick(st, prototype)
                        if mode == 'auto' and src is not None \
                                and st['collapse']:
                            prototype = np.uint32(P['vms'][pick])
                    pre = f'seq_{arm}_{phase}_'
                    cells[env][truth][pre + 'SEL'] = \
                        float(P['equiv'][pick])
                    cells[env][truth][pre + 'interv'] = interv
    return {'k': k, 'rep': rep, 'cells': cells}


def precision_estimate():
    """Iz cachea dobre vile: uparena SD V1-V0 makro po repu."""
    try:
        diffs = []
        for k in (8, 16):
            reps = json.load(open(
                '/home/hatch/workspace/proactivity/'
                f'dobra-vila-test/cache_k{k}.json'))
            for r in reps:
                vals = []
                for e in ENVS:
                    for t in TRUTHS:
                        c = r['cells'][e][t]
                        for bm in BEAMS:
                            vals.append(c[f'b{bm}_V1_SEL'] -
                                        c[f'b{bm}_V0_SEL'])
                diffs.append(np.mean(vals))
        sd = float(np.std(diffs, ddof=1))
        return {'paired_sd_macro': sd,
                'expected_ci95_halfwidth_200rep_k':
                float(1.96 * sd / np.sqrt(400)),
                'source': 'dobra-vila cache V1-V0'}
    except Exception as ex:
        return {'error': str(ex)}


def main():
    quick = '--quick' in sys.argv
    reps_n = 2 if quick else REPS
    B = 500 if quick else B_BOOT
    print('FAIRY-2 Rev B stvarno prijedlog nije kanon' +
          (' [QUICK]' if quick else ''), flush=True)
    prec = precision_estimate()
    print('preciznost procjena', prec, flush=True)
    reps_by_k = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'; reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache)); print(f'k={k} cache {len(reps)}')
        done = {r['rep'] for r in reps}
        todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '4')),
                      maxtasksperchild=5) as p:
                step = 2 if quick else 10
                for s in range(0, len(todo), step):
                    reps.extend(p.map(run_rep,
                                      [(k, r) for r in todo[s:s + step]]))
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(reps, open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps_by_k[k] = [r for r in reps if r['rep'] < reps_n]
    det = run_rep((8, 0))
    det_ok = det['cells'] == reps_by_k[8][0]['cells']
    print('determinism', det_ok, flush=True)
    keys = [(k, e, t) for k in (8, 16) for e in ENVS for t in TRUTHS]
    fields = sorted({f for t in TRUTHS
                     for f in reps_by_k[8][0]['cells']['OLD'][t]})
    F = {f: np.array([[r['cells'][e][t].get(f, np.nan)
                       for r in reps_by_k[k]]
                      for (k, e, t) in keys], float) for f in fields}
    rng = np.random.default_rng(BASE + 888000)
    counts = {}
    for k in (8, 16):
        idx = rng.integers(0, reps_n, size=(B, reps_n))
        c = np.zeros((B, reps_n))
        for b in range(B):
            c[b] = np.bincount(idx[b], minlength=reps_n)
        counts[k] = c / reps_n
    k_of = np.array([x[0] for x in keys])
    boot = {}
    for f in fields:
        bm_ = np.empty((len(keys), B))
        for k in (8, 16):
            rows = np.where(k_of == k)[0]
            bm_[rows] = F[f][rows] @ counts[k].T
        boot[f] = bm_

    def lin(combo, rows):
        """combo: list (coef, field). Makro jednake tezine."""
        est = sum(co * F[f][rows].mean() for co, f in combo) / \
            sum(abs(co) for co, f in combo) * len(combo) / len(combo)
        # coefi su vec normalizirani u pozivu; est = sum co*mean
        est = sum(co * F[f][rows].mean() for co, f in combo)
        boots = sum(co * boot[f][rows].mean(axis=0)
                    for co, f in combo)
        return float(est), boots

    def ci(boots, level=0.95):
        a = (1 - level) / 2
        return [float(np.percentile(boots, 100 * a)),
                float(np.percentile(boots, 100 * (1 - a)))]

    def contrast(combo, rows, adj_m=1):
        est, boots = lin(combo, rows)
        p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
        return {'delta': est, 'ci95': ci(boots),
                'ci_adj': ci(boots, 1 - 0.05 / adj_m),
                'p_diff': float(max(p, 1.0 / B))}

    def arm_combo(arm, coef=1.0):
        return [(coef / len(BEAMS), f'b{bm}_{arm}_SEL')
                for bm in BEAMS]

    def diff_combo(a, b):
        return arm_combo(a, 1.0) + arm_combo(b, -1.0)

    allrows = list(range(len(keys)))
    res = {'design': {'reps_per_k': reps_n, 'base': BASE,
                      'B_boot': B, 'q_collapse': Q_COLLAPSE,
                      'fairy_labels': FAIRY_N,
                      'determinism': bool(det_ok),
                      'precision_estimate': prec}}
    # tablica krakova
    table = {}
    for bm in BEAMS:
        for arm in ['V0'] + ARMS:
            est, _ = lin([(1.0, f'b{bm}_{arm}_SEL')], allrows)
            table[f'b{bm}_{arm}'] = est
        for f in ('G', 'A', 'collapse', 'Qsize', 'keep_Q',
                  'keep_POOL', 'empty_keep', 'keep_mismatch'):
            est, _ = lin([(1.0, f'b{bm}_{f}')], allrows)
            table[f'b{bm}_{f}'] = est
        print(f"b{bm} G={table[f'b{bm}_G']:.4f} "
              f"collapse={table[f'b{bm}_collapse']:.4f} "
              f"V0={table[f'b{bm}_V0']:.4f} " +
              ' '.join(f"{a}={table[f'b{bm}_{a}']:.4f}"
                       for a in ARMS), flush=True)
    res['table'] = table
    # H1 obitelj: 6 FAIRY-NEUTRAL
    h1 = {}
    for a in SCOPES:
        for b in SELS:
            h1[f'{a}_{b}'] = contrast(
                diff_combo(f'{a}_{b}_FAIRY', f'{a}_{b}_NEUTRAL'),
                allrows, adj_m=6)
    adj = C16.holm(np.array([h1[f'{a}_{b}']['p_diff']
                              for a in SCOPES for b in SELS]))
    for (a, b), p in zip([(a, b) for a in SCOPES for b in SELS], adj):
        h1[f'{a}_{b}']['holm_p'] = float(p)
        c = h1[f'{a}_{b}']
        print(f"H1 {a}_{b} DS={c['delta']:+.4f} "
              f"CI95[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] "
              f"CIadj[{c['ci_adj'][0]:+.4f},{c['ci_adj'][1]:+.4f}] "
              f"Holm={p:.4f}", flush=True)
    res['H1'] = h1
    prim = h1['POOL_S1']
    h1_pass = bool(prim['delta'] > DELTA and prim['holm_p'] < 0.05)
    # sekundarno primarni vs V0 + guardrail
    prim_v0 = contrast(diff_combo('POOL_S1_FAIRY', 'V0'), allrows)
    res['primary_vs_V0'] = prim_v0
    print(f"primarni-V0 {prim_v0['delta']:+.4f} "
          f"CI[{prim_v0['ci95'][0]:+.4f},{prim_v0['ci95'][1]:+.4f}]",
          flush=True)
    guard = {}
    for k in (8, 16):
        for e in ENVS:
            for gname, truths in (('primary', PRIMARY),
                                  ('wall', WALL)):
                for bm in BEAMS:
                    rows = [i for i, x in enumerate(keys)
                            if x[0] == k and x[1] == e
                            and x[2] in truths]
                    guard[f'k{k}_{e}_{gname}_b{bm}'] = contrast(
                        [(1.0, f'b{bm}_POOL_S1_FAIRY_SEL'),
                         (-1.0, f'b{bm}_V0_SEL')], rows)
    res['guardrail_primary_vs_V0'] = guard
    guard_min = min(guard.values(), key=lambda c: c['delta'])
    guard_viol = {n: c for n, c in guard.items()
                  if c['delta'] < GUARD}
    guard_confirmed = {n: c for n, c in guard.items()
                       if c['ci95'][1] < GUARD}
    print(f"guardrail min {guard_min['delta']:+.4f} "
          f"violations {len(guard_viol)}/32 "
          f"confirmed {len(guard_confirmed)}", flush=True)
    for n, c in sorted(guard.items(), key=lambda x: x[1]['delta']):
        print(f" guard {n} {c['delta']:+.4f} "
              f"CI[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]",
              flush=True)
    # faktorski ucinki
    def mean_combo(arms, coef):
        combo = []
        for arm in arms:
            combo += arm_combo(arm, coef / len(arms))
        return combo
    fairy = [a for a in ARMS if a.endswith('FAIRY')]
    neutral = [a for a in ARMS if a.endswith('NEUTRAL')]
    fact = {}
    fact['C_main_fairy-neutral'] = contrast(
        mean_combo(fairy, 1) + mean_combo(neutral, -1), allrows)
    fact['A_main_pool-q_fairy'] = contrast(
        mean_combo([a for a in fairy if a.startswith('POOL')], 1) +
        mean_combo([a for a in fairy if a.startswith('Q')], -1),
        allrows)
    for b1, b2 in (('S1', 'ARGMIN'), ('S1', 'ONE'),
                   ('ARGMIN', 'ONE')):
        fact[f'B_{b1}-{b2}_fairy'] = contrast(
            mean_combo([a for a in fairy if f'_{b1}_' in a], 1) +
            mean_combo([a for a in fairy if f'_{b2}_' in a], -1),
            allrows)
    # A x C: (POOL F-N) - (Q F-N) prosjek B
    combo = []
    for b in SELS:
        combo += arm_combo(f'POOL_{b}_FAIRY', 1 / 3)
        combo += arm_combo(f'POOL_{b}_NEUTRAL', -1 / 3)
        combo += arm_combo(f'Q_{b}_FAIRY', -1 / 3)
        combo += arm_combo(f'Q_{b}_NEUTRAL', 1 / 3)
    fact['AxC'] = contrast(combo, allrows)
    # B x C za S1 vs ONE i S1 vs ARGMIN
    for b1, b2 in (('S1', 'ONE'), ('S1', 'ARGMIN')):
        combo = []
        for a in SCOPES:
            combo += arm_combo(f'{a}_{b1}_FAIRY', 1 / 2)
            combo += arm_combo(f'{a}_{b1}_NEUTRAL', -1 / 2)
            combo += arm_combo(f'{a}_{b2}_FAIRY', -1 / 2)
            combo += arm_combo(f'{a}_{b2}_NEUTRAL', 1 / 2)
        fact[f'BxC_{b1}-{b2}'] = contrast(combo, allrows)
    # A x B (S1 vs ONE, fairy) i trostruka A x B x C (S1-ONE)
    combo = (arm_combo('POOL_S1_FAIRY', 1) +
             arm_combo('POOL_ONE_FAIRY', -1) +
             arm_combo('Q_S1_FAIRY', -1) +
             arm_combo('Q_ONE_FAIRY', 1))
    fact['AxB_S1-ONE_fairy'] = contrast(combo, allrows)
    combo = []
    for a, sa in (('POOL', 1), ('Q', -1)):
        for b, sb in (('S1', 1), ('ONE', -1)):
            combo += arm_combo(f'{a}_{b}_FAIRY', sa * sb)
            combo += arm_combo(f'{a}_{b}_NEUTRAL', -sa * sb)
    fact['AxBxC_S1-ONE'] = contrast(combo, allrows)
    for n, c in fact.items():
        print(f"fakt {n} {c['delta']:+.4f} "
              f"CI[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]",
              flush=True)
    res['factorial'] = fact
    # robustnost primarnog DS
    robust = {}
    for gname, rows in (
            ('OLD', [i for i, x in enumerate(keys) if x[1] == 'OLD']),
            ('NEW', [i for i, x in enumerate(keys) if x[1] == 'NEW']),
            ('primary', [i for i, x in enumerate(keys)
                         if x[2] in PRIMARY]),
            ('wall', [i for i, x in enumerate(keys) if x[2] in WALL]),
            ('k8', [i for i, x in enumerate(keys) if x[0] == 8]),
            ('k16', [i for i, x in enumerate(keys) if x[0] == 16])):
        robust[gname] = contrast(
            diff_combo('POOL_S1_FAIRY', 'POOL_S1_NEUTRAL'), rows)
        c = robust[gname]
        print(f"DS {gname} {c['delta']:+.4f} "
              f"CI[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]",
              flush=True)
    res['robustness_DS'] = robust
    # slijed H2/H3
    seq = {}
    for arm in ('SEQ_FAIRY', 'SEQ_NEUTRAL', 'SEQ_V0'):
        for phase in ('S', 'W1', 'W2', 'R1', 'R2'):
            est, boots = lin([(1.0, f'seq_{arm}_{phase}_SEL')],
                             allrows)
            seq[f'{arm}_{phase}'] = {'SEL': est, 'ci95': ci(boots)}
    for phase in ('S', 'W1', 'W2', 'R1', 'R2'):
        seq[f'FAIRY-NEUTRAL_{phase}'] = contrast(
            [(1.0, f'seq_SEQ_FAIRY_{phase}_SEL'),
             (-1.0, f'seq_SEQ_NEUTRAL_{phase}_SEL')],
            allrows, adj_m=2)
        seq[f'FAIRY-V0_{phase}'] = contrast(
            [(1.0, f'seq_SEQ_FAIRY_{phase}_SEL'),
             (-1.0, f'seq_SEQ_V0_{phase}_SEL')], allrows)
        c = seq[f'FAIRY-NEUTRAL_{phase}']
        print(f"seq {phase} F-N {c['delta']:+.4f} "
              f"CI95[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] "
              f"CIadj[{c['ci_adj'][0]:+.4f},{c['ci_adj'][1]:+.4f}]",
              flush=True)
    print('SEQ SEL', {n: round(v['SEL'], 4) for n, v in seq.items()
                      if 'SEL' in v}, flush=True)
    # Holm unutar H2 (W1,W2) i H3 (R1,R2)
    for fam_name, phases in (('H2', ('W1', 'W2')),
                             ('H3', ('R1', 'R2'))):
        adj = C16.holm(np.array(
            [seq[f'FAIRY-NEUTRAL_{p}']['p_diff'] for p in phases]))
        for p, hp in zip(phases, adj):
            seq[f'FAIRY-NEUTRAL_{p}']['holm_p'] = float(hp)
    res['sequence'] = seq
    h2_pass = bool(seq['FAIRY-NEUTRAL_W2']['ci_adj'][0] > DELTA)
    h3_pass = bool(seq['FAIRY-NEUTRAL_R1']['ci_adj'][0] > DELTA
                   and seq['FAIRY-NEUTRAL_R2']['ci_adj'][0] > DELTA)
    # zatvoreni redoslijed
    if not det_ok:
        verdict = 'STOP1_INVALID_DETERMINISM'
    elif table['b1_empty_keep'] > 0 or table['b2_empty_keep'] > 0 \
            or table['b1_keep_mismatch'] > 0 \
            or table['b2_keep_mismatch'] > 0:
        verdict = 'STOP2_CONTROL_FAIL'
    elif not h1_pass:
        verdict = 'H1_FAIL_NO_STIMULATION_BENEFIT'
    elif not h2_pass:
        verdict = 'H1_PASS_H2_FAIL_NO_PERSISTENCE_STOP5'
    elif not h3_pass:
        verdict = 'H1_H2_PASS_H3_FAIL_NO_AUTONOMOUS_RENEWAL_STOP5'
    else:
        verdict = 'H1_H2_H3_PASS'
    res['hierarchy'] = {'H1_pass': h1_pass, 'H2_pass': h2_pass,
                        'H3_pass': h3_pass,
                        'DS': prim['delta'],
                        'DR_W2': seq['FAIRY-NEUTRAL_W2']['delta'],
                        'R_descriptive': float(
                            seq['FAIRY-NEUTRAL_W2']['delta'] /
                            prim['delta']) if prim['delta'] > 0.02
                        else None,
                        'guardrail_violations': len(guard_viol),
                        'guardrail_confirmed': len(guard_confirmed),
                        'guardrail_min': guard_min['delta']}
    res['verdict'] = verdict
    print('HIJERARHIJA', res['hierarchy'], flush=True)
    print('PRESUDA', verdict, flush=True)
    if not quick:
        json.dump(res, open(f'{HERE}/rezultati_fairy2_revb.json', 'w'),
                  indent=1)
    return res


if __name__ == '__main__':
    main()
