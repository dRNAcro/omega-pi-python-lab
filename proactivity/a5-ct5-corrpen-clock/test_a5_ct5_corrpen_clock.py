#!/usr/bin/env python3
"""
CT-5 CorrPen ablacija + organizacijski sat - STVARNO,
PRIJEDLOG, nije kanon. 2026-12-16. Copilot AR136:
ne samo "treba li CorrPen" nego "koliko se promijeni
organizacijsko vrijeme zivota jezgre kad CorrPen nestane".

OPERACIONALIZACIJA ZAKLJUCANA PRIJE POKRETANJA:
 Aparat isti kao CT-2/CT-4: istina XOR2, 200 ponavljanja
 po k, k=8 BEAM=128 / k=16 BEAM=512, CORR=4, W67.5,
 beam pool min-size reprezentanti, ista data/CRN kao CT-4
 (seedovi 20261224/20261226); nije svjeza potvrda.
 Grupe (selektor errA + lam*corrpen na istom poolu):
  S0  lam=+0.10 (puni X7_CORRPEN)
  A1  lam=0     (CorrPen uklonjen = ERRA_ONLY)
  A2  lam=+0.10, corrpen permutiran medju kandidatima
      (fiksna permutacija po rep, deterministicki RNG)
  A3  lam=-0.10 (CorrPen invertiran)
  A4  lam=+0.20 (CorrPen pojacan 2x)
  REL_B sekundarna referenca (argmin errB/2, staticki
      vodja, ne ulazi u sat jer ne cita train uzorak).
 ORGANIZACIJSKI SAT: aparat nema internu dinamiku, pa je
 generacija = svjezi train uzorak (n=160, label noise
 0.05) na kojem se errA i corrpen ponovno racunaju za
 fiksni pool kandidata i vodja se ponovno bira. Dvije
 ruke, isti CRN (ista izvlacenja, samo prag agree):
  DRIFT: spur agree a(g)=0.90+0.09*g/(G-1), g=0..G-1,
         G=T_obs=100 (0.90 -> 0.99, mamci jacaju)
  STAT:  a(g)=0.90 konstantno (kontrola: koliko tau
         trosi samo resampling sum bez drifta)
 Primarna ruka DRIFT; STAT je kontrola, ne presuda.
 Po generaciji/grupe: CF (fiksni before/after izvorne
 rep), ekviv vodje, AUC(-score -> ekviv medju
 kandidatima), Q = eps-kvorum (eps=0.02 oko min scorea):
 udio ekvivalentnih u kvorumu i velicina kvoruma,
 ID = vodja je isti izraz kao vlastiti vodja u g=0.
 TAU po rep/grupe (prva generacija, cenzurirano na G):
  tau_CF  CF < 0.95
  tau_AUC AUC < 0.9*AUC(g=0)
  tau_Q   udio ekviv u eps-kvorumu < 0.5
  tau_ID  vodja != vodja(g=0)
  tau_core = min(tau_CF, tau_AUC, tau_Q, tau_ID)
 tau=0 moguc (vodja vec u g=0 ispod praga) i prijavljuje
 se; tau=G znaci prezivio cijeli prozor (cenzurirano).
 Sazetak: restricted mean tau (cenzura G), medijan,
 udio cenzuriranih, survival na kraju, krivulje sredina
 po generaciji. Q_tau(A)=mean_tau(A)/mean_tau(S0)
 upareni bootstrap CI95/p (10000), Holm obitelj
 A1..A4 x 2 k = 8 (DRIFT tau_core). R_tau=T_obs/mean_tau.
 Sekundarno: tau_core i Q_tau uvjetno na pool_equiv
 (generacijski promasaji daju tau=0 svim grupama).
 ECE/SP/DQR ne racunaju se: ECE nema kalibrirani model
 u ovom aparatu, DQR/RQ pripadaju Q-gate aparatu;
 prijavljeno kao odstupanje od Copilotove liste.
KRITERIJI PRIJE POKRETANJA:
 Replikacija tocna ili stani (staticki izvorni scoreovi):
  generated 196/197; S0 CF/ekviv 0.990/196 i 0.994/197;
  A1 (ERRA_ONLY) ekviv iz CT-4 mech; REL_B 0.846/167 i
  0.651/128.
 SCENARIJ A (CorrPen jezgreni stabilizator): Q_tau(A1)
  <= 0.5 na oba k uz CI gornju < 1.
 SCENARIJ B (CorrPen samo korelat): Q_tau(A1) >= 0.9
  i CI sadrzi 1 na oba k.
 Izmedju: UMJEREN stabilizator ako Q_tau(A1) < 0.9 i
  CI gornja < 1 na oba k; inace MJESOVITO po k.
 SPECIFICNOST: A2 Q_tau blizu A1 (|razlika| <= 0.15)
  i A3 Q_tau <= A1 Q_tau na oba k -> efekt nosi pravo
  mapiranje i predznak, ne sama velicina kazne.
 DOZA: A4 Q_tau >= 1 (CI donja > 0.9) -> pojacanje ne
  steti; A4 Q_tau > 1 CI donja > 1 -> monoton dobitak.
 SCENARIJ C (radi, ali nije ista jezgra): tau_ID(S0)
  restricted mean < 0.5*tau_CF(S0) na oba k.
 DRIFT vs SUM: ako je STAT tau_core(S0) restricted mean
  < 0.5*G, sat u ovom aparatu trosi uglavnom resampling
  sum i DRIFT tau se ne smije citati kao cisto starenje
  od stresa; to se prijavljuje kao ograda presude.
Ograde unaprijed: pool fiksan (generacija ne evoluira,
samo selekcija na svjezim uzorcima); drift agree izbor
dizajnera; pragovi tau izbori dizajnera; mamci kopiraju
oznaku (corrpen mehanizam ovisi o tome); ista data/CRN;
beam raste s k; jedna istina XOR2 i jedan W.
"""
import json, os, random, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/'
                   'a5-ct4-motif-decomposition')
import test_a5_ct4_motif_decomposition as CT4
import test_a5_adversarial_izvan_xor as M

REPS, G, EPSQ = 200, 100, 0.02
HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = ['S0', 'A1', 'A2', 'A3', 'A4']
LAM = {'S0': 0.10, 'A1': 0.0, 'A2': 0.10, 'A3': -0.10,
       'A4': 0.20}
ARMS = ['DRIFT', 'STAT']
TAUS = ['tau_CF', 'tau_AUC', 'tau_Q', 'tau_ID', 'tau_core']
REPL = {8: {'gen': 196, 'S0': (0.990, 196),
            'REL_B': (0.846, 167)},
        16: {'gen': 197, 'S0': (0.994, 197),
             'REL_B': (0.651, 128)}}
POP = np.array([bin(i).count('1') for i in range(256)],
               dtype=np.int64)


# ---------- vektorska evaluacija kandidata ----------
class PoolEval:
    """Svi kandidati kao cvorovi stabala; evaluacija po
    dubini numpy bitsetovima (160 bitova = 3 uint64)."""
    def __init__(self, cand, n_vars):
        self.n = len(cand)
        self.n_vars = n_vars
        ops, var, neg, ch1, ch2, depth = [], [], [], [], [], []
        self.roots = []
        for c in cand:
            self.roots.append(self._add(c['e'], ops, var, neg,
                                        ch1, ch2, depth))
        self.ops = np.array(ops); self.var = np.array(var)
        self.neg = np.array(neg, dtype=bool)
        self.ch1 = np.array(ch1); self.ch2 = np.array(ch2)
        self.depth = np.array(depth)
        self.roots = np.array(self.roots)
        self.by_depth = {}
        for d in range(1, self.depth.max() + 1):
            idx = np.where(self.depth == d)[0]
            self.by_depth[d] = {
                op: idx[self.ops[idx] == op]
                for op in (1, 2, 3)
                if (self.ops[idx] == op).any()}
        self.lit_idx = np.where(self.ops == 0)[0]
        inc = np.zeros((self.n, n_vars))
        for i, c in enumerate(cand):
            for v in c['vars']:
                inc[i, v] = 1.0
        self.inc = inc
        self.nvar = np.array([max(c['nvar'], 1) for c in cand],
                             dtype=float)
        self.equiv = np.array([c['equiv'] for c in cand],
                              dtype=float)

    def _add(self, e, ops, var, neg, ch1, ch2, depth):
        if e[0] == 'lit':
            ops.append(0); var.append(e[1]); neg.append(bool(e[2]))
            ch1.append(-1); ch2.append(-1); depth.append(0)
            return len(ops) - 1
        if e[0] == 'not':
            a = self._add(e[1], ops, var, neg, ch1, ch2, depth)
            ops.append(3); var.append(-1); neg.append(False)
            ch1.append(a); ch2.append(-1)
            depth.append(depth[a] + 1)
            return len(ops) - 1
        a = self._add(e[1], ops, var, neg, ch1, ch2, depth)
        b = self._add(e[2], ops, var, neg, ch1, ch2, depth)
        ops.append(1 if e[0] == 'and' else 2)
        var.append(-1); neg.append(False)
        ch1.append(a); ch2.append(b)
        depth.append(max(depth[a], depth[b]) + 1)
        return len(ops) - 1

    def err_corr(self, X, y):
        n = len(y)
        words = (n + 63) // 64
        litw = np.zeros((self.n_vars, words), dtype=np.uint64)
        for v in range(self.n_vars):
            col = X[:, v].astype(bool)
            for w in range(words):
                seg = col[w * 64:(w + 1) * 64]
                litw[v, w] = int(sum(int(b) << i
                                     for i, b in enumerate(seg)))
        yw = np.zeros(words, dtype=np.uint64)
        for w in range(words):
            seg = y[w * 64:(w + 1) * 64]
            yw[w] = int(sum(int(b) << i
                            for i, b in enumerate(seg)))
        full = np.full(words, np.uint64(0xFFFFFFFFFFFFFFFF))
        if n % 64:
            full[-1] = np.uint64((1 << (n % 64)) - 1)
        vals = np.zeros((len(self.ops), words), dtype=np.uint64)
        li = self.lit_idx
        vals[li] = litw[self.var[li]]
        ng = li[self.neg[li]]
        vals[ng] ^= full
        for d, groups in self.by_depth.items():
            for op, idx in groups.items():
                if op == 1:
                    vals[idx] = vals[self.ch1[idx]] & \
                        vals[self.ch2[idx]]
                elif op == 2:
                    vals[idx] = vals[self.ch1[idx]] | \
                        vals[self.ch2[idx]]
                else:
                    vals[idx] = ~vals[self.ch1[idx]] & full
        pred = vals[self.roots]
        diff = (pred ^ yw).view(np.uint8)
        err = POP[diff].sum(axis=1) / n
        py = y.mean()
        px = X.mean(axis=0)
        pxy = (X * y[:, None]).mean(axis=0)
        den = np.sqrt(px * (1 - px) * py * (1 - py))
        acorr = np.where(den > 0,
                         np.abs((pxy - px * py) /
                                np.where(den > 0, den, 1)), 0.0)
        corrpen = (self.inc @ acorr) / self.nvar
        return err, corrpen


def auc_neg(score, equiv):
    pos = equiv > 0.5
    npos, nneg = int(pos.sum()), int((~pos).sum())
    if npos == 0 or nneg == 0:
        return float('nan')
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(len(score), dtype=float)
    srt = score[order]
    i = 0
    r = np.empty(len(score), dtype=float)
    while i < len(score):
        j = i
        while j + 1 < len(score) and srt[j + 1] == srt[i]:
            j += 1
        r[i:j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    ranks[order] = r
    # manji score = bolji: AUC(-score)
    return float((ranks[~pos].sum() -
                  nneg * (nneg + 1) / 2) / (npos * nneg))


def run_rep(args):
    k, rep, d, env = args
    cand, generated = CT4.build_candidates(k, d, env, 'XOR2')
    pe = PoolEval(cand, 2 + k)
    # staticka replikacija s izvornim scoreovima
    stat = {}
    for name, fn in (('S0', CT4.SCORES['X7_CORRPEN']),
                     ('A1', CT4.SCORES['ERRA_ONLY']),
                     ('REL_B', CT4.SCORES['REL_B'])):
        c, s, fb = CT4.pick(cand, fn)
        stat[name] = CT4.metrics(c, d, 'XOR2', s, fb)
    # CF po kandidatu (fiksni before/after)
    lit_b, ym_b, full_b = d['before']
    lit_a, ym_a, full_a = d['after']
    cf_cand = np.empty(len(cand))
    for i, c in enumerate(cand):
        pb = M.eval_mask(c['e'], lit_b, full_b)
        pa = M.eval_mask(c['e'], lit_a, full_a)
        ab = 1 - (pb ^ ym_b).bit_count() / M.N_TEST
        aa = 1 - (pa ^ ym_a).bit_count() / M.N_TEST
        cf_cand[i] = aa / ab if ab else np.nan
    seq = np.array([c['seq'] for c in cand])
    rng_perm = random.Random(991500 + 1000 * k + rep)
    perm = list(range(len(cand)))
    rng_perm.shuffle(perm)
    perm = np.array(perm)
    # CRN izvlacenja generacija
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
    out = {'generated': bool(generated),
           'pool_equiv': bool(any(c['equiv'] for c in cand)),
           'stat': stat,
           'arms': {}}
    for arm in ARMS:
        curves = {grp: {'cf': [], 'equiv': [], 'auc': [],
                        'q_share': [], 'q_size': [], 'id': []}
                  for grp in GROUPS}
        leader0 = {}
        for g in range(G):
            agree = 0.90 + 0.09 * g / (G - 1) \
                if arm == 'DRIFT' else 0.90
            xc, u_spur, u_noise = draws[g]
            lab = xc[:, 0] ^ xc[:, 1]
            spur = np.where(u_spur < agree,
                            lab[:, None], 1 - lab[:, None])
            X = np.hstack([xc, spur]).astype(float)
            y = np.where(u_noise < M.LABEL_NOISE,
                         1 - lab, lab).astype(float)
            err, corrpen = pe.err_corr(X, y)
            for grp in GROUPS:
                cp = corrpen[perm] if grp == 'A2' else corrpen
                score = err + LAM[grp] * cp
                j = int(np.lexsort((seq, score))[0])
                if g == 0:
                    leader0[grp] = j
                qmask = score <= score[j] + EPSQ
                cur = curves[grp]
                cur['cf'].append(float(cf_cand[j]))
                cur['equiv'].append(float(pe.equiv[j]))
                cur['auc'].append(auc_neg(score, pe.equiv))
                cur['q_share'].append(
                    float(pe.equiv[qmask].mean()))
                cur['q_size'].append(int(qmask.sum()))
                cur['id'].append(float(j == leader0[grp]))
        taus = {}
        for grp in GROUPS:
            cur = curves[grp]
            def first(cond):
                idx = [g for g, v in enumerate(cond) if v]
                return idx[0] if idx else G
            t = {
                'tau_CF': first([v < 0.95 for v in cur['cf']]),
                'tau_AUC': first(
                    [v < 0.9 * cur['auc'][0]
                     for v in cur['auc']]),
                'tau_Q': first([v < 0.5
                                for v in cur['q_share']]),
                'tau_ID': first([v < 0.5 for v in cur['id']]),
            }
            t['tau_core'] = min(t.values())
            taus[grp] = t
        out['arms'][arm] = {'curves': curves, 'taus': taus}
    return out


def boot_ratio(a, b, rng, B=10000):
    a = np.array(a, dtype=float); b = np.array(b, dtype=float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    ra = a[idx].mean(axis=1); rb = b[idx].mean(axis=1)
    ratio = ra / rb
    diff = ra - rb
    return (float(a.mean() / b.mean()),
            [float(np.percentile(ratio, 2.5)),
             float(np.percentile(ratio, 97.5))],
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
    for name in ('S0', 'REL_B'):
        rows = [r['stat'][name] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in rows])), 3),
               int(sum(x['equiv'] for x in rows)))
        assert got == REPL[k][name], (name, got)
    a1_eq = int(sum(r['stat']['A1']['equiv'] for r in reps))
    print(f"\n=== k={k} replikacije OK "
          f"(A1 staticki ekviv {a1_eq}) ===", flush=True)
    out = {'k': k, 'a1_static_equiv': a1_eq, 'arms': {}}
    for arm in ARMS:
        ao = {'groups': {}}
        print(f"-- {arm} --")
        for grp in GROUPS:
            go = {'taus': {}}
            for tn in TAUS:
                vals = [r['arms'][arm]['taus'][grp][tn]
                        for r in reps]
                go['taus'][tn] = {
                    'mean': float(np.mean(vals)),
                    'mean_ci': boot_ci(vals, rng),
                    'median': float(np.median(vals)),
                    'censored_share': float(
                        np.mean([v >= G for v in vals])),
                    'zero_share': float(
                        np.mean([v == 0 for v in vals]))}
            cur = {m: [float(np.mean(
                        [r['arms'][arm]['curves'][grp][m][g]
                         for r in reps])) for g in range(G)]
                   for m in ('cf', 'equiv', 'auc', 'q_share',
                             'q_size', 'id')}
            go['curve'] = cur
            go['R_tau'] = float(G / go['taus']['tau_core']
                                ['mean']) \
                if go['taus']['tau_core']['mean'] > 0 else None
            ao['groups'][grp] = go
            tc = go['taus']['tau_core']
            print(f"{grp:<3} tau_core mean {tc['mean']:6.2f} "
                  f"CI[{tc['mean_ci'][0]:.2f},"
                  f"{tc['mean_ci'][1]:.2f}] med {tc['median']:.0f} "
                  f"cens {tc['censored_share']:.3f} "
                  f"zero {tc['zero_share']:.3f} | "
                  + ' '.join(
                      f"{tn} {go['taus'][tn]['mean']:.1f}"
                      for tn in TAUS[:-1])
                  + f" | CF g0 {cur['cf'][0]:.3f} "
                    f"g{G-1} {cur['cf'][-1]:.3f} "
                    f"ekviv g0 {cur['equiv'][0]:.3f} "
                    f"g{G-1} {cur['equiv'][-1]:.3f}")
        # Q_tau prema S0
        base = [r['arms'][arm]['taus']['S0']['tau_core']
                for r in reps]
        for grp in GROUPS[1:]:
            vals = [r['arms'][arm]['taus'][grp]['tau_core']
                    for r in reps]
            q, ci, p = boot_ratio(vals, base, rng)
            ao['groups'][grp]['Q_tau'] = q
            ao['groups'][grp]['Q_tau_ci'] = ci
            ao['groups'][grp]['Q_tau_p'] = p
            print(f"  Q_tau({grp}) {q:.3f} "
                  f"CI[{ci[0]:.3f},{ci[1]:.3f}] p {p:.4f}")
        sub = [r for r in reps if r['pool_equiv']]
        ao['pool_equiv_n'] = len(sub)
        base_c = [r['arms'][arm]['taus']['S0']['tau_core']
                  for r in sub]
        ao['tau_core_cond'] = {
            grp: float(np.mean(
                [r['arms'][arm]['taus'][grp]['tau_core']
                 for r in sub])) for grp in GROUPS}
        for grp in GROUPS[1:]:
            vals = [r['arms'][arm]['taus'][grp]['tau_core']
                    for r in sub]
            q, ci, p = boot_ratio(vals, base_c, rng)
            ao['groups'][grp]['Q_tau_cond'] = q
            ao['groups'][grp]['Q_tau_cond_ci'] = ci
            print(f"  uvjetno pool ({len(sub)}) Q_tau({grp}) "
                  f"{q:.3f} CI[{ci[0]:.3f},{ci[1]:.3f}]")
        out['arms'][arm] = ao
    return out


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('CT-5 CorrPen ablacija + organizacijski sat, '
          '200 ponavljanja po k, kriteriji prije pokretanja, '
          'prijedlog nije kanon' + (' [QUICK]' if quick else ''),
          flush=True)
    results = {}
    for k in ks:
        data = CT4.gen_data_n(k, 'XOR2')
        envs = CT4.gen_env_n(k, 'XOR2')
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], envs[rep])
                for rep in range(n)]
        if quick:
            with Pool(2) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, r['generated'],
                      {g: r['arms']['DRIFT']['taus'][g]
                       for g in GROUPS})
            continue
        cache = f'{HERE}/cache_ct5_k{k}.json'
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
    fam = [(k, g) for k in (8, 16) for g in GROUPS[1:]]
    padj = CT4.holm([results[k]['arms']['DRIFT']['groups'][g]
                     ['Q_tau_p'] for k, g in fam])
    for (k, g), pa in zip(fam, padj):
        results[k]['arms']['DRIFT']['groups'][g]['Q_tau_p_holm'] \
            = pa
    print('\nHolm Q_tau DRIFT (8):',
          {f'k{k}/{g}': round(results[k]['arms']['DRIFT']
                              ['groups'][g]['Q_tau_p_holm'], 4)
           for k, g in fam})
    def q(k, g):
        return results[k]['arms']['DRIFT']['groups'][g]['Q_tau']
    def qci(k, g):
        return results[k]['arms']['DRIFT']['groups'][g] \
            ['Q_tau_ci']
    scen_a = all(q(k, 'A1') <= 0.5 and qci(k, 'A1')[1] < 1
                 for k in (8, 16))
    scen_b = all(q(k, 'A1') >= 0.9 and
                 qci(k, 'A1')[0] <= 1 <= qci(k, 'A1')[1]
                 for k in (8, 16))
    moderate = all(q(k, 'A1') < 0.9 and qci(k, 'A1')[1] < 1
                   for k in (8, 16))
    specif = all(abs(q(k, 'A2') - q(k, 'A1')) <= 0.15 and
                 q(k, 'A3') <= q(k, 'A1') for k in (8, 16))
    dose_ok = all(q(k, 'A4') >= 1 and qci(k, 'A4')[0] > 0.9
                  for k in (8, 16))
    dose_gain = all(q(k, 'A4') > 1 and qci(k, 'A4')[0] > 1
                    for k in (8, 16))
    scen_c = all(
        results[k]['arms']['DRIFT']['groups']['S0']['taus']
        ['tau_ID']['mean'] < 0.5 *
        results[k]['arms']['DRIFT']['groups']['S0']['taus']
        ['tau_CF']['mean'] for k in (8, 16))
    stat_noise = {k: results[k]['arms']['STAT']['groups']
                  ['S0']['taus']['tau_core']['mean']
                  for k in (8, 16)}
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print('scenarij A stabilizator (Q<=0.5):', scen_a,
          '| scenarij B korelat:', scen_b,
          '| umjeren:', moderate)
    print('specificnost A2~A1 i A3<=A1:', specif,
          '| doza A4 ne steti:', dose_ok,
          '| A4 dobitak:', dose_gain)
    print('scenarij C tau_ID << tau_CF:', scen_c)
    print('STAT tau_core(S0) mean (kontrola suma):',
          stat_noise, 'G/2 =', G / 2)
    json.dump({'results': results, 'scen_a': scen_a,
               'scen_b': scen_b, 'moderate': moderate,
               'specificity': specif, 'dose_ok': dose_ok,
               'dose_gain': dose_gain, 'scen_c': scen_c,
               'stat_tau_s0': stat_noise},
              open(f'{HERE}/rezultati_ct5_corrpen_clock.json',
                   'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
