#!/usr/bin/env python3
"""
LI-6 minimalna nereduktibilna organizacija - STVARNO,
PRIJEDLOG, nije kanon. 2026-12-15.
Copilot AR121: forma nije jedinstvena (N2 je reproducira);
LI-6 = iterativna destrukcija stvarne jezgre (relacije,
cvorovi, memorijske komponente, ConPsi komponente,
kvorumski clanovi), pratiti AUC/CF/TR/I, cilj minimalni
skup koji se ne moze ukloniti bez gubitka efekta, odnosno
sto se vise ne moze reproducirati null-modelom.
Protokol nije definirao komponente aparata ni celiju;
operacionalizacija zakljucana PRIJE pokretanja:
  Aparat/CRN isti kao identitet/LI-3/LI-4/LI-5/null:
  200 ponavljanja po k, k=8 BEAM=128 / k=16 BEAM=512,
  CORR=4, search stvarno ponovno izveden po ponavljanju.
  Primarna celija W67.5 (zadnja funkcionalna/prijelazna,
  efekt velik: CF 0.872/0.656 naspram K0 0.159/0.053;
  W85 pod ne moze mjeriti destrukciju jer je efekt vec
  nestao). Sekundarno W75 kumulativna ljestvica. W50
  puni aparat = referenca za I.
  Komponente aparata (mapiranje Copilotove liste):
   QUORUM  eps=0.02 kvorum -> eps=0 (strogi argmin;
           vodja je u aparatu argmin, kvorum dijagnostika)
   SIZE    forma/size-penalty 0.008 -> 0
   CONPSI  ConPsi retrieval: dedup po maski + min-size
           reprezentant -> reprezentant = train-best
           (pool) izraz iste maske, velicina tog izraza
   MEMORY  arhiva svih evaluiranih maski -> kandidati
           samo finalni beam (top-BEAM maski po train
           pool scoreu)
   REL_B   relacija druge okoline: clan errB/2 -> 0
   REL_A   relacija train okoline: clan errA/2 -> 0
   NODE_SPUR cvorovi: zabranjeni mamac literali u
           reprezentantu (kontrola)
   NODE_CAUSAL cvorovi: zabranjen literal var0
           (gramaticka kontrola, XOR trazi obje uzrocne)
  Dvije destrukcije:
   (a) leave-one-out: svaka komponenta uklonjena sama
       iz punog aparata (W67.5);
   (b) kumulativna ljestvica periferija->jezgra:
       FULL, -QUORUM, +SIZE, +CONPSI, +MEMORY, +REL_B,
       +REL_A (endpoint score=0, degeneriran, analiticki)
       na W67.5 i W75.
  Varijantna selekcija: argmin scorea medju kandidatima,
  tie (score, seq) kao aparat; kvorum varijante = clanovi
  unutar eps od konacnog najboljeg (puni aparat racuna se
  izvornim analyze_full radi replikacije). Bound-scan
  lower bound wA*errA+sp*sz (errB>=0), egzaktan.
  Metrike po varijanti: CF, udio ekvivalentnih, Q,
  I = Jaccard(qmask varijante W, qmask puni W50),
  AUC(-Q -> ekviv) i AUC(I -> ekviv) unutar celije,
  Delta_core = CF(varijanta)-CF(K0 MDL baza),
  TR = Delta_core / Delta_core(FULL ista celija)
  (retencija efekta), upareni bootstrap CI (10000).
KRITERIJI (prije pokretanja):
  Replikacija tocna (odstupanje=stani): generated
  196/197; FULL W67.5 CF/ekviv/accept(Q<=2)
  0.872/172/141 i 0.656/129/60; W75 0.488/92/38 i
  0.156/26/1; K0 CF zaokruzen 0.159/0.053.
  Komponenta NUZNA (LOO) ako TR<0.50; jako nuzna ako
  TR<0.25 ili CI Delta_core sadrzi <=0; odbaciva ako
  TR>=0.90; inace djelomicna.
  Minimalna nereduktibilna razina (kumulativno): zadnja
  razina s TR>=0.50 i CI Delta_core >0; komponenta cije
  uklanjanje prvo lomi retenciju kriticna je u
  kumulativnom kontekstu.
  LI-6 invarijanta podrzana ako je ista komponenta
  prvo-lomeca na oba k i barem jedna komponenta nuzna
  (LOO) na oba k; inace minimalna organizacija ovisi
  o k/kontekstu uklanjanja. NODE kontrole nisu dokaz:
  spur-ban smije zadrzati/popraviti, causal-ban mora
  srusiti po gramatici dizajnera.
Ograde unaprijed: komponente/poredak/celija izbori su
dizajnera; ista data/CRN (nije svjeza potvrda); jedna
os CORR=4; beam raste s k; okolinu/gramatiku dao
dizajner; QUORUM je u ovom aparatu dijagnostika pa je
njegova inertnost svojstvo aparata, ne opci zakon;
CONPSI/MEMORY operacionalizacije su priblizne (pool
reprezentant / finalni beam), ne kanonske definicije.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
for _p in ('a5-identity-rc','a5-ablation-w675-w85',
           'a5-coverage-scaling','a5-cf-multi','a5-adversarial',
           'a5-q-gate','a5-retention'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_identity_rc as ID
import test_a5_ablation_w675_w85 as AB
import test_a5_adversarial_izvan_xor as M
from test_a5_coverage_scaling import gen_data
from test_a5_q_gate import BEAMS, EPS_MAIN

REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
REPL = {8: {'gen': 196, 67.5: (0.872, 172, 141), 75: (0.488, 92, 38),
            'k0': 0.159},
        16: {'gen': 197, 67.5: (0.656, 129, 60), 75: (0.156, 26, 1),
             'k0': 0.053}}
SP = AB.SIZE_PENALTY

# varijanta: dict parametara selekcije
def V(eps=EPS_MAIN, sp=SP, rep='minsize', cand='archive',
      wA=0.5, wB=0.5, ban=None):
    return dict(eps=eps, sp=sp, rep=rep, cand=cand,
                wA=wA, wB=wB, ban=ban)

LOO = {
    'LOO_QUORUM': V(eps=0.0),
    'LOO_SIZE': V(sp=0.0),
    'LOO_CONPSI': V(rep='pool'),
    'LOO_MEMORY': V(cand='beam'),
    'LOO_REL_B': V(wB=0.0),
    'LOO_REL_A': V(wA=0.0),
    'LOO_NODE_SPUR': V(ban='spur'),
    'LOO_NODE_CAUSAL': V(ban='causal0'),
}
CUM = [
    ('CUM1_QUORUM', V(eps=0.0)),
    ('CUM2_SIZE', V(eps=0.0, sp=0.0)),
    ('CUM3_CONPSI', V(eps=0.0, sp=0.0, rep='pool')),
    ('CUM4_MEMORY', V(eps=0.0, sp=0.0, rep='pool', cand='beam')),
    ('CUM5_REL_B', V(eps=0.0, sp=0.0, rep='pool', cand='beam', wB=0.0)),
    # CUM6_REL_A: score identicki 0, analiticki u kodu
]


class Base:
    """Dijeljeni kandidati jednog ponavljanja (optimizacija,
    bez promjene definicija): maske, errA, reprezentanti,
    beam, cacheovi velicine/varijabli i poretka bounda."""
    def __init__(self, k, d, pool, state):
        self.k = k
        self.masks = list(state.keys())
        self.errA = np.array([(m ^ d['ym']).bit_count() / M.N_TRAIN
                              for m in self.masks])
        self.sz_min = np.array([state[m][0] for m in self.masks],
                               dtype=float)
        self.mp = [list(state[m][1].items()) for m in self.masks]
        self.min_seq = [min(s for _, s in items) for items in self.mp]
        self.pool_expr = [pool[m][1] for m in self.masks]
        self.pool_score = np.array([pool[m][0] for m in self.masks])
        beam_idx = np.argpartition(self.pool_score,
                                   BEAMS[k] - 1)[:BEAMS[k]]
        self.beam_set = set(int(i) for i in beam_idx)
        self.var_cache = {}
        self.size_cache = {}
        self._pool_sz = None
        self.order_cache = {}

    def varmask(self, x):
        v = self.var_cache.get(x)
        if v is not None:
            return v
        if x[0] == 'lit':
            v = 1 << x[1]
        elif x[0] == 'not':
            v = self.varmask(x[1])
        else:
            v = self.varmask(x[1]) | self.varmask(x[2])
        self.var_cache[x] = v
        return v

    def expr_sz(self, x):
        s = self.size_cache.get(x)
        if s is not None:
            return s
        if x[0] == 'lit':
            s = 1
        elif x[0] == 'not':
            s = 1 + self.expr_sz(x[1])
        else:
            s = 1 + self.expr_sz(x[1]) + self.expr_sz(x[2])
        self.size_cache[x] = s
        return s

    @property
    def pool_sz(self):
        if self._pool_sz is None:
            self._pool_sz = np.array(
                [self.expr_sz(e) for e in self.pool_expr], dtype=float)
        return self._pool_sz

    def order_bound(self, wA, sp, rep):
        key = (wA, sp, rep)
        got = self.order_cache.get(key)
        if got is None:
            sz = self.sz_min if rep == 'minsize' else self.pool_sz
            bound = wA * self.errA + sp * sz
            got = (np.argsort(bound, kind='stable'), bound, sz)
            self.order_cache[key] = got
        return got

class Selector:
    def __init__(self, base, env):
        self.base = base
        self.env = env
        self.mask_cache = {}
        self.err_cache = {}

    def mask_e(self, x):
        m = self.mask_cache.get(x)
        if m is not None:
            return m
        lit_e, ym_e, full_e, n_e = self.env
        if x[0] == 'lit':
            m = lit_e[x[1]] if not x[2] else (~lit_e[x[1]]) & full_e
        elif x[0] == 'not':
            m = (~self.mask_e(x[1])) & full_e
        elif x[0] == 'and':
            m = self.mask_e(x[1]) & self.mask_e(x[2])
        else:
            m = self.mask_e(x[1]) | self.mask_e(x[2])
        self.mask_cache[x] = m
        return m

    def err_e(self, e):
        v = self.err_cache.get(e)
        if v is None:
            lit_e, ym_e, full_e, n_e = self.env
            v = (self.mask_e(e) ^ ym_e).bit_count() / n_e
            self.err_cache[e] = v
        return v

    def allowed(self, e, ban):
        if ban is None:
            return True
        vm = self.base.varmask(e)
        if ban == 'spur':
            return vm & ~0b11 == 0
        return not (vm & 1)  # causal0

    def select(self, var):
        """Vraca (best(score,seq,expr,mask), members)."""
        base = self.base
        order, bound, sz = base.order_bound(var['wA'], var['sp'],
                                            var['rep'])
        eps, wA, wB, sp = var['eps'], var['wA'], var['wB'], var['sp']
        beam_only = var['cand'] == 'beam'
        best = None
        members = []
        for idx in order:
            i = int(idx)
            if beam_only and i not in base.beam_set:
                continue
            if best is not None and bound[i] > best[0] + eps:
                break
            if var['rep'] == 'minsize':
                reps = [(e, seq) for e, seq in base.mp[i]
                        if self.allowed(e, var['ban'])]
            else:
                e = base.pool_expr[i]
                reps = [(e, base.min_seq[i])] \
                    if self.allowed(e, var['ban']) else []
            cand = None
            for e, seq in reps:
                err_e = self.err_e(e) if wB else 0.0
                # tocna aritmetika aparata (float tie-break):
                if wA == 0.5 and wB == 0.5:
                    s = (base.errA[i] + err_e) / 2 + sp * sz[i]
                else:
                    s = wA * base.errA[i] + wB * err_e + sp * sz[i]
                if cand is None or (s, seq) < (cand[0], cand[1]):
                    cand = (s, seq, e, base.masks[i])
            if cand is None:
                continue
            if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                best = cand
            if cand[0] <= best[0] + eps:
                members.append(cand)
        members = [c for c in members if c[0] <= best[0] + eps]
        return best, members

def record(best, members, d, ref_qmask):
    e = best[2]
    met = AB.metrics(e, d)
    qmask = {c[3] for c in members}
    inter = len(qmask & ref_qmask)
    return {'cf': float(met['cf']), 'equiv': bool(met['equiv']),
            'Q': len(members),
            'I': inter / len(qmask | ref_qmask),
            'leader_vars': ID.expr_vars(e)}

def run_rep(args):
    k, rep, d, envs = args
    pool, state, generated, evaluated = AB.search_state(d, k, BEAMS[k])
    base = Base(k, d, pool, state)
    # referenca W50 puni aparat (generic argmin/eps-kvorum,
    # identican analyze_full vodji i clanovima)
    _, ref_mem = Selector(base, envs[ID.name(50)]).select(V())
    ref_qmask = {c[3] for c in ref_mem}
    base_e = min(pool.values(), key=lambda t: t[0])[1]
    res = {'generated': generated,
           'K0': {'cf': float(AB.metrics(base_e, d)['cf']),
                  'equiv': bool(AB.metrics(base_e, d)['equiv'])}}
    for w, variants in ((67.5, list(LOO.items()) + CUM),
                        (75, CUM)):
        env = envs[ID.name(w)]
        sel = Selector(base, env)
        best, mem = sel.select(V())
        res[f'W{w}_FULL'] = record(best, mem, d, ref_qmask)
        for name, var in variants:
            b, m = sel.select(var)
            res[f'W{w}_{name}'] = record(b, m, d, ref_qmask)
        # CUM6 endpoint: score=0, kandidati beam+pool rep,
        # vodja min seq, kvorum svi beam kandidati
        beam_masks = [base.masks[i] for i in base.beam_set]
        cand6 = []
        for i in base.beam_set:
            e = base.pool_expr[i]
            cand6.append((0.0, base.min_seq[i], e, base.masks[i]))
        cand6.sort(key=lambda c: c[1])
        res[f'W{w}_CUM6_REL_A'] = record(cand6[0], cand6, d, ref_qmask)
    return res

def boot_ratio(num, den, seed, B=10000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(B, len(num)))
    with np.errstate(divide='ignore', invalid='ignore'):
        r = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    r = r[np.isfinite(r)]
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]

def boot_mean_ci(a, seed, B=10000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    bm = a[idx].mean(axis=1)
    return [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]

def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0
               for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

def analyze(k, reps):
    gen = sum(r['generated'] for r in reps)
    print(f"\n=== k={k} BEAM={BEAMS[k]} generated {gen}/{REPL[k]['gen']} ===")
    assert gen == REPL[k]['gen']
    k0 = np.array([r['K0']['cf'] for r in reps])
    print(f"K0 CF {k0.mean():.3f}/{REPL[k]['k0']}")
    assert round(float(k0.mean()), 3) == REPL[k]['k0']
    out = {'k': k, 'generated': gen, 'k0_cf': float(k0.mean()),
           'cells': {}}
    for w in (67.5, 75):
        full = [r[f'W{w}_FULL'] for r in reps]
        cf = float(np.mean([x['cf'] for x in full]))
        eq = sum(x['equiv'] for x in full)
        acc = sum(x['Q'] <= 2 for x in full)
        exp = REPL[k][w]
        ok = (round(cf, 3), eq, acc) == exp
        print(f"Replikacija W{w} FULL CF {cf:.3f}/{exp[0]} ekviv "
              f"{eq}/{exp[1]} accept {acc}/{exp[2]} -> "
              f"{'OK' if ok else 'ODSTUPANJE'}")
        assert ok
        names = ['FULL'] + ([n for n, _ in CUM] + ['CUM6_REL_A']
                            if w == 75 else
                            list(LOO) + [n for n, _ in CUM]
                            + ['CUM6_REL_A'])
        den = np.array([x['cf'] for x in full]) - k0
        cell = {}
        for name in names:
            rows = [r[f'W{w}_{name}'] for r in reps]
            cfs = np.array([x['cf'] for x in rows])
            dcore = cfs - k0
            tr = float(dcore.mean() / den.mean())
            cell[name] = {
                'cf': float(cfs.mean()),
                'cf_ci': boot_mean_ci(cfs, 20261400 + k),
                'equiv_n': int(sum(x['equiv'] for x in rows)),
                'Q': float(np.mean([x['Q'] for x in rows])),
                'I': float(np.mean([x['I'] for x in rows])),
                'auc_negQ': auc([-x['Q'] for x in rows],
                                [x['equiv'] for x in rows]),
                'auc_I': auc([x['I'] for x in rows],
                             [x['equiv'] for x in rows]),
                'dcore': float(dcore.mean()),
                'dcore_ci': boot_mean_ci(dcore, 20261410 + k),
                'tr': tr,
                'tr_ci': boot_ratio(dcore, den, 20261420 + k),
            }
            c = cell[name]
            print(f"W{w} {name:16s} CF {c['cf']:.3f} ekviv "
                  f"{c['equiv_n']:3d} Q {c['Q']:8.1f} I {c['I']:.3f} "
                  f"AUC(-Q) {c['auc_negQ']} AUC(I) {c['auc_I']} "
                  f"dCore {c['dcore']:+.3f} CI[{c['dcore_ci'][0]:+.3f},"
                  f"{c['dcore_ci'][1]:+.3f}] TR {c['tr']:.3f} "
                  f"CI[{c['tr_ci'][0]:.3f},{c['tr_ci'][1]:.3f}]")
        out['cells'][str(w)] = cell
    # presude
    loo = out['cells']['67.5']
    necessary = [n for n in LOO if loo[n]['tr'] < 0.50]
    strong = [n for n in LOO if loo[n]['tr'] < 0.25
              or loo[n]['dcore_ci'][0] <= 0]
    dispensable = [n for n in LOO if loo[n]['tr'] >= 0.90]
    ladder = ['FULL'] + [n for n, _ in CUM] + ['CUM6_REL_A']
    first_break = {}
    for w in ('67.5', '75'):
        cell = out['cells'][w]
        fb = None
        for name in ladder[1:]:
            if not (cell[name]['tr'] >= 0.50
                    and cell[name]['dcore_ci'][0] > 0):
                fb = name
                break
        first_break[w] = fb
    out['necessary_loo'] = necessary
    out['strong_necessary_loo'] = strong
    out['dispensable_loo'] = dispensable
    out['first_break'] = first_break
    print(f"LOO nuzne TR<0.5: {necessary}; jako: {strong}; "
          f"odbacive TR>=0.9: {dispensable}")
    print(f"Kumulativni prvi lom: {first_break}")
    return out

def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') else [8, 16]
    print('LI-6 minimalna nereduktibilna organizacija, 200 '
          'ponavljanja po k, kriteriji prije pokretanja, '
          'prijedlog nije kanon' + (' [QUICK 2]' if quick else ''),
          flush=True)
    results = {}
    for k in ks:
        data = gen_data(k)
        envs = ID.gen_envs_grid(k)
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], envs[rep]) for rep in range(n)]
        if quick:
            with Pool(2) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, r['generated'],
                      {key: (round(v['cf'], 3), v['equiv'], v.get('Q'))
                       for key, v in r.items() if isinstance(v, dict)})
            continue
        cache = f'{HERE}/cache_li6_k{k}.json'
        reps = json.load(open(cache)) if os.path.exists(cache) else []
        print(f'Cache k={k}: {len(reps)}/{REPS}', flush=True)
        with Pool(int(os.environ.get('POOL_N', '4'))) as p:
            while len(reps) < REPS:
                chunk = args[len(reps):len(reps) + 10]
                reps.extend(p.map(run_rep, chunk))
                json.dump(reps, open(cache, 'w'))
                print(f'Napredak k={k}: {len(reps)}/{REPS}', flush=True)
        results[k] = analyze(k, reps)
    if quick:
        return
    fb8 = results[8]['first_break']['67.5']
    fb16 = results[16]['first_break']['67.5']
    nec_both = sorted(set(results[8]['necessary_loo'])
                      & set(results[16]['necessary_loo']))
    invariant = bool(fb8 == fb16 and fb8 is not None and nec_both)
    verdict = ('LI-6 INVARIJANTA PODRZANA (isti prvi lom oba k, '
               'zajednicka nuzna komponenta)' if invariant else
               'LI-6 INVARIJANTA NIJE PODRZANA (minimalna '
               'organizacija ovisi o k/kontekstu)')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(f'Prvi lom W67.5 k8={fb8} k16={fb16}; '
          f'nuzne obje k: {nec_both}')
    print(verdict)
    json.dump({'results': results, 'necessary_both': nec_both,
               'verdict': verdict},
              open(f'{HERE}/rezultati_li6_minimal.json', 'w'),
              indent=1, default=str)

if __name__ == '__main__':
    main()
