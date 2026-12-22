#!/usr/bin/env python3
"""
LI-7 dostatnost minimalne jezgre s kontrolama K1-K8 -
STVARNO, PRIJEDLOG, nije kanon. 2026-12-15.
Copilot AR122: LI-6 nuzni REL_B + ConPsi, lom na ConPsi,
kvorum dijagnostika. LI-7 ne smije dokazivati samo
"radi li S0=REL_B+ConPsi", nego radi li bolje od svih
strukturiranih nullova iste slozenosti (K1-K8 kontrole).
Operacionalizacija zakljucana PRIJE pokretanja (protokol
nije definirao aparatne detalje):
  Aparat/CRN isti kao identitet/LI-3..LI-6/null: 200
  ponavljanja po k, k=8 BEAM=128 / k=16 BEAM=512,
  CORR=4, search stvarno ponovno izveden po ponavljanju.
  Primarna celija W67.5, sekundarno W75 (podskup
  varijanti), W50 puni aparat referenca za identitet
  vodje. Ista data/CRN, nije svjeza potvrda.
  S0_STRICT (minimalna jezgra sama): kandidati = finalni
  beam maski (arhiva/MEMORY uklonjena), ConPsi =
  dedup po maski + min-size reprezentanti, score =
  errB/2 (samo REL_B; bez REL_A, bez SIZE penaltyja,
  bez kvoruma eps=0), tie seq. Ograda: beam/generator
  i dalje nose train kontekst (pool score), pa "sama"
  znaci sama u selekciji, ne u generaciji.
  S0_CTX (kontekstna usporedba): arhiva kandidati,
  score=(errA+errB)/2, bez SIZE/kvoruma (= LI-6 CUM2
  vodja). S0_RELA: beam kandidati, score=(errA+errB)/2,
  bez SIZE/kvoruma (izolira REL_A unutar istog skupa).
  Kontrole (sve beam kandidati, min-size reprezentant,
  score errB/2 osim gdje je receno; fiksni seedovi):
   K1 random REL_B: oznake druge okoline permutirane
      (prevalencija/gustoca ocuvane), selekcija ponovno.
   K2 random ConPsi: mapiranje maska->reprezentant
      permutirano medju beam maskama (broj retrievala i
      multiskup velicina reprezentanta tocno ocuvani;
      reprezentant = min-seq min-size izraz izvorne
      maske), vodja je permutirani reprezentant.
   K3 matched-size random modul: score = uniformna
      slucajna vrijednost po beam maski (isti broj
      kandidata/memorijska masa), reprezentant min-seq.
   K4 label-free topologija: score leksikografski
      (min velicina, seq), bez oznaka A ni B.
   K5 hold-out ConPsi/REL_B: errB samo na polovici
      druge okoline (bitovi 0-39 = H1, 40-79 = H2,
      n=40), bez zajednickih pokazivaca s drugom
      polovicom; obje polovice zasebno.
   K6 time-shift: errB u okolini sljedecjeg ponavljanja
      (rep+1, isti W, drugi uzorak/pokazivaci), vodja
      evaluiran na vlastitom ponavljanju. Aparat nema
      vrijeme; ovo je shift uzorka, ne pravi t+Delta.
   K7 redoslijed: K7_RELFIRST leksikografski
      (errB, velicina, seq); K7_CONFIRST
      (velicina, errB, seq).
   K8 null S0': identiteti varijabli okoline permutirani
      kao cjeline (zajednicka struktura/gustoca ocuvani)
      + ConPsi mapiranje permutirano; isti broj
      elemenata/relacija/memorijska masa, bez
      organizacije identiteta.
  Metrike: CF, udio ekvivalentnih, velicina vodje,
  I_vodja = vodja izraz identican W50 FULL vodji,
  Delta_core = CF-CF(K0 MDL baza), TR = Delta_core /
  Delta_core(FULL ista celija), uparene razlike CF
  S0_STRICT - kontrola, bootstrap CI 10000, Holm
  korekcija primarne obitelji razlika (5 null kontrola
  K1/K2/K3/K4/K8 x 2 k = 10).
KRITERIJI (prije pokretanja):
  Replikacija tocna (odstupanje=stani): generated
  196/197; FULL W67.5 CF/ekviv/accept(Q<=2)
  0.872/172/141 i 0.656/129/60; W75 0.488/92/38 i
  0.156/26/1; K0 CF zaokruzen 0.159/0.053.
  Dostatnost S0_STRICT: TR>=0.50 i CI Delta_core>0 na
  oba k (W67.5).
  Pobjeda nad nullovima: CF(S0_STRICT)-CF(kontrola)
  >=0.02 i donja granica uparenog CI95>0 za svaku od
  K1/K2/K3/K4/K8 na oba k.
  LI-7 PODRZAN samo ako dostatnost + sve pobjede.
  Ako S0_STRICT padne, a S0_CTX ima TR>=0.50 oba k:
  presuda "REL_B+ConPsi nisu dostatni sami; treba
  kontekst (REL_A/arhiva)". K5/K6/K7 dijagnostike:
  K5 obje polovice TR>=0.50 = hold-out robustnost;
  K6 TR i razlika prema S0 = pointer-specificnost;
  K7 razlika redoslijeda CI bez 0 = organizacija, ne
  samo skup komponenti.
Ograde unaprijed: generator/beam nose train kontekst;
ista data/CRN; jedna os CORR=4; beam raste s k;
okolinu/gramatiku/mamce dao dizajner; K5 polovice
n=40 bucnije; K6 nije pravo vrijeme; K2/K8 permutacije
ocuvaju multiskup, ne svaku statistiku.
"""
import json, os, random, sys
import numpy as np
from multiprocessing import Pool
for _p in ('a5-li6-minimal', 'a5-identity-rc',
           'a5-ablation-w675-w85', 'a5-coverage-scaling',
           'a5-cf-multi', 'a5-adversarial', 'a5-q-gate',
           'a5-retention'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_li6_minimal as L6
import test_a5_identity_rc as ID
import test_a5_ablation_w675_w85 as AB
from test_a5_coverage_scaling import gen_data
from test_a5_q_gate import BEAMS

REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
REPL = L6.REPL
NULLS = ['K1_RAND_RELB', 'K2_RAND_CONPSI', 'K3_RAND_MODULE',
         'K4_TOPOLOGY', 'K8_NULL_S0P']
PRIMARY = ['FULL', 'S0_STRICT', 'S0_CTX', 'S0_RELA'] + NULLS + \
          ['K5_HOLDOUT_H1', 'K5_HOLDOUT_H2', 'K6_SHIFT',
           'K7_RELFIRST', 'K7_CONFIRST']
SECONDARY = ['FULL', 'S0_STRICT', 'S0_CTX', 'K2_RAND_CONPSI',
             'K8_NULL_S0P']


class EnvErr:
    """errB izraza u zadanoj okolini, memoizirano."""
    def __init__(self, env):
        self.lit, self.ym, self.full, self.n = env
        self.memo = {}
        self.cache = {}

    def mask_e(self, x):
        m = self.memo.get(x)
        if m is not None:
            return m
        if x[0] == 'lit':
            m = self.lit[x[1]] if not x[2] else \
                (~self.lit[x[1]]) & self.full
        elif x[0] == 'not':
            m = (~self.mask_e(x[1])) & self.full
        elif x[0] == 'and':
            m = self.mask_e(x[1]) & self.mask_e(x[2])
        else:
            m = self.mask_e(x[1]) | self.mask_e(x[2])
        self.memo[x] = m
        return m

    def err(self, e):
        v = self.cache.get(e)
        if v is None:
            v = (self.mask_e(e) ^ self.ym).bit_count() / self.n
            self.cache[e] = v
        return v


def half_env(env, hi):
    lit, ym, full, n = env
    hm = ((1 << 40) - 1) << 40 if hi else (1 << 40) - 1
    return ([l & hm for l in lit], ym & hm, hm, 40)


def varperm_env(env, seed):
    lit, ym, full, n = env
    rng = random.Random(seed)
    perm = list(range(len(lit)))
    rng.shuffle(perm)
    return ([lit[p] for p in perm], ym, full, n)


def beam_reps(base):
    """Po beam maski: min-seq min-size reprezentant i lista."""
    out = {}
    for i in base.beam_set:
        items = sorted(base.mp[i], key=lambda t: t[1])
        out[i] = items
    return out


def pick_errb(base, breps, ee, wA=0.0):
    """Argmin wA*errA + errB/2 medju beam maskama,
    reprezentant biran istim scoreom (errA isti po maski)."""
    best = None
    for i, items in breps.items():
        for e, seq in items:
            s = wA * base.errA[i] + ee.err(e) / 2
            if best is None or (s, seq) < (best[0], best[1]):
                best = (s, seq, e)
    return best[2]


def record(e, d, ref_leader, base):
    met = AB.metrics(e, d)
    return {'cf': float(met['cf']), 'equiv': bool(met['equiv']),
            'size': int(base.expr_sz(e)),
            'I_leader': bool(e == ref_leader)}


def run_rep(args):
    k, rep, d, envs, envs_next = args
    pool, state, generated, evaluated = AB.search_state(
        d, k, BEAMS[k])
    base = L6.Base(k, d, pool, state)
    breps = beam_reps(base)
    beam_idx = sorted(base.beam_set)
    # referenca W50 puni aparat
    ref_best, _ = L6.Selector(base, envs[ID.name(50)]).select(L6.V())
    ref_leader = ref_best[2]
    base_e = min(pool.values(), key=lambda t: t[0])[1]
    res = {'generated': generated,
           'K0': {'cf': float(AB.metrics(base_e, d)['cf']),
                  'equiv': bool(AB.metrics(base_e, d)['equiv'])}}

    def seed(tag):
        return 20261500 + 100000 * k + 100 * rep + tag

    for w, names in ((67.5, PRIMARY), (75, SECONDARY)):
        env = envs[ID.name(w)]
        ee = EnvErr(env)
        sel = L6.Selector(base, env)
        # FULL (replikacija + Q accept)
        best, mem = sel.select(L6.V())
        r = record(best[2], d, ref_leader, base)
        r['Q'] = len(mem)
        res[f'W{w}_FULL'] = r
        # S0 obitelj
        res[f'W{w}_S0_STRICT'] = record(
            pick_errb(base, breps, ee), d, ref_leader, base)
        b_ctx, _ = sel.select(L6.V(eps=0.0, sp=0.0))
        res[f'W{w}_S0_CTX'] = record(b_ctx[2], d, ref_leader, base)
        res[f'W{w}_S0_RELA'] = record(
            pick_errb(base, breps, ee, wA=0.5), d, ref_leader, base)
        # K2 permutacija mapiranja (dijeli je i K8)
        rng2 = random.Random(seed(2))
        perm_idx = beam_idx[:]
        rng2.shuffle(perm_idx)
        perm_map = dict(zip(beam_idx, perm_idx))
        if 'K1_RAND_RELB' in names:
            ee1 = EnvErr(AB.permuted_env(env, seed(1)))
            res[f'W{w}_K1_RAND_RELB'] = record(
                pick_errb(base, breps, ee1), d, ref_leader, base)
        if 'K2_RAND_CONPSI' in names:
            # vodja: argmin errB permutiranog reprezentanta
            best2 = None
            for i in beam_idx:
                e, seq = breps[perm_map[i]][0]
                s = ee.err(e) / 2
                if best2 is None or (s, seq) < (best2[0], best2[1]):
                    best2 = (s, seq, e)
            res[f'W{w}_K2_RAND_CONPSI'] = record(
                best2[2], d, ref_leader, base)
        if 'K3_RAND_MODULE' in names:
            rng3 = random.Random(seed(3))
            i3 = min(beam_idx, key=lambda i: rng3.random())
            res[f'W{w}_K3_RAND_MODULE'] = record(
                breps[i3][0][0], d, ref_leader, base)
        if 'K4_TOPOLOGY' in names:
            i4 = min(beam_idx,
                     key=lambda i: (base.sz_min[i], breps[i][0][1]))
            res[f'W{w}_K4_TOPOLOGY'] = record(
                breps[i4][0][0], d, ref_leader, base)
        if 'K5_HOLDOUT_H1' in names:
            for tag, hi in (('K5_HOLDOUT_H1', False),
                            ('K5_HOLDOUT_H2', True)):
                ee5 = EnvErr(half_env(env, hi))
                res[f'W{w}_{tag}'] = record(
                    pick_errb(base, breps, ee5), d, ref_leader, base)
        if 'K6_SHIFT' in names:
            ee6 = EnvErr(envs_next[ID.name(w)])
            res[f'W{w}_K6_SHIFT'] = record(
                pick_errb(base, breps, ee6), d, ref_leader, base)
        if 'K7_RELFIRST' in names:
            # po maski najbolji (errB, seq) reprezentant
            cand = []
            for i in beam_idx:
                e, seq = min(breps[i],
                             key=lambda t: (ee.err(t[0]), t[1]))
                cand.append((ee.err(e), base.sz_min[i], seq, e))
            e_rel = min(cand, key=lambda t: (t[0], t[1], t[2]))[3]
            e_con = min(cand, key=lambda t: (t[1], t[0], t[2]))[3]
            res[f'W{w}_K7_RELFIRST'] = record(
                e_rel, d, ref_leader, base)
            res[f'W{w}_K7_CONFIRST'] = record(
                e_con, d, ref_leader, base)
        if 'K8_NULL_S0P' in names:
            ee8 = EnvErr(varperm_env(env, seed(8)))
            best8 = None
            for i in beam_idx:
                e, seq = breps[perm_map[i]][0]
                s = ee8.err(e) / 2
                if best8 is None or (s, seq) < (best8[0], best8[1]):
                    best8 = (s, seq, e)
            res[f'W{w}_K8_NULL_S0P'] = record(
                best8[2], d, ref_leader, base)
    return res


def boot_mean_ci(a, seed, B=10000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    bm = a[idx].mean(axis=1)
    return [float(np.percentile(bm, 2.5)),
            float(np.percentile(bm, 97.5))], bm


def boot_ratio(num, den, seed, B=10000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(B, len(num)))
    with np.errstate(divide='ignore', invalid='ignore'):
        r = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    r = r[np.isfinite(r)]
    return [float(np.percentile(r, 2.5)),
            float(np.percentile(r, 97.5))]


def analyze(k, reps):
    gen = sum(r['generated'] for r in reps)
    print(f"\n=== k={k} BEAM={BEAMS[k]} generated "
          f"{gen}/{REPL[k]['gen']} ===")
    assert gen == REPL[k]['gen']
    k0 = np.array([r['K0']['cf'] for r in reps])
    print(f"K0 CF {k0.mean():.3f}/{REPL[k]['k0']}")
    assert round(float(k0.mean()), 3) == REPL[k]['k0']
    out = {'k': k, 'generated': gen, 'k0_cf': float(k0.mean()),
           'cells': {}}
    for w, names in ((67.5, PRIMARY), (75, SECONDARY)):
        full = [r[f'W{w}_FULL'] for r in reps]
        cf = float(np.mean([x['cf'] for x in full]))
        eq = sum(x['equiv'] for x in full)
        acc = sum(x['Q'] <= 2 for x in full)
        exp = REPL[k][w]
        ok = (round(cf, 3), eq, acc) == exp
        print(f"Replikacija W{w} FULL CF {cf:.3f}/{exp[0]} "
              f"ekviv {eq}/{exp[1]} accept {acc}/{exp[2]} -> "
              f"{'OK' if ok else 'ODSTUPANJE'}")
        assert ok
        den = np.array([x['cf'] for x in full]) - k0
        s0 = np.array([r[f'W{w}_S0_STRICT']['cf'] for r in reps])
        cell = {}
        for name in names:
            rows = [r[f'W{w}_{name}'] for r in reps]
            cfs = np.array([x['cf'] for x in rows])
            dcore = cfs - k0
            dci, _ = boot_mean_ci(dcore, 20261510 + k)
            diff = s0 - cfs
            diff_ci, bm = boot_mean_ci(diff, 20261520 + k)
            cell[name] = {
                'cf': float(cfs.mean()),
                'equiv_n': int(sum(x['equiv'] for x in rows)),
                'size': float(np.mean([x['size'] for x in rows])),
                'I_leader': float(np.mean(
                    [x['I_leader'] for x in rows])),
                'dcore': float(dcore.mean()), 'dcore_ci': dci,
                'tr': float(dcore.mean() / den.mean()),
                'tr_ci': boot_ratio(dcore, den, 20261530 + k),
                'diff_vs_s0strict': float(diff.mean()),
                'diff_ci': diff_ci,
                'diff_p_le0': float((np.sum(bm <= 0) + 1) /
                                    (len(bm) + 1)),
            }
            c = cell[name]
            print(f"W{w} {name:16s} CF {c['cf']:.3f} ekviv "
                  f"{c['equiv_n']:3d} size {c['size']:.2f} "
                  f"Ivod {c['I_leader']:.3f} dCore "
                  f"{c['dcore']:+.3f} CI[{dci[0]:+.3f},{dci[1]:+.3f}] "
                  f"TR {c['tr']:.3f} CI[{c['tr_ci'][0]:.3f},"
                  f"{c['tr_ci'][1]:.3f}] S0-ovo "
                  f"{c['diff_vs_s0strict']:+.3f} "
                  f"CI[{diff_ci[0]:+.3f},{diff_ci[1]:+.3f}]")
        out['cells'][str(w)] = cell
    return out


def holm(pvals):
    """Holm korekcija; vraca prilagodjene p u izvornom redu."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('LI-7 dostatnost s kontrolama K1-K8, 200 '
          'ponavljanja po k, kriteriji prije pokretanja, '
          'prijedlog nije kanon' + (' [QUICK 2]' if quick else ''),
          flush=True)
    results = {}
    for k in ks:
        data = gen_data(k)
        envs = ID.gen_envs_grid(k)
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], envs[rep],
                 envs[(rep + 1) % REPS]) for rep in range(n)]
        if quick:
            with Pool(2) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, r['generated'],
                      {key: (round(v['cf'], 3), v['equiv'])
                       for key, v in r.items()
                       if isinstance(v, dict)})
            continue
        cache = f'{HERE}/cache_li7_k{k}.json'
        reps = json.load(open(cache)) if os.path.exists(cache) else []
        print(f'Cache k={k}: {len(reps)}/{REPS}', flush=True)
        with Pool(int(os.environ.get('POOL_N', '4'))) as p:
            while len(reps) < REPS:
                chunk = args[len(reps):len(reps) + 10]
                reps.extend(p.map(run_rep, chunk))
                json.dump(reps, open(cache, 'w'))
                print(f'Napredak k={k}: {len(reps)}/{REPS}',
                      flush=True)
        results[k] = analyze(k, reps)
    if quick:
        return
    # Holm primarna obitelj: S0_STRICT - null, W67.5, 5x2
    keys = [(k, n) for k in (8, 16) for n in NULLS]
    pvals = [results[k]['cells']['67.5'][n]['diff_p_le0']
             for k, n in keys]
    adj = holm(pvals)
    holm_out = {f'k{k}_{n}': a for (k, n), a in zip(keys, adj)}
    print('\n=== Holm (primarna obitelj 10 razlika) ===')
    for (k, n), p, a in zip(keys, pvals, adj):
        print(f'k{k} S0-{n}: p={p:.4f} Holm={a:.4f}')
    suff = {}
    beats = {}
    for k in (8, 16):
        cell = results[k]['cells']['67.5']
        s0 = cell['S0_STRICT']
        suff[k] = bool(s0['tr'] >= 0.50 and s0['dcore_ci'][0] > 0)
        beats[k] = {n: bool(cell[n]['diff_vs_s0strict'] >= 0.02
                            and cell[n]['diff_ci'][0] > 0)
                    for n in NULLS}
    ctx_ok = all(results[k]['cells']['67.5']['S0_CTX']['tr'] >= 0.50
                 for k in (8, 16))
    supported = all(suff.values()) and \
        all(all(b.values()) for b in beats.values())
    if supported:
        verdict = ('LI-7 PODRZAN: S0=REL_B+ConPsi dostatan '
                   '(TR>=0.5 oba k) i bolji od svih nullova '
                   'K1/K2/K3/K4/K8 oba k')
    elif not all(suff.values()) and ctx_ok:
        verdict = ('LI-7 NIJE PODRZAN za S0 sam: REL_B+ConPsi '
                   'nisu dostatni sami; kontekst (REL_A/arhiva, '
                   'S0_CTX TR>=0.5 oba k) nosi efekt')
    else:
        verdict = ('LI-7 NIJE PODRZAN: dostatnost i/ili '
                   'pobjede nad nullovima ne prolaze oba k')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(f'Dostatnost S0_STRICT po k: {suff}')
    print(f'Pobjede nad nullovima po k: {beats}')
    print(f'S0_CTX TR>=0.5 oba k: {ctx_ok}')
    print(verdict)
    json.dump({'results': results, 'holm': holm_out,
               'sufficiency': suff, 'beats': beats,
               'ctx_ok': ctx_ok, 'verdict': verdict},
              open(f'{HERE}/rezultati_li7_sufficiency.json', 'w'),
              indent=1, default=str)


if __name__ == '__main__':
    main()
