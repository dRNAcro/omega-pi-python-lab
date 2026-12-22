#!/usr/bin/env python3
"""
CF(K) blizu granice (A5 stability) - STVARNO, PRIJEDLOG,
nije kanon. 2026-12-15. Copilotov prijedlog nakon presude
glatke granice: skaliranje K uz fiksnu tocku blizu granice,
W70 CORR6 i W75 CORR6, K=2,4,8,16,32; postoji li optimalni
K nakon kojeg dodatna sirina postaje stetna.

VAZNA NAPOMENA O NOTACIJI (zapisana prije pokretanja):
u ovom aparatu k = broj spurious mamaca (S-os), a sirina
pretrage je BEAM, zaseban parametar. Copilotova formulacija
"sirina pretrage" mjesa k i beam; test mjeri CF(k) uz beam
raspored dolje, pa je ucinkak k operativan za taj raspored,
ne cisti ucinkak broja mamaca ni cisti ucinkak sirine.

OPERACIONALIZACIJA (zapisana prije pokretanja):
  Identican aparat kao 2D karta W x CORR: S-os, Y=A XOR C,
  mamci 90% trening / 10% nakon flipa, n_train=160, 5%
  suma, n_test=500, ROUNDS=3, MDL, R1 pretraga, dedup slot
  po maski (MDL, stability-env, dolazak), m=1, bocni kanal,
  zavrsna selekcija min stability-env. 200 ponavljanja po k,
  CRN seed 20261226 za drugu okolinu (n=80, sum 5%), ista
  arhiva za sve tocke unutar k (upareno), usporedba medu k
  nije uparena.
  k = 2,4,8,16,32. BEAM raspored: k2=16, k4=32 (beam80 iz
  coverage scalinga), k8=128, k16=512 (replikacijski
  raspored karte), k32=512 (CAP zapisan unaprijed zbog
  cijene; generacija/coverage/B60 dijagnosticiraju cap).
  Tocke druge okoline (agree%, CORR%):
    B60    (60,0)  sidro bez stresa
    W65C4  (65,4)  blizu granice (k8 PASS, k16 FAIL na Acc)
    W70C3  (70,3)  blizu granice (k8 PASS, k16 FAIL)
    W70C6  (70,6)  Copilotova tocka (duboko iza granice)
    W75C6  (75,6)  Copilotova tocka (duboko iza granice)

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacije tocne (coverage, CF 3 decimale) iz 2D karte:
    k8:  B60 196/0.990, W65C4 195/0.954, W70C3 194/0.877,
         W70C6 171/0.548, W75C6 129/0.242
    k16: B60 197/0.993, W65C4 189/0.839, W70C3 165/0.618,
         W70C6 76/0.180, W75C6 20/0.049
    Odstupanje = test staje.
  PASS po (k,tocka): CF>=0.80 i Acc_after>=0.85.
  Optimalni k* po tocki = argmax srednjeg CF.
  Hipoteza "veci k steti u degradiranim uvjetima"
  PODRZANA na tocki ako: (a) CF monotono ne raste s k do
  tolerancije 0.02, i (b) CF(k=2)-CF(k=32) >= 0.10 uz
  bootstrap 95% CI razlike (neupareno) iznad 0.
  Unutarnji optimum (k* nije rub) prijavljuje se odvojeno:
  postoji samo ako CF(k*) nadmasuje oba susjeda za >0.02.
  B60 valjanost: CF>=0.95 ocekuje se za k<=16; k32 se
  prijavljuje kakav jest (cap dijagnostika).
  Uz to: generated/coverage/survival/ekviv./spurious po
  (k,tocka), bootstrap CI za CF, evaluacije pretrage.
Ograda unaprijed: okolinu/tocke dao dizajner, korupcija
simetricna, epsilon netestiran; k i beam konfounderi,
k32 beam capiran na 512.
PILOT NAPOMENA (prije punog pokretanja, kriteriji
nepromijenjeni): --quick (2 ponavljanja) pokazao je da se
pri k32/beam512 ekvivalentan izraz ne generira; dodatni
pilot k32/beam1024 na prvih 16 ponavljanja: generated
0/16, B60 CF 0.072, 2.40M evaluacija/ponavljanje. Beam
1024 dakle ne spasava generaciju pri k32, pa cap 512
ostaje i k32 se tumaci kroz generated/B60 dijagnostiku.
"""
import random, statistics, sys
from functools import lru_cache
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-retention')
import test_a5_adversarial_izvan_xor as M
import test_a5_retention_ablation as R
from test_a5_cf_multi import vars_of
from test_a5_coverage_scaling import gen_data, wilson, masks_of
from test_a5_retention_ablation import eval_pick, SIZE_PENALTY

@lru_cache(maxsize=None)
def is_equiv(e):
    """Tocna ekvivalencija s A XOR C; dinamicka velicina
    (izvorna ima lit=[0]*18, puca za k=32)."""
    vs = sorted(vars_of(e) | {0, 1})
    pos = {v: i for i, v in enumerate(vs)}
    n_all = 1 << len(vs)
    full = (1 << n_all) - 1
    lit = [0] * (max(vs) + 1)
    for v in vs:
        block = 1 << pos[v]
        m = ((1 << block) - 1) << block
        shift = 2 * block
        while shift < n_all:
            m |= m << shift
            shift *= 2
        lit[v] = m
    return M.eval_mask(e, lit, full) == (lit[0] ^ lit[1])

R.is_equiv = is_equiv  # search_r1 koristi modul-global

REPS = 200
KS = [2, 4, 8, 16, 32]
BEAMS = {2: 16, 4: 32, 8: 128, 16: 512, 32: 512}
PASS_CF, PASS_ACC = 0.80, 0.85
POINTS = [('W65C4', 65, 4), ('W70C3', 70, 3),
          ('W70C6', 70, 6), ('W75C6', 75, 6)]
VARIANTS = ['B60'] + [p[0] for p in POINTS]
REPLICATION = {
    8: {'B60': (196, 0.990), 'W65C4': (195, 0.954),
        'W70C3': (194, 0.877), 'W70C6': (171, 0.548),
        'W75C6': (129, 0.242)},
    16: {'B60': (197, 0.993), 'W65C4': (189, 0.839),
         'W70C3': (165, 0.618), 'W70C6': (76, 0.180),
         'W75C6': (20, 0.049)},
}

def gen_env_variants(k):
    """Isti bazni izvucaji/CRN kao 2D karta (seed 20261226);
    gradi samo potrebne tocke (deterministicki po tocki)."""
    rng = random.Random(20261226)
    spur = list(range(2, 2 + k))
    out = []
    for _ in range(REPS):
        base = []
        for _ in range(80):
            a, c = rng.randrange(2), rng.randrange(2)
            lab = a ^ c
            u_spur = [rng.random() for _ in spur]
            u_noise = rng.random()
            u_flip = [rng.random(), rng.random()]
            base.append((a, c, lab, u_spur, u_noise, u_flip))
        def build(agree, flip):
            X, y = [], []
            for a, c, lab, u_spur, u_noise, u_flip in base:
                x = [a, c] + [0] * k
                if u_flip[0] < flip:
                    x[0] = 1 - x[0]
                if u_flip[1] < flip:
                    x[1] = 1 - x[1]
                for idx, j in enumerate(spur):
                    x[j] = lab if u_spur[idx] < agree else 1 - lab
                yy = 1 - lab if u_noise < M.LABEL_NOISE else lab
                X.append(x); y.append(yy)
            lit, ym, full = masks_of(X, y, 2 + k)
            return (lit, ym, full, 80)
        out.append({name: build(a / 100, p / 100)
                    for name, a, p in POINTS})
    return out

def run_rep(args):
    k, beam, d, envs = args
    spur = set(range(2, 2 + k))
    pool, archive, whitelist, generated, retained_r1, \
        first_hit, evaluated = R.search_r1(d, k, beam)
    clean = d['clean']
    state = {}
    for seq, (mask, e, sz, err_a) in enumerate(archive):
        st = state.get(mask)
        if st is None:
            state[mask] = [sz, {e: seq}]
        elif sz < st[0]:
            st[0] = sz
            st[1] = {e: seq}
        elif sz == st[0] and e not in st[1]:
            st[1][e] = seq
    masks_sorted = sorted(
        ((mask, sz, (mask ^ d['ym']).bit_count() / M.N_TRAIN, mp)
         for mask, (sz, mp) in state.items()),
        key=lambda t: t[2] / 2 + SIZE_PENALTY * t[1])
    env_all = dict(envs)
    lit_b, ym_b, full_b = d['envb']
    env_all['B60'] = (lit_b, ym_b, full_b, 80)
    res = {'generated': generated, 'evaluated': evaluated}
    for var in VARIANTS:
        lit_e, ym_e, full_e, n_e = env_all[var]
        memo = {}
        stab_cache = {}
        actual = [0]
        def mask_e(x):
            m = memo.get(id(x))
            if m is not None:
                return m
            if x[0] == 'lit':
                m = lit_e[x[1]] if not x[2] else (~lit_e[x[1]]) & full_e
            elif x[0] == 'not':
                m = (~mask_e(x[1])) & full_e
            elif x[0] == 'and':
                m = mask_e(x[1]) & mask_e(x[2])
            else:
                m = mask_e(x[1]) | mask_e(x[2])
            memo[id(x)] = m
            return m
        def stab(e, err_a, sz):
            s = stab_cache.get(id(e))
            if s is None:
                err_e = (mask_e(e) ^ ym_e).bit_count() / n_e
                s = (err_a + err_e) / 2 + SIZE_PENALTY * sz
                stab_cache[id(e)] = s
                actual[0] += 1
            return s
        rank_equiv = None
        coverage = False
        best_s, best_seq, best_e = None, None, None
        if clean in state:
            csz, cmap = state[clean]
            cerr = (clean ^ d['ym']).bit_count() / M.N_TRAIN
            scored = sorted(
                ((stab(e, cerr, csz), seq, e)
                 for e, seq in cmap.items()),
                key=lambda t: (t[0], t[1]))
            best_s, best_seq, best_e = scored[0]
            coverage = bool(is_equiv(best_e))
            for i, (s, seq, e) in enumerate(scored):
                if is_equiv(e):
                    rank_equiv = i + 1
                    break
        for mask, sz, err_a, mp in masks_sorted:
            if mask == clean:
                continue
            if best_s is not None and \
                    err_a / 2 + SIZE_PENALTY * sz > best_s:
                break
            for e, seq in mp.items():
                s = stab(e, err_a, sz)
                if best_s is None or s < best_s or \
                        (s == best_s and seq < best_seq):
                    best_s, best_seq, best_e = s, seq, e
        ab, aa, cf = eval_pick(best_e, d)
        res[var] = {
            'coverage': coverage, 'rank_equiv': rank_equiv,
            'ab': ab, 'aa': aa, 'cf': cf,
            'equiv_pick': bool(is_equiv(best_e)),
            'spur_pick': bool(vars_of(best_e) & spur),
            'actual_evals': actual[0],
        }
    return res

def main():
    quick = '--quick' in sys.argv
    print(f"CF(K) blizu granice (A5 stability), {REPS} "
          f"ponavljanja po k, kriteriji zapisani prije "
          f"pokretanja" + (" [QUICK: 2 ponavljanja]" if quick else ""))
    results = {}
    for k in KS:
        beam = BEAMS[k]
        data = gen_data(k)
        envs = gen_env_variants(k)
        if quick:
            data, envs = data[:2], envs[:2]
        args = [(k, beam, d, e) for d, e in zip(data, envs)]
        with Pool(4) as p:
            reps = p.map(run_rep, args)
        if quick:
            for r in reps:
                print(k, 'gen', r['generated'], 'eval', r['evaluated'],
                      {v: (r[v]['coverage'], round(r[v]['cf'], 3))
                       for v in VARIANTS})
            continue
        gen = sum(r['generated'] for r in reps)
        print(f"\nk={k} BEAM={beam}: generated {gen}/{REPS}; "
              f"evaluacija pretrage sr. "
              f"{statistics.mean(r['evaluated'] for r in reps):.0f}")
        results[k] = {}
        for var in VARIANTS:
            cov = sum(r[var]['coverage'] for r in reps)
            cfs = [r[var]['cf'] for r in reps]
            cf_m = statistics.mean(cfs)
            aa_m = statistics.mean(r[var]['aa'] for r in reps)
            ab_m = statistics.mean(r[var]['ab'] for r in reps)
            lo, hi = M.bootstrap_ci(cfs, random.Random(999))
            wlo, whi = wilson(cov, REPS)
            verdict = ('PASS' if cf_m >= PASS_CF and aa_m >= PASS_ACC
                       else 'FAIL')
            print(f"  {var:8s}: coverage {cov}/{REPS}={cov/REPS:.3f} "
                  f"Wilson [{wlo:.3f}, {whi:.3f}]; survival "
                  f"{cov}/{gen}={cov/gen if gen else 0:.3f}; "
                  f"Acc {ab_m:.3f}->{aa_m:.3f} CF {cf_m:.3f} "
                  f"CI [{lo:.3f}, {hi:.3f}] {verdict}; ekviv. "
                  f"{sum(r[var]['equiv_pick'] for r in reps)}/{REPS}, "
                  f"spurious "
                  f"{sum(r[var]['spur_pick'] for r in reps)}/{REPS}")
            results[k][var] = {'cf': cf_m, 'aa': aa_m,
                               'verdict': verdict, 'cov': cov,
                               'gen': gen, 'cfs': cfs}
        for var, (exp_cov, exp_cf) in REPLICATION.get(k, {}).items():
            got = results[k][var]
            ok = (got['cov'] == exp_cov
                  and round(got['cf'], 3) == exp_cf)
            print(f"  Replikacija {var} k={k}: coverage {got['cov']} "
                  f"(ocekivano {exp_cov}), CF {got['cf']:.3f} "
                  f"(ocekivano {exp_cf}) -> "
                  + ("OK" if ok else "ODSTUPANJE"))
            if not ok:
                sys.exit(1)
    if quick:
        return
    print("\n=== CF(k) po tocki ===")
    print("tocka\\k " + " ".join(f"{k:>14d}" for k in KS))
    for var in VARIANTS:
        row = []
        for k in KS:
            r = results[k][var]
            mark = 'P' if r['verdict'] == 'PASS' else '.'
            row.append(f"{r['cf']:.3f}{mark:>2s}       ")
        print(f"{var:8s}" + " ".join(row))
    print("\n=== coverage(k) po tocki ===")
    for var in VARIANTS:
        print(f"{var:8s}" + " ".join(
            f"{results[k][var]['cov']:>14d}" for k in KS))
    print("\nPresuda po kriteriju prije pokretanja:")
    for var in VARIANTS:
        cfs = [results[k][var]['cf'] for k in KS]
        kstar = KS[max(range(len(KS)), key=lambda i: cfs[i])]
        rises = [(KS[i], KS[i + 1], cfs[i + 1] - cfs[i])
                 for i in range(len(KS) - 1)
                 if cfs[i + 1] - cfs[i] > 0.02]
        # neupareni bootstrap razlike k2-k32
        rng = random.Random(999)
        a = results[2][var]['cfs']
        b = results[32][var]['cfs']
        diffs = []
        for _ in range(2000):
            diffs.append(
                statistics.mean(rng.choice(a) for _ in a)
                - statistics.mean(rng.choice(b) for _ in b))
        diffs.sort()
        dlo, dhi = diffs[50], diffs[1949]
        drop = cfs[0] - cfs[-1]
        supported = (not rises) and drop >= 0.10 and dlo > 0
        interior = None
        i = KS.index(kstar)
        if 0 < i < len(KS) - 1 and cfs[i] - cfs[i - 1] > 0.02 \
                and cfs[i] - cfs[i + 1] > 0.02:
            interior = kstar
        print(f"  {var}: CF(k) " +
              "/".join(f"{c:.3f}" for c in cfs) +
              f"; k*={kstar}; rastovi>0.02: {rises}; "
              f"pad k2->k32 {drop:+.3f} CI [{dlo:+.3f}, {dhi:+.3f}]; "
              f"hipoteza veci-k-steti: "
              f"{'PODRZANA' if supported else 'NIJE PODRZANA'}; "
              f"unutarnji optimum: {interior}")

if __name__ == '__main__':
    main()
