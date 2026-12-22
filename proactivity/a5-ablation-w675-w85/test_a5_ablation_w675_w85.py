#!/usr/bin/env python3
"""
Ablation W67.5 -> W85 (A5 stability/Q-gate) - STVARNO,
PRIJEDLOG, nije kanon. 2026-12-15. Copilotov protokol
AR110: odvojiti degradaciju jezgre, Q-gatea, baznog
modela i podni efekt na tockama W67.5, W72.5, W77.5,
W82.5, W85 (CORR=4 fiksan, kao srednja celija), k=8
BEAM=128 / k=16 BEAM=512, 200 ponavljanja po k.

OPERACIONALIZACIJE ZAKLJUCANE PRIJE POKRETANJA (protokol
nije definirao bazni model, fallback odbijenih odluka ni
Score; bez fallbacka K1/K2 nemaju usporediv Score na svih
200 ponavljanja):
  Score = CF = Acc_after/Acc_before, sredina omjera po
    ponavljanju. Uz to Acc_after, recall i precision na
    after testu (n=500), udio ekvivalentnih izbora.
  K0 Base: isti R1 generator/pool, MDL izbor
    min(train_err + 0.008*velicina) iz zadrzanog poola,
    bez druge okoline/jezgre/gatea. Uvijek odlucuje.
  K3 Base+Core bez Q-gatea: postojeci stability aparat
    srednje celije (arhiva, dedup po maski + min velicina,
    stability tie-break, argmin stability scorea u drugoj
    okolini W x CORR4). Uvijek odlucuje.
  K1 Base+Core: isti izbor kao K3, ali Q-gate TQ=2
    (eps-kvorum 0.02): prihvati jezgru ako Q<=2, inace
    fallback na K0 bazni izbor. AR = udio prihvacenih.
  K2 Base+Random Core: ista arhitektura kao K1, ali
    ConPsi/stability signal je slucajan: oznake druge
    okoline permutirane su unutar ponavljanja/celije
    (prevalencija ocuvana, fiksni seed), a Q-score za
    gate permutiran je preko ponavljanja unutar (k,celija)
    prije primjene TQ=2 i fallbacka na K0.
  Delta_core = CF(K1)-CF(K0); Delta_real = CF(K1)-CF(K2);
    Delta_Q = CF(K1)-CF(K3); TR(W)=Delta_core(W)/
    Delta_core(W67.5). Upareni bootstrap 95% CI razlika
    i TR (10000, fiksni seed); Wilson CI za AR.
  Podna zona gatea: AR<0.05.

KRITERIJI ODLUKE (po k, prije pokretanja):
  Jezgra transferira: Delta_real>0 (sredina) i TR>0.5 u
    vecini (>1/2) transfer tocki W72.5/77.5/82.5/85.
  Jezgra degradira: Delta_real>0 na referenci i TR
    monotono ne raste (tol. 0.02) prema W85 uz TR(W85)<=0.5.
  Bazni model nosi: |Delta_real|<=0.02 ili CI sadrzi 0 u
    vecini svih 5 tocki, uz raspon CF(K0)<=0.05.
  Q-gate dominantan uzrok: AR padne ispod 0.05 i
    CF(K3)-CF(K1)>0 s uparenim CI iznad 0 u vecini
    podnih tocki. Mjesovita presuda je dopustena; kriteriji
    se ne prisiljavaju u jednu etiketu.
  Replikacija tocna (odstupanje = stani): generated
    196/197; K3 CF/ekviv/accept W67.5 0.872/172/141,
    W72.5 0.653/127/65, W85 0.071/6/2 (k=8) i
    0.656/129/60, 0.255/46/9, 0.032/0/0 (k=16).

Ograde unaprijed: K0/K1/K2/K3 dijele isti generator i
pool, pa test ne mjeri doprinos generacije; fallback na
K0 dio je definicije gated sustava i Delta_Q ovisi o
njemu; random core cuva arhitekturu i prevalenciju, ali
label-permutacija mijenja i raspodjelu stability scoreova;
okolinu, gramatiku i mamce dao dizajner; beam raste s k;
jedna os CORR=4.
"""
import json, math, os, random, statistics, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-retention')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-q-gate')
import test_a5_adversarial_izvan_xor as M
from test_a5_coverage_scaling import gen_data, masks_of, wilson, is_equiv
from test_a5_retention_ablation import SIZE_PENALTY
from test_a5_q_gate import BEAMS, EPS_MAIN

REPS = 200
AGREES = [67.5, 72.5, 77.5, 82.5, 85]
def name(a):
    a = int(a) if float(a).is_integer() else a
    return f'W{a}C4'
NAMES = [name(a) for a in AGREES]
REF = NAMES[0]
REPLICATION = {
    8: {'generated': 196, 'W67.5C4': (0.872, 172, 141),
        'W72.5C4': (0.653, 127, 65), 'W85C4': (0.071, 6, 2)},
    16: {'generated': 197, 'W67.5C4': (0.656, 129, 60),
         'W72.5C4': (0.255, 46, 9), 'W85C4': (0.032, 0, 0)},
}

def gen_envs(k):
    """Isti bazni izvucaji/CRN kao srednja celija."""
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
        def build(agree, flip=0.04):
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
        out.append({name(a): build(a / 100) for a in AGREES})
    return out

def search_state(d, k, beam):
    """Tocna R1 trajektorija search_r1, ali bez pohrane
    cijele arhive: odrzava pool i state (maska -> min
    velicina + izrazi min velicine s prvim seq), sto je
    tocno ono sto analyze() srednje celije koristi."""
    lit, ym, full, clean = d['lit'], d['ym'], d['full'], d['clean']
    n_vars = 2 + k
    literals = [('lit', v, neg) for v in range(n_vars)
                for neg in (False, True)]
    lit_masks = [lit[v] if not neg else (~lit[v]) & full
                 for v in range(n_vars) for neg in (False, True)]
    pool = {}
    state = {}
    evaluated = 0
    generated = False
    def consider(e, mask, sz):
        nonlocal evaluated, generated
        seq = evaluated
        evaluated += 1
        err_a = (mask ^ ym).bit_count() / M.N_TRAIN
        if mask == clean and not generated and is_equiv(e):
            generated = True
        st = state.get(mask)
        if st is None:
            state[mask] = [sz, {e: seq}]
        elif sz < st[0]:
            st[0] = sz; st[1] = {e: seq}
        elif sz == st[0] and e not in st[1]:
            st[1][e] = seq
        s = err_a + SIZE_PENALTY * sz
        cur = pool.get(mask)
        if cur is None or s < cur[0]:
            pool[mask] = (s, e, sz)
    for e, m in zip(literals, lit_masks):
        consider(e, m, 1)
    for _ in range(M.ROUNDS):
        beam_items = sorted(pool.items(), key=lambda kv: kv[1][0])[:beam]
        seeds = [(e, m, sz) for m, (s, e, sz) in beam_items]
        seeds += [(e, m, 1) for e, m in zip(literals, lit_masks)]
        new = [(('not', e), (~m) & full, sz + 1)
               for e, m, sz in seeds]
        for i in range(len(seeds)):
            e1, m1, s1 = seeds[i]
            for j in range(i + 1, len(seeds)):
                e2, m2, s2 = seeds[j]
                new.append((('and', e1, e2), m1 & m2, s1 + s2 + 1))
                new.append((('or', e1, e2), m1 | m2, s1 + s2 + 1))
        for e, m, sz in new:
            consider(e, m, sz)
    return pool, state, generated, evaluated

def analyze_pick(k, d, state, masks_sorted, env):
    """Ista logika odlucivanja kao analyze() Q-gate testa;
    vraca i izabrani izraz. Q = eps-kvorum (eps=0.02)."""
    lit_e, ym_e, full_e, n_e = env
    memo = {}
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
    def winner(mask, sz, err_a, mp):
        cand = None
        for e, seq in mp.items():
            err_e = (mask_e(e) ^ ym_e).bit_count() / n_e
            s = (err_a + err_e) / 2 + SIZE_PENALTY * sz
            if cand is None or (s, seq) < (cand[0], cand[1]):
                cand = (s, seq, e, mask)
        return cand
    clean = d['clean']
    coverage = False
    best = None
    members = []
    if clean in state:
        sz, mp = state[clean]
        err_a = (clean ^ d['ym']).bit_count() / M.N_TRAIN
        cand = winner(clean, sz, err_a, mp)
        coverage = bool(is_equiv(cand[2]))
        best = cand
        members.append(cand)
    for mask, sz, err_a, mp in masks_sorted:
        if mask == clean:
            continue
        bound = err_a / 2 + SIZE_PENALTY * sz
        if best is not None and bound > best[0] + 0.03:
            break
        cand = winner(mask, sz, err_a, mp)
        if best is None or (cand[0], cand[1]) < (best[0], best[1]):
            best = cand
        if cand[0] <= best[0] + 0.03:
            members.append(cand)
    mem = [c for c in members if c[0] <= best[0] + EPS_MAIN]
    return best[2], len(mem), coverage

def metrics(e, d):
    lit_b, ym_b, full_b = d['before']
    lit_a, ym_a, full_a = d['after']
    pred_b = M.eval_mask(e, lit_b, full_b)
    pred_a = M.eval_mask(e, lit_a, full_a)
    ab = 1 - (pred_b ^ ym_b).bit_count() / M.N_TEST
    aa = 1 - (pred_a ^ ym_a).bit_count() / M.N_TEST
    tp = (pred_a & ym_a).bit_count()
    fp = (pred_a & ~ym_a & full_a).bit_count()
    fn = (~pred_a & ym_a & full_a).bit_count()
    return {'cf': aa / ab, 'aa': aa, 'ab': ab,
            'recall': tp / (tp + fn) if tp + fn else 0.0,
            'precision': tp / (tp + fp) if tp + fp else 0.0,
            'equiv': bool(is_equiv(e))}

def permuted_env(env, seed):
    lit, ym, full, n = env
    rng = random.Random(seed)
    perm = list(range(n)); rng.shuffle(perm)
    ym2 = 0
    for i, j in enumerate(perm):
        if (ym >> j) & 1:
            ym2 |= 1 << i
    return (lit, ym2, full, n)

def run_rep(args):
    k, rep, d, envs = args
    pool, state, generated, evaluated = search_state(d, k, BEAMS[k])
    masks_sorted = sorted(
        ((mask, sz, (mask ^ d['ym']).bit_count() / M.N_TRAIN, mp)
         for mask, (sz, mp) in state.items()),
        key=lambda t: t[2] / 2 + SIZE_PENALTY * t[1])
    base_e = min(pool.values(), key=lambda t: t[0])[1]
    base = metrics(base_e, d)
    res = {'generated': generated, 'evaluated': evaluated}
    for ci, var in enumerate(NAMES):
        e3, q1, cov = analyze_pick(k, d, state, masks_sorted, envs[var])
        env_r = permuted_env(envs[var],
                             20261215 + 100000 * k + 1000 * rep + ci)
        e2, q2, _ = analyze_pick(k, d, state, masks_sorted, env_r)
        res[var] = {'K0': base, 'K3': metrics(e3, d),
                    'K2core': metrics(e2, d),
                    'Q1': q1, 'Q2': q2, 'coverage': cov}
    return res

def boot_ci(vals, seed=20261215, B=10000):
    a = np.array(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    means = a[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def paired_diff_ci(a, b, seed=20261216):
    return boot_ci([x - y for x, y in zip(a, b)], seed=seed)

def finalize(reps, k):
    """K1 = K3 ako Q1<=2 inace K0. K2 = K2core ako
    permutirani Q2<=2 inace K0 (permutacija preko
    ponavljanja unutar celije, fiksni seed)."""
    out = []
    q2_perm = {}
    for ci, var in enumerate(NAMES):
        qs = [r[var]['Q2'] for r in reps]
        rng = random.Random(20261217 + 1000 * k + ci)
        rng.shuffle(qs)
        q2_perm[var] = qs
    for i, r in enumerate(reps):
        row = {'generated': r['generated']}
        for var in NAMES:
            c = r[var]
            row[var] = {
                'K0': c['K0'], 'K3': c['K3'],
                'K1': c['K3'] if c['Q1'] <= 2 else c['K0'],
                'K2': c['K2core'] if q2_perm[var][i] <= 2 else c['K0'],
                'Q1': c['Q1'], 'Q2perm': q2_perm[var][i],
                'coverage': c['coverage'],
            }
        out.append(row)
    return out

def summarize(reps, k):
    stats = {}
    for var in NAMES:
        s = {}
        for cfg in ('K0', 'K1', 'K2', 'K3'):
            rows = [r[var][cfg] for r in reps]
            s[cfg] = {
                'cf': statistics.mean(x['cf'] for x in rows),
                'cf_ci': boot_ci([x['cf'] for x in rows]),
                'aa': statistics.mean(x['aa'] for x in rows),
                'recall': statistics.mean(x['recall'] for x in rows),
                'precision': statistics.mean(x['precision'] for x in rows),
                'equiv': sum(x['equiv'] for x in rows),
            }
        cf = {cfg: [r[var][cfg]['cf'] for r in reps]
              for cfg in ('K0', 'K1', 'K2', 'K3')}
        s['d_core'] = s['K1']['cf'] - s['K0']['cf']
        s['d_core_ci'] = paired_diff_ci(cf['K1'], cf['K0'])
        s['d_real'] = s['K1']['cf'] - s['K2']['cf']
        s['d_real_ci'] = paired_diff_ci(cf['K1'], cf['K2'])
        s['d_q'] = s['K1']['cf'] - s['K3']['cf']
        s['d_q_ci'] = paired_diff_ci(cf['K1'], cf['K3'])
        s['d_core_ungated'] = s['K3']['cf'] - s['K0']['cf']
        accept = sum(1 for r in reps if r[var]['Q1'] <= 2)
        s['accept'] = accept
        s['ar'] = accept / len(reps)
        s['ar_ci'] = wilson(accept, len(reps))
        s['coverage'] = sum(r[var]['coverage'] for r in reps)
        stats[var] = s
    ref = stats[REF]['d_core']
    for var in NAMES:
        stats[var]['tr'] = (stats[var]['d_core'] / ref
                            if ref != 0 else float('nan'))
        # upareni bootstrap TR
        num = np.array([r[var]['K1']['cf'] - r[var]['K0']['cf']
                        for r in reps])
        den = np.array([r[REF]['K1']['cf'] - r[REF]['K0']['cf']
                        for r in reps])
        rng = np.random.default_rng(20261218)
        idx = rng.integers(0, len(reps), size=(10000, len(reps)))
        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = num[idx].mean(axis=1) / den[idx].mean(axis=1)
        ratios = ratios[np.isfinite(ratios)]
        stats[var]['tr_ci'] = (float(np.percentile(ratios, 2.5)),
                               float(np.percentile(ratios, 97.5))) \
            if len(ratios) else (float('nan'), float('nan'))
    return stats

def verdict(stats):
    transfer = NAMES[1:]
    tr_ok = sum(1 for v in transfer
                if stats[v]['d_real'] > 0 and stats[v]['tr'] > 0.5)
    transfers = tr_ok > len(transfer) / 2
    trs = [stats[v]['tr'] for v in NAMES]
    mono = all(trs[i + 1] <= trs[i] + 0.02 for i in range(len(trs) - 1))
    degrades = bool(stats[REF]['d_real'] > 0 and mono
                    and stats[NAMES[-1]]['tr'] <= 0.5)
    base_like = sum(1 for v in NAMES
                    if abs(stats[v]['d_real']) <= 0.02
                    or stats[v]['d_real_ci'][0] <= 0 <= stats[v]['d_real_ci'][1])
    k0_range = max(stats[v]['K0']['cf'] for v in NAMES) - \
        min(stats[v]['K0']['cf'] for v in NAMES)
    base_carries = bool(base_like > len(NAMES) / 2 and k0_range <= 0.05)
    floor = [v for v in NAMES if stats[v]['ar'] < 0.05]
    q_dom_points = [v for v in floor
                    if stats[v]['K3']['cf'] - stats[v]['K1']['cf'] > 0
                    and -stats[v]['d_q_ci'][1] > 0]
    q_dominant = bool(floor and len(q_dom_points) > len(floor) / 2)
    return {'transfers': transfers, 'tr_ok': tr_ok,
            'degrades': degrades, 'mono_tr': mono,
            'base_carries': base_carries, 'base_like': base_like,
            'k0_range': k0_range, 'floor': floor,
            'q_dominant': q_dominant, 'q_dom_points': q_dom_points}

def main():
    quick = '--quick' in sys.argv
    print(f"Ablation W67.5->W85 CORR4, {REPS} ponavljanja po k, "
          f"kriteriji zapisani prije pokretanja"
          + (" [QUICK: 2 ponavljanja]" if quick else ""), flush=True)
    all_verdicts = {}
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') else [8, 16]
    for k in ks:
        data = gen_data(k)
        envs = gen_envs(k)
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], envs[rep]) for rep in range(n)]
        if quick:
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                reps = p.map(run_rep, args)
            fin = finalize(reps, k)
            for r in fin:
                print(k, 'gen', r['generated'],
                      {v: (round(r[v]['K0']['cf'], 3),
                           round(r[v]['K1']['cf'], 3),
                           round(r[v]['K2']['cf'], 3),
                           round(r[v]['K3']['cf'], 3), r[v]['Q1'])
                       for v in NAMES})
            continue
        cache = os.path.join(os.path.dirname(__file__), f'cache_k{k}.json')
        reps = []
        if os.path.exists(cache):
            with open(cache) as f:
                reps = json.load(f)
            print(f"  Cache k={k}: {len(reps)}/{REPS}", flush=True)
        with Pool(int(os.environ.get('POOL_N', '4'))) as p:
            while len(reps) < REPS:
                chunk = args[len(reps):len(reps) + 10]
                reps.extend(p.map(run_rep, chunk))
                with open(cache, 'w') as f:
                    json.dump(reps, f)
                print(f"  Napredak k={k}: {len(reps)}/{REPS}", flush=True)
        fin = finalize(reps, k)
        gen = sum(r['generated'] for r in fin)
        stats = summarize(fin, k)
        print(f"\n=== k={k} BEAM={BEAMS[k]} generated {gen}/{REPS} ===")
        exp = REPLICATION[k]
        ok = gen == exp['generated']
        print(f"  Replikacija generated {gen} (ocekivano "
              f"{exp['generated']}) -> {'OK' if ok else 'ODSTUPANJE'}")
        if not ok:
            sys.exit(1)
        for var in ('W67.5C4', 'W72.5C4', 'W85C4'):
            e_cf, e_eq, e_acc = exp[var]
            s = stats[var]
            ok = (round(s['K3']['cf'], 3) == e_cf
                  and s['K3']['equiv'] == e_eq and s['accept'] == e_acc)
            print(f"  Replikacija K3 {var}: CF {s['K3']['cf']:.3f} "
                  f"(ocekivano {e_cf}), ekviv {s['K3']['equiv']} "
                  f"({e_eq}), accept {s['accept']} ({e_acc}) -> "
                  + ("OK" if ok else "ODSTUPANJE"))
            if not ok:
                sys.exit(1)
        print(f"  {'celija':9s} {'K0 CF':>7s} {'K1 CF':>7s} "
              f"{'K2 CF':>7s} {'K3 CF':>7s} {'dCore':>7s} "
              f"{'dReal':>7s} {'dQ':>7s} {'TR':>6s} {'AR':>12s}")
        for var in NAMES:
            s = stats[var]
            print(f"  {var:9s} {s['K0']['cf']:7.3f} {s['K1']['cf']:7.3f} "
                  f"{s['K2']['cf']:7.3f} {s['K3']['cf']:7.3f} "
                  f"{s['d_core']:+7.3f} {s['d_real']:+7.3f} "
                  f"{s['d_q']:+7.3f} {s['tr']:6.3f} "
                  f"{s['accept']:3d}/200 ({s['ar']:.3f})")
        for var in NAMES:
            s = stats[var]
            print(f"  {var}: dCore CI[{s['d_core_ci'][0]:+.3f},"
                  f"{s['d_core_ci'][1]:+.3f}] dReal "
                  f"CI[{s['d_real_ci'][0]:+.3f},{s['d_real_ci'][1]:+.3f}] "
                  f"dQ CI[{s['d_q_ci'][0]:+.3f},{s['d_q_ci'][1]:+.3f}] "
                  f"TR CI[{s['tr_ci'][0]:.3f},{s['tr_ci'][1]:.3f}] "
                  f"AR Wilson[{s['ar_ci'][0]:.3f},{s['ar_ci'][1]:.3f}] "
                  f"dCoreUngated {s['d_core_ungated']:+.3f} "
                  f"cov {s['coverage']}")
            for cfg in ('K0', 'K1', 'K2', 'K3'):
                c = s[cfg]
                print(f"    {cfg}: CF {c['cf']:.3f} "
                      f"CI[{c['cf_ci'][0]:.3f},{c['cf_ci'][1]:.3f}] "
                      f"Acc {c['aa']:.3f} Recall {c['recall']:.3f} "
                      f"Precision {c['precision']:.3f} "
                      f"ekviv {c['equiv']}/200")
        v = verdict(stats)
        all_verdicts[k] = v
        print(f"  Presuda k={k}: transferira={v['transfers']} "
              f"({v['tr_ok']}/4), degradira={v['degrades']} "
              f"(monoTR={v['mono_tr']}), bazni nosi="
              f"{v['base_carries']} (base-like {v['base_like']}/5, "
              f"K0 raspon {v['k0_range']:.3f}), Q dominantan="
              f"{v['q_dominant']} (podne {v['floor']}, "
              f"K3>K1 znacajno {v['q_dom_points']})")
    if quick:
        return
    print("\n=== Presuda po kriterijima prije pokretanja ===")
    for k, v in all_verdicts.items():
        print(f"  k={k}: {v}")

if __name__ == '__main__':
    main()
