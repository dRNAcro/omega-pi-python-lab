#!/usr/bin/env python3
"""
Srednja celija izmedju funkcionalne i podne zone (A5
stability) - STVARNO, PRIJEDLOG, nije kanon. 2026-12-15.
Nastavak podnog efekta (AR109): Copilotova presuda je da
treba lokalizirati funkcionalna -> prijelazna -> podna zona
srednjom celijom, ne novom metrikom ni normalizacijom.

APARAT: identican Q-gate transfer / 2D karta testu.
k=8 BEAM=128, k=16 BEAM=512, 200 ponavljanja po k,
eps-kvorum 0.02, argmin stability odluka, R1 pretraga,
isti bazni izvucaji okoline (CRN seed 20261226) i isti
trening podaci kao karta/transfer. Jedna arhiva po
ponavljanju evaluira sve celije (uparena usporedba).

TRANSEKT: CORR=4% fiksan, agree mamaca u drugoj okolini
50, 60, 62.5, 65, 67.5, 70, 72.5, 75, 85%. Nove srednje
celije su 62.5/67.5/72.5; primarna srednja celija je
W67.5C4 (izmedju W65C4, zadnje gotovo funkcionalne na
karti, i W70C4/W75C4 prijelaza prema podu). Sidra:
CORR0 (W60C0), W50C4, W60C4, W65C4, W70C4, W75C4, W85C4.

ZONE I KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Funkcionalna: srednji CF>=0.80 I srednji Acc_after>=0.85
    I udio ekvivalentnih izbora >=0.80.
  Podna: udio ekvivalentnih <=0.10 ILI udio ponavljanja
    s CF<=0.10 >=0.90.
  Prijelazna: sve ostalo.
  Lokalizacija USPJESNA po k ako transekt agree 50..85
    sadrzi sve tri zone, zone idu redom funkcionalna ->
    prijelazna -> podna bez povratka, i udio ekvivalentnih
    monotono ne raste izmedju susjednih celija do
    tolerancije 0.02.
  Granice se interpoliraju linearno izmedju susjednih
    celija: agree*(equiv=0.50) i agree*(CF=0.80).
  Replikacija tocna (odstupanje = stani): CORR0 coverage/
    CF 196/0.990 (k8), 197/0.994 (k16); W75C4 163/0.488,
    60/0.156; W85C4 74/0.071, 0/0.032; CF karte W60C4
    0.977/0.975, W65C4 0.954/0.839, W70C4 0.810/0.414.
  Prijavljuje se i accept_rate zakljucanog Q-gatea TQ=2,
    medijan Q i udio CF<=0.10, radi usporedbe s podnim
    efektom; accept ne ulazi u definiciju zone jer TQ=2
    je kalibriran na lakoj W50 celiji.
  Nesigurnost: bootstrap 95% CI srednjeg CF (10000,
    fiksni seed), Wilson 95% CI udjela ekvivalentnih i
    accept_rate.

Ograde unaprijed: okolinu, gramatiku i mamce dao
dizajner; korupcija simetricna; beam raste s k pa je
pomak granice operativna funkcija aparata; zone ovise o
gornjim pragovima; jedna os transekta (CORR=4) ne
opisuje cijelu 2D granicu.
"""
import json, math, os, random, statistics, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-retention')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-w-corr-map')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-q-gate')
import test_a5_adversarial_izvan_xor as M
from test_a5_coverage_scaling import gen_data, masks_of, wilson
from test_a5_retention_ablation import search_r1, SIZE_PENALTY
from test_a5_q_gate import analyze, BEAMS

REPS = 200
# (agree %, corr %); CORR0 je W60C0 sidro karte
CELLS = [(60, 0), (50, 4), (60, 4), (62.5, 4), (65, 4),
         (67.5, 4), (70, 4), (72.5, 4), (75, 4), (85, 4)]
def name(a, p):
    if p == 0:
        return 'CORR0'
    a = int(a) if float(a).is_integer() else a
    return f'W{a}C{p}'
NAMES = [name(a, p) for a, p in CELLS]
TRANSECT = [name(a, 4) for a in (50, 60, 62.5, 65, 67.5, 70, 72.5, 75, 85)]
AGREES = [50, 60, 62.5, 65, 67.5, 70, 72.5, 75, 85]
PRIMARY = 'W67.5C4'
REPLICATION = {
    8: {'CORR0': (196, 0.990), 'W75C4': (163, 0.488),
        'W85C4': (74, 0.071)},
    16: {'CORR0': (197, 0.994), 'W75C4': (60, 0.156),
         'W85C4': (0, 0.032)},
}
MAP_CF = {
    8: {'W60C4': 0.977, 'W65C4': 0.954, 'W70C4': 0.810},
    16: {'W60C4': 0.975, 'W65C4': 0.839, 'W70C4': 0.414},
}

def gen_envs(k):
    """Isti bazni izvucaji i redoslijed RNG-a kao transfer
    test; bazna izvlacenja ne ovise o popisu celija."""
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
        out.append({name(a, p): build(a / 100, p / 100)
                    for a, p in CELLS})
    return out

def run_rep(args):
    k, rep, d, envs = args
    pool, archive, whitelist, generated, retained_r1, \
        first_hit, evaluated = search_r1(d, k, BEAMS[k])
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
    res = {'generated': generated}
    for var in NAMES:
        res[var] = analyze(k, d, state, masks_sorted, envs[var])
    return res

def boot_ci(vals, seed=20261215, B=10000):
    a = np.array(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    means = a[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def cell_stats(rows):
    n = len(rows)
    equiv = sum(r['equiv_pick'] for r in rows)
    accept = sum(1 for r in rows if r['Q'] <= 2)
    cf = statistics.mean(r['cf'] for r in rows)
    aa = statistics.mean(r['aa'] for r in rows)
    low = sum(1 for r in rows if r['cf'] <= 0.10) / n
    qs = sorted(r['Q'] for r in rows)
    if cf >= 0.80 and aa >= 0.85 and equiv / n >= 0.80:
        zone = 'funkcionalna'
    elif equiv / n <= 0.10 or low >= 0.90:
        zone = 'podna'
    else:
        zone = 'prijelazna'
    return {
        'coverage': sum(r['coverage'] for r in rows),
        'equiv': equiv, 'equiv_rate': equiv / n,
        'equiv_ci': wilson(equiv, n),
        'cf': cf, 'cf_ci': boot_ci([r['cf'] for r in rows]),
        'aa': aa, 'accept': accept, 'accept_rate': accept / n,
        'accept_ci': wilson(accept, n),
        'q_med': statistics.median(qs),
        'q_q1': qs[n // 4], 'q_q3': qs[(3 * n) // 4],
        'low': low, 'zone': zone,
        'pass': cf >= 0.80 and aa >= 0.85,
    }

def interp_boundary(xs, ys, target):
    """Prvi silazni prijelaz preko target, linearna
    interpolacija; None ako nema prijelaza u rasponu."""
    for i in range(len(xs) - 1):
        if ys[i] >= target > ys[i + 1]:
            t = (ys[i] - target) / (ys[i] - ys[i + 1])
            return xs[i] + t * (xs[i + 1] - xs[i])
    return None

def main():
    quick = '--quick' in sys.argv
    print(f"Srednja celija transekt CORR4, {REPS} ponavljanja "
          f"po k, kriteriji zapisani prije pokretanja"
          + (" [QUICK: 2 ponavljanja]" if quick else ""))
    overall = {}
    for k in (8, 16):
        data = gen_data(k)
        envs = gen_envs(k)
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], envs[rep]) for rep in range(n)]
        if quick:
            with Pool(4) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, 'gen', r['generated'],
                      {v: (round(r[v]['cf'], 3), r[v]['Q'],
                           r[v]['equiv_pick']) for v in NAMES})
            continue
        cache = os.path.join(os.path.dirname(__file__),
                             f'cache_k{k}.json')
        reps = []
        if os.path.exists(cache):
            with open(cache) as f:
                reps = json.load(f)
            print(f"  Cache k={k}: {len(reps)}/{REPS}", flush=True)
        with Pool(4) as p:
            while len(reps) < REPS:
                chunk = args[len(reps):len(reps) + 20]
                reps.extend(p.map(run_rep, chunk))
                with open(cache, 'w') as f:
                    json.dump(reps, f)
                print(f"  Napredak k={k}: {len(reps)}/{REPS}",
                      flush=True)
        gen = sum(r['generated'] for r in reps)
        print(f"\n=== k={k} BEAM={BEAMS[k]}: generated {gen}/{REPS} ===")
        stats = {v: cell_stats([r[v] for r in reps]) for v in NAMES}
        for var, (exp_cov, exp_cf) in REPLICATION[k].items():
            s = stats[var]
            ok = s['coverage'] == exp_cov and round(s['cf'], 3) == exp_cf
            print(f"  Replikacija {var}: coverage {s['coverage']} "
                  f"(ocekivano {exp_cov}), CF {s['cf']:.3f} "
                  f"(ocekivano {exp_cf}) -> "
                  + ("OK" if ok else "ODSTUPANJE"))
            if not ok:
                sys.exit(1)
        for var, exp_cf in MAP_CF[k].items():
            s = stats[var]
            ok = round(s['cf'], 3) == exp_cf
            print(f"  Replikacija karta {var}: CF {s['cf']:.3f} "
                  f"(ocekivano {exp_cf}) -> "
                  + ("OK" if ok else "ODSTUPANJE"))
            if not ok:
                sys.exit(1)
        print(f"  {'celija':9s} {'zona':12s} {'CF':>6s} "
              f"{'CI95 CF':>17s} {'Acc':>6s} {'ekviv':>11s} "
              f"{'acceptTQ2':>11s} {'Qmed':>5s} {'CF<=.10':>8s} cov")
        for v in NAMES:
            s = stats[v]
            print(f"  {v:9s} {s['zone']:12s} {s['cf']:.3f} "
                  f"[{s['cf_ci'][0]:.3f},{s['cf_ci'][1]:.3f}] "
                  f"{s['aa']:.3f} {s['equiv']:3d}/200 "
                  f"({s['equiv_rate']:.3f}) {s['accept']:3d}/200 "
                  f"({s['accept_rate']:.3f}) {s['q_med']:5.0f} "
                  f"{s['low']:.3f}   {s['coverage']}")
        zones = [stats[v]['zone'] for v in TRANSECT]
        order = {'funkcionalna': 0, 'prijelazna': 1, 'podna': 2}
        no_return = all(order[zones[i]] <= order[zones[i + 1]]
                        for i in range(len(zones) - 1))
        all_zones = set(zones) == {'funkcionalna', 'prijelazna', 'podna'}
        equivs = [stats[v]['equiv_rate'] for v in TRANSECT]
        mono = all(equivs[i + 1] <= equivs[i] + 0.02
                   for i in range(len(equivs) - 1))
        success = all_zones and no_return and mono
        b_equiv = interp_boundary(AGREES, equivs, 0.50)
        b_cf = interp_boundary(
            AGREES, [stats[v]['cf'] for v in TRANSECT], 0.80)
        print(f"  Zone transekta: {list(zip(TRANSECT, zones))}")
        print(f"  Sve tri zone: {all_zones}; bez povratka: "
              f"{no_return}; ekviv monoton (tol 0.02): {mono}")
        print(f"  Lokalizacija uspjesna: {success}")
        print(f"  Primarna srednja celija {PRIMARY}: zona "
              f"{stats[PRIMARY]['zone']}, CF {stats[PRIMARY]['cf']:.3f}, "
              f"ekviv {stats[PRIMARY]['equiv']}/200, accept "
              f"{stats[PRIMARY]['accept']}/200")
        print(f"  Granica agree*(ekviv=0.50): "
              f"{b_equiv if b_equiv is None else round(b_equiv, 2)}; "
              f"agree*(CF=0.80): "
              f"{b_cf if b_cf is None else round(b_cf, 2)}")
        overall[k] = (success, stats[PRIMARY]['zone'], b_equiv, b_cf)
    if quick:
        return
    print("\n=== Presuda po kriterijima prije pokretanja ===")
    for k, (s, z, be, bc) in overall.items():
        print(f"  k={k}: lokalizacija={s}, {PRIMARY} zona={z}, "
              f"agree*(ekviv.50)={be if be is None else round(be,2)}, "
              f"agree*(CF.80)={bc if bc is None else round(bc,2)}")
    print(f"  Oba k lokalizacija: {all(v[0] for v in overall.values())}")

if __name__ == '__main__':
    main()
