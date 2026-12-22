#!/usr/bin/env python3
"""
Q-gate transfer test (A5 stability) - STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Protokol koji je Danijel donio od Copilota (AR104):
kalibrirati prag Q-gatea jednom i testirati radi li bez
rekalibracije u drugim W x CORR rezimima.

APARAT: identican Q-gate/kvorum testu. k=8 BEAM=128,
k=16 BEAM=512, 200 ponavljanja po k, eps-kvorum 0.02,
argmin stability odluka, ista pretraga i isti bazni izvucaji
okoline (CRN seed 20261226) kao 2D karta. W = agree mamaca
u drugoj okolini (%), CORR = korupcija uzrocnih znacajki (%).
Gate je post-hoc: prihvati odluku ako Q <= TQ; odbijene
odluke nemaju fallback.

CELIJE:
  TRAIN: W50xCORR4
  TEST: W75xCORR4, W75xCORR6, W85xCORR6,
        W75xCORR8, W85xCORR8
  CROSS: train W75xCORR6 -> test W50xCORR4
  Sidra replikacije: CORR0, W75C4, W85C4.

OPERACIONALIZACIJA ZAPISANA PRIJE PUNOG POKRETANJA
(protokol ne definira "optimalan" prag ni vjerojatnosni
model za ECE, pa se ovdje zakljucava):
  Primarni TQ: prag koji na train celiji maksimizira
    Youdenov J = osjetljivost + specificnost - 1 za
    klasifikaciju ekvivalentnog izbora (prihvati Q<=TQ).
    Kandidati su opazene vrijednosti Q. Izjednacenje:
    manja stopa odbijanja, zatim manji TQ.
  AUC: Q kao rizik za neekvivalentan izbor (veci Q =
    veci rizik), Mann-Whitney s izjednacenjima 0.5.
  ECE: logisticki model P(ekviv | log1p(Q)), fitan samo
    na train celiji (Newton, L2 kazna 1.0 na nagib),
    primijenjen bez rekalibracije; 10 jednakih binova.
  CF(Q-gate) = srednji CF prihvacenih; Gain =
    CF prihvacenih - CF svih bez gatea. PASS-rate =
    udio ekvivalentnih medju prihvacenima; uz to se
    prijavljuje prolazi li prihvaceni podskup celijski
    PASS kriterij CF>=0.80 i Acc_after>=0.85.
  Osjetljivost: utility-optimalan prag = najveci
    CF prihvacenih uz odbijanje <=50% na train celiji
    (izjednacenje: manje odbijanje), prenesen isto.
    Presuda se donosi po primarnom TQ; osjetljivost se
    prijavljuje odvojeno.

KRITERIJI IZ PROTOKOLA (po k, preko 5 testnih celija):
  Razina A (jak transfer): |dAUC|<0.03 i |dECE|<0.03 i
    Gain>0 u SVIM testnim celijama.
  Razina B (umjeren): |dAUC|<0.05 i |dECE|<0.05 u svim
    celijama i Gain>0 u vecini (>50%) celija.
  Razina C (nema transfera): dijagnosticki - optimalni
    TQ svake testne celije (Youden, isti postupak)
    razlikuje se od train TQ u svim celijama.
  Uspjeh eksperimenta: AUC>0.90, ECE<0.05, Gain>0 bez
    promjene praga (prijavljuje se po celiji i ukupno).
  Cross-transfer: isti kriteriji uspjeha na jednoj celiji
    i usporedba TQ_A (W50C4) vs TQ_B (W75C6).
  Replikacija tocna: CORR0 coverage/CF 196/0.990 (k=8),
    197/0.994 (k=16); W75C4 163/0.488, 60/0.156;
    W85C4 74/0.071, 0/0.032. Odstupanje = stani.

Ograde unaprijed: gate bez fallbacka (Gain je CF
prihvacenog podskupa, ne end-to-end spas); train celija
W50 je jaca okolina od svih testnih (mamci slucajni
prema oznaci), pa je transfer namjerno u tezi rezim;
ECE ovisi o izabranom logistickom modelu; okolinu,
gramatiku i mamce dao dizajner; beam raste s k.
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
from test_a5_coverage_scaling import gen_data, masks_of
from test_a5_retention_ablation import search_r1, SIZE_PENALTY
import test_a5_w_corr_map as MAP
from test_a5_q_gate import analyze, BEAMS

REPS = 200
CELLS = [(60, 0), (50, 4), (75, 4), (75, 6), (85, 4),
         (85, 6), (75, 8), (85, 8)]
def name(a, p):
    return f'W{a}C{p}' if a != 60 else f'CORR{p}'
NAMES = [name(a, p) for a, p in CELLS]
TRAIN = 'W50C4'
TESTS = ['W75C4', 'W75C6', 'W85C6', 'W75C8', 'W85C8']
CROSS_TRAIN = 'W75C6'
REPLICATION = {
    8: {'CORR0': (196, 0.990), 'W75C4': (163, 0.488),
        'W85C4': (74, 0.071)},
    16: {'CORR0': (197, 0.994), 'W75C4': (60, 0.156),
         'W85C4': (0, 0.032)},
}

def gen_envs(k):
    """Isti bazni izvucaji i redoslijed RNG-a kao
    MAP.gen_env_variants, prosireno na nove celije."""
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

def auc_risk(rows):
    pos = [r['Q'] for r in rows if not r['equiv_pick']]
    neg = [r['Q'] for r in rows if r['equiv_pick']]
    if not pos or not neg:
        return float('nan')
    score = 0.0
    for p in pos:
        for n in neg:
            score += 1.0 if p > n else 0.5 if p == n else 0.0
    return score / (len(pos) * len(neg))

def fit_logistic(rows):
    x = np.array([math.log1p(r['Q']) for r in rows])
    y = np.array([1.0 if r['equiv_pick'] else 0.0 for r in rows])
    beta = np.zeros(2)
    for _ in range(100):
        z = beta[0] + beta[1] * x
        p = 1.0 / (1.0 + np.exp(-z))
        g = np.array([np.sum(p - y),
                      np.sum((p - y) * x) + 1.0 * beta[1]])
        w = p * (1 - p)
        H = np.array([[np.sum(w), np.sum(w * x)],
                      [np.sum(w * x), np.sum(w * x * x) + 1.0]])
        step = np.linalg.solve(H, g)
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta

def predict(beta, rows):
    x = np.array([math.log1p(r['Q']) for r in rows])
    return 1.0 / (1.0 + np.exp(-(beta[0] + beta[1] * x)))

def ece(rows, probs):
    y = np.array([1.0 if r['equiv_pick'] else 0.0 for r in rows])
    total = 0.0
    for i in range(10):
        lo, hi = i / 10, (i + 1) / 10
        m = (probs >= lo) & (probs < hi if i < 9 else probs <= hi)
        if m.sum():
            total += m.mean() * abs(probs[m].mean() - y[m].mean())
    return float(total)

def gate_metrics(rows, tq, beta):
    acc = [r for r in rows if r['Q'] <= tq]
    base_cf = statistics.mean(r['cf'] for r in rows)
    cf_acc = statistics.mean(r['cf'] for r in acc) if acc else float('nan')
    probs = predict(beta, rows)
    y = np.array([1.0 if r['equiv_pick'] else 0.0 for r in rows])
    return {
        'n': len(rows), 'n_acc': len(acc),
        'reject': 1 - len(acc) / len(rows),
        'base_cf': base_cf, 'cf_acc': cf_acc,
        'gain': cf_acc - base_cf,
        'pass_rate': (statistics.mean(r['equiv_pick'] for r in acc)
                      if acc else float('nan')),
        'acc_after': (statistics.mean(r['aa'] for r in acc)
                      if acc else float('nan')),
        'equiv_all': statistics.mean(r['equiv_pick'] for r in rows),
        'auc': auc_risk(rows), 'ece': ece(rows, probs),
        'brier': float(np.mean((probs - y) ** 2)),
    }

def youden_threshold(rows):
    best = None
    for tq in sorted(set(r['Q'] for r in rows)):
        tp = sum(1 for r in rows if r['equiv_pick'] and r['Q'] <= tq)
        fn = sum(1 for r in rows if r['equiv_pick'] and r['Q'] > tq)
        tn = sum(1 for r in rows if not r['equiv_pick'] and r['Q'] > tq)
        fp = sum(1 for r in rows if not r['equiv_pick'] and r['Q'] <= tq)
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        j = sens + spec - 1
        rej = (fn + tn) / len(rows)
        key = (j, -rej, -tq)
        if best is None or key > best[0]:
            best = (key, tq, j, sens, spec, rej)
    return best[1], best[2], best[3], best[4], best[5]

def utility_threshold(rows):
    best = None
    for tq in sorted(set(r['Q'] for r in rows)):
        acc = [r for r in rows if r['Q'] <= tq]
        rej = 1 - len(acc) / len(rows)
        if rej > 0.50 or not acc:
            continue
        cf = statistics.mean(r['cf'] for r in acc)
        key = (cf, -rej, -tq)
        if best is None or key > best[0]:
            best = (key, tq, cf, rej)
    return best[1], best[2], best[3]

def boot_gain_ci(rows, tq, seed=999, B=2000):
    rng = np.random.default_rng(seed)
    cf = np.array([r['cf'] for r in rows])
    ok = np.array([r['Q'] <= tq for r in rows])
    gains = []
    for _ in range(B):
        idx = rng.integers(0, len(rows), len(rows))
        if ok[idx].sum() == 0:
            continue
        gains.append(cf[idx][ok[idx]].mean() - cf[idx].mean())
    if not gains:
        return (float('nan'), float('nan'))
    return (float(np.percentile(gains, 2.5)),
            float(np.percentile(gains, 97.5)))

def fmt_cell(label, m, tq, train_m=None, ci=None):
    cell_pass = (m['cf_acc'] >= 0.80 and m['acc_after'] >= 0.85)
    s = (f"  {label:8s} TQ<={tq:3d} CF bez {m['base_cf']:.3f} "
         f"CF prihv {m['cf_acc']:.3f} Gain {m['gain']:+.3f}")
    if ci and not math.isnan(ci[0]):
        s += f" CI[{ci[0]:+.3f},{ci[1]:+.3f}]"
    s += (f" PASS-rate(ekviv prihv) {m['pass_rate']:.3f} "
          f"Acc_prihv {m['acc_after']:.3f} "
          f"{'PASS' if cell_pass else 'FAIL'} "
          f"AUC {m['auc']:.3f} ECE {m['ece']:.3f} "
          f"Brier {m['brier']:.3f} Reject {m['reject']:.3f} "
          f"(prihv {m['n_acc']}/{m['n']}, ekviv svi "
          f"{m['equiv_all']:.3f})")
    if train_m:
        s += (f" | dAUC {m['auc']-train_m['auc']:+.3f} "
              f"dECE {m['ece']-train_m['ece']:+.3f}")
    print(s)
    return cell_pass

def main():
    quick = '--quick' in sys.argv
    print(f"Q-gate transfer test, {REPS} ponavljanja po k, "
          f"kriteriji zapisani prije pokretanja"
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
        else:
            # Chunked JSON cache: izvrsenje se moze nastaviti
            # nakon prekida bez ponavljanja zavrsenih
            # ponavljanja. Ne mijenja aparat ni kriterije.
            cache = os.path.join(os.path.dirname(__file__),
                                 f'cache_k{k}.json')
            reps = []
            if not os.path.exists(cache):
                # Sastavi cache iz shard datoteka ako postoje.
                shards = [os.path.join(os.path.dirname(__file__),
                                       f'shard_k{k}_{a}_{b}.json')
                          for a, b in ((0, 50), (50, 100),
                                       (100, 150), (150, 200))]
                if all(os.path.exists(s) for s in shards):
                    for s in shards:
                        with open(s) as f:
                            reps.extend(json.load(f))
                    with open(cache, 'w') as f:
                        json.dump(reps, f)
            if os.path.exists(cache):
                with open(cache) as f:
                    reps = json.load(f)
                print(f"  Cache k={k}: {len(reps)}/{REPS} "
                      f"ponavljanja vec izvedeno", flush=True)
            with Pool(4) as p:
                while len(reps) < REPS:
                    chunk = args[len(reps):len(reps) + 20]
                    reps.extend(p.map(run_rep, chunk))
                    with open(cache, 'w') as f:
                        json.dump(reps, f)
                    print(f"  Napredak k={k}: {len(reps)}/{REPS}",
                          flush=True)
        if quick:
            for r in reps:
                print(k, 'gen', r['generated'],
                      {v: (r[v]['coverage'], round(r[v]['cf'], 3),
                           r[v]['Q'], r[v]['equiv_pick'])
                       for v in NAMES})
            continue
        gen = sum(r['generated'] for r in reps)
        print(f"\n=== k={k} BEAM={BEAMS[k]}: generated {gen}/{REPS} ===")
        for var, (exp_cov, exp_cf) in REPLICATION[k].items():
            cov = sum(r[var]['coverage'] for r in reps)
            cf = statistics.mean(r[var]['cf'] for r in reps)
            ok = cov == exp_cov and round(cf, 3) == exp_cf
            print(f"  Replikacija {var}: coverage {cov} "
                  f"(ocekivano {exp_cov}), CF {cf:.3f} "
                  f"(ocekivano {exp_cf}) -> "
                  + ("OK" if ok else "ODSTUPANJE"))
            if not ok:
                sys.exit(1)
        rows = {v: [r[v] for r in reps] for v in NAMES}
        for v in NAMES:
            qs = sorted(r['Q'] for r in rows[v])
            print(f"  {v:8s} Q medijan {statistics.median(qs):.0f} "
                  f"Q=1 {sum(1 for q in qs if q==1)}/{REPS} "
                  f"max {qs[-1]} ekviv "
                  f"{statistics.mean(r['equiv_pick'] for r in rows[v]):.3f}")

        # --- primarni transfer ---
        tq, j, sens, spec, rej = youden_threshold(rows[TRAIN])
        beta = fit_logistic(rows[TRAIN])
        train_m = gate_metrics(rows[TRAIN], tq, beta)
        print(f"\n-- TRAIN {TRAIN}: TQ={tq} (Youden J={j:.3f} "
              f"sens={sens:.3f} spec={spec:.3f}); logistic "
              f"beta=({beta[0]:.3f},{beta[1]:.3f})")
        fmt_cell(TRAIN, train_m, tq)
        test_ms = {}
        for v in TESTS:
            m = gate_metrics(rows[v], tq, beta)
            test_ms[v] = m
            fmt_cell(v, m, tq, train_m,
                     boot_gain_ci(rows[v], tq))
        level_a = all(abs(m['auc'] - train_m['auc']) < 0.03
                      and abs(m['ece'] - train_m['ece']) < 0.03
                      and m['gain'] > 0 for m in test_ms.values())
        level_b = (all(abs(m['auc'] - train_m['auc']) < 0.05
                       and abs(m['ece'] - train_m['ece']) < 0.05
                       for m in test_ms.values())
                   and sum(m['gain'] > 0 for m in test_ms.values())
                   > len(TESTS) / 2)
        success = {v: (m['auc'] > 0.90 and m['ece'] < 0.05
                       and m['gain'] > 0)
                   for v, m in test_ms.items()}
        opt = {}
        for v in TESTS:
            otq, oj, _, _, _ = youden_threshold(rows[v])
            opt[v] = otq
            print(f"  Optimalni TQ {v}: {otq} (J={oj:.3f}) "
                  f"vs train {tq}")
        level_c = all(otq != tq for otq in opt.values())
        print(f"  Razina A (jak): {level_a}; Razina B "
              f"(umjeren): {level_b}; Razina C dijagnostika "
              f"(svi optimalni TQ != train): {level_c}")
        print(f"  Uspjeh po celiji (AUC>0.90, ECE<0.05, "
              f"Gain>0): {success}; sve: {all(success.values())}")

        # --- osjetljivost: utility prag ---
        utq, ucf, urej = utility_threshold(rows[TRAIN])
        print(f"\n-- Osjetljivost utility prag: train TQ={utq} "
              f"(CF prihv {ucf:.3f}, reject {urej:.3f})")
        fmt_cell(TRAIN, gate_metrics(rows[TRAIN], utq, beta), utq)
        for v in TESTS:
            fmt_cell(v, gate_metrics(rows[v], utq, beta), utq,
                     train_m, boot_gain_ci(rows[v], utq))

        # --- cross-transfer ---
        ctq, cj, csens, cspec, crej = youden_threshold(rows[CROSS_TRAIN])
        cbeta = fit_logistic(rows[CROSS_TRAIN])
        ctrain_m = gate_metrics(rows[CROSS_TRAIN], ctq, cbeta)
        cross_m = gate_metrics(rows[TRAIN], ctq, cbeta)
        print(f"\n-- CROSS train {CROSS_TRAIN}: TQ={ctq} "
              f"(J={cj:.3f} sens={csens:.3f} spec={cspec:.3f}); "
              f"logistic beta=({cbeta[0]:.3f},{cbeta[1]:.3f})")
        fmt_cell(CROSS_TRAIN, ctrain_m, ctq)
        fmt_cell(TRAIN, cross_m, ctq, ctrain_m,
                 boot_gain_ci(rows[TRAIN], ctq))
        cross_success = (cross_m['auc'] > 0.90
                         and cross_m['ece'] < 0.05
                         and cross_m['gain'] > 0)
        print(f"  Cross uspjeh: {cross_success}; TQ_A={tq} "
              f"TQ_B={ctq} jednaki: {tq == ctq}")
        overall[k] = (level_a, level_b, level_c,
                      all(success.values()), cross_success, tq, ctq)
    if quick:
        return
    print("\n=== Presuda po kriterijima prije pokretanja ===")
    for k, (a, b, c, s, cs, tq, ctq) in overall.items():
        print(f"  k={k}: A={a} B={b} C-dijagnostika={c} "
              f"uspjeh sve celije={s} cross={cs} "
              f"TQ_A={tq} TQ_B={ctq}")
    print(f"  Oba k razina A: {all(v[0] for v in overall.values())}; "
          f"oba k razina B: {all(v[1] for v in overall.values())}; "
          f"oba k uspjeh: {all(v[3] for v in overall.values())}")

if __name__ == '__main__':
    main()
