#!/usr/bin/env python3
"""
Normalizirani Q-gate prag (A5 stability) - STVARNO, PRIJEDLOG,
nije kanon. 2026-12-15.

Pitanje nakon Q-gate transfer testa (AR104/AR105): pomaze li
fiksna normalizacija praga da isti TQ radi u drugim W x CORR
rezimima, bez rekalibracije?

PODACI / APARAT: iste stvarno izvedene odluke kao transfer test:
k=8 BEAM=128, k=16 BEAM=512, 200 ponavljanja po k i celiji,
eps-kvorum 0.02, argmin stability, CRN seed 20261226.
Ucitavaju se cache datoteke transfer testa (cache_k8/k16.json),
koje sadrze Q, ekvivalentnost i CF svake od 200 odluka po
celiji; nikakav novi search i nikakvo modeliranje. Replikacijska
sidra provjeravaju se prije analize i odstupanje zaustavlja test.

CELIJE (iste kao transfer protokol):
  TRAIN W50xCORR4
  TEST  W75xCORR4, W75xCORR6, W85xCORR6, W75xCORR8, W85xCORR8
  CROSS train W75xCORR6 -> test W50xCORR4

VARIJANTE NORMALIZACIJE (zakljucane prije pokretanja):
  RAW       score = Q, prag po k (replikacija transfer testa)
  Q_BEAM    score = Q / BEAM, prag po k
  LOGQ      score = log1p(Q), prag po k
  Q_SQRTB   score = Q / sqrt(BEAM), prag po k
  POOLED_*  jedan zajednicki prag za k=8 i k=16, kalibriran na
            spojenom train skupu (200+200): RAW, Q_BEAM,
            Q_SQRTB, LOGQ. Ovo je jedini oblik u kojem
            normalizacija moze promijeniti prihvacanje, jer
            unutar fiksnog k Q/beam, Q/sqrt(beam) i log Q
            monotoni su transformi Q pa uz rekalibrirani prag
            daju identicno prihvacanje kao RAW (matematicki,
            ne empirijski nalaz).
  BATCH_PCT dijagnostika, NIJE single-shot gate: u svakoj
            testnoj celiji prihvati 98% odluka s najmanjim Q
            (train reject bio je 2%). Koristi raspodjelu
            cijele testne celije (batch), pa mjeri samo bi li
            prisilna stopa odbijanja spasila CF.
  BATCH_MED dijagnostika adaptacije, NIJE fiksni prag:
            score = Q / medijan(Q testne celije), prag =
            TQ_train / medijan(Q train). Koristi batch
            medijan testnog rezima.

OPERACIONALIZACIJA (ista kao transfer test):
  TQ = Youden optimum za ekvivalentan izbor na train skupu
       (kandidati opazene vrijednosti scorea; izjednacenje:
       manja stopa odbijanja, zatim manji prag).
  AUC = score kao rizik za neekvivalentan izbor.
  ECE = logisticki P(ekviv | log1p Q) fitan samo na train
        skupu varijante (za BATCH_MED: P(ekviv | log1p score));
        10 binova. Za monotone varijante ECE je time
        identican RAW-u po konstrukciji modela.
  CF(Q-gate) = CF prihvacenih; Gain = CF prihv - CF svih;
  PASS-rate = udio ekvivalentnih medju prihvacenima.
  Gain je nedefiniran ako gate ne prihvati nijednu odluku.

KRITERIJI (isti kao protokol, po k preko 5 testnih celija):
  Razina A: |dAUC|<0.03, |dECE|<0.03, Gain>0 u svima.
  Razina B: |dAUC|<0.05, |dECE|<0.05, Gain>0 u vecini.
  Uspjeh celije: AUC>0.90, ECE<0.05, Gain>0.
  Normalizacija je PODRZANA samo ako neka fiksna (ne-batch)
  varijanta dosegne razinu B ili uspjeh u svim celijama na
  oba k. Batch varijante ne mogu podrzati fiksni prag jer
  koriste testnu raspodjelu.
  Replikacija: CORR0 coverage/CF 196/0.990 (k8), 197/0.994
  (k16); W75C4 163/0.488, 60/0.156; W85C4 74/0.071, 0/0.032.

Ograde unaprijed: gate bez fallbacka; train celija W50
prelagana; beam raste s k; okolinu/gramatiku/mamce dao
dizajner; W85 celije imaju 0-1 ekvivalentnih izbora pa
AUC/Gain tamo mogu biti nedefinirani.
"""
import json, math, os, statistics, sys
import numpy as np

REPS = 200
BEAMS = {8: 128, 16: 512}
CELLS = ['CORR0', 'W50C4', 'W75C4', 'W75C6', 'W85C4',
         'W85C6', 'W75C8', 'W85C8']
TRAIN = 'W50C4'
TESTS = ['W75C4', 'W75C6', 'W85C6', 'W75C8', 'W85C8']
CROSS_TRAIN = 'W75C6'
REPLICATION = {
    8: {'CORR0': (196, 0.990), 'W75C4': (163, 0.488),
        'W85C4': (74, 0.071)},
    16: {'CORR0': (197, 0.994), 'W75C4': (60, 0.156),
         'W85C4': (0, 0.032)},
}
CACHE_DIR = '/home/hatch/workspace/proactivity/a5-q-gate-transfer'

def load_rows():
    rows = {}
    for k in (8, 16):
        with open(os.path.join(CACHE_DIR, f'cache_k{k}.json')) as f:
            reps = json.load(f)
        assert len(reps) == REPS, (k, len(reps))
        rows[k] = {v: [dict(r[v], k=k, rep=i)
                       for i, r in enumerate(reps)]
                   for v in CELLS}
    return rows

def score(row, variant):
    q = row['Q']
    if variant == 'RAW':
        return float(q)
    if variant == 'Q_BEAM':
        return q / BEAMS[row['k']]
    if variant == 'Q_SQRTB':
        return q / math.sqrt(BEAMS[row['k']])
    if variant == 'LOGQ':
        return math.log1p(q)
    raise ValueError(variant)

def auc_risk(rows, variant):
    pos = [score(r, variant) for r in rows if not r['equiv_pick']]
    neg = [score(r, variant) for r in rows if r['equiv_pick']]
    if not pos or not neg:
        return float('nan')
    s = sum(1.0 if p > n else 0.5 if p == n else 0.0
            for p in pos for n in neg)
    return s / (len(pos) * len(neg))

def fit_logistic(xs, ys):
    x = np.array(xs, dtype=float)
    y = np.array(ys, dtype=float)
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

def ece_of(rows, beta, feature):
    x = np.array([feature(r) for r in rows], dtype=float)
    probs = 1.0 / (1.0 + np.exp(-(beta[0] + beta[1] * x)))
    y = np.array([1.0 if r['equiv_pick'] else 0.0 for r in rows])
    total = 0.0
    for i in range(10):
        lo, hi = i / 10, (i + 1) / 10
        m = (probs >= lo) & (probs < hi if i < 9 else probs <= hi)
        if m.sum():
            total += m.mean() * abs(probs[m].mean() - y[m].mean())
    return float(total)

def youden(rows, variant):
    best = None
    for tq in sorted(set(score(r, variant) for r in rows)):
        tp = sum(1 for r in rows if r['equiv_pick']
                 and score(r, variant) <= tq)
        fn = sum(1 for r in rows if r['equiv_pick']
                 and score(r, variant) > tq)
        tn = sum(1 for r in rows if not r['equiv_pick']
                 and score(r, variant) > tq)
        fp = sum(1 for r in rows if not r['equiv_pick']
                 and score(r, variant) <= tq)
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        j = sens + spec - 1
        rej = (fn + tn) / len(rows)
        key = (j, -rej, -tq)
        if best is None or key > best[0]:
            best = (key, tq, j, rej)
    return best[1], best[2], best[3]

def metrics(rows, accepted, variant, beta, feature):
    acc = [r for r, a in zip(rows, accepted) if a]
    base = statistics.mean(r['cf'] for r in rows)
    cf_acc = (statistics.mean(r['cf'] for r in acc)
              if acc else float('nan'))
    return {
        'n_acc': len(acc), 'reject': 1 - len(acc) / len(rows),
        'base_cf': base, 'cf_acc': cf_acc,
        'gain': cf_acc - base,
        'pass_rate': (statistics.mean(r['equiv_pick'] for r in acc)
                      if acc else float('nan')),
        'auc': auc_risk(rows, variant),
        'ece': ece_of(rows, beta, feature),
        'equiv_all': statistics.mean(r['equiv_pick'] for r in rows),
    }

def verdict(train_m, test_ms):
    def close(m, tol):
        return (abs(m['auc'] - train_m['auc']) < tol
                and abs(m['ece'] - train_m['ece']) < tol)
    level_a = all(close(m, 0.03) and m['gain'] > 0
                  for m in test_ms.values())
    level_b = (all(close(m, 0.05) for m in test_ms.values())
               and sum(1 for m in test_ms.values()
                       if m['gain'] > 0) > len(test_ms) / 2)
    success = {v: bool(m['auc'] > 0.90 and m['ece'] < 0.05
                       and m['gain'] > 0)
               for v, m in test_ms.items()}
    return level_a, level_b, success

def fmt_range(vals, spec='.3f'):
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return 'nedef.'
    return f"{min(vals):{spec}}..{max(vals):{spec}}"

def summarize(label, tq, train_m, test_ms, extra=''):
    a, b, succ = verdict(train_m, test_ms)
    undef = sum(1 for m in test_ms.values() if m['n_acc'] == 0)
    print(f"  {label:14s} TQ={tq:.6g} train AUC {train_m['auc']:.3f} "
          f"ECE {train_m['ece']:.3f} reject {train_m['reject']:.3f} | "
          f"test reject {fmt_range([m['reject'] for m in test_ms.values()])} "
          f"Gain {fmt_range([m['gain'] for m in test_ms.values()], '+.3f')} "
          f"AUC {fmt_range([m['auc'] for m in test_ms.values()])} "
          f"ECE {fmt_range([m['ece'] for m in test_ms.values()])} "
          f"prihv=0: {undef}/5 | A={a} B={b} "
          f"uspjeh {sum(succ.values())}/5{extra}")
    return a, b, succ

def detail(label, test_ms):
    for v in TESTS:
        m = test_ms[v]
        print(f"    {label} {v}: CF {m['base_cf']:.3f}->"
              f"{m['cf_acc']:.3f} Gain {m['gain']:+.3f} "
              f"PASS-rate {m['pass_rate']:.3f} AUC {m['auc']:.3f} "
              f"ECE {m['ece']:.3f} reject {m['reject']:.3f} "
              f"({m['n_acc']}/200)")

def main():
    print("Normalizirani Q-gate prag, 200 ponavljanja po k i "
          "celiji, kriteriji zapisani prije pokretanja")
    print("Podaci: stvarne odluke transfer testa iz cachea "
          "(bez novog searcha, bez modeliranja)")
    rows = load_rows()
    for k in (8, 16):
        print(f"\n=== k={k} BEAM={BEAMS[k]} ===")
        for var, (exp_cov, exp_cf) in REPLICATION[k].items():
            cov = sum(r['coverage'] for r in rows[k][var])
            cf = statistics.mean(r['cf'] for r in rows[k][var])
            ok = cov == exp_cov and round(cf, 3) == exp_cf
            print(f"  Replikacija {var}: coverage {cov} "
                  f"(ocekivano {exp_cov}), CF {cf:.3f} "
                  f"(ocekivano {exp_cf}) -> "
                  + ("OK" if ok else "ODSTUPANJE"))
            if not ok:
                sys.exit(1)
        for v in [TRAIN] + TESTS:
            qs = [r['Q'] for r in rows[k][v]]
            print(f"  {v:8s} Q medijan {statistics.median(qs):.0f} "
                  f"ekviv {statistics.mean(r['equiv_pick'] for r in rows[k][v]):.3f}")

    results = {}

    # --- fiksne varijante po k ---
    for k in (8, 16):
        print(f"\n-- k={k}: fiksne normalizacije, prag po k --")
        feature = lambda r: math.log1p(r['Q'])
        beta = fit_logistic([feature(r) for r in rows[k][TRAIN]],
                            [r['equiv_pick'] for r in rows[k][TRAIN]])
        raw_acc = None
        for variant in ('RAW', 'Q_BEAM', 'Q_SQRTB', 'LOGQ'):
            tq, j, rej = youden(rows[k][TRAIN], variant)
            train_m = metrics(
                rows[k][TRAIN],
                [score(r, variant) <= tq for r in rows[k][TRAIN]],
                variant, beta, feature)
            test_ms = {}
            identical = True
            for v in TESTS:
                acc = [score(r, variant) <= tq for r in rows[k][v]]
                if variant == 'RAW':
                    if v == TESTS[0]:
                        raw_acc = {}
                    raw_acc[v] = acc
                elif acc != raw_acc[v]:
                    identical = False
                test_ms[v] = metrics(rows[k][v], acc, variant,
                                     beta, feature)
            extra = ('' if variant == 'RAW' else
                     f" | prihvacanje identicno RAW: {identical}")
            results[(k, variant)] = summarize(
                variant, tq, train_m, test_ms, extra)
            if variant == 'RAW':
                detail(f'k{k} RAW', test_ms)

    # --- jedan zajednicki prag preko k ---
    print("\n-- POOLED: jedan zajednicki prag za k=8 i k=16 --")
    feature = lambda r: math.log1p(r['Q'])
    pooled_train = rows[8][TRAIN] + rows[16][TRAIN]
    beta_p = fit_logistic([feature(r) for r in pooled_train],
                          [r['equiv_pick'] for r in pooled_train])
    for variant in ('RAW', 'Q_BEAM', 'Q_SQRTB', 'LOGQ'):
        tq, j, rej = youden(pooled_train, variant)
        train_m = metrics(
            pooled_train,
            [score(r, variant) <= tq for r in pooled_train],
            variant, beta_p, feature)
        print(f"  POOLED_{variant}: TQ={tq:.6g} (J={j:.3f}) "
              f"train AUC {train_m['auc']:.3f} "
              f"ECE {train_m['ece']:.3f} reject {train_m['reject']:.3f}; "
              f"ekvivalentan sirovi Q prag: "
              f"k8 {tq * (BEAMS[8] if variant=='Q_BEAM' else math.sqrt(BEAMS[8]) if variant=='Q_SQRTB' else 1):.3g}, "
              f"k16 {tq * (BEAMS[16] if variant=='Q_BEAM' else math.sqrt(BEAMS[16]) if variant=='Q_SQRTB' else 1):.3g}"
              + (" (LOGQ: Q<=2 oba k)" if variant == 'LOGQ' else ""))
        for k in (8, 16):
            test_ms = {v: metrics(
                rows[k][v],
                [score(r, variant) <= tq for r in rows[k][v]],
                variant, beta_p, feature) for v in TESTS}
            results[(k, 'POOLED_' + variant)] = summarize(
                f'k{k} POOLED', tq, train_m, test_ms)
            if variant == 'Q_BEAM':
                detail(f'k{k} POOLED_Q_BEAM', test_ms)

    # --- batch dijagnostike (nisu fiksni prag) ---
    print("\n-- BATCH dijagnostike (koriste testnu raspodjelu; "
          "nisu fiksni prag) --")
    for k in (8, 16):
        feature = lambda r: math.log1p(r['Q'])
        beta = fit_logistic([feature(r) for r in rows[k][TRAIN]],
                            [r['equiv_pick'] for r in rows[k][TRAIN]])
        tq_raw, _, train_rej = youden(rows[k][TRAIN], 'RAW')
        train_m = metrics(
            rows[k][TRAIN],
            [r['Q'] <= tq_raw for r in rows[k][TRAIN]],
            'RAW', beta, feature)
        # BATCH_PCT: prihvati 98% najmanjih Q u celiji
        n_acc = round(REPS * (1 - train_rej))
        test_ms = {}
        for v in TESTS:
            order = sorted(range(REPS),
                           key=lambda i: (rows[k][v][i]['Q'],
                                          -rows[k][v][i]['margin'], i))
            keep = set(order[:n_acc])
            test_ms[v] = metrics(rows[k][v],
                                 [i in keep for i in range(REPS)],
                                 'RAW', beta, feature)
        results[(k, 'BATCH_PCT')] = summarize(
            f'k{k} BATCH_PCT', n_acc / REPS, train_m, test_ms,
            ' | batch, nije fiksni prag')
        detail(f'k{k} BATCH_PCT', test_ms)
        # BATCH_MED: Q / medijan celije, prag iz train omjera
        med_train = statistics.median(r['Q'] for r in rows[k][TRAIN])
        ratio = tq_raw / med_train
        beta_med = fit_logistic(
            [math.log1p(r['Q'] / med_train) for r in rows[k][TRAIN]],
            [r['equiv_pick'] for r in rows[k][TRAIN]])
        train_m_med = metrics(
            rows[k][TRAIN],
            [r['Q'] / med_train <= ratio for r in rows[k][TRAIN]],
            'RAW', beta_med,
            lambda r: math.log1p(r['Q'] / med_train))
        test_ms = {}
        for v in TESTS:
            med = statistics.median(r['Q'] for r in rows[k][v])
            test_ms[v] = metrics(
                rows[k][v],
                [r['Q'] / med <= ratio for r in rows[k][v]],
                'RAW', beta_med,
                lambda r, med=med: math.log1p(r['Q'] / med))
        results[(k, 'BATCH_MED')] = summarize(
            f'k{k} BATCH_MED', ratio, train_m_med, test_ms,
            ' | batch medijan, nije fiksni prag')
        detail(f'k{k} BATCH_MED', test_ms)

    # --- cross-transfer normaliziranih varijanti ---
    print("\n-- CROSS train W75C6 -> W50C4 --")
    for k in (8, 16):
        feature = lambda r: math.log1p(r['Q'])
        beta_c = fit_logistic(
            [feature(r) for r in rows[k][CROSS_TRAIN]],
            [r['equiv_pick'] for r in rows[k][CROSS_TRAIN]])
        for variant in ('RAW', 'Q_BEAM', 'LOGQ'):
            tq, j, rej = youden(rows[k][CROSS_TRAIN], variant)
            m = metrics(rows[k][TRAIN],
                        [score(r, variant) <= tq
                         for r in rows[k][TRAIN]],
                        variant, beta_c, feature)
            print(f"  k{k} {variant}: TQ_B={tq:.6g} na W50C4 "
                  f"CF {m['base_cf']:.3f}->{m['cf_acc']:.3f} "
                  f"Gain {m['gain']:+.3f} AUC {m['auc']:.3f} "
                  f"ECE {m['ece']:.3f} reject {m['reject']:.3f}")

    # --- optimalni pragovi testnih celija (dijagnostika) ---
    print("\n-- Optimalni sirovi TQ testnih celija vs train --")
    for k in (8, 16):
        tq_train, _, _ = youden(rows[k][TRAIN], 'RAW')
        opts = []
        for v in TESTS:
            otq, oj, _ = youden(rows[k][v], 'RAW')
            opts.append(f"{v} {otq:.0f} (x{otq/tq_train:.1f})")
        print(f"  k{k}: train TQ={tq_train:.0f}; " + "; ".join(opts))

    print("\n=== Presuda po kriterijima prije pokretanja ===")
    fixed = [v for v in ('RAW', 'Q_BEAM', 'Q_SQRTB', 'LOGQ',
                         'POOLED_RAW', 'POOLED_Q_BEAM',
                         'POOLED_Q_SQRTB', 'POOLED_LOGQ')]
    for variant in fixed:
        both_b = all(results[(k, variant)][1] for k in (8, 16))
        both_succ = all(all(results[(k, variant)][2].values())
                        for k in (8, 16))
        print(f"  {variant:14s} razina B oba k: {both_b}; "
              f"uspjeh sve celije oba k: {both_succ}")
    supported = any(
        all(results[(k, v)][1] for k in (8, 16))
        or all(all(results[(k, v)][2].values()) for k in (8, 16))
        for v in fixed)
    print(f"  Fiksna normalizacija PODRZANA: {supported}")
    for variant in ('BATCH_PCT', 'BATCH_MED'):
        print(f"  {variant:14s} (batch dijagnostika) "
              f"B k8={results[(8, variant)][1]} "
              f"k16={results[(16, variant)][1]}; "
              f"uspjeh k8 {sum(results[(8, variant)][2].values())}/5 "
              f"k16 {sum(results[(16, variant)][2].values())}/5")

if __name__ == '__main__':
    main()
