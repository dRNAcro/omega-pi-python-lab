#!/usr/bin/env python3
"""
Kalibracija margine (A5 stability) - STVARNO, PRIJEDLOG,
nije kanon. 2026-12-15. Copilotov prijedlog nakon presude
detektora margine (AUC 0.943/0.946): ne samo rangira li
margina dobro, nego nosi li kvantitativnu informaciju o
riziku - binovi margine vs stvarni PASS/CF.

OPERACIONALIZACIJA (zapisana prije pokretanja):
  Identican aparat i mreza kao 2D karta W x CORR i detektor
  margine: seedovi karte, 200 ponavljanja, k=8 BEAM=128,
  k=16 BEAM=512, agree 60..85 x CORR 0,1,2,3,4,6 (36
  celija), n_env=80, stability tie-break selekcija.
  Za svako (ponavljanje, celija):
    T = agree_hat + 2.86*CORR_hat(%) iz uzorka druge
        okoline, tocno D1 formula detektora (oracle par
        A,C i sum 5% poznati - ograda naslijedena);
    ishodi po ponavljanju iz stvarne selekcije: equiv_pick
        (izabran ekvivalentan izraz, binarni PASS po
        ponavljanju), CF, Acc_after.
  T_true = agree + 2.86*CORR kao oracle kontrola (koliko
  kalibracije gubi procjena iz n=80).
  Analize po k:
    (1) decili T (10 binova jednakog broja, 720 po binu):
        raspon/srednji T, equiv stopa s Wilson CI, srednji
        CF i Acc_after, udio opazanja u PASS celijama karte.
    (2) isti decili za T_true (kontrola).
    (3) fiksni binovi T-Tcrit_k (Tcrit k=8 83.6, k=16 77.8
        iz detektora): <-15,-15..-10,-10..-5,-5..0,0..5,
        5..10,>10.
    (4) logisticka kalibracija P(equiv|T): fit na
        ponavljanjima 0-99, test na 100-199 (sve celije);
        Brier vs bazna stopa, ECE (decili predikcije),
        AUC na testu, koeficijenti.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacija: PASS celije 18 (k=8) i 13 (k=16); sidra
    B60 coverage/CF 196/0.990 i 197/0.993; W75C4
    163/0.488 i 60/0.156. Odstupanje = test staje.
  Margina KVANTITATIVNO KALIBRIRANA ako na oba k:
    (a) equiv stopa po decilima T monotono ne raste do
        tolerancije 0.03 po koraku i Spearman(bin, equiv)
        <= -0.90;
    (b) gradijent rizika: najvisi decil (najmanji T)
        equiv >= 0.90, najnizi (najveci T) equiv <= 0.20;
    (c) gradacija, ne samo binarno: barem jedan srednji
        decil (4.-7.) ima equiv u [0.30, 0.70];
    (d) srednji CF po decilima: Spearman <= -0.90,
        prvi decil >= 0.90, zadnji <= 0.20;
    (e) izvan uzorka: Brier logisticke <= 0.80 * Brier
        bazne stope i ECE <= 0.05.
  Ako (a)-(d) drze, a (e) padne: gradijent postoji, ali
  brojka rizika iz T ne prenosi se cisto. Ako (b) padne:
  margina rangira (AUC), ali ne razdvaja rizik
  kvantitativno na ovoj mrezi.
Ograde unaprijed: T zna uzrocni par i sum; nagib 2.86 i
Tcrit kalibrirani iz karte; decili su relativni na mjesavinu
celija ove mreze (druga mjesavina = drugi decili, rizik po
apsolutnom T citati iz fiksnih binova); T i pick dijele isti
uzorak okoline n=80 (interni signal, ali dijeljeni sum moze
pojacati vezu); okolinu/mrezu dao dizajner; korupcija
simetricna; beam raste s k.
"""
import math, random, statistics, sys
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-w-corr-map')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
import test_a5_w_corr_map as MAP
from test_a5_coverage_scaling import gen_data, wilson

REPS = 200
SLOPE = 2.86
TCRIT = {8: 83.6, 16: 77.8}
ANCHORS = {8: {'B60': (196, 0.990), 'W75C4': (163, 0.488)},
           16: {'B60': (197, 0.993), 'W75C4': (60, 0.156)}}
PASS_CELLS = {8: 18, 16: 13}

def corr_hat_pct(m):
    q = min(max((m - 0.05) / 0.9, 0.0), 0.5)
    p = (1 - math.sqrt(max(1 - 2 * q, 0.0))) / 2
    return 100 * p

def t_score(lit, ym, n, k):
    m = ((lit[0] ^ lit[1]) ^ ym).bit_count() / n
    agree_raw = statistics.mean(
        1 - (lit[j] ^ ym).bit_count() / n for j in range(2, 2 + k))
    agree_hat = 100 * (agree_raw - 0.05) / 0.9
    return agree_hat + SLOPE * corr_hat_pct(m)

def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for t in range(i, j + 1):
            r[order[t]] = avg
        i = j + 1
    return r

def spearman(xs, ys):
    return statistics.correlation(ranks(xs), ranks(ys))

def auc(pairs):
    import bisect
    pos = sorted(s for s, t in pairs if t == 1)
    neg = sorted(s for s, t in pairs if t == 0)
    if not pos or not neg:
        return float('nan')
    total = 0.0
    for s in pos:
        lo = bisect.bisect_left(neg, s)
        hi = bisect.bisect_right(neg, s)
        total += lo + 0.5 * (hi - lo)
    return total / (len(pos) * len(neg))

def bin_stats(rows):
    """rows: lista dictova jednog bina."""
    n = len(rows)
    eq = sum(r['equiv'] for r in rows)
    lo, hi = wilson(eq, n)
    return {
        'n': n, 'eq': eq / n, 'eq_lo': lo, 'eq_hi': hi,
        'cf': statistics.mean(r['cf'] for r in rows),
        'aa': statistics.mean(r['aa'] for r in rows),
        'pass_cell': statistics.mean(r['pass_cell'] for r in rows),
    }

def deciles(rows, key):
    srt = sorted(rows, key=lambda r: r[key])
    n = len(srt)
    bins = []
    for b in range(10):
        part = srt[b * n // 10:(b + 1) * n // 10]
        st = bin_stats(part)
        st['lo'] = part[0][key]
        st['hi'] = part[-1][key]
        st['mean'] = statistics.mean(r[key] for r in part)
        bins.append(st)
    return bins

def print_deciles(title, bins):
    print(f"  {title}")
    print("    decil  raspon T        sr.T   equiv [Wilson CI]      "
          "sr.CF  sr.Acc  PASS-celija")
    for i, b in enumerate(bins, 1):
        print(f"    {i:5d}  {b['lo']:6.1f}..{b['hi']:6.1f}  "
              f"{b['mean']:6.1f}  {b['eq']:.3f} "
              f"[{b['eq_lo']:.3f},{b['eq_hi']:.3f}]  "
              f"{b['cf']:.3f}  {b['aa']:.3f}   {b['pass_cell']:.3f}")

def fit_logistic(xs, ys):
    """x = (T-75)/10; Newton, bez regularizacije."""
    x = [(v - 75) / 10 for v in xs]
    b0 = b1 = 0.0
    for _ in range(100):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for xi, yi in zip(x, ys):
            z = b0 + b1 * xi
            p = 1/(1+math.exp(-z)) if z >= 0 else math.exp(z)/(1+math.exp(z))
            w = p * (1 - p)
            g0 += yi - p
            g1 += (yi - p) * xi
            h00 += w; h01 += w * xi; h11 += w * xi * xi
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        d0 = (h11 * g0 - h01 * g1) / det
        d1 = (h00 * g1 - h01 * g0) / det
        b0 += d0; b1 += d1
        if abs(d0) + abs(d1) < 1e-10:
            break
    return b0, b1

def main():
    print(f"Kalibracija margine, {REPS} ponavljanja, kriteriji "
          "zapisani prije pokretanja")
    verdicts = {}
    for k in (8, 16):
        beam = MAP.BEAMS[k]
        data = gen_data(k)
        envs = MAP.gen_env_variants(k)
        args = [(k, beam, d, e) for d, e in zip(data, envs)]
        with Pool(4) as p:
            reps = p.map(MAP.run_rep, args)
        # replikacija + PASS celije iz ovog izvodjenja
        cell_verdict = {}
        for a, p_ in MAP.CELLS:
            var = MAP.cell_name(a, p_)
            cf = statistics.mean(r[var]['cf'] for r in reps)
            aa = statistics.mean(r[var]['aa'] for r in reps)
            cell_verdict[(a, p_)] = (cf >= 0.80 and aa >= 0.85)
        n_pass = sum(cell_verdict.values())
        print(f"\nk={k} BEAM={beam}: PASS celija {n_pass}/36 "
              f"(ocekivano {PASS_CELLS[k]})")
        if n_pass != PASS_CELLS[k]:
            print("  ODSTUPANJE PASS celija - test staje")
            sys.exit(1)
        for var, (exp_cov, exp_cf) in ANCHORS[k].items():
            cov = sum(r[var]['coverage'] for r in reps)
            cf = statistics.mean(r[var]['cf'] for r in reps)
            ok = cov == exp_cov and round(cf, 3) == exp_cf
            print(f"  Replikacija {var}: coverage {cov} "
                  f"(ocekivano {exp_cov}), CF {cf:.3f} "
                  f"(ocekivano {exp_cf}) -> "
                  + ("OK" if ok else "ODSTUPANJE"))
            if not ok:
                sys.exit(1)
        # redovi po (ponavljanje, celija)
        rows = []
        for ri, (rep, env) in enumerate(zip(reps, envs)):
            for a, p_ in MAP.CELLS:
                var = MAP.cell_name(a, p_)
                lit, ym, full, n = env[var]
                rows.append({
                    'rep': ri, 'agree': a, 'corr': p_,
                    'T': t_score(lit, ym, n, k),
                    'T_true': a + SLOPE * p_,
                    'equiv': 1 if rep[var]['equiv_pick'] else 0,
                    'cf': rep[var]['cf'], 'aa': rep[var]['aa'],
                    'pass_cell': 1 if cell_verdict[(a, p_)] else 0,
                })
        print(f"  opazanja {len(rows)}, equiv ukupno "
              f"{statistics.mean(r['equiv'] for r in rows):.3f}, "
              f"sr.CF {statistics.mean(r['cf'] for r in rows):.3f}")
        bins = deciles(rows, 'T')
        print_deciles("Decili T (1 = najmanji T = najveca margina):",
                      bins)
        bins_true = deciles(rows, 'T_true')
        print_deciles("Decili T_true (oracle kontrola):", bins_true)
        # fiksni binovi T-Tcrit
        edges = [-1e9, -15, -10, -5, 0, 5, 10, 1e9]
        labels = ['<-15', '-15..-10', '-10..-5', '-5..0',
                  '0..5', '5..10', '>10']
        print(f"  Fiksni binovi T-Tcrit (Tcrit={TCRIT[k]}):")
        for lab, lo_e, hi_e in zip(labels, edges, edges[1:]):
            part = [r for r in rows
                    if lo_e <= r['T'] - TCRIT[k] < hi_e]
            if not part:
                print(f"    {lab:9s} n=0")
                continue
            st = bin_stats(part)
            print(f"    {lab:9s} n={st['n']:4d} equiv {st['eq']:.3f} "
                  f"[{st['eq_lo']:.3f},{st['eq_hi']:.3f}] "
                  f"sr.CF {st['cf']:.3f} sr.Acc {st['aa']:.3f}")
        # logisticka izvan uzorka
        train = [r for r in rows if r['rep'] < 100]
        test = [r for r in rows if r['rep'] >= 100]
        b0, b1 = fit_logistic([r['T'] for r in train],
                              [r['equiv'] for r in train])
        base = statistics.mean(r['equiv'] for r in train)
        def sig(z):
            return (1 / (1 + math.exp(-z)) if z >= 0
                    else math.exp(z) / (1 + math.exp(z)))
        preds = [sig(b0 + b1 * (r['T'] - 75) / 10) for r in test]
        ys = [r['equiv'] for r in test]
        brier = statistics.mean((p - y) ** 2
                                for p, y in zip(preds, ys))
        brier_base = statistics.mean((base - y) ** 2 for y in ys)
        # ECE po decilima predikcije
        order = sorted(range(len(test)), key=lambda i: preds[i])
        ece = 0.0
        cal_rows = []
        for b in range(10):
            idx = order[b * len(order) // 10:(b + 1) * len(order) // 10]
            mp = statistics.mean(preds[i] for i in idx)
            my = statistics.mean(ys[i] for i in idx)
            ece += len(idx) / len(test) * abs(mp - my)
            cal_rows.append((mp, my, len(idx)))
        auc_test = auc([(-r['T'], r['equiv']) for r in test])
        print(f"  Logisticka P(equiv|T) fit reps0-99: "
              f"b0={b0:.3f} b1={b1:.3f} (x=(T-75)/10); "
              f"T za P=0.5: {75 - 10 * b0 / b1:.1f}, "
              f"P=0.9: {75 + 10 * (math.log(9) - b0) / b1:.1f}, "
              f"P=0.1: {75 + 10 * (-math.log(9) - b0) / b1:.1f}")
        print(f"  Test reps100-199: Brier {brier:.4f} vs bazna "
              f"{brier_base:.4f} (omjer {brier / brier_base:.3f}), "
              f"ECE {ece:.4f}, AUC(equiv po -T) {auc_test:.3f}")
        print("  Kalibracija test (sr.predikcija -> equiv stopa): "
              + ", ".join(f"{mp:.2f}->{my:.2f}" for mp, my, _ in cal_rows))
        # kriteriji
        eqs = [b['eq'] for b in bins]
        cfs = [b['cf'] for b in bins]
        mono_viol = [round(eqs[i + 1] - eqs[i], 3)
                     for i in range(9) if eqs[i + 1] - eqs[i] > 0.03]
        crit = {
            'a': not mono_viol
                 and spearman(list(range(10)), eqs) <= -0.90,
            'b': eqs[0] >= 0.90 and eqs[-1] <= 0.20,
            'c': any(0.30 <= eqs[i] <= 0.70 for i in (3, 4, 5, 6)),
            'd': spearman(list(range(10)), cfs) <= -0.90
                 and cfs[0] >= 0.90 and cfs[-1] <= 0.20,
            'e': brier <= 0.80 * brier_base and ece <= 0.05,
        }
        print(f"  Spearman decil-equiv {spearman(list(range(10)), eqs):.3f}, "
              f"decil-CF {spearman(list(range(10)), cfs):.3f}, "
              f"monotonost prekrsaji >0.03: {mono_viol}")
        print(f"  Kriteriji k={k}: " + ", ".join(
            f"({c}) {'PASS' if v else 'FAIL'}"
            for c, v in crit.items()))
        verdicts[k] = crit
    both = {c: all(verdicts[k][c] for k in (8, 16))
            for c in 'abcde'}
    print("\nPresuda po kriteriju prije pokretanja:")
    if all(both.values()):
        print("  KVANTITATIVNO KALIBRIRANA na oba k "
              "((a)-(e) svi PASS).")
    elif all(both[c] for c in 'abcd'):
        print("  GRADIJENT RIZIKA POSTOJI ((a)-(d) PASS), ali "
              "brojka rizika iz T ne prenosi se cisto ((e) FAIL).")
    elif not both['b']:
        print("  Margina rangira, ali ne razdvaja rizik "
              "kvantitativno na ovoj mrezi ((b) FAIL).")
    else:
        print("  DJELOMICNO: " + ", ".join(
            f"({c}) {'PASS' if v else 'FAIL'}"
            for c, v in both.items()))

if __name__ == '__main__':
    main()
