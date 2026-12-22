#!/usr/bin/env python3
"""
Detekcija margine (A5 stability) - STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Sljedeci test (a) iz 2D karte W x CORR: moze li
sustav iz same druge okoline procijeniti marginu (udaljenost
od granice) i prepoznati da je iza granice, gdje karta daje
ground truth PASS/FAIL po celiji.

OPERACIONALIZACIJA (zapisana prije pokretanja):
  Iste okoline kao 2D karta: seed 20261226, 200 ponavljanja,
  n=80, sum oznaka 5%, agree 60..85 x CORR 0,1,2,3,4,6,
  k=8 i k=16 mamaca. Bez pretrage arhive: detektor vidi samo
  uzorak druge okoline (X, y) po celiji i ponavljanju.
  Ground truth: PASS/FAIL celije iz izvedene 2D karte
  (CF>=0.80 i Acc_after>=0.85; k=8 18/36, k=16 13/36),
  prepisano iz izvjestaja karte. To je oznaka rezima celije,
  ne ishoda pojedinog ponavljanja.
  D1 (oracle-par): sustav zna koji je par uzrocan (A, C) i
    sum oznaka 5% (dizajner dao - ograda).
    m = udio (A xor C) != y  ->  CORR_hat iz
        m = 0.05 + 0.9*2p(1-p), p u [0, 0.5].
    agree_raw = srednje slaganje mamaca s y  ->
        agree_hat = (agree_raw - 0.05)/0.9.
    Skor margine T = agree_hat + 2.86*CORR_hat(%).
    Omjer 2.86 bodova agree po bodu CORR iz nagiba granice
    karte (~5 agree ~ 1.5-2 CORR), zapisan prije pokretanja.
    Predikcija FAIL ako T > Tcrit_k, Tcrit iz karte
    agree*(CORR=0): k=8 83.6, k=16 77.8 (CF=0.80 krivulja;
    PASS/Acc granica lezi nesto unutar nje - poznata ograda).
  D2 (slijepi par): par (i,j) s najmanjim XOR neslaganjem s y
    medu svim parovima; m_best i srednje slaganje preostalih
    znacajki s y ulaze u isti T. Biljezi je li najbolji par
    uzrocni (0,1).
  Kontrole/ablacije: samo agree_raw, samo m (AUC svake).

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Sidro: PASS celija 18 (k=8) i 13 (k=16); srednji agree_raw
    i m u celiji (60,0) unutar 0.02 od analitickih 0.59/0.05.
  Detektor D1 koristan ako na oba k:
    AUC(T; FAIL celije) >= 0.90  I
    balansirana tocnost na Tcrit_k >= 0.80.
  Ako AUC drzi, a balansirana tocnost padne: signal postoji,
    kalibracija praga iz karte ne prenosi se. Ako AUC padne:
    margina se iz uzorka n=80 ne cita pouzdano.
  Uz to: cluster-bootstrap 95% CI za AUC (resample
  ponavljanja, jer celije dijele CRN), korelacija i RMSE
  T prema T_true = agree + 2.86*CORR, AUC kontrola i D2,
  udio D2 najboljeg para = uzrocni par po celiji.
Ograde unaprijed: D1 zna uzrocni par i sum; granica i omjer
kalibrirani iz karte (nije otkrivanje granice iz nicega);
oznaka je rezim celije, ne pojedini pick; okolinu dao
dizajner; korupcija simetricna.
"""
import math, random, statistics
from itertools import combinations

REPS = 200
AGREES = [60, 65, 70, 75, 80, 85]
CORRS = [0, 1, 2, 3, 4, 6]
SLOPE = 2.86
TCRIT = {8: 83.6, 16: 77.8}
# PASS celije iz izvedene 2D karte (izvjestaj 2026-12-15)
PASS = {
    8: {(60, p) for p in CORRS} | {(65, p) for p in (0, 1, 2, 3, 4)}
       | {(70, p) for p in (0, 1, 2, 3)} | {(75, p) for p in (0, 1)}
       | {(80, 0)},
    16: {(60, p) for p in CORRS} | {(65, p) for p in (0, 1, 2, 3)}
        | {(70, p) for p in (0, 1)} | {(75, 0)},
}

def gen_cells(k):
    """Ista RNG sekvenca kao gen_env_variants u karti;
    vraca po ponavljanju dict celija -> (X, y)."""
    rng = random.Random(20261226)
    out = []
    for _ in range(REPS):
        base = []
        for _ in range(80):
            a, c = rng.randrange(2), rng.randrange(2)
            lab = a ^ c
            u_spur = [rng.random() for _ in range(k)]
            u_noise = rng.random()
            u_flip = [rng.random(), rng.random()]
            base.append((a, c, lab, u_spur, u_noise, u_flip))
        cells = {}
        for agree in AGREES:
            for corr in CORRS:
                X, y = [], []
                for a, c, lab, u_spur, u_noise, u_flip in base:
                    x = [a, c] + [0] * k
                    if u_flip[0] < corr / 100:
                        x[0] = 1 - x[0]
                    if u_flip[1] < corr / 100:
                        x[1] = 1 - x[1]
                    for idx in range(k):
                        x[2 + idx] = (lab if u_spur[idx] < agree / 100
                                      else 1 - lab)
                    y.append(1 - lab if u_noise < 0.05 else lab)
                    X.append(x)
                cells[(agree, corr)] = (X, y)
        out.append(cells)
    return out

def corr_hat_pct(m):
    q = min(max((m - 0.05) / 0.9, 0.0), 0.5)
    p = (1 - math.sqrt(max(1 - 2 * q, 0.0))) / 2
    return 100 * p

def score(m, agree_raw):
    agree_hat = 100 * (agree_raw - 0.05) / 0.9
    return agree_hat + SLOPE * corr_hat_pct(m)

def auc(pairs):
    """pairs: (skor, oznaka 1=FAIL). Mann-Whitney s tie 0.5."""
    pos = [s for s, t in pairs if t == 1]
    neg = [s for s, t in pairs if t == 0]
    if not pos or not neg:
        return float('nan')
    neg_sorted = sorted(neg)
    import bisect
    total = 0.0
    for s in pos:
        lo = bisect.bisect_left(neg_sorted, s)
        hi = bisect.bisect_right(neg_sorted, s)
        total += lo + 0.5 * (hi - lo)
    return total / (len(pos) * len(neg))

def main():
    print(f"Detekcija margine, {REPS} ponavljanja, kriteriji "
          "zapisani prije pokretanja")
    for k in (8, 16):
        assert len(PASS[k]) == (18 if k == 8 else 13), len(PASS[k])
        reps = gen_cells(k)
        rows = []  # (rep, agree, corr, fail, T, agree_raw, m,
                   #  T_blind, blind_causal)
        for ri, cells in enumerate(reps):
            for (agree, corr), (X, y) in cells.items():
                n = len(y)
                m = sum(1 for x, yy in zip(X, y)
                        if (x[0] ^ x[1]) != yy) / n
                agree_raw = statistics.mean(
                    sum(1 for x, yy in zip(X, y) if x[j] == yy) / n
                    for j in range(2, 2 + k))
                # D2 slijepi par
                best = None
                for i, j in combinations(range(2 + k), 2):
                    mm = sum(1 for x, yy in zip(X, y)
                             if (x[i] ^ x[j]) != yy) / n
                    if best is None or mm < best[0]:
                        best = (mm, i, j)
                m_best, bi, bj = best
                rest = [j for j in range(2 + k) if j not in (bi, bj)]
                agree_blind = statistics.mean(
                    sum(1 for x, yy in zip(X, y) if x[j] == yy) / n
                    for j in rest)
                rows.append((ri, agree, corr,
                             0 if (agree, corr) in PASS[k] else 1,
                             score(m, agree_raw), agree_raw, m,
                             score(m_best, agree_blind),
                             1 if (bi, bj) == (0, 1) else 0))
        # sidro (60,0)
        anchor = [r for r in rows if r[1] == 60 and r[2] == 0]
        a_raw = statistics.mean(r[5] for r in anchor)
        m_raw = statistics.mean(r[6] for r in anchor)
        print(f"\nk={k}: PASS celija {len(PASS[k])}/36; sidro "
              f"(60,0) agree_raw {a_raw:.3f} (analiticki 0.590), "
              f"m {m_raw:.3f} (0.050) -> "
              + ("OK" if abs(a_raw - 0.59) < 0.02
                 and abs(m_raw - 0.05) < 0.02 else "ODSTUPANJE"))
        def auc_of(idx):
            return auc([(r[idx], r[3]) for r in rows])
        a_t, a_agree, a_m, a_blind = (auc_of(4), auc_of(5),
                                      auc_of(6), auc_of(7))
        # cluster bootstrap AUC(T) po ponavljanju
        by_rep = {}
        for r in rows:
            by_rep.setdefault(r[0], []).append((r[4], r[3]))
        rng = random.Random(999)
        boots = []
        rep_ids = list(by_rep)
        for _ in range(500):
            sample = []
            for _ in rep_ids:
                sample += by_rep[rng.choice(rep_ids)]
            boots.append(auc(sample))
        boots.sort()
        lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]
        # balansirana tocnost na Tcrit
        tp = sum(1 for r in rows if r[3] == 1 and r[4] > TCRIT[k])
        fn = sum(1 for r in rows if r[3] == 1 and r[4] <= TCRIT[k])
        tn = sum(1 for r in rows if r[3] == 0 and r[4] <= TCRIT[k])
        fp = sum(1 for r in rows if r[3] == 0 and r[4] > TCRIT[k])
        bal = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
        # T prema T_true
        ts = [r[4] for r in rows]
        tt = [r[1] + SLOPE * r[2] for r in rows]
        rmse = math.sqrt(statistics.mean(
            (a - b) ** 2 for a, b in zip(ts, tt)))
        corr_t = statistics.correlation(ts, tt)
        print(f"  AUC D1 T {a_t:.3f} cluster-CI [{lo:.3f}, {hi:.3f}]; "
              f"kontrole: samo agree {a_agree:.3f}, samo m {a_m:.3f}; "
              f"D2 slijepi {a_blind:.3f}")
        print(f"  Balansirana tocnost na Tcrit={TCRIT[k]}: {bal:.3f} "
              f"(FAIL uhvaceno {tp}/{tp+fn}={tp/(tp+fn):.3f}, "
              f"PASS zadrzano {tn}/{tn+fp}={tn/(tn+fp):.3f})")
        print(f"  T prema T_true: korelacija {corr_t:.3f}, "
              f"RMSE {rmse:.2f} bodova agree-ekvivalenta")
        print(f"  D2 najbolji par = uzrocni: "
              f"{statistics.mean(r[8] for r in rows):.3f} ukupno; "
              "po celiji (red agree, stupac CORR):")
        for agree in AGREES:
            print(f"    {agree}: " + " ".join(
                f"{statistics.mean(r[8] for r in rows if r[1]==agree and r[2]==corr):.2f}"
                for corr in CORRS))
        print("  Srednji T po celiji (P=PASS celija karte):")
        for agree in AGREES:
            print(f"    {agree}: " + " ".join(
                f"{statistics.mean(r[4] for r in rows if r[1]==agree and r[2]==corr):.1f}"
                + ('P' if (agree, corr) in PASS[k] else '.')
                for corr in CORRS))
        verdict = ("KORISTAN po kriteriju" if a_t >= 0.90 and bal >= 0.80
                   else "SIGNAL BEZ KALIBRACIJE" if a_t >= 0.90
                   else "NE CITA MARGINU po kriteriju")
        print(f"  Presuda k={k}: {verdict} "
              f"(AUC>=0.90 i bal>=0.80 zapisano prije pokretanja)")

if __name__ == '__main__':
    main()
