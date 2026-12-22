#!/usr/bin/env python3
"""8 kljucnih metrika iz postojecih podataka (bez novog izvodjenja).
Izvori (200 ponavljanja svaki, prijedlozi, nije kanon):
- a5-w-corr-map/rezultati_w_corr_map.txt   (CF karta, PASS celije)
- a5-quorum-rq/rezultati_quorum_rq.txt     (RQ=DQR binovi, sr. RQ po celiji)
- a5-margin-detector/rezultati_margin_detector.txt (AUC)
- a5-margin-calibration/rezultati_margin_calibration.txt (ECE, Brier, AUC equiv)
- a5-corr-k/rezultati_corr_k.txt + a5-corr-fine (CORR*(k))
- a5-cf-k/rezultati_cf_k.txt               (DECOY*: CF(k))
Tablice dolje prepisane su iz tih izlaza; skripta racuna izvedene velicine.
"""
agree = [60, 65, 70, 75, 80, 85]
corr = [0, 1, 2, 3, 4, 6]
cf = {
    8: [[.990, .989, .986, .986, .977, .975],
        [.988, .982, .982, .974, .954, .851],
        [.982, .978, .936, .877, .810, .548],
        [.983, .929, .846, .672, .488, .242],
        [.942, .736, .479, .302, .209, .085],
        [.744, .425, .199, .100, .071, .038]],
    16: [[.994, .994, .989, .987, .975, .897],
         [.988, .986, .961, .916, .839, .576],
         [.988, .951, .811, .618, .414, .180],
         [.932, .704, .449, .239, .156, .049],
         [.694, .268, .103, .050, .045, .030],
         [.192, .071, .037, .032, .032, .032]],
}
# PASS = CF>=0.80 i Acc_after>=0.85 (kriterij karte)
pass_cells = {
    8: {(60,0),(60,1),(60,2),(60,3),(60,4),(60,6),(65,0),(65,1),(65,2),
        (65,3),(65,4),(70,0),(70,1),(70,2),(70,3),(75,0),(75,1),(80,0)},
    16: {(60,0),(60,1),(60,2),(60,3),(60,4),(60,6),(65,0),(65,1),(65,2),
         (65,3),(70,0),(70,1),(75,0)},
}
rq_mean = {  # sr. RQ po celiji, eps=0.02
    8: [[0.020,0.023,0.027,0.038,0.056,0.144],
        [0.023,0.034,0.056,0.106,0.175,0.394],
        [0.029,0.078,0.177,0.304,0.440,0.702],
        [0.101,0.303,0.487,0.668,0.775,0.926],
        [0.466,0.699,0.844,0.917,0.955,0.990],
        [0.902,0.943,0.977,0.987,0.989,0.999]],
    16: [[0.018,0.020,0.033,0.053,0.140,0.328],
         [0.019,0.053,0.126,0.282,0.427,0.738],
         [0.104,0.298,0.550,0.728,0.840,0.944],
         [0.496,0.806,0.924,0.970,0.986,0.998],
         [0.963,0.990,0.996,0.999,0.999,1.000],
         [0.998,1.000,1.000,1.000,1.000,1.000]],
}
# reprezentativne sirine celija: agree domena 60-85, CORR domena 0-6 (sredista)
aw = [2.5, 5, 5, 5, 5, 2.5]
cw = [0.5, 1, 1, 1, 1.5, 1.0]
DOMAIN = 25 * 6  # 150 pp*%

for k in (8, 16):
    ps = pass_cells[k]
    area = sum(aw[agree.index(a)] * cw[corr.index(c)] for a, c in ps)
    cf80 = sum(v >= 0.80 for r in cf[k] for v in r)
    print(f"k={k}: RA celije {len(ps)}/36={len(ps)/36:.3f}; "
          f"RA povrsinski {area:.1f}/{DOMAIN}={area/DOMAIN:.3f}; "
          f"samo CF>=0.80: {cf80}/36={cf80/36:.3f}; "
          f"sr.CF karte {sum(sum(r) for r in cf[k])/36:.3f}")
    for lab, sel in [("PASS", ps),
                     ("FAIL", {(a, c) for a in agree for c in corr} - ps)]:
        vals = [rq_mean[k][agree.index(a)][corr.index(c)] for a, c in sel]
        print(f"  sr.RQ(DQR) {lab} celije: {sum(vals)/len(vals):.3f} "
              f"(QP={1-sum(vals)/len(vals):.3f})")

def get(k, a, c):
    return cf[k][agree.index(a)][corr.index(c)]

for k, base in [(8, 0.990), (16, 0.994)]:
    print(f"k={k} SP = CF(W)*CF(CORR)/CF(W+CORR) [sirovi / norm. bazom]:")
    for a in (65, 70, 75, 80, 85):
        row = []
        for c in (2, 4, 6):
            A, B, AB = get(k, a, 0), get(k, 60, c), get(k, a, c)
            row.append(f"W{a}C{c} {A*B/AB:.2f}/{A*B/(base*AB):.2f}")
        print("  " + "  ".join(row))

print("PI = AUC_detektor*(1-ECE): k8", round(0.943*(1-0.0291), 3),
      "k16", round(0.946*(1-0.0106), 3))
print("IB proxy (trapez RA celija, log2 k 8->16):",
      round((18/36 + 13/36) / 2, 3), "oktava*udio")
