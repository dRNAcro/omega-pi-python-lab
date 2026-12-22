#!/usr/bin/env python3
"""D i Dn iz postojecih Q-gate odluka (prijedlog, nije kanon).

Operacionalizacija zapisana prije izracuna:
- Isti cache i iste trojke kao KI izracun: CORR4 -> CORR6 -> CORR8
  pri W75 i W85, k=8 (BEAM=128) i k=16 (BEAM=512),
  200 uparenih ponavljanja po k, bez novog searcha/modeliranja.
- Primarno P = CF pojedinog ponavljanja.
- Copilotove definicije:
    D  = B - (A+C)/2
    Dn = D / (|A-C| + eps), eps=1e-12.
  Negativan D/Dn: B je ispod tetive A-C (rani veci pad, zatim pod).
  Pozitivan D/Dn: B je iznad tetive (odgodjeni pad).
- Primarni estimand je agregatni D/Dn iz srednjih CF triju celija.
  Bootstrap 10000 uparenih resampliranja indeksa ponavljanja:
  u svakom se resamplu prvo racunaju sredine A/B/C, zatim D i Dn.
- Dijagnostika po ponavljanju: D_r i Dn_r, medijani, raspodjela i
  bootstrap CI sredine D_r. Sredina D_r mora biti jednaka
  agregatnom D jer je D linearan; sredina Dn_r nije jednaka
  agregatnom Dn jer je Dn omjer. Ako je A=C i B razlicit, Dn_r je
  singularan (nazivnik ~0); takva se ponavljanja broje zasebno i
  sirova sredina Dn_r tada nije interpretabilna.
- Osjetljivost: P = indikator ekvivalentnog izbora; eps=0.01 za Dn.
- Copilot nije dao formalni prag prolaza za D/Dn, samo primjere
  Dn=0.15 mali, 0.45 umjeren, 1.2 vrlo jak lom. Zato se ne
  proglasava PASS/FAIL; magnitude se opisuju, a predznak zadrzava.
  Napomena: za monotonu trojku (B izmedju A i C) vrijedi |Dn|<=0.5,
  pa Dn=1.2 zahtijeva nemonotono prebacivanje B izvan [A,C].
"""
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path.home() / "workspace/proactivity"
CACHE = ROOT / "a5-q-gate-transfer"
OUT = ROOT / "a5-d-dn"
EPS = 1e-12
BOOT = 10000
SEED = 20261215


def d_dn(a, b, c, eps=EPS):
    d = b - (a + c) / 2.0
    return d, d / (abs(a - c) + eps)


def quantile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - pos) + sorted_vals[hi] * (pos - lo)


def ci(vals, lo=0.025, hi=0.975):
    s = sorted(vals)
    return (quantile(s, lo), quantile(s, hi))


def summarize(k, w, rows, kind="cf", eps=EPS, rng=None):
    cells = [f"W{w}C{x}" for x in (4, 6, 8)]
    P = np.array([[float(r[c]["cf"] if kind == "cf" else r[c]["equiv_pick"])
                   for c in cells] for r in rows], dtype=float)
    n = len(P)
    assert n == 200
    means = P.mean(axis=0)
    d_agg, dn_agg = d_dn(*means, eps=eps)

    d_r = P[:, 1] - (P[:, 0] + P[:, 2]) / 2.0
    dn_r = d_r / (np.abs(P[:, 0] - P[:, 2]) + eps)

    idx = rng.integers(0, n, size=(BOOT, n))
    bm = P[idx].mean(axis=1)                     # bootstrap sredine celija
    boot_d_agg = bm[:, 1] - (bm[:, 0] + bm[:, 2]) / 2.0
    boot_dn_agg = boot_d_agg / (np.abs(bm[:, 0] - bm[:, 2]) + eps)
    boot_d_r_mean = d_r[idx].mean(axis=1)
    boot_dn_r_mean = dn_r[idx].mean(axis=1)

    # Raspodjela Dn_r zaokruzena na 6 decimala (dijagnostika degeneracije)
    dist = Counter(round(float(x), 6) for x in dn_r)
    top_dist = sorted(dist.items(), key=lambda kv: -kv[1])[:6]
    singular = (np.abs(P[:, 0] - P[:, 2]) <= 1e-9) & (np.abs(d_r) > 1e-9)
    dn_r_regular = dn_r[~singular]

    return {
        "k": k, "W": w, "cells": cells, "kind": kind, "eps": eps, "n": n,
        "cell_means": means.tolist(),
        "total_change_C_minus_A": float(means[2] - means[0]),
        "segment_changes": [float(means[1] - means[0]),
                            float(means[2] - means[1])],
        "D_agg": float(d_agg),
        "D_agg_boot_ci95": ci(boot_d_agg.tolist()),
        "D_agg_bonferroni_ci": ci(boot_d_agg.tolist(), 0.00625, 0.99375),
        "Dn_agg": float(dn_agg),
        "Dn_agg_boot_ci95": ci(boot_dn_agg.tolist()),
        "Dn_agg_bonferroni_ci": ci(boot_dn_agg.tolist(), 0.00625, 0.99375),
        "D_r_mean": float(d_r.mean()),
        "D_r_sd": float(d_r.std(ddof=1)),
        "D_r_median": float(np.median(d_r)),
        "D_r_q1_q3": [float(np.quantile(d_r, 0.25)),
                      float(np.quantile(d_r, 0.75))],
        "D_r_mean_boot_ci95": ci(boot_d_r_mean.tolist()),
        "D_r_negative_zero_positive": [int((d_r < -1e-12).sum()),
                                       int((np.abs(d_r) <= 1e-12).sum()),
                                       int((d_r > 1e-12).sum())],
        "Dn_r_mean": float(dn_r.mean()),
        "Dn_r_sd": float(dn_r.std(ddof=1)),
        "Dn_r_median": float(np.median(dn_r)),
        "Dn_r_q1_q3": [float(np.quantile(dn_r, 0.25)),
                       float(np.quantile(dn_r, 0.75))],
        "Dn_r_mean_boot_ci95": ci(boot_dn_r_mean.tolist()),
        "Dn_r_top_values": [[float(v), int(c)] for v, c in top_dist],
        "Dn_r_distinct_values": len(dist),
        "Dn_r_singular_count": int(singular.sum()),
        "Dn_r_mean_excluding_singular": (
            float(dn_r_regular.mean()) if len(dn_r_regular) else None),
        "Dn_r_max_abs": float(np.max(np.abs(dn_r))),
    }


def main():
    rng = np.random.default_rng(SEED)
    all_rows = {}
    lines = []
    lines.append("D i Dn — postojeci podaci, 200 uparenih ponavljanja po k")
    lines.append(f"bootstrap={BOOT}, seed={SEED}, eps={EPS:g}, P=CF primarno")
    lines.append("D=B-(A+C)/2; Dn=D/(|A-C|+eps); negativno = B ispod tetive")
    lines.append("")

    for k in (8, 16):
        rows = json.loads((CACHE / f"cache_k{k}.json").read_text())
        assert len(rows) == 200
        all_rows[k] = rows
        lines.append(f"REPLIKACIJE k={k}")
        for cell in ("CORR0", "W75C4", "W85C4"):
            cov = sum(bool(r[cell]["coverage"]) for r in rows)
            eq = sum(bool(r[cell]["equiv_pick"]) for r in rows)
            cf = statistics.mean(r[cell]["cf"] for r in rows)
            lines.append(f"  {cell}: coverage={cov}/200 equiv={eq}/200 CF={cf:.4f}")
        lines.append("")

    results = []
    for k in (8, 16):
        for w in (75, 85):
            r = summarize(k, w, all_rows[k], "cf", EPS, rng)
            results.append(r)
            lines.append(f"PRIMARNO k={k} W{w}: CORR4->6->8, P=CF")
            lines.append("  srednji CF A/B/C = " +
                         "/".join(f"{x:.4f}" for x in r["cell_means"]) +
                         f"  ukupna promjena C-A={r['total_change_C_minus_A']:+.4f}" +
                         "  segmenti=" +
                         "/".join(f"{x:+.4f}" for x in r["segment_changes"]))
            lines.append(
                f"  D_agg={r['D_agg']:+.4f} bootstrap CI95="
                f"[{r['D_agg_boot_ci95'][0]:+.4f},{r['D_agg_boot_ci95'][1]:+.4f}] "
                f"Bonferroni98.75=[{r['D_agg_bonferroni_ci'][0]:+.4f},"
                f"{r['D_agg_bonferroni_ci'][1]:+.4f}]")
            lines.append(
                f"  Dn_agg={r['Dn_agg']:+.4f} bootstrap CI95="
                f"[{r['Dn_agg_boot_ci95'][0]:+.4f},{r['Dn_agg_boot_ci95'][1]:+.4f}] "
                f"Bonferroni98.75=[{r['Dn_agg_bonferroni_ci'][0]:+.4f},"
                f"{r['Dn_agg_bonferroni_ci'][1]:+.4f}]")
            lines.append(
                f"  D_r: mean={r['D_r_mean']:+.4f} sd={r['D_r_sd']:.4f} "
                f"medijan={r['D_r_median']:+.4f} Q1/Q3="
                f"{r['D_r_q1_q3'][0]:+.4f}/{r['D_r_q1_q3'][1]:+.4f} "
                f"mean CI95=[{r['D_r_mean_boot_ci95'][0]:+.4f},"
                f"{r['D_r_mean_boot_ci95'][1]:+.4f}] "
                f"neg/zero/pos={r['D_r_negative_zero_positive']}")
            if r["Dn_r_singular_count"]:
                lines.append(
                    f"  Dn_r: SINGULARNO u {r['Dn_r_singular_count']}/200 "
                    f"(A=C, B razlicit; max|Dn_r|={r['Dn_r_max_abs']:.3g}); "
                    f"sredina/CI sirovog Dn_r nisu interpretabilni. "
                    f"medijan={r['Dn_r_median']:+.4f} Q1/Q3="
                    f"{r['Dn_r_q1_q3'][0]:+.4f}/{r['Dn_r_q1_q3'][1]:+.4f} "
                    f"sredina bez singularnih (dijagnostika)="
                    f"{r['Dn_r_mean_excluding_singular']:+.4f}")
            else:
                lines.append(
                    f"  Dn_r: mean={r['Dn_r_mean']:+.4f} sd={r['Dn_r_sd']:.4f} "
                    f"medijan={r['Dn_r_median']:+.4f} Q1/Q3="
                    f"{r['Dn_r_q1_q3'][0]:+.4f}/{r['Dn_r_q1_q3'][1]:+.4f} "
                    f"mean CI95=[{r['Dn_r_mean_boot_ci95'][0]:+.4f},"
                    f"{r['Dn_r_mean_boot_ci95'][1]:+.4f}] "
                    f"razlicitih vrijednosti={r['Dn_r_distinct_values']}")
            lines.append("  Dn_r najcesce vrijednosti: " +
                         ", ".join(f"{v:+.4f}x{c}"
                                   for v, c in r["Dn_r_top_values"]))
            lines.append("")

    lines.append("OSJETLJIVOST P=indikator ekvivalentnog izbora (agregatno)")
    sens = []
    for k in (8, 16):
        for w in (75, 85):
            r = summarize(k, w, all_rows[k], "equiv", EPS, rng)
            sens.append(r)
            lines.append(
                f"  k={k} W{w}: sredine=" +
                "/".join(f"{x:.4f}" for x in r["cell_means"]) +
                f" D_agg={r['D_agg']:+.4f} CI95=[{r['D_agg_boot_ci95'][0]:+.4f},"
                f"{r['D_agg_boot_ci95'][1]:+.4f}] Dn_agg={r['Dn_agg']:+.4f} "
                f"CI95=[{r['Dn_agg_boot_ci95'][0]:+.4f},"
                f"{r['Dn_agg_boot_ci95'][1]:+.4f}] "
                f"Dn_r_singular={r['Dn_r_singular_count']} "
                f"Dn_r_mean_bez_singularnih="
                f"{r['Dn_r_mean_excluding_singular']:+.4f}")
    lines.append("")
    lines.append("OSJETLJIVOST eps=0.01, P=CF (samo Dn_agg i Dn_r_mean)")
    eps_sens = []
    for k in (8, 16):
        for w in (75, 85):
            cells = [f"W{w}C{x}" for x in (4, 6, 8)]
            P = np.array([[r[c]["cf"] for c in cells] for r in all_rows[k]],
                         dtype=float)
            means = P.mean(axis=0)
            _, dn_agg = d_dn(*means, eps=0.01)
            d_r = P[:, 1] - (P[:, 0] + P[:, 2]) / 2.0
            dn_r_mean = float((d_r / (np.abs(P[:, 0] - P[:, 2]) + 0.01)).mean())
            eps_sens.append({"k": k, "W": w, "Dn_agg_eps001": float(dn_agg),
                             "Dn_r_mean_eps001": dn_r_mean})
            lines.append(f"  k={k} W{w}: Dn_agg={dn_agg:+.4f} "
                         f"Dn_r_mean={dn_r_mean:+.4f}")

    text = "\n".join(lines) + "\n"
    (OUT / "rezultati_d_dn.txt").write_text(text)
    (OUT / "rezultati_d_dn.json").write_text(
        json.dumps({"primary_cf": results, "sensitivity_equiv": sens,
                    "sensitivity_eps001": eps_sens},
                   indent=2, ensure_ascii=False))
    print(text)


if __name__ == "__main__":
    main()
