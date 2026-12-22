#!/usr/bin/env python3
"""KI / CI95 / Zbreak iz postojecih Q-gate odluka (prijedlog, nije kanon).

Operacionalizacija zapisana prije izracuna:
- Izvor: cache_k8.json i cache_k16.json iz Q-gate transfer testa;
  200 uparenih ponavljanja po k, bez novog searcha i bez modeliranja.
- Primarno P = CF pojedinog ponavljanja.
- Jedino jednako razmaknute trojke u cacheu: CORR 4 -> 6 -> 8
  pri W75 i W85, za k=8 i k=16 (4 primarne trojke).
- KI_r = |P(A)-2P(B)+P(C)| / (|P(A)-P(B)|+|P(B)-P(C)|+eps),
  eps=1e-12.
- Copilotov kriterij prijeloma: KI_mean > 0.5 i donja granica
  bootstrap CI95 > 0.2. Zbreak = KI_mean / (s/sqrt(n)).
- Bootstrap: 10000 resampliranja ponavljanja s vracanjem, seed fiksan.
- Revizija: KI_agg iz srednjih CF triju celija i upareni bootstrap CI
  (resamplira se indeks ponavljanja, pa se racunaju sredine i tek onda KI).
  Za KI_agg nije unaprijed proglasen zaseban kriterij; pragovi 0.5/0.2
  prikazuju se samo deskriptivno.
- Osjetljivost: P = indikator ekvivalentnog izbora; eps=0.01;
  Bonferroni 98.75% CI za 4 primarne trojke.
"""
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path.home() / "workspace/proactivity"
CACHE = ROOT / "a5-q-gate-transfer"
OUT = ROOT / "a5-ki-break"
EPS = 1e-12
BOOT = 10000
SEED = 20261215


def ki(a, b, c, eps=EPS):
    return abs(a - 2 * b + c) / (abs(a - b) + abs(b - c) + eps)


def quantile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - pos) + sorted_vals[hi] * (pos - lo)


def summarize(k, w, rows, kind="cf", eps=EPS, rng=None):
    cells = [f"W{w}C{x}" for x in (4, 6, 8)]
    P = [[float(r[c]["cf"] if kind == "cf" else r[c]["equiv_pick"])
          for c in cells] for r in rows]
    n = len(P)
    assert n == 200
    kis = [ki(*p, eps=eps) for p in P]
    mean = statistics.mean(kis)
    sd = statistics.stdev(kis) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    zbreak = mean / se if se > 0 else None
    t_ci = (mean - 1.97 * se, mean + 1.97 * se)

    cell_means = [statistics.mean(p[i] for p in P) for i in range(3)]
    ki_agg = ki(*cell_means, eps=eps)
    signed_d = cell_means[0] - 2 * cell_means[1] + cell_means[2]

    idx = rng.integers(0, n, size=(BOOT, n))
    kis_np = np.asarray(kis)
    p_np = np.asarray(P)
    boot_mean = sorted(kis_np[idx].mean(axis=1).tolist())
    bm = p_np[idx].mean(axis=1)
    boot_agg = sorted((np.abs(bm[:, 0] - 2 * bm[:, 1] + bm[:, 2]) /
                       (np.abs(bm[:, 0] - bm[:, 1]) +
                        np.abs(bm[:, 1] - bm[:, 2]) + eps)).tolist())
    boot_d = sorted((bm[:, 0] - 2 * bm[:, 1] + bm[:, 2]).tolist())
    ci95 = (quantile(boot_mean, 0.025), quantile(boot_mean, 0.975))
    ci_bonf = (quantile(boot_mean, 0.00625), quantile(boot_mean, 0.99375))
    agg_ci95 = (quantile(boot_agg, 0.025), quantile(boot_agg, 0.975))
    d_ci95 = (quantile(boot_d, 0.025), quantile(boot_d, 0.975))
    agg_sd = statistics.stdev(boot_agg)
    return {
        "k": k, "W": w, "cells": cells, "kind": kind, "eps": eps, "n": n,
        "cell_means": cell_means,
        "ki_mean": mean, "ki_sd": sd, "ki_se": se, "zbreak": zbreak,
        "ki_median": statistics.median(kis),
        "ki_gt_0_5": sum(x > 0.5 for x in kis),
        "ki_zero": sum(x == 0 for x in kis),
        "ki_one": sum(x > 0.999999 for x in kis),
        "t_ci95": t_ci, "boot_ci95": ci95, "bonferroni_ci": ci_bonf,
        "copilot_break": bool(mean > 0.5 and ci95[0] > 0.2),
        "ki_agg": ki_agg, "ki_agg_boot_ci95": agg_ci95,
        "ki_agg_boot_sd": agg_sd,
        "ki_agg_z_boot": ki_agg / agg_sd if agg_sd > 0 else None,
        "signed_second_difference": signed_d,
        "signed_d_boot_ci95": d_ci95,
    }


def fmt(x, digits=4):
    return "nedef." if x is None else f"{x:.{digits}f}"


def main():
    rng = np.random.default_rng(SEED)
    all_rows = {}
    lines = []
    lines.append("KI / CI95 / Zbreak — postojeci podaci, 200 ponavljanja")
    lines.append(f"bootstrap={BOOT}, seed={SEED}, eps={EPS:g}, P=CF primarno")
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
                         "/".join(f"{x:.4f}" for x in r["cell_means"]))
            lines.append(
                f"  KI_mean={r['ki_mean']:.4f} sd={r['ki_sd']:.4f} "
                f"SE={r['ki_se']:.4f} Zbreak={fmt(r['zbreak'], 2)} "
                f"medijan={r['ki_median']:.4f}")
            lines.append(
                f"  t CI95=[{r['t_ci95'][0]:.4f},{r['t_ci95'][1]:.4f}] "
                f"bootstrap CI95=[{r['boot_ci95'][0]:.4f},{r['boot_ci95'][1]:.4f}] "
                f"Bonferroni98.75=[{r['bonferroni_ci'][0]:.4f},{r['bonferroni_ci'][1]:.4f}]")
            lines.append(
                f"  KI_r raspodjela: >0.5 {r['ki_gt_0_5']}/200, "
                f"=0 {r['ki_zero']}/200, ~1 {r['ki_one']}/200")
            lines.append(
                f"  Copilot kriterij (mean>0.5 i lower95>0.2): "
                f"{'PRIJELOM' if r['copilot_break'] else 'NEMA PRIJELOMA'}")
            lines.append(
                f"  REVIZIJA KI_agg={r['ki_agg']:.4f} "
                f"upareni bootstrap CI95=[{r['ki_agg_boot_ci95'][0]:.4f},"
                f"{r['ki_agg_boot_ci95'][1]:.4f}] "
                f"boot_sd={r['ki_agg_boot_sd']:.4f} "
                f"Z_agg_boot={fmt(r['ki_agg_z_boot'], 2)}")
            lines.append(
                f"  predznacena druga razlika D={r['signed_second_difference']:+.4f} "
                f"CI95=[{r['signed_d_boot_ci95'][0]:+.4f},"
                f"{r['signed_d_boot_ci95'][1]:+.4f}]")
            lines.append("")

    lines.append("OSJETLJIVOST P=indikator ekvivalentnog izbora")
    sens = []
    for k in (8, 16):
        for w in (75, 85):
            r = summarize(k, w, all_rows[k], "equiv", EPS, rng)
            sens.append(r)
            lines.append(
                f"  k={k} W{w}: sredine=" +
                "/".join(f"{x:.4f}" for x in r["cell_means"]) +
                f" KI_mean={r['ki_mean']:.4f} CI95=[{r['boot_ci95'][0]:.4f},"
                f"{r['boot_ci95'][1]:.4f}] Zbreak={fmt(r['zbreak'], 2)} "
                f"KI_agg={r['ki_agg']:.4f} aggCI95=[{r['ki_agg_boot_ci95'][0]:.4f},"
                f"{r['ki_agg_boot_ci95'][1]:.4f}]")
    lines.append("")
    lines.append("OSJETLJIVOST eps=0.01, P=CF (samo KI_mean/KI_agg)")
    for k in (8, 16):
        for w in (75, 85):
            cells = [f"W{w}C{x}" for x in (4, 6, 8)]
            P = [[r[c]["cf"] for c in cells] for r in all_rows[k]]
            kis = [ki(*p, eps=0.01) for p in P]
            means = [statistics.mean(p[i] for p in P) for i in range(3)]
            lines.append(f"  k={k} W{w}: KI_mean={statistics.mean(kis):.4f} "
                         f"KI_agg={ki(*means, eps=0.01):.4f}")

    text = "\n".join(lines) + "\n"
    (OUT / "rezultati_ki_ci95_zbreak.txt").write_text(text)
    (OUT / "rezultati_ki_ci95_zbreak.json").write_text(
        json.dumps({"primary_cf": results, "sensitivity_equiv": sens},
                   indent=2, ensure_ascii=False))
    print(text)


if __name__ == "__main__":
    main()
