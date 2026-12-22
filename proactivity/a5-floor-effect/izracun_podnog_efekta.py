#!/usr/bin/env python3
"""Provjera podnog efekta iz postojecih Q-gate odluka.

Prijedlog, nije kanon. Bez novog searcha/modeliranja.

Operacionalizacija zakljucana prije izracuna:
- Isti cache kao Q-gate transfer/KI/D-Dn: k=8 BEAM=128,
  k=16 BEAM=512, 200 uparenih ponavljanja po k.
- Primarne trojke A/B/C = CORR4/CORR6/CORR8 pri W75 i W85.
  Dodatno se za kontekst prijavljuju CORR0 i train W50C4.
- P_r = CF pojedinog ponavljanja (kao u KI i D/Dn).
  Literalni pod: P_r == 0. Blizu poda: P_r <= 0.05 i <=0.10.
  Takoder ekvivalentan izbor (equiv_pick) i Acc_after (aa),
  jer CF u ovom aparatu nije nula nego omjer aa/ab.
- Q-gate je zakljucani transfer prag TQ=2: R_r = 1[Q_r<=2].
  accept_count = sum(R_r), accept_rate = accept_count/200.
  Udio R_r=0 jednak je stopi odbijanja.
- Deskriptivne razine acceptance poda (nase, ne Copilotov
  formalni kriterij): <=0.02 tezak, <=0.05 jak, <=0.20 znatan.
  Ishodni pod opisuje se udjelima equiv=0, CF<=0.05/0.10,
  medijanom/IQR-om i brojem razlicitih CF vrijednosti.
- Wilson 95% CI za udjele; bootstrap 10000 uparenih indeksa
  za srednji CF i razlike udjela C-A unutar trojke.
"""
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path.home() / "workspace/proactivity"
CACHE = ROOT / "a5-q-gate-transfer"
OUT = ROOT / "a5-floor-effect"
TQ = 2
BOOT = 10000
SEED = 20261215
CELLS = ["CORR0", "W50C4", "W75C4", "W75C6", "W75C8",
         "W85C4", "W85C6", "W85C8"]


def wilson(x, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = x / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, center - half), min(1.0, center + half))


def q(vals, p):
    return float(np.quantile(np.array(vals, dtype=float), p))


def boot_ci(vals, rng):
    arr = np.array(vals, dtype=float)
    idx = rng.integers(0, len(arr), size=(BOOT, len(arr)))
    means = arr[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)))


def cell_summary(rows):
    n = len(rows)
    cf = [float(r["cf"]) for r in rows]
    aa = [float(r["aa"]) for r in rows]
    equiv = [bool(r["equiv_pick"]) for r in rows]
    accept = [int(r["Q"] <= TQ) for r in rows]
    qs = [int(r["Q"]) for r in rows]
    out = {
        "n": n,
        "accept_count": int(sum(accept)),
        "accept_rate": sum(accept) / n,
        "accept_rate_wilson95": wilson(sum(accept), n),
        "reject_count_R0": int(n - sum(accept)),
        "reject_rate_R0": 1 - sum(accept) / n,
        "equiv_count": int(sum(equiv)),
        "equiv_rate": sum(equiv) / n,
        "equiv0_count": int(n - sum(equiv)),
        "equiv0_rate": 1 - sum(equiv) / n,
        "cf_mean": statistics.mean(cf),
        "cf_sd": statistics.stdev(cf),
        "cf_min": min(cf), "cf_q1": q(cf, 0.25),
        "cf_median": q(cf, 0.5), "cf_q3": q(cf, 0.75),
        "cf_max": max(cf), "cf_iqr": q(cf, 0.75) - q(cf, 0.25),
        "cf_distinct": len(set(cf)),
        "cf_top_values": [[float(v), int(c)] for v, c in
                          Counter(cf).most_common(5)],
        "aa_mean": statistics.mean(aa), "aa_median": q(aa, 0.5),
        "aa_min": min(aa), "aa_max": max(aa),
        "Q_min": min(qs), "Q_median": q(qs, 0.5), "Q_max": max(qs),
    }
    for label, vals in [
        ("cf_eq0", [x == 0 for x in cf]),
        ("cf_le_0_05", [x <= 0.05 for x in cf]),
        ("cf_le_0_10", [x <= 0.10 for x in cf]),
        ("cf_le_0_20", [x <= 0.20 for x in cf]),
        ("aa_le_0_05", [x <= 0.05 for x in aa]),
        ("aa_le_0_10", [x <= 0.10 for x in aa]),
    ]:
        x = int(sum(vals))
        out[label + "_count"] = x
        out[label + "_rate"] = x / n
        out[label + "_wilson95"] = wilson(x, n)
    return out


def paired_floor_diffs(rows_by_cell, w, rng):
    cells = [f"W{w}C{x}" for x in (4, 6, 8)]
    indicators = {}
    for name, fn in {
        "reject_R0": lambda r: float(r["Q"] > TQ),
        "equiv0": lambda r: float(not r["equiv_pick"]),
        "cf_le_0_10": lambda r: float(r["cf"] <= 0.10),
    }.items():
        arr = np.array([[fn(r) for r in rows_by_cell[c]] for c in cells])
        diffs = arr[2] - arr[0]
        idx = rng.integers(0, 200, size=(BOOT, 200))
        boot = diffs[idx].mean(axis=1)
        indicators[name] = {
            "rates_ABC": arr.mean(axis=1).tolist(),
            "C_minus_A": float(diffs.mean()),
            "bootstrap_ci95": [float(np.quantile(boot, 0.025)),
                               float(np.quantile(boot, 0.975))],
            "paired_counts_A0C1_A1C0": [
                int(((arr[0] == 0) & (arr[2] == 1)).sum()),
                int(((arr[0] == 1) & (arr[2] == 0)).sum())],
        }
    return indicators


def main():
    rng = np.random.default_rng(SEED)
    lines = []
    lines.append("Podni efekt — postojeci Q-gate podaci, 200 ponavljanja po k")
    lines.append(f"TQ={TQ}, bootstrap={BOOT}, seed={SEED}; prijedlog, nije kanon")
    lines.append("P=CF po ponavljanju; R=1[Q<=2]; accept_rate=sum(R)/200")
    lines.append("")
    results = {}

    for k in (8, 16):
        reps = json.loads((CACHE / f"cache_k{k}.json").read_text())
        assert len(reps) == 200
        rows = {c: [r[c] for r in reps] for c in CELLS}
        results[str(k)] = {"cells": {}, "triples": {}}
        lines.append(f"REPLIKACIJE k={k}")
        for cell in ("CORR0", "W75C4", "W85C4"):
            cov = sum(bool(r["coverage"]) for r in rows[cell])
            eq = sum(bool(r["equiv_pick"]) for r in rows[cell])
            cf = statistics.mean(r["cf"] for r in rows[cell])
            lines.append(f"  {cell}: coverage={cov}/200 equiv={eq}/200 CF={cf:.4f}")
        lines.append("")
        lines.append(f"CELIJE k={k}")
        lines.append("cell accept accept_rate Wilson95 equiv equiv0_rate "
                     "CFmean CFmed[IQR] CF<=.05 CF<=.10 CF=0 distinct Qmed")
        for cell in CELLS:
            s = cell_summary(rows[cell])
            s["cf_mean_bootstrap_ci95"] = boot_ci(
                [r["cf"] for r in rows[cell]], rng)
            results[str(k)]["cells"][cell] = s
            lines.append(
                f"{cell:6s} {s['accept_count']:3d}/200 {s['accept_rate']:.3f} "
                f"[{s['accept_rate_wilson95'][0]:.3f},{s['accept_rate_wilson95'][1]:.3f}] "
                f"{s['equiv_count']:3d}/200 {s['equiv0_rate']:.3f} "
                f"{s['cf_mean']:.4f} {s['cf_median']:.4f}[{s['cf_iqr']:.4f}] "
                f"{s['cf_le_0_05_count']:3d} {s['cf_le_0_10_count']:3d} "
                f"{s['cf_eq0_count']:3d} {s['cf_distinct']:3d} {s['Q_median']:.0f}")
        lines.append("")
        for w in (75, 85):
            d = paired_floor_diffs(rows, w, rng)
            results[str(k)]["triples"][f"W{w}"] = d
            lines.append(f"TROJKA k={k} W{w}: A/B/C=CORR4/6/8, razlike C-A")
            for name, v in d.items():
                lines.append(
                    f"  {name}: stope=" +
                    "/".join(f"{x:.3f}" for x in v["rates_ABC"]) +
                    f" C-A={v['C_minus_A']:+.3f} CI95="
                    f"[{v['bootstrap_ci95'][0]:+.3f},{v['bootstrap_ci95'][1]:+.3f}] "
                    f"prijelazi A0C1/A1C0={v['paired_counts_A0C1_A1C0']}")
            # Zajednicki pod u C i prijelazi u njega
            a, b, c = (rows[f"W{w}C{x}"] for x in (4, 6, 8))
            joint = {
                "C_reject_and_equiv0": sum(r["Q"] > TQ and not r["equiv_pick"] for r in c),
                "C_reject_and_cf_le_0_10": sum(r["Q"] > TQ and r["cf"] <= 0.10 for r in c),
                "all_ABC_reject": sum(x["Q"] > TQ and y["Q"] > TQ and z["Q"] > TQ
                                      for x, y, z in zip(a, b, c)),
                "all_ABC_equiv0": sum(not x["equiv_pick"] and not y["equiv_pick"]
                                      and not z["equiv_pick"] for x, y, z in zip(a, b, c)),
                "all_ABC_cf_le_0_10": sum(x["cf"] <= 0.10 and y["cf"] <= 0.10
                                          and z["cf"] <= 0.10 for x, y, z in zip(a, b, c)),
                "cf_identical_ABC": sum(x["cf"] == y["cf"] == z["cf"]
                                        for x, y, z in zip(a, b, c)),
                "equiv_identical_ABC": sum(x["equiv_pick"] == y["equiv_pick"]
                                           == z["equiv_pick"]
                                           for x, y, z in zip(a, b, c)),
                "Q_identical_ABC": sum(x["Q"] == y["Q"] == z["Q"]
                                       for x, y, z in zip(a, b, c)),
            }
            results[str(k)]["triples"][f"W{w}"]["joint"] = joint
            lines.append("  zajednicki pod: " + ", ".join(
                f"{key}={val}/200" for key, val in joint.items()))
        lines.append("")

    text = "\n".join(lines) + "\n"
    (OUT / "rezultati_podnog_efekta.txt").write_text(text)
    (OUT / "rezultati_podnog_efekta.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False))
    print(text)


if __name__ == "__main__":
    main()
