#!/usr/bin/env python3
"""
CT-9 adaptivni eps regulator -- STVARNO IZVEDENO na CT-8b cacheu.
PRIJEDLOG, NIJE KANON. Kanon ostaje REF v0.9.7.

=====================================================================
ZAKLJUCANI KRITERIJI (zapisani PRIJE racunanja ishoda pravila;
svaka kasnija izmjena = novi test, ne ovaj)
=====================================================================
Pitanje (Copilotovo br.3 iz CT-8/CT-8b): sto smije prilagodjavati eps
bez curenja istine? CT-8b: AND2 NEW eps=0.02 gate artefakt
(equiv-in 0.150/0.010, EQ @0.05 1.000/0.990), OLD siri eps pusta
mamce (EQ @0.01 ~0.975/0.985, @0.10 pada 0.325/0.145).

PODACI: CT-8b cache (cache_k8.json, cache_k16.json), 200 rep/k,
celije AND2/XOR2 x OLD/NEW, RA_FULL equiv po eps gridu.
ISTI seedovi kao CT-8b -- NIJE svjeza replikacija. Signali su
motivirani CT-8b nalazom; split-half stiti samo fitanje praga,
NE izbor signala.

PRAVILO: bira eps u {0.01, 0.05} po JEDNOM signalu, bez znanja o
istini (AND2/XOR2) ni okolini (OLD/NEW). Arm je RA_FULL iz cachea.

DOPUSTENI signali (dostupni pri selekciji):
  primarni:   log Q@0.02            -- prag po k, smjer zajednicki
  sekundarni: Q@0.02/pool_size      -- ZAJEDNICKI prag preko k, smjer zajednicki
              leader_score          -- prag po k, smjer zajednicki
              log(Q@0.02/Q@0.005)   -- prag po k, smjer zajednicki
              (grid ima obje tocke 0.005 i 0.02; Q>=1 jer lider
               uvijek ulazi u vlastiti kvorum)
ZABRANJENI ulazi (curenje/dizajner): gap_best_equiv, equiv_in,
  decoy_label_corr, near_density_* (acc_AFTER), uses_spur, equiv/cf.
  Smiju se koristiti SAMO za evaluaciju/dijagnostiku, oznaceno.

FIT: 2-fold po rep parnosti (parni train -> neparni test i obrnuto).
  Smjer i prag biraju se SAMO na train dijelu maksimiziranjem
  srednjeg EQ preko 4 AND2 celije (OLD/NEW x k8/k16). Za per-k
  signal: prag po k, smjer zajednicki (zakljucano ovdje). Kandidati
  praga: sredine izmedju sortiranih jedinstvenih train vrijednosti
  + rubovi (uvijek 0.01 / uvijek 0.05). Tie-break: smjer +1 prije -1
  (signal>prag -> eps=0.05), zatim prag najblizi train medijanu.
  Evaluacija na pooled held-out predikcijama (svaki rep jednom,
  model fitan na suprotnoj parnosti).

BASELINEI: fiksni eps 0.01 / 0.02 / 0.05; oracle po celiji =
  najbolji fiksni eps iz {0.01,0.02,0.05} po celiji (gornja granica,
  oznacen kao oracle; full-grid oracle samo dijagnosticki).

PROLAZ (primarni signal, AND2) -- sve mora vrijediti:
  (P1) held-out adaptivni EQ >= 0.90 u sve 4 celije (OLD/NEW x k);
  (P2) srednji EQ preko 4 celije >= najbolji jedinstveni fiksni
       eps (max srednjeg EQ medju 0.01/0.02/0.05) + 0.05;
  (P3) upareni CI razlike adaptivni - najbolji fiksni > 0 i Holm
       p < 0.05 (obitelj primarnih usporedbi: adaptivni vs svaki
       od 3 fiksna epsa, 3 usporedbe);
  (P4) nijedna celija ne pada > 0.05 ispod svog celijskog oraclea.
  Ako bilo sto padne: presuda NE, neuljepsano. Sekundarni signali
  evaluiraju se istim kriterijima samo deskriptivno/eksploratorno;
  njihov prolaz NE mijenja presudu primarnog pravila.

XOR2 SEKUNDARNO: isti fit (prag/smjer iz AND2 fita, bez refita na
  XOR2) primjenjuje se na XOR2 OLD/NEW; EQ po celiji = transfer
  provjera, NIJE dio prolaza.

KONTROLE:
  (K1) permutirani signal: shuffle signala preko repova unutar k
       (pool OLD+NEW, AND2; unistava i per-rep vezu i razliku
       marginalnih raspodjela OLD/NEW), cijeli protokol refitan,
       1000 permutacija; adaptivni dobitak (srednji EQ - najbolji
       fiksni) mora nestati (perm raspodjela oko <=0, obs u repu).
  (K2) udio izbora eps=0.05 po celiji.
  (K3) AUC signala OLD vs NEW (dijagnostika, ne dokaz).
  (K4) Q/pool varijanta adresira radi li pravilo samo kao detektor
       okoline preko Q skale aparata (k): zajednicki prag preko k.

REPLIKACIJSKO SIDRO (prije vjerovanja cacheu): iz cachea mora izaci
  RA_FULL EQ AND2 NEW @0.02 = 0.150/0.010 i @0.05 = 1.000/0.990
  (k8/k16) te AND2 OLD @0.01 ~= 0.975/0.985 (tol 0.002). Ako se ne
  poklapa: STOP, izvijesti nesklad umjesto presude.

STATISTIKA: headline EQ s 95% CI (Wilson po celiji; bootstrap po
  repovima, zajednicki preko celija, za srednji EQ); uparene razlike
  adaptivni-fiksni s bootstrap CI, sign-flip permutacijski p i Holm.
  Bez golih srednjih vrijednosti za presudu.

OGRADE (moraju stajati u izvjestaju i poruci za Copilota): isti
seedovi kao CT-8b, signal motiviran CT-8b nalazom, aparat/proxy RA/
dizajnerove reprezentacije, prolaz != kanon ni opci regulator.
=====================================================================
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.expanduser("~/workspace/proactivity/a5-ct8b-eps-gate")
KS = [8, 16]
ENVS = ["OLD", "NEW"]
EPS_CHOICES = [0.01, 0.05]
EPS_FIXED = [0.01, 0.02, 0.05]
PASS_CELL_MIN = 0.90
PASS_GAIN = 0.05
PASS_ORACLE_TOL = 0.05
N_PERM = 1000
N_BOOT = 20000
N_SIGNFLIP = 20000
RNG_SEED = 20261216

SIGNALS = {
    "logQ02":        {"primary": True,  "per_k": True,
                      "desc": "log Q@0.02, prag po k"},
    "Q02_over_pool": {"primary": False, "per_k": False,
                      "desc": "Q@0.02/pool_size, zajednicki prag preko k"},
    "leader_score":  {"primary": False, "per_k": True,
                      "desc": "leader_score, prag po k"},
    "logQ_ratio":    {"primary": False, "per_k": True,
                      "desc": "log(Q@0.02/Q@0.005), prag po k"},
}
PRIMARY = "logQ02"


def ename(eps):
    return f"E{eps:g}"


def signal_value(name, cell):
    q02 = cell["eps"]["E0.02"]["Q"]
    if name == "logQ02":
        return math.log(max(q02, 1))
    if name == "Q02_over_pool":
        return q02 / cell["pool_size"]
    if name == "leader_score":
        return float(cell["leader_score"])
    if name == "logQ_ratio":
        q005 = cell["eps"]["E0.005"]["Q"]
        return math.log(max(q02, 1) / max(q005, 1))
    raise KeyError(name)


def load():
    data = {}  # data[k][truth][env] = dict of arrays over reps 0..199
    for k in KS:
        reps = json.load(open(os.path.join(CACHE_DIR, f"cache_k{k}.json")))
        assert len(reps) == 200 and [r["rep"] for r in reps] == list(range(200))
        data[k] = {}
        for truth in ["AND2", "XOR2"]:
            data[k][truth] = {}
            for env in ENVS:
                cells = [r["cells"][truth][env] for r in reps]
                d = {"generated": np.array([bool(c["generated"]) for c in cells]),
                     "pool_size": np.array([c["pool_size"] for c in cells], float),
                     "eq": {}, "cf": {}, "Q": {}}
                for eps in [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03,
                            0.04, 0.05, 0.075, 0.1, 0.15]:
                    en = ename(eps)
                    d["eq"][eps] = np.array(
                        [c["eps"][en]["arms"]["RA_FULL"]["equiv"] for c in cells], float)
                    d["cf"][eps] = np.array(
                        [c["eps"][en]["arms"]["RA_FULL"]["cf"] for c in cells], float)
                    d["Q"][eps] = np.array([c["eps"][en]["Q"] for c in cells], float)
                for sname in SIGNALS:
                    d[sname] = np.array([signal_value(sname, c) for c in cells], float)
                data[k][truth][env] = d
    return data


def wilson(x, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = x / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, ctr - half), min(1.0, ctr + half))


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie), Mann-Whitney."""
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), float)
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit_threshold(s, eq01, eq05, direction):
    """Best threshold for one group; direction +1: s>thr -> eps0.05.
    Returns (total_eq, thr). Tie: thr closest to median(s)."""
    g = eq05 - eq01
    base = eq01.sum()
    med = float(np.median(s))
    cands = [(-np.inf if direction > 0 else np.inf)]  # always 0.05
    uniq = np.unique(s)
    cands += list((uniq[:-1] + uniq[1:]) / 2)
    cands += [(np.inf if direction > 0 else -np.inf)]  # always 0.01
    best = None
    for thr in cands:
        sel = s > thr if direction > 0 else s < thr
        tot = base + g[sel].sum()
        key = (tot, -abs(thr - med) if np.isfinite(thr) else -1e18)
        if best is None or key > best[0]:
            best = (key, tot, float(thr))
    return best[1], best[2]


def fit_rule(data, sname, train_mask, sig_override=None):
    """Fit on AND2 train reps. Returns {direction, thr: {k: thr} or {'all': thr},
    train_mean_eq}. sig_override: {(k,env): signal array} for permutation."""
    per_k = SIGNALS[sname]["per_k"]

    def sig(k, env):
        if sig_override is not None:
            return sig_override[(k, env)]
        return data[k]["AND2"][env][sname]

    best = None
    for direction in (+1, -1):  # tie-break: +1 first (strict > keeps first)
        if per_k:
            thr, tot = {}, 0.0
            for k in KS:
                s = np.concatenate([sig(k, e)[train_mask] for e in ENVS])
                e01 = np.concatenate([data[k]["AND2"][e]["eq"][0.01][train_mask] for e in ENVS])
                e05 = np.concatenate([data[k]["AND2"][e]["eq"][0.05][train_mask] for e in ENVS])
                t, th = fit_threshold(s, e01, e05, direction)
                thr[k] = th; tot += t
        else:
            s = np.concatenate([sig(k, e)[train_mask] for k in KS for e in ENVS])
            e01 = np.concatenate([data[k]["AND2"][e]["eq"][0.01][train_mask]
                                  for k in KS for e in ENVS])
            e05 = np.concatenate([data[k]["AND2"][e]["eq"][0.05][train_mask]
                                  for k in KS for e in ENVS])
            tot, th = fit_threshold(s, e01, e05, direction)
            thr = {"all": th}
        n_train_cells = int(train_mask.sum()) * 4
        mean_eq = tot / n_train_cells
        if best is None or mean_eq > best["train_mean_eq"] + 1e-12:
            best = {"direction": direction, "thr": thr, "train_mean_eq": float(mean_eq)}
    return best


def apply_rule(data, sname, rule, truth, sig_override=None):
    """Held-out choice for every rep/cell: returns {(k,env): (choose05 bool[200], eq[200])}
    using rule fitted on opposite parity (rule is dict fold->rule)."""
    out = {}
    for k in KS:
        for env in ENVS:
            s = (sig_override[(k, env)] if sig_override is not None and truth == "AND2"
                 else data[k][truth][env][sname])
            choose05 = np.zeros(200, bool)
            for parity in (0, 1):
                r = rule[parity]  # fitted on train parity, applied to 1-parity
                thr = r["thr"][k] if SIGNALS[sname]["per_k"] else r["thr"]["all"]
                sel = s > thr if r["direction"] > 0 else s < thr
                mask = (np.arange(200) % 2) == (1 - parity)
                choose05[mask] = sel[mask]
            eq = np.where(choose05, data[k][truth][env]["eq"][0.05],
                          data[k][truth][env]["eq"][0.01])
            out[(k, env)] = (choose05, eq)
    return out


def run_protocol(data, sname, sig_override=None):
    rules = {}
    for parity in (0, 1):
        train_mask = (np.arange(200) % 2) == parity
        rules[parity] = fit_rule(data, sname, train_mask, sig_override)
    and2 = apply_rule(data, sname, rules, "AND2", sig_override)
    xor2 = apply_rule(data, sname, rules, "XOR2")  # transfer, no refit
    return rules, and2, xor2


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def paired_stats(diff_per_rep, rng):
    """diff_per_rep: mean diff per rep (over cells). Bootstrap CI + sign-flip p."""
    d = np.asarray(diff_per_rep, float)
    n = len(d)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(N_SIGNFLIP, n))
    perm = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(perm) >= abs(d.mean())) + 1) / (N_SIGNFLIP + 1)
    return float(d.mean()), float(lo), float(hi), float(p)


def main():
    rng = np.random.default_rng(RNG_SEED)
    data = load()
    out = {"meta": {"test": "CT-9 adaptivni eps regulator",
                    "status": "prijedlog, nije kanon; kanon REF v0.9.7",
                    "data": "CT-8b cache, isti seedovi, nije svjeza replikacija",
                    "reps_per_k": 200, "ks": KS}}
    lines = []
    def pr(s=""):
        lines.append(s); print(s, flush=True)

    pr("CT-9 adaptivni eps regulator -- stvarno na CT-8b cacheu (prijedlog, nije kanon)")
    pr("Kanon REF v0.9.7. Isti seedovi kao CT-8b; split-half stiti prag, ne izbor signala.")
    pr("")

    # ---- replikacijsko sidro ----
    anchor_expected = {(8, "NEW", 0.02): 0.150, (16, "NEW", 0.02): 0.010,
                       (8, "NEW", 0.05): 1.000, (16, "NEW", 0.05): 0.990,
                       (8, "OLD", 0.01): 0.975, (16, "OLD", 0.01): 0.985}
    anchor = {}
    ok = True
    pr("== Replikacijsko sidro (RA_FULL EQ AND2 iz cachea) ==")
    for (k, env, eps), exp in sorted(anchor_expected.items()):
        got = float(data[k]["AND2"][env]["eq"][eps].mean())
        good = abs(got - exp) <= 0.002
        ok &= good
        anchor[f"k{k}_{env}_eps{eps}"] = {"got": got, "expected": exp, "ok": bool(good)}
        pr(f"  k{k} {env} eps={eps}: {got:.3f} (ocekivano {exp:.3f}) {'OK' if good else 'NESKLAD'}")
    out["anchor"] = anchor
    if not ok:
        pr("SIDRO PALO -- STOP, nema presude.")
        out["verdict"] = "STOP: replikacijsko sidro palo"
        json.dump(out, open(os.path.join(HERE, "rezultati_ct9.json"), "w"), indent=1)
        open(os.path.join(HERE, "rezultati_ct9.txt"), "w").write("\n".join(lines) + "\n")
        sys.exit(1)
    pr("Sidro OK.")
    pr("")

    # ---- baselinei AND2 ----
    fixed_mean = {}
    oracle = {}
    pr("== Baselinei AND2 (RA_FULL EQ, n=200/celija) ==")
    for eps in EPS_FIXED:
        per_cell = {(k, e): float(data[k]["AND2"][e]["eq"][eps].mean())
                    for k in KS for e in ENVS}
        fixed_mean[eps] = float(np.mean(list(per_cell.values())))
        pr(f"  fiksni eps={eps}: srednji EQ {fixed_mean[eps]:.3f} | " +
           " ".join(f"k{k}{e} {v:.3f}" for (k, e), v in sorted(per_cell.items())))
    best_fixed_eps = max(EPS_FIXED, key=lambda e: fixed_mean[e])
    pr(f"  najbolji jedinstveni fiksni eps: {best_fixed_eps} "
       f"(srednji EQ {fixed_mean[best_fixed_eps]:.3f})")
    for k in KS:
        for e in ENVS:
            cand = {eps: float(data[k]["AND2"][e]["eq"][eps].mean()) for eps in EPS_FIXED}
            be = max(cand, key=cand.get)
            full = {eps: float(data[k]["AND2"][e]["eq"][eps].mean())
                    for eps in data[k]["AND2"][e]["eq"]}
            fe = max(full, key=full.get)
            oracle[(k, e)] = {"eps": be, "eq": cand[be],
                              "full_grid_eps": fe, "full_grid_eq": full[fe]}
            pr(f"  oracle k{k} {e}: eps={be} EQ {cand[be]:.3f} "
               f"(full-grid dijagnosticki: eps={fe} EQ {full[fe]:.3f})")
    out["fixed_mean_eq"] = {str(e): fixed_mean[e] for e in EPS_FIXED}
    out["best_fixed_eps"] = best_fixed_eps
    out["oracle"] = {f"k{k}_{e}": oracle[(k, e)] for k in KS for e in ENVS}
    pr("")

    # per-rep fixed means (za uparene razlike)
    fixed_per_rep = {eps: np.mean([data[k]["AND2"][e]["eq"][eps]
                                   for k in KS for e in ENVS], axis=0)
                     for eps in EPS_FIXED}

    results = {}
    for sname, cfg in SIGNALS.items():
        rules, and2, xor2 = run_protocol(data, sname)
        tag = "PRIMARNI" if cfg["primary"] else "sekundarni (eksploratorno)"
        pr(f"== Signal {sname} [{tag}]: {cfg['desc']} ==")
        rule_info = {}
        for parity in (0, 1):
            r = rules[parity]
            thr_s = ", ".join(f"{kk}={v:.4f}" + (f" (Q~{math.exp(v):.1f})"
                              if sname == "logQ02" and np.isfinite(v) else "")
                              for kk, v in r["thr"].items())
            pr(f"  fit train parnost={parity}: smjer {r['direction']:+d} "
               f"(signal {'>' if r['direction']>0 else '<'} prag -> eps=0.05), "
               f"prag {thr_s}, train srednji EQ {r['train_mean_eq']:.3f}")
            rule_info[str(parity)] = {"direction": r["direction"],
                                      "thr": {str(kk): vv for kk, vv in r["thr"].items()},
                                      "train_mean_eq": r["train_mean_eq"]}
        cells = {}
        for k in KS:
            for e in ENVS:
                choose05, eq = and2[(k, e)]
                lo, hi = wilson(eq.sum(), 200)
                cells[(k, e)] = {"eq": float(eq.mean()), "wilson95": [lo, hi],
                                 "share_eps005": float(choose05.mean()),
                                 "oracle_eq": oracle[(k, e)]["eq"],
                                 "oracle_gap": float(eq.mean() - oracle[(k, e)]["eq"])}
                pr(f"  AND2 k{k} {e}: held-out EQ {eq.mean():.3f} "
                   f"Wilson95 [{lo:.3f},{hi:.3f}], udio eps=0.05 {choose05.mean():.3f}, "
                   f"oracle {oracle[(k,e)]['eq']:.3f} (gap {eq.mean()-oracle[(k,e)]['eq']:+.3f})")
        adapt_per_rep = np.mean([and2[(k, e)][1] for k in KS for e in ENVS], axis=0)
        mean_eq = float(adapt_per_rep.mean())
        idx = rng.integers(0, 200, size=(N_BOOT, 200))
        boots = adapt_per_rep[idx].mean(axis=1)
        mlo, mhi = np.percentile(boots, [2.5, 97.5])
        pr(f"  AND2 srednji held-out EQ {mean_eq:.3f} bootstrap95 [{mlo:.3f},{mhi:.3f}]")
        diffs = {}
        pvals = []
        for eps in EPS_FIXED:
            dmean, dlo, dhi, p = paired_stats(adapt_per_rep - fixed_per_rep[eps], rng)
            diffs[eps] = {"diff": dmean, "ci95": [dlo, dhi], "p_raw": p}
            pvals.append(p)
        padj = holm(pvals)
        for eps, pa in zip(EPS_FIXED, padj):
            diffs[eps]["p_holm"] = pa
            d = diffs[eps]
            pr(f"  adaptivni - fiksni {eps}: {d['diff']:+.3f} CI95 [{d['ci95'][0]:+.3f},"
               f"{d['ci95'][1]:+.3f}] p={d['p_raw']:.4g} Holm p={pa:.4g}")
        # pass criteria (descriptive for secondary)
        p1 = all(cells[(k, e)]["eq"] >= PASS_CELL_MIN for k in KS for e in ENVS)
        p2 = mean_eq >= fixed_mean[best_fixed_eps] + PASS_GAIN
        db = diffs[best_fixed_eps]
        p3 = db["ci95"][0] > 0 and db["p_holm"] < 0.05
        p4 = all(cells[(k, e)]["oracle_gap"] >= -PASS_ORACLE_TOL
                 for k in KS for e in ENVS)
        passed = bool(p1 and p2 and p3 and p4)
        pr(f"  kriteriji: P1 sve celije>=0.90: {'DA' if p1 else 'NE'} | "
           f"P2 srednji>=najbolji fiksni+0.05 ({fixed_mean[best_fixed_eps]+PASS_GAIN:.3f}): "
           f"{'DA' if p2 else 'NE'} | P3 CI>0 i Holm<0.05: {'DA' if p3 else 'NE'} | "
           f"P4 unutar 0.05 oraclea: {'DA' if p4 else 'NE'} -> "
           f"{'PROLAZ' if passed else 'PAD'}"
           + ("" if cfg["primary"] else " (deskriptivno, ne mijenja presudu)"))
        # XOR2 transfer
        xor_cells = {}
        for k in KS:
            for e in ENVS:
                choose05, eq = xor2[(k, e)]
                lo, hi = wilson(eq.sum(), 200)
                xor_cells[(k, e)] = {"eq": float(eq.mean()), "wilson95": [lo, hi],
                                     "share_eps005": float(choose05.mean()),
                                     "fixed001": float(data[k]["XOR2"][e]["eq"][0.01].mean()),
                                     "fixed005": float(data[k]["XOR2"][e]["eq"][0.05].mean())}
                pr(f"  XOR2 transfer k{k} {e}: EQ {eq.mean():.3f} Wilson95 [{lo:.3f},{hi:.3f}], "
                   f"udio eps=0.05 {choose05.mean():.3f} "
                   f"(fiksni 0.01: {xor_cells[(k,e)]['fixed001']:.3f}, "
                   f"0.05: {xor_cells[(k,e)]['fixed005']:.3f})")
        # AUC OLD vs NEW (dijagnostika)
        aucs = {}
        for k in KS:
            a = auc(data[k]["AND2"]["NEW"][sname], data[k]["AND2"]["OLD"][sname])
            aucs[k] = a
            pr(f"  AUC signal NEW vs OLD AND2 k{k}: {a:.3f} (orijentirani {max(a,1-a):.3f}) [dijagnostika]")
        results[sname] = {
            "primary": cfg["primary"], "desc": cfg["desc"], "rules": rule_info,
            "and2_cells": {f"k{k}_{e}": cells[(k, e)] for k in KS for e in ENVS},
            "and2_mean_eq": mean_eq, "and2_mean_ci95": [float(mlo), float(mhi)],
            "diffs_vs_fixed": {str(e): diffs[e] for e in EPS_FIXED},
            "criteria": {"P1_cells_ge_090": bool(p1), "P2_gain_ge_005": bool(p2),
                         "P3_ci_holm": bool(p3), "P4_oracle_tol": bool(p4),
                         "pass": passed},
            "xor2_transfer": {f"k{k}_{e}": xor_cells[(k, e)] for k in KS for e in ENVS},
            "auc_new_vs_old_and2": {str(k): aucs[k] for k in KS},
        }
        pr("")

    # ---- K1 permutacijska kontrola (primarni signal) ----
    pr(f"== K1 permutacijska kontrola: {PRIMARY}, {N_PERM} permutacija ==")
    pr("  shuffle signala preko repova unutar k (pool OLD+NEW, AND2),")
    pr("  cijeli protokol (fit+held-out) refitan po permutaciji.")
    obs_gain = results[PRIMARY]["and2_mean_eq"] - fixed_mean[best_fixed_eps]
    perm_gains = np.empty(N_PERM)
    for i in range(N_PERM):
        override = {}
        for k in KS:
            pooled = np.concatenate([data[k]["AND2"][e][PRIMARY] for e in ENVS])
            rng.shuffle(pooled)
            for j, e in enumerate(ENVS):
                override[(k, e)] = pooled[j * 200:(j + 1) * 200].copy()
        _, and2p, _ = run_protocol(data, PRIMARY, sig_override=override)
        perm_mean = np.mean([and2p[(k, e)][1].mean() for k in KS for e in ENVS])
        perm_gains[i] = perm_mean - fixed_mean[best_fixed_eps]
    perm_p = float((np.sum(perm_gains >= obs_gain) + 1) / (N_PERM + 1))
    pr(f"  opazeni dobitak vs najbolji fiksni: {obs_gain:+.3f}")
    pr(f"  perm dobitak: srednji {perm_gains.mean():+.3f}, medijan "
       f"{np.median(perm_gains):+.3f}, 95. pct {np.percentile(perm_gains,95):+.3f}, "
       f"max {perm_gains.max():+.3f}; perm p (gain>=obs) = {perm_p:.4f}")
    out["permutation_control_primary"] = {
        "n_perm": N_PERM, "observed_gain": float(obs_gain),
        "perm_mean": float(perm_gains.mean()), "perm_median": float(np.median(perm_gains)),
        "perm_p95": float(np.percentile(perm_gains, 95)),
        "perm_max": float(perm_gains.max()), "perm_p": perm_p}
    pr("")

    verdict = "DA (prolaz)" if results[PRIMARY]["criteria"]["pass"] else "NE (pad)"
    pr(f"== PRESUDA CT-9 (primarni signal {PRIMARY}, zakljucani kriteriji): {verdict} ==")
    c = results[PRIMARY]["criteria"]
    pr(f"  P1={c['P1_cells_ge_090']} P2={c['P2_gain_ge_005']} "
       f"P3={c['P3_ci_holm']} P4={c['P4_oracle_tol']}")
    pr("  Prijedlog, nije kanon. Isti seedovi kao CT-8b; signal motiviran CT-8b;")
    pr("  aparat/proxy RA/dizajnerove reprezentacije; prolaz != opci regulator.")
    out["signals"] = results
    out["verdict_primary"] = verdict
    json.dump(out, open(os.path.join(HERE, "rezultati_ct9.json"), "w"), indent=1)
    open(os.path.join(HERE, "rezultati_ct9.txt"), "w").write("\n".join(lines) + "\n")
    pr("")
    pr(f"JSON: {os.path.join(HERE,'rezultati_ct9.json')}")


if __name__ == "__main__":
    main()
