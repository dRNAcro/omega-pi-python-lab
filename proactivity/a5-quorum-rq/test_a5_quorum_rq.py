#!/usr/bin/env python3
"""
Kvorum test RQ (A5 stability) - STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Copilotov prijedlog nakon beam sweep presude:
steta ne dolazi od broja kandidata nego od mamaca koji
prijedju prag ukljucivanja u kvorum i postanu odluka.
Instrumentirati Q = broj clanova kvoruma, DQ = broj mamaca
u kvorumu, RQ = DQ/Q, CF = f(RQ); jaci test: prisilno
ubaciti 0,1,2,... mamaca u kvorum pri istim ulazima.

VAZNA OPERACIONALIZACIJA (zapisana prije punog pokretanja):
  Izvorni aparat NEMA eksplicitan kvorum ni glasovanje:
  odluka je argmin stability-env scorea medju zadrzanim
  ST-1 pobjednicima (1 po maski). Kvorum se ovdje definira
  kao skup zadrzanih kandidata koji su usli u odlucivanje,
  tj. ciji je stability score unutar epsilon od najboljeg
  (mogli bi pobijediti uz malu perturbaciju scorea).
  Primarni epsilon = 0.02, osjetljivost 0.01 i 0.03.
  Mamac u kvorumu = izraz sadrzi mamac varijablu i nije
  funkcionalno ekvivalentan A XOR C.
  Pilot (10 ponavljanja, k=8, prije ovog pokretanja, isti
  seedovi pa se prvih 10 ponavljanja preklapa s punim
  testom) pokazao je da je alternativna definicija
  kvorum = top-Q po scoreu beskorisna: RQ ~ 0.94 i u
  dobroj okolini, jer su rangovi 2..Q gotovo uvijek
  mamac-izrazi; ekvivalentan pobjednik je izoliran.
  Zato epsilon-kvorum. Posljedica (ograda unaprijed):
  vodja je clan kvoruma, pa RQ djelomicno redeskribira
  marginu/izolaciju pobjednika; opazajna veza RQ-CF nije
  sama po sebi dokaz uzrocnog mehanizma kvoruma.

DIZAJN:
  Identican aparat kao 2D karta W x CORR: S-os, Y=A XOR C,
  k=8 BEAM=128, k=16 BEAM=512, mamci 90% trening / 10%
  nakon flipa, n_train=160, 5% suma, n_test=500, ROUNDS=3,
  R1 pretraga, ST-1 dedup (MDL, stability, dolazak), m=1,
  zavrsna selekcija argmin stability. 200 ponavljanja po k,
  isti podaci i varijante okoline kao karta (seedovi
  20261224/25/26), 36 celija agree 60..85 x CORR 0..6.
  (1) OPAZAJNO: za svaku (k, ponavljanje, celija) Q, DQ,
      RQ (eps 0.01/0.02/0.03), ekvivalentan izbor, CF.
      Pool 7200 opazanja po k; binovi RQ (eps 0.02):
      [0], (0,0.1], (0.1,0.2], (0.2,0.3], (0.3,0.4],
      (0.4,0.6], (0.6,0.8], (0.8,1]. AUC RQ -> neekviv.,
      Spearman RQ vs ekviv.; usporedba AUC za Q i DQ same.
  (2) PRISILNO UBACIVANJE (uzrocna kontrola, celija CORR0):
      odluka = vecinsko glasovanje clanova kvoruma
      (eps 0.02; izjednacenje rjesava vodja). Ubacuje se
      j = 0,1,2,3,4,6,8,12,16 dodatnih clanova:
        DECOY: najbolji mamac-kandidati izvan kvoruma;
        CAUSAL kontrola: najbolji kandidati samo s
          uzrocnim varijablama, neekvivalentni, izvan
          kvoruma;
        RANDOM kontrola: slucajni zadrzani pobjednici
          maski izvan kvoruma (seed po ponavljanju).
      Mjeri CF glasovanja i RQ nakon ubacivanja.
      OGRADA: glasovanje je nametnuta agregacija, nije
      izvorna argmin odluka; pod argminom ubacivanje
      kandidata ispod vodje po konstrukciji ne mijenja
      nista dok njihov score ne prijedje vodjin.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacija (coverage/CF, 3 decimale): CORR0 196/0.990
    (k=8), 197/0.994 (k=16); W75C4 163/0.488, 60/0.156;
    W85C4 74/0.071, 0/0.032. Odstupanje = test staje.
  PASS: CF>=0.80 i Acc_after>=0.85.
  RQ opazajno PODRZAN ako na oba k: AUC>=0.90,
    Spearman<=-0.70, bin RQ<=0.1 ekviv>=0.90, bin
    RQ>0.4 ekviv<=0.30 (binovi n>=200).
  Copilotov oblik (plato RQ<0.1, degradacija ~0.2,
    litica 0.3-0.4) PODRZAN samo ako binovi (0.1,0.2],
    (0.2,0.3], (0.3,0.4] svaki imaju n>=100 i
    ekviv(0.1-0.2)>=0.70 uz ekviv(0.3-0.4)<=0.50;
    ako su srednji binovi rijetki, oblik u tom obliku
    nije testabilan i prijavljuje se raspodjela RQ.
  Ubacivanje: mamac-specificna litica PODRZANA ako na
    oba k glasovanje j=0 PASS, CF padne >=0.20 do j=4,
    j=4 FAIL, i DECOY CF pri j=4 barem 0.10 ispod obje
    kontrole. Ako kontrole padaju slicno: razrjedjenje
    vodje, ne mamac-specifican mehanizam.
Ograde unaprijed: kvorum i glasovanje operacionalizacije
su ovog testa, ne dijelovi izvornog aparata; okolinu,
mrezu, gramatiku i mamce dao dizajner; epsilon izbor
osjetljivost se prijavljuje; beam raste s k.
"""
import random, statistics, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-retention')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-w-corr-map')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of
from test_a5_coverage_scaling import gen_data, is_equiv, wilson
from test_a5_retention_ablation import search_r1, eval_pick, SIZE_PENALTY
import test_a5_w_corr_map as MAP

REPS = 200
BEAMS = MAP.BEAMS
EPSILONS = (0.01, 0.02, 0.03)
EPS_MAIN = 0.02
JS = (0, 1, 2, 3, 4, 6, 8, 12, 16)
REPLICATION = {
    8: {'CORR0': (196, 0.990), 'W75C4': (163, 0.488),
        'W85C4': (74, 0.071)},
    16: {'CORR0': (197, 0.994), 'W75C4': (60, 0.156),
         'W85C4': (0, 0.032)},
}
BINS = [(0.0, 0.0), (0.0, 0.1), (0.1, 0.2), (0.2, 0.3),
        (0.3, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]

def analyze(k, d, state, masks_sorted, env, need_inject=False,
            rep=0):
    """Kvorum (eps) + izbor za jednu okolinu. Vraca dict."""
    spur = set(range(2, 2 + k))
    lit_e, ym_e, full_e, n_e = env
    memo = {}
    def mask_e(x):
        m = memo.get(id(x))
        if m is not None:
            return m
        if x[0] == 'lit':
            m = lit_e[x[1]] if not x[2] else (~lit_e[x[1]]) & full_e
        elif x[0] == 'not':
            m = (~mask_e(x[1])) & full_e
        elif x[0] == 'and':
            m = mask_e(x[1]) & mask_e(x[2])
        else:
            m = mask_e(x[1]) | mask_e(x[2])
        memo[id(x)] = m
        return m
    def winner(mask, sz, err_a, mp):
        cand = None
        for e, seq in mp.items():
            err_e = (mask_e(e) ^ ym_e).bit_count() / n_e
            s = (err_a + err_e) / 2 + SIZE_PENALTY * sz
            if cand is None or (s, seq) < (cand[0], cand[1]):
                cand = (s, seq, e, mask)
        return cand
    clean = d['clean']
    coverage = False
    best = None
    members = []          # kandidati unutar best+max(eps)
    decoy_out = []        # najbolji mamci izvan kvoruma
    causal_out = []       # najbolji uzrocni neekviv. izvan
    if clean in state:
        sz, mp = state[clean]
        err_a = (clean ^ d['ym']).bit_count() / M.N_TRAIN
        cand = winner(clean, sz, err_a, mp)
        coverage = bool(is_equiv(cand[2]))
        best = cand
        members.append(cand)
    for mask, sz, err_a, mp in masks_sorted:
        if mask == clean:
            continue
        bound = err_a / 2 + SIZE_PENALTY * sz
        if best is not None:
            thr = best[0] + max(EPSILONS)
            if need_inject:
                if len(decoy_out) >= 16:
                    thr = max(thr, decoy_out[-1][0])
                else:
                    thr = float('inf')
                if len(causal_out) >= 16:
                    thr = max(thr, causal_out[-1][0])
                else:
                    thr = float('inf')
            if bound > thr:
                break
        cand = winner(mask, sz, err_a, mp)
        if best is None or (cand[0], cand[1]) < (best[0], best[1]):
            best = cand
        if cand[0] <= best[0] + max(EPSILONS):
            members.append(cand)
        if need_inject:
            vs = vars_of(cand[2])
            if vs & spur:
                decoy_out.append(cand)
                decoy_out = sorted(decoy_out,
                                   key=lambda t: (t[0], t[1]))[:16]
            else:
                causal_out.append(cand)
                causal_out = sorted(causal_out,
                                    key=lambda t: (t[0], t[1]))[:16]
    # tocni kvorumi po epsilonu (best je konacan)
    out = {'coverage': coverage, 'pick': best[2],
           'equiv_pick': bool(best[3] == clean
                              and is_equiv(best[2]))}
    ab, aa, cf = eval_pick(best[2], d)
    out.update({'ab': ab, 'aa': aa, 'cf': cf})
    quorum_main = None
    for eps in EPSILONS:
        mem = [c for c in members if c[0] <= best[0] + eps]
        dq = sum(1 for c in mem
                 if (vars_of(c[2]) & spur)
                 and not (c[3] == clean and is_equiv(c[2])))
        out[f'Q{eps}'] = len(mem)
        out[f'DQ{eps}'] = dq
        out[f'RQ{eps}'] = dq / len(mem)
        if eps == EPS_MAIN:
            quorum_main = mem
    if need_inject:
        qexprs = {id(c[2]) for c in quorum_main}
        decoy = [c for c in decoy_out
                 if c[0] > best[0] + EPS_MAIN][:16]
        causal = [c for c in causal_out
                  if c[0] > best[0] + EPS_MAIN][:16]
        rng = random.Random(20261227 + rep)
        masks = list(state.items())
        rand_c = []
        seen = set(qexprs)
        tries = 0
        while len(rand_c) < 16 and tries < 10000:
            tries += 1
            mask, (sz, mp) = masks[rng.randrange(len(masks))]
            err_a = (mask ^ d['ym']).bit_count() / M.N_TRAIN
            cand = winner(mask, sz, err_a, mp)
            if id(cand[2]) in seen:
                continue
            seen.add(id(cand[2]))
            rand_c.append(cand)
        out['inject'] = vote_arms(quorum_main, decoy, causal,
                                  rand_c, d)
        out['n_decoy_avail'] = len(decoy)
        out['n_causal_avail'] = len(causal)
    return out

def pred_bits(e, masks):
    lit, ym, full = masks
    m = M.eval_mask(e, lit, full)
    b = np.frombuffer(m.to_bytes(63, 'little'), dtype=np.uint8)
    return np.unpackbits(b, bitorder='little')[:M.N_TEST].astype(int)

def vote_arms(quorum, decoy, causal, rand_c, d):
    """Vecinsko glasovanje kvoruma + j ubacenih; izjednacenje
    rjesava vodja (prvi clan kvoruma po scoreu)."""
    quorum = sorted(quorum, key=lambda c: (c[0], c[1]))
    arms = {'DECOY': decoy, 'CAUSAL': causal, 'RANDOM': rand_c}
    res = {}
    for name, extra in arms.items():
        exprs = [c[2] for c in quorum] + [c[2] for c in extra]
        bits = {}
        for key in ('before', 'after'):
            bits[key] = np.array([pred_bits(e, d[key])
                                  for e in exprs])
        leader = {key: bits[key][0] for key in bits}
        y = {}
        for key in ('before', 'after'):
            ym = d[key][1]
            y[key] = np.unpackbits(
                np.frombuffer(ym.to_bytes(63, 'little'),
                              dtype=np.uint8),
                bitorder='little')[:M.N_TEST].astype(int)
        for j in JS:
            # efektivni j: ne moze se ubaciti vise clanova
            # nego sto ih grana ima dostupnih (causal ~12)
            m = len(quorum) + min(j, len(extra))
            accs = []
            for key in ('before', 'after'):
                votes = bits[key][:m].sum(axis=0)
                pred = np.where(votes * 2 > m, 1,
                                np.where(votes * 2 < m, 0,
                                         leader[key]))
                accs.append(float((pred == y[key]).mean()))
            res[(name, j)] = (accs[0], accs[1], accs[1] / accs[0])
    return res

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
    for var in MAP.VARIANTS[1:]:   # 36 celija, bez B60 sidra
        r = analyze(k, d, state, masks_sorted, envs[var],
                    need_inject=(var == 'CORR0'), rep=rep)
        r.pop('pick', None)
        res[var] = r
    return res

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

def auc(scores, labels):
    """AUC score -> label=1, s izjednacenjima (rangovi)."""
    r = ranks(scores)
    n1 = sum(labels)
    n0 = len(labels) - n1
    return (sum(ri for ri, l in zip(r, labels) if l)
            - n1 * (n1 + 1) / 2) / (n1 * n0)

def boot_ci(vals, seed=999, B=2000):
    a = np.array(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    means = a[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))

def main():
    quick = '--quick' in sys.argv
    print(f"Kvorum test RQ (A5 stability), {REPS} ponavljanja "
          f"po k, kriteriji zapisani prije pokretanja"
          + (" [QUICK: 2 ponavljanja]" if quick else ""))
    all_reps = {}
    for k in (8, 16):
        data = gen_data(k)
        envs = MAP.gen_env_variants(k)
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], envs[rep])
                for rep in range(n)]
        with Pool(4) as p:
            reps = p.map(run_rep, args)
        all_reps[k] = reps
        if quick:
            for r in reps:
                print(k, 'gen', r['generated'],
                      {v: (r[v]['coverage'], round(r[v]['cf'], 3),
                           r[v][f'Q{EPS_MAIN}'],
                           round(r[v][f'RQ{EPS_MAIN}'], 3))
                       for v in ('CORR0', 'W75C4', 'W85C4')},
                      'inject DECOY j4',
                      r['CORR0']['inject'][('DECOY', 4)])
            continue
        gen = sum(r['generated'] for r in reps)
        print(f"\nk={k} BEAM={BEAMS[k]}: generated {gen}/{REPS}")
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
    if quick:
        return
    print("\n=== OPAZAJNO: RQ vs ishod (pool 36 celija) ===")
    verdicts = {}
    for k in (8, 16):
        reps = all_reps[k]
        rows = []
        for var in MAP.VARIANTS[1:]:
            for r in reps:
                rows.append(r[var])
        print(f"\nk={k}: {len(rows)} opazanja")
        for eps in EPSILONS:
            rq = [r[f'RQ{eps}'] for r in rows]
            eq = [1 if r['equiv_pick'] else 0 for r in rows]
            print(f"  eps={eps}: sr.Q "
                  f"{statistics.mean(r[f'Q{eps}'] for r in rows):.2f} "
                  f"sr.DQ "
                  f"{statistics.mean(r[f'DQ{eps}'] for r in rows):.2f} "
                  f"sr.RQ {statistics.mean(rq):.3f}; "
                  f"AUC(RQ->neekviv) "
                  f"{auc(rq, [1 - e for e in eq]):.3f}; "
                  f"Spearman(RQ,ekviv) {spearman(rq, eq):.3f}")
        eq = [1 if r['equiv_pick'] else 0 for r in rows]
        print(f"  AUC(Q->neekviv) "
              f"{auc([r[f'Q{EPS_MAIN}'] for r in rows], [1-e for e in eq]):.3f}; "
              f"AUC(DQ->neekviv) "
              f"{auc([r[f'DQ{EPS_MAIN}'] for r in rows], [1-e for e in eq]):.3f}")
        print(f"  Raspodjela RQ (eps {EPS_MAIN}): "
              f"RQ=0: {sum(1 for r in rows if r[f'RQ{EPS_MAIN}']==0)}, "
              f"0<RQ<=0.1: {sum(1 for r in rows if 0<r[f'RQ{EPS_MAIN}']<=0.1)}, "
              f"0.1-0.4: {sum(1 for r in rows if 0.1<r[f'RQ{EPS_MAIN}']<=0.4)}, "
              f"RQ>0.4: {sum(1 for r in rows if r[f'RQ{EPS_MAIN}']>0.4)}")
        print("  Binovi RQ:")
        bin_eq = []
        for lo, hi in BINS:
            if lo == hi:
                part = [r for r in rows if r[f'RQ{EPS_MAIN}'] == 0]
                label = 'RQ=0'
            else:
                part = [r for r in rows
                        if lo < r[f'RQ{EPS_MAIN}'] <= hi]
                label = f'({lo},{hi}]'
            if not part:
                print(f"    {label:10s} n=0")
                bin_eq.append((label, 0, None, None))
                continue
            e = sum(r['equiv_pick'] for r in part)
            wlo, whi = wilson(e, len(part))
            cfs = [r['cf'] for r in part]
            clo, chi = boot_ci(cfs)
            print(f"    {label:10s} n={len(part):5d} "
                  f"ekviv {e/len(part):.3f} [{wlo:.3f},{whi:.3f}] "
                  f"sr.CF {statistics.mean(cfs):.3f} "
                  f"[{clo:.3f},{chi:.3f}] sr.Q "
                  f"{statistics.mean(r[f'Q{EPS_MAIN}'] for r in part):.1f}")
            bin_eq.append((label, len(part), e / len(part),
                           statistics.mean(cfs)))
        low = [r for r in rows if r[f'RQ{EPS_MAIN}'] <= 0.1]
        high = [r for r in rows if r[f'RQ{EPS_MAIN}'] > 0.4]
        rq = [r[f'RQ{EPS_MAIN}'] for r in rows]
        supported = (
            auc(rq, [1 - e for e in eq]) >= 0.90
            and spearman(rq, eq) <= -0.70
            and len(low) >= 200 and len(high) >= 200
            and statistics.mean(r['equiv_pick'] for r in low) >= 0.90
            and statistics.mean(r['equiv_pick'] for r in high) <= 0.30)
        mid = {lab: (n, e) for lab, n, e, cf in bin_eq}
        shape = (
            all(mid.get(lab, (0, None))[0] >= 100
                for lab in ('(0.1,0.2]', '(0.2,0.3]', '(0.3,0.4]'))
            and mid['(0.1,0.2]'][1] >= 0.70
            and mid['(0.3,0.4]'][1] <= 0.50)
        verdicts[k] = (supported, shape)
        print(f"  RQ opazajno podrzan (kriterij): {supported}; "
              f"Copilotov oblik plato/litica: {shape}")
        # po celiji sr RQ za granicu
        print("  sr.RQ po celiji (red agree, stupac CORR):")
        for a in MAP.AGREES:
            print(f"    agree{a}: " + " ".join(
                f"{statistics.mean(r[MAP.cell_name(a,p)][f'RQ{EPS_MAIN}'] for r in reps):.3f}"
                for p in MAP.CORRS))
    print("\n=== PRISILNO UBACIVANJE (CORR0, glasovanje) ===")
    inj_verdict = {}
    for k in (8, 16):
        reps = all_reps[k]
        print(f"\nk={k}: sr.Q0 "
              f"{statistics.mean(r['CORR0'][f'Q{EPS_MAIN}'] for r in reps):.2f}, "
              f"sr.RQ0 "
              f"{statistics.mean(r['CORR0'][f'RQ{EPS_MAIN}'] for r in reps):.3f}, "
              f"decoy dostupno sr. "
              f"{statistics.mean(r['CORR0']['n_decoy_avail'] for r in reps):.1f}, "
              f"causal dostupno sr. "
              f"{statistics.mean(r['CORR0']['n_causal_avail'] for r in reps):.1f} "
              f"(min decoy {min(r['CORR0']['n_decoy_avail'] for r in reps)}, "
              f"min causal {min(r['CORR0']['n_causal_avail'] for r in reps)})")
        cf_arm = {}
        for arm in ('DECOY', 'CAUSAL', 'RANDOM'):
            line = []
            for j in JS:
                vals = [r['CORR0']['inject'][(arm, j)] for r in reps]
                cf = statistics.mean(v[2] for v in vals)
                aa = statistics.mean(v[1] for v in vals)
                cf_arm[(arm, j)] = (cf, aa)
                line.append(f"j{j}:{cf:.3f}"
                            + ('P' if cf >= 0.80 and aa >= 0.85
                               else '.'))
            print(f"  {arm:7s} CF " + " ".join(line))
            for j in (0, 2, 4, 8, 16):
                cfs = [r['CORR0']['inject'][(arm, j)][2]
                       for r in reps]
                lo, hi = boot_ci(cfs)
                print(f"    {arm} j={j}: CF "
                      f"{statistics.mean(cfs):.3f} CI "
                      f"[{lo:.3f},{hi:.3f}] Acc_after "
                      f"{cf_arm[(arm,j)][1]:.3f}")
        base = cf_arm[('DECOY', 0)]
        ok = (base[0] >= 0.80 and base[1] >= 0.85
              and base[0] - cf_arm[('DECOY', 4)][0] >= 0.20
              and not (cf_arm[('DECOY', 4)][0] >= 0.80
                       and cf_arm[('DECOY', 4)][1] >= 0.85)
              and cf_arm[('DECOY', 4)][0]
                  <= cf_arm[('CAUSAL', 4)][0] - 0.10
              and cf_arm[('DECOY', 4)][0]
                  <= cf_arm[('RANDOM', 4)][0] - 0.10)
        inj_verdict[k] = ok
        print(f"  Mamac-specificna litica (kriterij): {ok}")
    print("\nPresuda po kriterijima prije pokretanja:")
    print(f"  RQ opazajno: k8 {verdicts[8][0]}, k16 "
          f"{verdicts[16][0]}; oblik plato/litica: k8 "
          f"{verdicts[8][1]}, k16 {verdicts[16][1]}")
    print(f"  Ubacivanje mamac-specificno: k8 {inj_verdict[8]}, "
          f"k16 {inj_verdict[16]}")

if __name__ == '__main__':
    main()
