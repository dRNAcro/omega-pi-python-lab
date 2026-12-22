#!/usr/bin/env python3
"""
Q-gate test (A5 stability) - STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Nastavak kvorum RQ testa
(~/workspace/proactivity/a5-quorum-rq/): RQ = DQ/Q rangira
ishod gotovo savrseno (AUC 0.985/0.989), ali DQ zahtijeva
znanje koji su kandidati mamci/nekvivalentni - oracle
informacija koju sustav interno nema. Q (velicina
eps-kvoruma, eps=0.02) interno je izracunljiv iz scoreova.
Pitanje: moze li Q-gate (odbij odluku kad je Q velik)
spasiti CF uz prihvatljivu cijenu odbijanja, i koliko gubi
naspram oracle RQ-gatea?

APARAT: identican kvorum testu (k=8 BEAM=128, k=16
BEAM=512, 200 ponavljanja po k, isti podaci/okoline,
36 celija W x CORR, eps-kvorum 0.02, argmin stability
odluka). Funkcije analyze/run_rep kopirane iz
test_a5_quorum_rq.py bez mijenjanja logike odlucivanja;
izbaceno prisilno ubacivanje, dodana margina vodje
(gap scorea najboljeg do drugog najboljeg zadrzanog
kandidata; cenzurirana na >0.03 zbog break uvjeta u
petlji - kandidati iza breaka imaju score > best+0.03,
pa je margina iznad 0.03 zapisana kao 0.031 sentinel).

GATEOVI (svi post-hoc na istim opazanjima, odluka se ne
mijenja, samo se prihvaca/odbija):
  Q-gate: prihvati ako Q <= Q*, Q* u
    {1,2,3,4,6,8,12,16,24,32,64}.
  Oracle RQ-gate: prihvati ako RQ <= 0.8 (litica iz
    kvorum testa je iznad 0.8). ORACLE: koristi DQ.
  Margin-gate: prihvati ako margina >= tau; tau se bira
    da broj prihvacenih bude jednak Q-gateu pri svakom Q*
    (ista cijena odbijanja, usporedba CF prihvacenih).
    Margina je interno dostupna kao i Q.
Mjeri se po k, u poolu (7200 opazanja) i u celijama blizu
granice (W65/70/75 x CORR3/4/6, 9 celija, 1800 opazanja,
gdje gate ima smisla jer ni sve prolazi ni sve pada):
udio prihvacenih, CF i ekviv medju prihvacenima i
odbijenima, bootstrap CI za CF prihvacenih.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacija tocna: CORR0 coverage/CF 196/0.990 (k=8),
    197/0.994 (k=16); W75C4 163/0.488, 60/0.156;
    (dodatno W85C4 74/0.071, 0/0.032). Odstupanje = stani.
  Q-gate KORISTAN (pool) ako na OBA k postoji Q* iz
    sweepa s CF prihvacenih >= 0.90 i odbijanjem <= 50%.
    Obrazlozenje pragova: 0.90 je iznad PASS praga CF
    0.80 s rezervom (gate mora spasiti, ne jedva proci);
    odbijanje > 50% nije spas nego abdikacija - sustav
    koji odbija vecinu odluka nije upotrebljiv gate.
  Q-gate KORISTAN (granica) ako isto vrijedi unutar
    granicnih celija na oba k (strozi test: pool sadrzi
    lake celije koje gate ne mora spasavati).
  Q-gate BLIZU ORACLEA ako na oba k, pri odbijanju
    <= oracle odbijanje + 5 postotnih bodova (najbolji Q*
    u tom budzetu), CF prihvacenih zaostaje za oracle
    CF prihvacenih najvise 0.02. (U poolu i na granici
    zasebno.)
  Margin-gate vs Q-gate: pri istoj cijeni odbijanja,
    razlika CF prihvacenih >= 0.02 u korist jednoga
    racuna se kao prednost; inace izjednaceni.
Ograde unaprijed: gate je post-hoc odbijanje, ne nova
odluka - odbijene odluke nemaju zamjenu u ovom testu
(cijena odbijanja je samo udio, ne posljedica); Q ovisi
o eps=0.02 izboru; okolinu, gramatiku i mamce dao
dizajner; beam raste s k; margina cenzurirana iznad 0.03.
"""
import statistics, sys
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
EPSILONS = (0.01, 0.02, 0.03)   # kao kvorum test (break uvjet)
EPS_MAIN = 0.02
Q_SWEEP = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64)
RQ_ORACLE = 0.8
BOUNDARY = [MAP.cell_name(a, p) for a in (65, 70, 75)
            for p in (3, 4, 6)]
REPLICATION = {
    8: {'CORR0': (196, 0.990), 'W75C4': (163, 0.488),
        'W85C4': (74, 0.071)},
    16: {'CORR0': (197, 0.994), 'W75C4': (60, 0.156),
         'W85C4': (0, 0.032)},
}

def analyze(k, d, state, masks_sorted, env):
    """Kopija analyze() iz kvorum testa (bez ubacivanja),
    + margina vodje. Logika odlucivanja nepromijenjena."""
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
    second_score = None   # drugi najbolji score (margina)
    members = []
    def note_score(s):
        nonlocal second_score
        if best is not None and s > best[0]:
            if second_score is None or s < second_score:
                second_score = s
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
        if best is not None and bound > best[0] + max(EPSILONS):
            break
        cand = winner(mask, sz, err_a, mp)
        if best is None or (cand[0], cand[1]) < (best[0], best[1]):
            if best is not None:
                note_score(best[0])
            best = cand
        else:
            note_score(cand[0])
        if cand[0] <= best[0] + max(EPSILONS):
            members.append(cand)
    out = {'coverage': coverage,
           'equiv_pick': bool(best[3] == clean
                              and is_equiv(best[2]))}
    ab, aa, cf = eval_pick(best[2], d)
    out.update({'ab': ab, 'aa': aa, 'cf': cf})
    mem = [c for c in members if c[0] <= best[0] + EPS_MAIN]
    dq = sum(1 for c in mem
             if (vars_of(c[2]) & spur)
             and not (c[3] == clean and is_equiv(c[2])))
    out['Q'] = len(mem)
    out['DQ'] = dq
    out['RQ'] = dq / len(mem)
    # margina: gap do drugog; iza breaka score > best+0.03,
    # pa je sve iznad 0.03 cenzurirano na sentinel 0.031
    if second_score is None:
        out['margin'] = 0.031
    else:
        out['margin'] = min(second_score - best[0], 0.031)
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
    for var in MAP.VARIANTS[1:]:
        res[var] = analyze(k, d, state, masks_sorted, envs[var])
    return res

def boot_ci(vals, seed=999, B=2000):
    a = np.array(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    means = a[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))

def gate_stats(rows, accept):
    acc = [r for r in rows if accept(r)]
    rej = [r for r in rows if not accept(r)]
    def summ(part):
        if not part:
            return None
        return (len(part),
                statistics.mean(r['cf'] for r in part),
                statistics.mean(r['equiv_pick'] for r in part))
    return summ(acc), summ(rej)

def fmt(s):
    if s is None:
        return "n=0"
    return f"n={s[0]:5d} CF {s[1]:.3f} ekviv {s[2]:.3f}"

def evaluate(rows, label):
    """Vraca dict s presudama za jedan skup opazanja."""
    n = len(rows)
    base_cf = statistics.mean(r['cf'] for r in rows)
    base_eq = statistics.mean(r['equiv_pick'] for r in rows)
    print(f"\n-- {label}: n={n}, bez gatea CF {base_cf:.3f} "
          f"ekviv {base_eq:.3f}")
    print("  Q-gate (prihvati Q<=Q*):")
    q_rows = []
    for qstar in Q_SWEEP:
        acc, rej = gate_stats(rows, lambda r, q=qstar: r['Q'] <= q)
        rej_frac = (rej[0] / n) if rej else 0.0
        clo, chi = boot_ci([r['cf'] for r in rows
                            if r['Q'] <= qstar])
        print(f"    Q*<={qstar:3d} prihvaceno {acc[0]/n:.3f} "
              f"(odbijeno {rej_frac:.3f}) | prihvaceni "
              f"{fmt(acc)} CI[{clo:.3f},{chi:.3f}] | "
              f"odbijeni {fmt(rej)}")
        q_rows.append((qstar, acc, rej_frac))
    acc_o, rej_o = gate_stats(rows,
                              lambda r: r['RQ'] <= RQ_ORACLE)
    rej_o_frac = (rej_o[0] / n) if rej_o else 0.0
    clo, chi = boot_ci([r['cf'] for r in rows
                        if r['RQ'] <= RQ_ORACLE])
    print(f"  Oracle RQ-gate (prihvati RQ<={RQ_ORACLE}): "
          f"prihvaceno {acc_o[0]/n:.3f} "
          f"(odbijeno {rej_o_frac:.3f}) | prihvaceni "
          f"{fmt(acc_o)} CI[{clo:.3f},{chi:.3f}] | "
          f"odbijeni {fmt(rej_o)}")
    # margin-gate pri istoj cijeni kao svaki Q*
    print("  Margin-gate pri istoj cijeni odbijanja "
          "(prihvati najvece margine, isti broj kao Q-gate):")
    by_margin = sorted(rows, key=lambda r: -r['margin'])
    m_rows = []
    for qstar, acc, rej_frac in q_rows:
        top = by_margin[:acc[0]]
        mcf = statistics.mean(r['cf'] for r in top)
        meq = statistics.mean(r['equiv_pick'] for r in top)
        tau = top[-1]['margin'] if top else float('nan')
        print(f"    cijena Q*<={qstar:3d} (odbijeno "
              f"{rej_frac:.3f}, tau~{tau:.4f}): margin CF "
              f"{mcf:.3f} ekviv {meq:.3f} | Q CF {acc[1]:.3f} "
              f"| razlika margin-Q {mcf-acc[1]:+.3f}")
        m_rows.append((qstar, mcf, rej_frac))
    useful = any(acc[1] >= 0.90 and rej_frac <= 0.50
                 for _, acc, rej_frac in q_rows)
    best_useful = [(q, acc, rf) for q, acc, rf in q_rows
                   if acc[1] >= 0.90 and rf <= 0.50]
    # blizu oraclea: najbolji Q CF unutar budzeta odbijanja
    budget = rej_o_frac + 0.05
    in_budget = [(q, acc, rf) for q, acc, rf in q_rows
                 if rf <= budget]
    best_q = max(in_budget, key=lambda t: t[1][1]) \
        if in_budget else None
    near_oracle = bool(best_q
                       and acc_o[1] - best_q[1][1] <= 0.02)
    print(f"  Kriterij koristan (CF>=0.90, odbijanje<=50%): "
          f"{useful}"
          + (f" (Q*={[q for q,_,_ in best_useful]})"
             if best_useful else ""))
    if best_q:
        print(f"  Blizu oraclea (budzet odbijanja "
              f"{budget:.3f}): najbolji Q*<={best_q[0]} CF "
              f"{best_q[1][1]:.3f} odbijeno {best_q[2]:.3f} "
              f"vs oracle CF {acc_o[1]:.3f} odbijeno "
              f"{rej_o_frac:.3f} -> {near_oracle}")
    return {'useful': useful, 'near_oracle': near_oracle,
            'oracle': (acc_o, rej_o_frac),
            'q_rows': q_rows, 'm_rows': m_rows,
            'base_cf': base_cf}

def main():
    quick = '--quick' in sys.argv
    print(f"Q-gate test (A5 stability), {REPS} ponavljanja "
          f"po k, kriteriji zapisani prije pokretanja"
          + (" [QUICK: 2 ponavljanja]" if quick else ""))
    print(f"Granicne celije: {BOUNDARY}")
    verdicts = {}
    for k in (8, 16):
        data = gen_data(k)
        envs = MAP.gen_env_variants(k)
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], envs[rep])
                for rep in range(n)]
        with Pool(4) as p:
            reps = p.map(run_rep, args)
        if quick:
            for r in reps:
                print(k, 'gen', r['generated'],
                      {v: (r[v]['coverage'],
                           round(r[v]['cf'], 3), r[v]['Q'],
                           round(r[v]['RQ'], 3),
                           round(r[v]['margin'], 4))
                       for v in ('CORR0', 'W75C4', 'W85C4')})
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
        pool_rows = [r[var] for var in MAP.VARIANTS[1:]
                     for r in reps]
        bound_rows = [r[var] for var in BOUNDARY for r in reps]
        print(f"\n=== k={k} ===")
        print(f"  Raspodjela Q (pool): Q=1: "
              f"{sum(1 for r in pool_rows if r['Q']==1)}, "
              f"2-4: {sum(1 for r in pool_rows if 2<=r['Q']<=4)}, "
              f"5-16: {sum(1 for r in pool_rows if 5<=r['Q']<=16)}, "
              f">16: {sum(1 for r in pool_rows if r['Q']>16)}; "
              f"medijan Q "
              f"{statistics.median(r['Q'] for r in pool_rows)}")
        verdicts[(k, 'pool')] = evaluate(pool_rows,
                                         f"k={k} pool 36 celija")
        verdicts[(k, 'granica')] = evaluate(
            bound_rows, f"k={k} granicne celije W65-75 x CORR3-6")
    if quick:
        return
    print("\n=== Presuda po kriterijima prije pokretanja ===")
    for scope in ('pool', 'granica'):
        u = all(verdicts[(k, scope)]['useful'] for k in (8, 16))
        o = all(verdicts[(k, scope)]['near_oracle']
                for k in (8, 16))
        print(f"  {scope}: Q-gate koristan na oba k: {u} "
              f"(k8 {verdicts[(8,scope)]['useful']}, k16 "
              f"{verdicts[(16,scope)]['useful']}); "
              f"blizu oraclea na oba k: {o} "
              f"(k8 {verdicts[(8,scope)]['near_oracle']}, k16 "
              f"{verdicts[(16,scope)]['near_oracle']})")

if __name__ == '__main__':
    main()
