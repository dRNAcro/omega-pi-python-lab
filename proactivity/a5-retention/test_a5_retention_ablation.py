#!/usr/bin/env python3
"""
Retention Ablation — STVARNO, PRIJEDLOG, nije kanon. 2026-12-14.

Copilotov prijedlog nakon coverage scaling presude (generacija
radi, retencija zid, dedup izbacuje rjesenje): isti problem,
isti beam, usporedi
  R0 = bez dedupa
  R1 = sadasnji dedup (po trening maski, izjednacenje zadrzava
       prvi izraz)
  R2 = dedup + whitelist oracle klase
  R3 = dedup nakon selekcije
Mjeri coverage, CF, survival rate oracle kandidata
(retention = P(prezivi do kraja | pojavio se)), first-hit.

OPERACIONALIZACIJE (zapisane prije pokretanja):
  Zajednicko: S-os, uzrok Y=A XOR C, k mamaca (90% trening,
  10% nakon flipa), n_train=160, 5% suma, n_test=500,
  ROUNDS=3, MDL-vodena pretraga (train_err + 0.008*velicina),
  zavrsna selekcija STABILITY-ENV (okolina B n=80, mamci 60%),
  isti podaci/seedovi kao coverage scaling, 200 ponavljanja.
  Beam po k (odabran prije pokretanja iz scaling rezultata,
  da generacija uopce radi i retencija bude mjerljiva):
  k=8 BEAM=128 (generated 196/200, coverage 61/200),
  k=16 BEAM=512 (generated 197/200, coverage 0/200).
  R1: sadasnji aparat; pool = dict maska -> najbolji (nizi
    score; izjednacenje zadrzava prvi). Selekcija iz poola.
  R2: ista pretraga kao R1; ako je ekvivalentan izraz ikad
    generiran, zadrzava se u whitelist slotu i ulazi u
    zavrsnu selekciju. ORACLE DIJAGNOSTIKA, ne rjesenje:
    survival je po konstrukciji 1 kad je generiran; sluzi
    kao gornja granica retencije.
  R3: ista pretraga kao R1 (dedup vodi beam), ali se svaki
    evaluirani kandidat arhivira; stability-env selekcija
    radi nad arhivom PRIJE dedupa (dedup nakon selekcije
    ne moze utjecati na izbor). Survival = ekvivalentan
    kandidat prisutan u arhivi na kraju (= generiran).
  R0: bez dedupa bilo gdje; pool je lista svih kandidata,
    beam sjeme = top-BEAM po scoreu medu svim kandidatima
    (duplikati maski/izraza natjecu se za mjesta u beamu),
    selekcija nad cijelim poolom. POZOR: R0 mijenja i
    pretragu, ne samo retenciju — generacija se moze
    promijeniti; zato se generated prijavljuje odvojeno i
    survival racuna uvjetno na generaciju te grane.
  First-hit (R1/R2/R3 trajektorija): runda i indeks
    evaluacije prvog generiranog ekvivalentnog izraza;
    retained = ekvivalentan izraz u R1 poolu na kraju.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacija R1: k=8 coverage 61/200, STAB CF 0.668;
    k=16 coverage 0/200, STAB CF 0.493 (3 decimale).
    Odstupanje = greska aparata, test staje.
  PASS po grani: CF>=0.80 i Acc_after>=0.85.
  Hipoteza retencije podrzana ako survival(R3)-survival(R1)
    >= 0.50 i R3 PASS na oba k. R2 se ne racuna kao dokaz
    (oracle). R0 se tumaci odvojeno (mijenja pretragu).
  Wilson 95% CI za coverage/survival, bootstrap CI za CF.

Ograda unaprijed: gramatiku, pravilo, mamce i okolinu B dao
je dizajner; whitelist je oracle; stability-env dobiva
informaciju o invarijantnosti; beam je velik i skup
(k=16: ~606k evaluacija/ponavljanje u R1).
"""
import math, random, statistics, sys
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of
from test_a5_coverage_scaling import (gen_data, is_equiv, wilson,
                                      pick_stability_env)

REPS = 200
BEAMS = {8: 128, 16: 512}
PASS_CF, PASS_ACC = 0.80, 0.85
SIZE_PENALTY = 0.008

def stability_score(e, mask, sz, ym, envb, memo):
    lit_b, ym_b, full_b = envb
    def mask_b(x):
        m = memo.get(id(x))
        if m is not None:
            return m
        if x[0] == 'lit':
            m = lit_b[x[1]] if not x[2] else (~lit_b[x[1]]) & full_b
        elif x[0] == 'not':
            m = (~mask_b(x[1])) & full_b
        elif x[0] == 'and':
            m = mask_b(x[1]) & mask_b(x[2])
        else:
            m = mask_b(x[1]) | mask_b(x[2])
        memo[id(x)] = m
        return m
    err_a = (mask ^ ym).bit_count() / M.N_TRAIN
    err_b = (mask_b(e) ^ ym_b).bit_count() / 80
    return (err_a + err_b) / 2 + SIZE_PENALTY * sz

def pick_from_candidates(cands, ym, envb, init=None):
    """Tocan stability-env izbor medu kandidatima
    (mask, e, sz, err_a); donja ograda err_a/2+penalty
    reze kandidate koji ne mogu pobijediti trenutnog
    najboljeg. init=(score, e) pocetni najbolji."""
    memo = {}
    best_s, best_e = init if init else (None, None)
    ordered = sorted(cands,
                       key=lambda c: c[3] / 2 + SIZE_PENALTY * c[2])
    for mask, e, sz, err_a in ordered:
        if best_s is not None and \
                err_a / 2 + SIZE_PENALTY * sz >= best_s:
            break
        s = stability_score(e, mask, sz, ym, envb, memo)
        if best_s is None or s < best_s:
            best_s, best_e = s, e
    return best_e, best_s

def accuracy_mask(e, masks, n):
    lit, ym, full = masks
    return 1 - (M.eval_mask(e, lit, full) ^ ym).bit_count() / n

def search_r1(d, k, beam):
    """R1 trajektorija + arhiva svih kandidata (R3) +
    whitelist ekvivalent (R2) + first-hit."""
    lit, ym, full, clean = d['lit'], d['ym'], d['full'], d['clean']
    n_vars = 2 + k
    literals = [('lit', v, neg) for v in range(n_vars)
                for neg in (False, True)]
    lit_masks = [lit[v] if not neg else (~lit[v]) & full
                 for v in range(n_vars) for neg in (False, True)]
    pool = {}
    archive = []
    evaluated = 0
    generated = False
    first_hit = None
    whitelist = None
    rnd = [0]
    def consider(e, mask, sz):
        nonlocal evaluated, generated, first_hit, whitelist
        evaluated += 1
        err_a = (mask ^ ym).bit_count() / M.N_TRAIN
        archive.append((mask, e, sz, err_a))
        if mask == clean and is_equiv(e):
            if not generated:
                generated = True
                first_hit = (rnd[0], evaluated)
                whitelist = (mask, e, sz, err_a)
        s = err_a + SIZE_PENALTY * sz
        cur = pool.get(mask)
        if cur is None or s < cur[0]:
            pool[mask] = (s, e, sz)
    for e, m in zip(literals, lit_masks):
        consider(e, m, 1)
    for r in range(1, M.ROUNDS + 1):
        rnd[0] = r
        beam_items = sorted(pool.items(),
                            key=lambda kv: kv[1][0])[:beam]
        seeds = [(e, m, sz) for m, (s, e, sz) in beam_items]
        seeds += [(e, m, 1) for e, m in zip(literals, lit_masks)]
        new = [(('not', e), (~m) & full, sz + 1)
               for e, m, sz in seeds]
        for i in range(len(seeds)):
            e1, m1, s1 = seeds[i]
            for j in range(i + 1, len(seeds)):
                e2, m2, s2 = seeds[j]
                new.append((('and', e1, e2), m1 & m2, s1 + s2 + 1))
                new.append((('or', e1, e2), m1 | m2, s1 + s2 + 1))
        for e, m, sz in new:
            consider(e, m, sz)
    retained = any(m == clean and is_equiv(e)
                   for m, (s, e, sz) in pool.items())
    return pool, archive, whitelist, generated, retained, \
        first_hit, evaluated

def search_r0(d, k, beam):
    """Bez dedupa: pool lista svih kandidata, beam sjeme
    top-BEAM po scoreu medu svima."""
    lit, ym, full, clean = d['lit'], d['ym'], d['full'], d['clean']
    n_vars = 2 + k
    literals = [('lit', v, neg) for v in range(n_vars)
                for neg in (False, True)]
    lit_masks = [lit[v] if not neg else (~lit[v]) & full
                 for v in range(n_vars) for neg in (False, True)]
    pool = []  # (score, seq, mask, e, sz, err_a)
    seq = 0
    generated = False
    def consider(e, mask, sz):
        nonlocal seq, generated
        seq += 1
        err_a = (mask ^ ym).bit_count() / M.N_TRAIN
        if mask == clean and not generated and is_equiv(e):
            generated = True
        pool.append((err_a + SIZE_PENALTY * sz, seq, mask, e,
                     sz, err_a))
    for e, m in zip(literals, lit_masks):
        consider(e, m, 1)
    for r in range(M.ROUNDS):
        top = sorted(pool, key=lambda t: (t[0], t[1]))[:beam]
        seeds = [(e, m, sz) for (s, q, m, e, sz, ea) in top]
        seeds += [(e, m, 1) for e, m in zip(literals, lit_masks)]
        new = [(('not', e), (~m) & full, sz + 1)
               for e, m, sz in seeds]
        for i in range(len(seeds)):
            e1, m1, s1 = seeds[i]
            for j in range(i + 1, len(seeds)):
                e2, m2, s2 = seeds[j]
                new.append((('and', e1, e2), m1 & m2, s1 + s2 + 1))
                new.append((('or', e1, e2), m1 | m2, s1 + s2 + 1))
        for e, m, sz in new:
            consider(e, m, sz)
    cands = [(m, e, sz, ea) for (s, q, m, e, sz, ea) in pool]
    return cands, generated, seq

def eval_pick(e, d):
    ab = accuracy_mask(e, d['before'], M.N_TEST)
    aa = accuracy_mask(e, d['after'], M.N_TEST)
    return ab, aa, aa / ab

def run_rep(args):
    k, beam, d = args
    spur = set(range(2, 2 + k))
    pool, archive, whitelist, generated, retained, \
        first_hit, evaluated = search_r1(d, k, beam)
    pool_cands = [(m, e, sz,
                   (m ^ d['ym']).bit_count() / M.N_TRAIN)
                  for m, (s, e, sz) in pool.items()]
    picks = {}
    # R1: izvorni pick_stability_env (redoslijed poola,
    # strogo poboljsanje) — tocna replikacija aparata
    e1 = pick_stability_env(pool, d['ym'], d['envb'])
    m1 = next(m for m, (s, e, sz) in pool.items() if e is e1)
    sz1 = next(sz for m, (s, e, sz) in pool.items() if e is e1)
    s1 = stability_score(e1, m1, sz1, d['ym'], d['envb'], {})
    picks['R1'] = e1
    # R2: pool + whitelist slot, isti redoslijed/tie pravilo
    if whitelist is not None:
        memo = {}
        best_s, e2 = None, None
        for mask, e, sz, err_a in pool_cands + [whitelist]:
            if best_s is not None and \
                    err_a / 2 + SIZE_PENALTY * sz >= best_s:
                continue
            s = stability_score(e, mask, sz, d['ym'],
                                d['envb'], memo)
            if best_s is None or s < best_s:
                best_s, e2 = s, e
    else:
        e2 = e1
    picks['R2'] = e2
    # R3: arhiva prije dedupa; pocetni najbolji je R1 izbor
    e3, _ = pick_from_candidates(archive, d['ym'], d['envb'],
                                 init=(s1, e1))
    picks['R3'] = e3
    # R0: bez dedupa bilo gdje
    cands0, generated0, evaluated0 = search_r0(d, k, beam)
    e0, _ = pick_from_candidates(cands0, d['ym'], d['envb'])
    picks['R0'] = e0
    out = {
        'generated': generated, 'retained_r1': retained,
        'first_hit_round': first_hit[0] if first_hit else None,
        'evaluated': evaluated,
        'generated_r0': generated0, 'evaluated_r0': evaluated0,
        'pool_r1': len(pool), 'archive': len(archive),
    }
    for name, e in picks.items():
        ab, aa, cf = eval_pick(e, d)
        out[name] = {'ab': ab, 'aa': aa, 'cf': cf,
                     'equiv': bool(is_equiv(e)),
                     'spur': bool(vars_of(e) & spur)}
    return out

def summarize(k, beam, reps):
    gen = sum(r['generated'] for r in reps)
    ret = sum(r['retained_r1'] for r in reps)
    gen0 = sum(r['generated_r0'] for r in reps)
    print(f"\nk={k} BEAM={beam}: R1-trajektorija generated "
          f"{gen}/{REPS}, retained (coverage) {ret}/{REPS}; "
          f"R0 generated {gen0}/{REPS}; evaluacija sr. "
          f"R1 {statistics.mean(r['evaluated'] for r in reps):.0f}, "
          f"R0 {statistics.mean(r['evaluated_r0'] for r in reps):.0f}; "
          f"pool R1 sr. {statistics.mean(r['pool_r1'] for r in reps):.0f}, "
          f"arhiva sr. {statistics.mean(r['archive'] for r in reps):.0f}")
    fh = [r['first_hit_round'] for r in reps
          if r['first_hit_round'] is not None]
    if fh:
        from collections import Counter
        print(f"  first-hit runda (R1 trajektorija): "
              f"{dict(sorted(Counter(fh).items()))}")
    surv = {}
    for name in ('R0', 'R1', 'R2', 'R3'):
        cfs = [r[name]['cf'] for r in reps]
        aas = [r[name]['aa'] for r in reps]
        abs_ = [r[name]['ab'] for r in reps]
        equiv = sum(r[name]['equiv'] for r in reps)
        spur = sum(r[name]['spur'] for r in reps)
        lo, hi = M.bootstrap_ci(cfs, random.Random(999))
        cf_m, aa_m = statistics.mean(cfs), statistics.mean(aas)
        verdict = ('PASS' if cf_m >= PASS_CF and aa_m >= PASS_ACC
                   else 'FAIL')
        if name == 'R0':
            surv[name] = (gen0, gen0)
            cov_txt = f"coverage(generirano=zadrzano) {gen0}/{REPS}"
        elif name == 'R1':
            surv[name] = (ret, gen)
            wlo, whi = wilson(ret, REPS)
            cov_txt = (f"coverage {ret}/{REPS}={ret/REPS:.3f} "
                       f"Wilson [{wlo:.3f}, {whi:.3f}]")
        elif name == 'R2':
            surv[name] = (gen, gen)
            cov_txt = f"coverage(whitelist) {gen}/{REPS}"
        else:
            surv[name] = (gen, gen)
            cov_txt = f"coverage(arhiva) {gen}/{REPS}"
        num, den = surv[name]
        s_txt = (f"survival {num}/{den}={num/den:.3f}"
                 if den else "survival -/-")
        print(f"  {name}: {cov_txt}; {s_txt}; STAB Acc "
              f"{statistics.mean(abs_):.3f}->{aa_m:.3f} CF "
              f"{cf_m:.3f} CI [{lo:.3f}, {hi:.3f}] {verdict}; "
              f"ekviv. izbor {equiv}/{REPS}, spurious {spur}/{REPS}")
    return surv

def main():
    quick = '--quick' in sys.argv
    print(f"Retention Ablation, {REPS} ponavljanja po k, "
          f"stability-env selekcija, kriteriji zapisani prije "
          f"pokretanja" + (" [QUICK: 2 ponavljanja]" if quick else ""))
    results = {}
    for k in (8, 16):
        beam = BEAMS[k]
        data = gen_data(k)
        if quick:
            data = data[:2]
        args = [(k, beam, d) for d in data]
        with Pool(4) as p:
            reps = p.map(run_rep, args)
        if quick:
            for r in reps:
                print(k, r['generated'], r['retained_r1'],
                      r['generated_r0'],
                      {n: round(r[n]['cf'], 3)
                       for n in ('R0', 'R1', 'R2', 'R3')})
            continue
        results[k] = summarize(k, beam, reps)
        # replikacija R1
        ret = sum(r['retained_r1'] for r in reps)
        cf1 = statistics.mean(r['R1']['cf'] for r in reps)
        exp = {8: (61, 0.668), 16: (0, 0.493)}[k]
        ok = ret == exp[0] and round(cf1, 3) == exp[1]
        print(f"  Replikacija R1 k={k}: coverage {ret} "
              f"(ocekivano {exp[0]}), CF {cf1:.3f} "
              f"(ocekivano {exp[1]}) -> "
              + ("OK" if ok else "ODSTUPANJE"))
        if not ok:
            sys.exit(1)
    if quick:
        return
    print("\nPresuda po kriteriju prije pokretanja:")
    for k in (8, 16):
        surv = results[k]
        s1 = surv['R1'][0] / surv['R1'][1] if surv['R1'][1] else 0
        s3 = surv['R3'][0] / surv['R3'][1] if surv['R3'][1] else 0
        print(f"k={k}: survival R1 {s1:.3f}, R3 {s3:.3f}, "
              f"razlika {s3 - s1:+.3f} (prag +0.50)")

if __name__ == '__main__':
    main()
