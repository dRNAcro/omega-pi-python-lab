#!/usr/bin/env python3
"""
Top-m Retention — STVARNO, PRIJEDLOG, nije kanon. 2026-12-14.

Copilotov prijedlog nakon retention ablation presude (dedup
nuzan za generaciju, stetan za retenciju; R3 arhiva svega
PASS ali nije rjesenje): jeftina retencija
  dedup -> zadrzi najboljih m izraza po maski, m=1,2,4,8
umjesto whitelist oraclea / pune arhive.

OPERACIONALIZACIJE (zapisane prije pokretanja):
  Zajednicko: S-os, uzrok Y=A XOR C, k=8 i k=16 mamaca
  (90% trening, 10% nakon flipa), n_train=160, 5% suma,
  n_test=500, ROUNDS=3, MDL score train_err + 0.008*velicina,
  zavrsna selekcija STABILITY-ENV (okolina B n=80, mamci
  60%), isti podaci/seedovi kao coverage scaling i retention
  ablation, 200 ponavljanja po k. Beam: k=8 BEAM=128,
  k=16 BEAM=512 (kao retention ablation).
  Top-m po maski: medu razlicitim izrazima s istom trening
  maskom zadrzava se m najboljih po (MDL score, redoslijed
  dolaska); izjednacenje scorea zadrzava raniji izraz
  (isti tie princip kao R1 dedup).
  RET-m (primarno): pretraga identicna R1 (dedup m=1 vodi
    beam); retencija se primjenjuje na arhivu evaluiranih
    kandidata te trajektorije — po maski top-m ulazi u
    zavrsnu stability-env selekciju. m=1 je tocno R1.
    Izolira retenciju: generacija/trajektorija nepromijenjena,
    cijena je zadrzani skup (broj unosa) umjesto pune arhive.
  INT-m (sekundarno, m=2,4,8): top-m pool tijekom pretrage;
    beam sjeme = top-BEAM unosa po (score, prvo pojavljivanje
    maske, dolazak unosa) medu zadrzanima; zavrsna selekcija
    iz poola. Testira crowding: duplikati maske u beamu mogu
    stetiti generaciji (kao R0 bez dedupa). INT m=1 se ne
    vrti (po konstrukciji R1 uz isti tie redoslijed beama).
  Survivor audit (RET trajektorija): rang prvog ekvivalentnog
    izraza medu razlicitim izrazima ciste maske po
    (score, dolazak); coverage(m) = P(rang<=m | generirano)
    za m=1,2,4,8 plus medijan/kvartili ranga.
  Mjere po (k,m,grana): generated, coverage (ekvivalentan u
    zadrzanom skupu), survival=coverage/generated, STAB
    Acc_before->after, CF, ekvivalentan/spurious izbor,
    zadrzani unosi (sr.), evaluacije (sr.).

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacija RET m=1 = R1: k=8 coverage 61/200, CF 0.668;
    k=16 coverage 0/200, CF 0.493 (3 decimale). Odstupanje
    = greska aparata, test staje.
  PASS po (k,m,grana): CF>=0.80 i Acc_after>=0.85.
  Jeftina retencija PODRZANA ako postoji m<=8 s RET PASS na
    oba k; JAKA ako je najmanji takav m<=4. Prijavljuje se
    najmanji PASS m po k i cijena (zadrzani unosi vs R1 pool
    i vs R3 arhiva 45428 / 605828 sr.).
  Crowding kazna (INT): CF_INT(m) <= CF_RET(m)-0.05 za isti
    (k,m) = integrirana retencija steti pretrazi.
  Wilson 95% CI za coverage, bootstrap 95% CI za CF.

Ograda unaprijed: gramatiku, pravilo, mamce i okolinu B dao
je dizajner; stability-env dobiva informaciju o
invarijantnosti; beam velik i skup; RET-m retencija radi
nad arhivom tijekom pretrage (zadrzani skup je ono sto se
cuva, ali pretraga i dalje evaluira sve kandidate R1
trajektorije); INT-m mijenja trajektoriju pa generated nije
uparen s RET.
"""
import random, statistics, sys
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-retention')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of
from test_a5_coverage_scaling import (gen_data, is_equiv, wilson,
                                      pick_stability_env)
from test_a5_retention_ablation import (search_r1, stability_score,
                                        eval_pick, SIZE_PENALTY)

REPS = 200
BEAMS = {8: 128, 16: 512}
MS = (1, 2, 4, 8)
PASS_CF, PASS_ACC = 0.80, 0.85
R3_ARCHIVE = {8: 45428, 16: 605828}

def ret_topm(archive, clean, ym, envb, e_r1, s_r1):
    """RET-m iz arhive R1 trajektorije. Vraca dict m->pick
    info, coverage po m, velicine zadrzanih skupova, rang
    prvog ekvivalentnog izraza ciste maske (None ako nije
    generiran)."""
    groups = {}
    for seq, (mask, e, sz, err_a) in enumerate(archive):
        score = err_a + SIZE_PENALTY * sz
        groups.setdefault(mask, []).append((score, seq, e, sz, err_a))
    retained = []  # (lower_bound, seq, rank, mask, e, sz, err_a)
    rank_counts = [0] * 9
    rank_equiv = None
    clean_top_equiv = []
    for mask, lst in groups.items():
        lst.sort(key=lambda t: (t[0], t[1]))
        seen = set()
        rank = 0
        for score, seq, e, sz, err_a in lst:
            if e in seen:
                continue
            seen.add(e)
            rank += 1
            if mask == clean and rank_equiv is None and is_equiv(e):
                rank_equiv = rank
            if rank <= 8:
                if mask == clean:
                    clean_top_equiv.append(bool(is_equiv(e)))
                retained.append((err_a / 2 + SIZE_PENALTY * sz,
                                 seq, rank, mask, e, sz, err_a))
                rank_counts[rank] += 1
            elif mask != clean or rank_equiv is not None:
                # izvan top-8 i rang vec nadjen (ili maska nije
                # cista): daljnji unosi grupe ne trebaju
                if mask == clean and rank_equiv is None:
                    continue
                break
    sizes = {m: sum(rank_counts[1:m + 1]) for m in MS}
    retained.sort(key=lambda t: (t[0], t[1]))
    coverage = {}
    for m in MS:
        coverage[m] = any(clean_top_equiv[:m])
    picks = {1: e_r1}
    best_s, best_e = s_r1, e_r1
    memo = {}
    for m in (2, 4, 8):
        for lower, seq, rank, mask, e, sz, err_a in retained:
            if rank > m:
                continue
            if lower >= best_s:
                break
            s = stability_score(e, mask, sz, ym, envb, memo)
            if s < best_s:
                best_s, best_e = s, e
        picks[m] = best_e
    return picks, coverage, sizes, rank_equiv

def search_int(d, k, beam, m):
    """INT-m: top-m po maski u poolu tijekom pretrage."""
    lit, ym, full, clean = d['lit'], d['ym'], d['full'], d['clean']
    n_vars = 2 + k
    literals = [('lit', v, neg) for v in range(n_vars)
                for neg in (False, True)]
    lit_masks = [lit[v] if not neg else (~lit[v]) & full
                 for v in range(n_vars) for neg in (False, True)]
    pool = {}        # mask -> list of [score, seq, e, sz, err_a]
    mask_first = {}  # mask -> seq prvog pojavljivanja
    seq = 0
    generated = False
    pool_get = pool.get
    n_train = M.N_TRAIN
    def consider(e, mask, sz):
        nonlocal seq, generated
        seq += 1
        if not generated and mask == clean and is_equiv(e):
            generated = True
        err_a = (mask ^ ym).bit_count() / n_train
        score = err_a + SIZE_PENALTY * sz
        lst = pool_get(mask)
        if lst is None:
            pool[mask] = [[score, seq, e, sz, err_a]]
            mask_first[mask] = seq
            return
        if len(lst) >= m and score >= lst[-1][0]:
            return
        for ent in lst:
            if ent[2] == e:
                return
        if len(lst) < m:
            lst.append([score, seq, e, sz, err_a])
        else:
            lst[-1] = [score, seq, e, sz, err_a]
        lst.sort(key=lambda t: (t[0], t[1]))
    for e, mm in zip(literals, lit_masks):
        consider(e, mm, 1)
    for _ in range(M.ROUNDS):
        entries = []
        for mask, lst in pool.items():
            mf = mask_first[mask]
            for score, sq, e, sz, err_a in lst:
                entries.append((score, mf, sq, e, mask, sz))
        entries.sort(key=lambda t: (t[0], t[1], t[2]))
        seeds = [(e, mask, sz)
                 for score, mf, sq, e, mask, sz in entries[:beam]]
        seeds += [(e, mm, 1) for e, mm in zip(literals, lit_masks)]
        for e, mm, sz in seeds:
            consider(('not', e), (~mm) & full, sz + 1)
        for i in range(len(seeds)):
            e1, m1, s1 = seeds[i]
            for j in range(i + 1, len(seeds)):
                e2, m2, s2 = seeds[j]
                consider(('and', e1, e2), m1 & m2, s1 + s2 + 1)
                consider(('or', e1, e2), m1 | m2, s1 + s2 + 1)
    retained_equiv = any(is_equiv(ent[2])
                         for ent in pool.get(clean, []))
    # zavrsna stability-env selekcija iz poola
    cands = []
    for mask, lst in pool.items():
        for score, sq, e, sz, err_a in lst:
            cands.append((err_a / 2 + SIZE_PENALTY * sz, sq,
                          mask, e, sz, err_a))
    cands.sort(key=lambda t: (t[0], t[1]))
    memo = {}
    best_s, best_e = None, None
    for lower, sq, mask, e, sz, err_a in cands:
        if best_s is not None and lower >= best_s:
            break
        s = stability_score(e, mask, sz, d['ym'], d['envb'], memo)
        if best_s is None or s < best_s:
            best_s, best_e = s, e
    n_entries = sum(len(lst) for lst in pool.values())
    return best_e, generated, retained_equiv, seq, n_entries

def pick_info(e, d, spur):
    ab, aa, cf = eval_pick(e, d)
    return {'ab': ab, 'aa': aa, 'cf': cf,
            'equiv': bool(is_equiv(e)),
            'spur': bool(vars_of(e) & spur)}

def run_rep(args):
    k, beam, d = args
    spur = set(range(2, 2 + k))
    pool, archive, whitelist, generated, retained, \
        first_hit, evaluated = search_r1(d, k, beam)
    e1 = pick_stability_env(pool, d['ym'], d['envb'])
    m1mask = next(m for m, (s, e, sz) in pool.items() if e is e1)
    sz1 = next(sz for m, (s, e, sz) in pool.items() if e is e1)
    s1 = stability_score(e1, m1mask, sz1, d['ym'], d['envb'], {})
    picks, coverage, sizes, rank_equiv = ret_topm(
        archive, d['clean'], d['ym'], d['envb'], e1, s1)
    out = {'generated': generated, 'evaluated': evaluated,
           'pool_r1': len(pool), 'archive': len(archive),
           'rank_equiv': rank_equiv, 'RET': {}, 'INT': {}}
    for m in MS:
        info = pick_info(picks[m], d, spur)
        info['coverage'] = coverage[m]
        info['size'] = sizes[m]
        out['RET'][m] = info
    for m in (2, 4, 8):
        e, gen, ret_eq, ev, n_ent = search_int(d, k, beam, m)
        info = pick_info(e, d, spur)
        info['coverage'] = ret_eq
        info['generated'] = gen
        info['size'] = n_ent
        info['evaluated'] = ev
        out['INT'][m] = info
    return out

def summarize(k, beam, reps):
    gen = sum(r['generated'] for r in reps)
    ranks = sorted(r['rank_equiv'] for r in reps
                   if r['rank_equiv'] is not None)
    def pct(p):
        return ranks[min(len(ranks) - 1, int(p * len(ranks)))] \
            if ranks else None
    print(f"\nk={k} BEAM={beam}: RET trajektorija generated "
          f"{gen}/{REPS}; evaluacija sr. "
          f"{statistics.mean(r['evaluated'] for r in reps):.0f}; "
          f"pool R1 sr. {statistics.mean(r['pool_r1'] for r in reps):.0f}; "
          f"arhiva R3 sr. {statistics.mean(r['archive'] for r in reps):.0f}")
    if ranks:
        print(f"  survivor audit: rang prvog ekvivalentnog "
              f"(cista maska, score+dolazak) medijan {pct(0.5)}, "
              f"Q1 {pct(0.25)}, Q3 {pct(0.75)}, max {ranks[-1]}; "
              f"rang<=2 {sum(r <= 2 for r in ranks)}/{len(ranks)}, "
              f"<=4 {sum(r <= 4 for r in ranks)}/{len(ranks)}, "
              f"<=8 {sum(r <= 8 for r in ranks)}/{len(ranks)}")
    summary = {}
    for branch in ('RET', 'INT'):
        for m in MS:
            if branch == 'INT' and m == 1:
                continue
            infos = [r[branch][m] for r in reps]
            cov = sum(i['coverage'] for i in infos)
            if branch == 'RET':
                den = gen
            else:
                den = sum(i['generated'] for i in infos)
            cfs = [i['cf'] for i in infos]
            cf_m = statistics.mean(cfs)
            aa_m = statistics.mean(i['aa'] for i in infos)
            ab_m = statistics.mean(i['ab'] for i in infos)
            lo, hi = M.bootstrap_ci(cfs, random.Random(999))
            wlo, whi = wilson(cov, REPS)
            verdict = ('PASS' if cf_m >= PASS_CF and aa_m >= PASS_ACC
                       else 'FAIL')
            size_m = statistics.mean(i['size'] for i in infos)
            summary[(branch, m)] = (cf_m, aa_m, verdict, cov)
            print(f"  {branch} m={m}: coverage {cov}/{REPS}="
                  f"{cov/REPS:.3f} Wilson [{wlo:.3f}, {whi:.3f}]; "
                  f"survival {cov}/{den}="
                  f"{cov/den if den else 0:.3f}; "
                  f"STAB Acc {ab_m:.3f}->{aa_m:.3f} CF {cf_m:.3f} "
                  f"CI [{lo:.3f}, {hi:.3f}] {verdict}; "
                  f"ekviv. izbor {sum(i['equiv'] for i in infos)}/{REPS}, "
                  f"spurious {sum(i['spur'] for i in infos)}/{REPS}; "
                  f"zadrzani unosi sr. {size_m:.0f}")
    return summary

def main():
    quick = '--quick' in sys.argv
    print(f"Top-m Retention, {REPS} ponavljanja po k, "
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
                print(k, 'gen', r['generated'], 'rank',
                      r['rank_equiv'],
                      'RET', {m: (r['RET'][m]['coverage'],
                                  round(r['RET'][m]['cf'], 3),
                                  r['RET'][m]['size'])
                              for m in MS},
                      'INT', {m: (r['INT'][m]['generated'],
                                  r['INT'][m]['coverage'],
                                  round(r['INT'][m]['cf'], 3),
                                  r['INT'][m]['size'])
                              for m in (2, 4, 8)})
            continue
        results[k] = summarize(k, beam, reps)
        cov1 = results[k][('RET', 1)][3]
        cf1 = results[k][('RET', 1)][0]
        exp = {8: (61, 0.668), 16: (0, 0.493)}[k]
        ok = cov1 == exp[0] and round(cf1, 3) == exp[1]
        print(f"  Replikacija RET m=1 k={k}: coverage {cov1} "
              f"(ocekivano {exp[0]}), CF {cf1:.3f} "
              f"(ocekivano {exp[1]}) -> "
              + ("OK" if ok else "ODSTUPANJE"))
        if not ok:
            sys.exit(1)
    if quick:
        return
    print("\nPresuda po kriteriju prije pokretanja:")
    for branch in ('RET', 'INT'):
        for m in MS:
            if branch == 'INT' and m == 1:
                continue
            vs = [results[k][(branch, m)][2] for k in (8, 16)]
            print(f"{branch} m={m}: k=8 {vs[0]}, k=16 {vs[1]}")
    for k in (8, 16):
        for m in (2, 4, 8):
            d = results[k][('INT', m)][0] - results[k][('RET', m)][0]
            print(f"crowding k={k} m={m}: CF_INT-CF_RET {d:+.3f} "
                  f"(kazna ako <= -0.05)")

if __name__ == '__main__':
    main()
