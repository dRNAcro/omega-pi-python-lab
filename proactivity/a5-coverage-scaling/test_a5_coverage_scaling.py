#!/usr/bin/env python3
"""
Coverage Scaling Test — STVARNO, PRIJEDLOG, nije kanon. 2026-12-14.

Copilotov prijedlog nakon pool coverage presude (pokrivenost
dominantna): fiksiraj selektor koji se najbolje pokazao
(stability-env) i mjeri coverage(k) za rast slozenosti
k=1,2,4,8,16; biljezi coverage, CF, beam potreban za 80% i
90% coverage. Kljucno pitanje: kako beam mora rasti da zadrzi
coverage — umjereno (polinomno) ili eksplozivno?

OS SKALIRANJA (odluka zapisana prije pokretanja): k = broj
spurious mamaca (S-os iz CF-Multi), uzrok fiksan Y=A XOR C.
Razlozi: (1) coverage je definiran i izmjeren na toj osi
(k=4: 0 do beam16, 0.890 pri 32, 0.940 pri 64) pa k=4 sluzi
kao replikacijsko sidro; (2) C-os (broj uzrocnih varijabli,
DNF parovi) pri k=16 ima oracle velicine 31, a ROUNDS=3
dopusta izraz najvece velicine 15 — coverage bi bio 0 po
konstrukciji aparata, ne nalaz o skaliranju. Mijesanje osi
u jednom k (izvorni Copilotov CF-Multi) vec je razdvojeno u
CF-Multi testu i ovdje se ne ponavlja.

Dizajn: identican aparat kao pool coverage / selector swap.
Mamci u treningu prate oznaku 90%, nakon flipa 10% (CF-2
logika), n_train=160, 5% suma oznaka, n_test=500 ciste
oznake, ROUNDS=3, MDL-vodena pretraga (score train_err +
0.008*velicina) generira pool; zavrsna selekcija je
STABILITY-ENV: min (errA + errB)/2 + 0.008*velicina, gdje je
okolina B dodatnih n=80, mamci 60%, 5% suma (selektor dobiva
informaciju o invarijantnosti; okolinu je dao dizajner).
MDL izbor prijavljuje se kao sekundarna kontrola iz istog
poola. 200 ponavljanja po (k, beam), isti podaci za sve
beamove unutar k (upareno), FROZEN.
Seedovi: podaci 20261224, okolina B 20261225 za svaki k
(generalizacija procedure; k=4 time tocno replicira ranije
podatke, ostali k dijele pocetak RNG slijeda, ali usporedba
medu k nije uparena).
BEAM osnovna mreza: 4,8,16,24,32,48,64,96,128. Adaptivno
prosirenje zapisano prije pokretanja: ako je coverage pri
najvecem testiranom beamu < 0.90, dodaju se beamovi
256, pa 512 (udvostrucavanje), dok coverage ne dosegne 0.90
ili beam ne dosegne 512. Beam80/90 stoga su intervalno
cenzurirani: prijavljuju se kao najmanji testirani beam s
coverage >= prag, uz coverage prethodnog beama kao donju
ogradu intervala; ako ni 512 ne dosegne prag, vrijednost je
>512 (desno cenzurirano), ne procjena.

Definicije:
  Coverage(k,beam): udio ponavljanja u kojima zadrzani pool
    (dedup po trening maski) sadrzi izraz funkcionalno
    ekvivalentan oracleu (provjera na svim ulazima varijabli
    izraza + kauzalnih; kandidat mora prvo pogoditi cistu
    trening masku, sto je nuzan uvjet ekvivalencije).
  Generated coverage: ekvivalentan izraz ikad evaluiran.
  CF: Acc_after/Acc_before za stability-env izbor (primarno)
    i MDL izbor (sekundarno), sredina omjera po ponavljanju.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacija (k=4): coverage beam16=0/200, beam32=178/200,
    MDL CF 0.073/0.700, stability-env CF 0.265/0.940
    (3 decimale). Odstupanje = greska aparata, test staje.
  PASS po (k,beam) za stability-env: CF>=0.80 i
    Acc_after>=0.85 (kriterij selector swapa).
  Beam80(k) / Beam90(k): najmanji testirani beam s
    Coverage>=0.80 / >=0.90.
  Presuda skaliranja (beam80):
    UMJERENO ako je beam80 necenzuriran za sve k, log-log
      nagib beam80 prema k <= 1.5 i nijedan omjer po
      udvostrucenju k nije > 3.
    EKSPLOZIJA ako je beam80 desno cenzuriran (>512) za
      neki k, ili log-log nagib > 2.5, ili omjer po
      udvostrucenju > 4.
    Inace: INTERMEDIJARNO / cenzurirano — prijavljuje se
      sto krivulja pokazuje, bez prisilne presude.
    Nagib se racuna najmanjim kvadratima na necenzuriranim
    tockama; beam80=4 (najmanji u mrezi) lijevo je
    cenzuriran i nagib je tada donja granica rasta.
  Uz to: Wilson 95% CI za coverage, bootstrap 95% CI za CF,
  evaluacije i velicina poola (cijena pokrivenosti),
  udio ekvivalentnih u stability izboru, spurious u izboru.

Ograda unaprijed: gramatiku, pravilo, mamce i okolinu B dao
je dizajner; pool je MDL-vodena pretraga, pa je coverage
svojstvo generator+pretraga+score, ne cistog A5; ROUNDS=3
fiksan, pa je prag vezan uz dubinu kompozicije XOR izraza;
stability-env prolaz ne dokazuje da sustav sam nalazi drugu
okolinu.
"""
import math, random, statistics, sys
from functools import lru_cache
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of

REPS = 200
KS = [1, 2, 4, 8, 16]
BASE_BEAMS = [4, 8, 16, 24, 32, 48, 64, 96, 128]
EXT_BEAMS = [256, 512]
PASS_CF, PASS_ACC = 0.80, 0.85
SIZE_PENALTY = 0.008

@lru_cache(maxsize=None)
def is_equiv(e):
    """Tocna ekvivalencija s A XOR C na svim ulazima
    varijabli izraza i kauzalnih varijabli."""
    vs = sorted(vars_of(e) | {0, 1})
    pos = {v: i for i, v in enumerate(vs)}
    n_all = 1 << len(vs)
    full = (1 << n_all) - 1
    lit = [0] * 18
    for v in vs:
        block = 1 << pos[v]
        m = ((1 << block) - 1) << block
        shift = 2 * block
        while shift < n_all:
            m |= m << shift
            shift *= 2
        lit[v] = m
    return M.eval_mask(e, lit, full) == (lit[0] ^ lit[1])

def masks_of(X, y, n_vars):
    full = (1 << len(X)) - 1
    lit = [0] * n_vars
    ym = 0
    for i, row in enumerate(X):
        bit = 1 << i
        for v in range(n_vars):
            if row[v]:
                lit[v] |= bit
        if y[i]:
            ym |= bit
    return lit, ym, full

def gen_data(k):
    """Podaci za zadani k; k=4 tocno replicira gen_datasets
    (seed 20261224) i gen_env_b (seed 20261225). Vraca listu
    maski po ponavljanju."""
    rng = random.Random(20261224)
    spur = list(range(2, 2 + k))
    def gen(n, agree):
        X, y = [], []
        for _ in range(n):
            x = [rng.randrange(2), rng.randrange(2)] + [0] * k
            lab = x[0] ^ x[1]
            for j in spur:
                x[j] = lab if rng.random() < agree else 1 - lab
            X.append(x); y.append(lab)
        return X, y
    raw = []
    for _ in range(REPS):
        Xtr, yc = gen(M.N_TRAIN, 0.9)
        ytr = [1 - v if rng.random() < M.LABEL_NOISE else v
               for v in yc]
        Xb, yb = gen(M.N_TEST, 0.9)
        Xa, ya = gen(M.N_TEST, 0.1)
        raw.append((Xtr, ytr, Xb, yb, Xa, ya))
    rngb = random.Random(20261225)
    envb = []
    for _ in range(REPS):
        X, y = [], []
        for _ in range(80):
            x = [rngb.randrange(2), rngb.randrange(2)] + [0] * k
            lab = x[0] ^ x[1]
            for j in spur:
                x[j] = lab if rngb.random() < 0.6 else 1 - lab
            if rngb.random() < M.LABEL_NOISE:
                lab = 1 - lab
            X.append(x); y.append(lab)
        envb.append((X, y))
    n_vars = 2 + k
    data = []
    for rep, (Xtr, ytr, Xb, yb, Xa, ya) in enumerate(raw):
        lit, ym, full = masks_of(Xtr, ytr, n_vars)
        data.append({
            'lit': lit, 'ym': ym, 'full': full,
            'clean': lit[0] ^ lit[1],
            'envb': masks_of(envb[rep][0], envb[rep][1], n_vars),
            'before': masks_of(Xb, yb, n_vars),
            'after': masks_of(Xa, ya, n_vars),
        })
    return data

def run_search(lit, ym, full, beam, n_vars, clean_mask):
    """Semanticki identicna replika MDL-vodene pretrage iz
    beam-fixed/pool coverage (isti redoslijed kandidata,
    dedup po maski, tie po redoslijedu umetanja), uz
    pracenje generated coverage. Optimizacija: velicina se
    nosi uz izraz umjesto rekurzivnog racunanja u scoreu."""
    literals = [('lit', v, neg) for v in range(n_vars)
                for neg in (False, True)]
    lit_masks = [lit[v] if not neg else (~lit[v]) & full
                 for v in range(n_vars) for neg in (False, True)]
    pool = {}
    evaluated = 0
    generated_equiv = False
    def consider(e, mask, sz):
        nonlocal evaluated, generated_equiv
        evaluated += 1
        if (mask == clean_mask and not generated_equiv
                and is_equiv(e)):
            generated_equiv = True
        s = (mask ^ ym).bit_count() / M.N_TRAIN + SIZE_PENALTY * sz
        cur = pool.get(mask)
        if cur is None or s < cur[0]:
            pool[mask] = (s, e, sz)
    for e, m in zip(literals, lit_masks):
        consider(e, m, 1)
    for _ in range(M.ROUNDS):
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
    return pool, evaluated, generated_equiv

def pick_stability_env(pool, ym, envb):
    lit_b, ym_b, full_b = envb
    memo = {}
    def mask_b(e):
        m = memo.get(id(e))
        if m is not None:
            return m
        if e[0] == 'lit':
            m = lit_b[e[1]] if not e[2] else (~lit_b[e[1]]) & full_b
        elif e[0] == 'not':
            m = (~mask_b(e[1])) & full_b
        elif e[0] == 'and':
            m = mask_b(e[1]) & mask_b(e[2])
        else:
            m = mask_b(e[1]) | mask_b(e[2])
        memo[id(e)] = m
        return m
    best_e, best_s = None, None
    for mask, (s, e, sz) in pool.items():
        err_a = (mask ^ ym).bit_count() / M.N_TRAIN
        # donja ograda: err_b >= 0; strogo poboljsanje nemoguce
        if (best_s is not None
                and err_a / 2 + SIZE_PENALTY * sz >= best_s):
            continue
        err_b = (mask_b(e) ^ ym_b).bit_count() / 80
        se = (err_a + err_b) / 2 + SIZE_PENALTY * sz
        if best_s is None or se < best_s:
            best_s, best_e = se, e
    return best_e

def accuracy_mask(e, masks, n):
    lit, ym, full = masks
    return 1 - (M.eval_mask(e, lit, full) ^ ym).bit_count() / n

def wilson(k_, n, z=1.959964):
    if n == 0:
        return (0.0, 0.0)
    p = k_ / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def run_condition(k, beam, data):
    spur = set(range(2, 2 + k))
    cov = gen_cov = stab_equiv = stab_spur = mdl_equiv = 0
    pool_sizes, budgets = [], []
    cf_stab, cf_mdl, aa_stab, ab_stab = [], [], [], []
    for d in data:
        pool, budget, generated = run_search(
            d['lit'], d['ym'], d['full'], beam, 2 + k, d['clean'])
        budgets.append(budget); pool_sizes.append(len(pool))
        gen_cov += int(generated)
        cov += int(any(m == d['clean'] and is_equiv(e)
                       for m, (s, e, sz) in pool.items()))
        mdl_e = min(pool.values(), key=lambda t: t[0])[1]
        stab_e = pick_stability_env(pool, d['ym'], d['envb'])
        mdl_equiv += int(is_equiv(mdl_e))
        stab_equiv += int(is_equiv(stab_e))
        stab_spur += int(bool(vars_of(stab_e) & spur))
        for e, cfs in ((stab_e, cf_stab), (mdl_e, cf_mdl)):
            ab = accuracy_mask(e, d['before'], M.N_TEST)
            aa = accuracy_mask(e, d['after'], M.N_TEST)
            cfs.append(aa / ab)
            if cfs is cf_stab:
                ab_stab.append(ab); aa_stab.append(aa)
    lo, hi = M.bootstrap_ci(cf_stab, random.Random(999))
    return {
        'k': k, 'beam': beam, 'cov': cov, 'coverage': cov / REPS,
        'gen_cov': gen_cov, 'pool': statistics.mean(pool_sizes),
        'evals': statistics.mean(budgets),
        'cf_stab': statistics.mean(cf_stab), 'cf_ci': (lo, hi),
        'aa_stab': statistics.mean(aa_stab),
        'ab_stab': statistics.mean(ab_stab),
        'cf_mdl': statistics.mean(cf_mdl),
        'stab_equiv': stab_equiv, 'stab_spur': stab_spur,
        'mdl_equiv': mdl_equiv,
    }

def fmt_row(r):
    wlo, whi = wilson(r['cov'], REPS)
    verdict = ('PASS' if r['cf_stab'] >= PASS_CF
               and r['aa_stab'] >= PASS_ACC else 'FAIL')
    return (f"k={r['k']:2d} BEAM={r['beam']:3d}: Coverage "
            f"{r['coverage']:.3f} ({r['cov']}/{REPS}) Wilson "
            f"[{wlo:.3f}, {whi:.3f}], generated {r['gen_cov']}/{REPS}; "
            f"STAB Acc {r['ab_stab']:.3f}->{r['aa_stab']:.3f} "
            f"CF {r['cf_stab']:.3f} CI [{r['cf_ci'][0]:.3f}, "
            f"{r['cf_ci'][1]:.3f}] {verdict}, ekviv. izbor "
            f"{r['stab_equiv']}/{REPS}, spurious {r['stab_spur']}/{REPS}; "
            f"MDL CF {r['cf_mdl']:.3f} ekviv. {r['mdl_equiv']}/{REPS}; "
            f"pool sr. {r['pool']:.0f}, evaluacija sr. {r['evals']:.0f}")

def beam_for(rows, threshold):
    for r in rows:
        if r['coverage'] >= threshold:
            return r
    return None

def loglog_slope(points):
    if len(points) < 2:
        return None
    xs = [math.log2(k) for k, b in points]
    ys = [math.log2(b) for k, b in points]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den

def main():
    print(f"Coverage Scaling (S-os, k=mamci), {REPS} ponavljanja "
          f"po (k,beam), stability-env selekcija, FROZEN, "
          f"kriteriji zapisani prije pokretanja")
    all_rows = {}
    for k in KS:
        data = gen_data(k)
        rows = []
        for beam in BASE_BEAMS:
            r = run_condition(k, beam, data)
            rows.append(r)
            print(fmt_row(r), flush=True)
        for beam in EXT_BEAMS:
            if rows[-1]['coverage'] >= 0.90:
                break
            r = run_condition(k, beam, data)
            rows.append(r)
            print(fmt_row(r) + "  [adaptivno prosirenje]",
                  flush=True)
        all_rows[k] = rows
        if k == 4:
            by_beam = {r['beam']: r for r in rows}
            checks = [
                (by_beam[16]['cov'] == 0, 'cov beam16=0'),
                (by_beam[32]['cov'] == 178, 'cov beam32=178'),
                (round(by_beam[16]['cf_mdl'], 3) == 0.073,
                 'MDL CF beam16=0.073'),
                (round(by_beam[32]['cf_mdl'], 3) == 0.700,
                 'MDL CF beam32=0.700'),
                (round(by_beam[16]['cf_stab'], 3) == 0.265,
                 'STAB CF beam16=0.265'),
                (round(by_beam[32]['cf_stab'], 3) == 0.940,
                 'STAB CF beam32=0.940'),
            ]
            failed = [name for ok, name in checks if not ok]
            print("Replikacija k=4: "
                  + ("OK (sve)" if not failed
                     else f"ODSTUPANJE: {failed}"))
            if failed:
                sys.exit(1)
    print("\nSazetak po k:")
    beam80, beam90 = {}, {}
    for k in KS:
        rows = all_rows[k]
        r80, r90 = beam_for(rows, 0.80), beam_for(rows, 0.90)
        beam80[k], beam90[k] = r80, r90
        def desc(r, thr):
            if r is None:
                return (f"beam{thr} >{rows[-1]['beam']} "
                        f"(coverage pri max {rows[-1]['coverage']:.3f}, "
                        f"desno cenzurirano)")
            idx = rows.index(r)
            prev = (f", prethodni beam {rows[idx-1]['beam']} "
                    f"coverage {rows[idx-1]['coverage']:.3f}"
                    if idx > 0 else ", najmanji u mrezi (lijevo "
                    "cenzurirano)")
            return (f"beam{thr}={r['beam']} (coverage "
                    f"{r['coverage']:.3f}{prev}; STAB CF "
                    f"{r['cf_stab']:.3f}, Acc_after {r['aa_stab']:.3f}, "
                    f"evaluacija sr. {r['evals']:.0f})")
        cov_at = {r['beam']: r['coverage'] for r in rows}
        print(f"k={k:2d}: " + desc(r80, 80) + "; " + desc(r90, 90)
              + "; coverage@32/64/128 = "
              + "/".join(f"{cov_at.get(b, float('nan')):.3f}"
                         for b in (32, 64, 128)))
    for name, table in (('beam80', beam80), ('beam90', beam90)):
        pts = [(k, table[k]['beam']) for k in KS if table[k]]
        ratios = []
        for k1, k2 in zip(KS, KS[1:]):
            if table[k1] and table[k2]:
                ratios.append(table[k2]['beam'] / table[k1]['beam'])
        slope = loglog_slope(pts)
        print(f"{name}(k) = " + ", ".join(
            f"k={k}:{' >' + str(all_rows[k][-1]['beam']) if not table[k] else table[k]['beam']}"
            for k in KS)
            + f"; omjeri po udvostrucenju k: "
            + (", ".join(f"{r:.2f}x" for r in ratios) or "-")
            + f"; log-log nagib (necenzurirane tocke) "
            + (f"{slope:.2f}" if slope is not None else "-"))
    pts80 = [(k, beam80[k]['beam']) for k in KS if beam80[k]]
    slope80 = loglog_slope(pts80)
    ratios80 = [beam80[k2]['beam'] / beam80[k1]['beam']
                for k1, k2 in zip(KS, KS[1:])
                if beam80[k1] and beam80[k2]]
    censored = any(beam80[k] is None for k in KS)
    if censored or (slope80 is not None and slope80 > 2.5) \
            or (ratios80 and max(ratios80) > 4):
        verdict = "EKSPLOZIJA (po kriteriju prije pokretanja)"
    elif slope80 is not None and slope80 <= 1.5 \
            and (not ratios80 or max(ratios80) <= 3):
        verdict = "UMJERENO (po kriteriju prije pokretanja)"
    else:
        verdict = "INTERMEDIJARNO (po kriteriju prije pokretanja)"
    print(f"\nPresuda skaliranja beam80: {verdict}; "
          f"desno cenzurirano: {censored}, nagib: "
          f"{slope80 if slope80 is None else round(slope80, 2)}, "
          f"max omjer: {max(ratios80) if ratios80 else '-'}")

if __name__ == '__main__':
    main()
