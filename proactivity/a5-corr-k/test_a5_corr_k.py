#!/usr/bin/env python3
"""
CORR*(k) funkcija (A5 stability) - STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Nastavak finog CORR sweepta 6-8: k=8 produzetak
8-10 i k=12 kao medjutocka, da se dobije CORR*(k).

PREREGISTRACIJA (zapisana u kodu PRIJE pokretanja):
  Isti aparat kao fini CORR sweep: S-os, Y=A XOR C, mamci
  90% trening / 10% nakon flipa, n_train=160, 5% sum,
  n_test=500, ROUNDS=3, MDL score, R1 pretraga, dedup slot
  po maski rangiran po (MDL, stability-env, dolazak), m=1,
  bocni kanal nad arhivom, zavrsna selekcija min
  stability-env. Druga okolina n=80, mamci agree 60%, sum
  oznaka 5%, simetricna korupcija uzrocnih znacajki (svaka
  okrenuta s vjerojatnoscu p, oznaka iz pravih vrijednosti),
  CRN seed 20261226, ista arhiva za sve razine (uparena
  usporedba), 200 ponavljanja po k.
  k=8 BEAM=128 (kao prije), k=12 BEAM=256 (geometrijska
  interpolacija izmedju 128 za k=8 i 512 za k=16).
  OGRADA UNAPRIJED: beam je konfounder u CORR*(k), pa je
  funkcija operativna za ovaj beam raspored, ne cisti
  ucinak k.
  Razine za oba k: CORR 6.00 do 10.00 korak 0.25 (17
  razina) + B60 sidro. k=12 dobiva cijelu krivulju, k=8
  replikacije i produzetak istom rezolucijom.
  Replikacijska sidra k=8 moraju biti tocna (coverage/CF
  3 decimale): B60 196/0.990, CORR6.00 196/0.975,
  CORR8.00 192/0.878, CORR10.00 184/0.728. Odstupanje =
  greska aparata, test staje i ne tumace se nove razine.
  Za k=12 nema ranijeg sidra (novi k): valjanost aparata
  unaprijed = B60 CF>=0.95; ako padne, to je neuspjeh
  usporedivosti, ne nalaz o CORR*.
  PASS po (k, razina): CF>=0.80 i Acc_after>=0.85 na
  sredinama. CORR* interpolacije (linearne, prvi prijelaz
  prema dolje): Acc85 (Acc_after kroz 0.85), CF80 (CF kroz
  0.80), eq50 (udio ekvivalentnih izbora kroz 0.50),
  PASS50 (stopa PASS po ponavljanju kroz 0.50), po k.
  Poznata usporedba k=16 (fini sweep): Acc85 ~6.26,
  CF80 ~6.97, eq50 >8.
  HIPOTEZA zapisana prije: CORR*(k) monotono pada s k,
  tj. CORR*_Acc85 i CORR*_CF80 za k=12 leze strogo izmedju
  k=16 vrijednosti (6.26 / 6.97) i k=8 vrijednosti iz ovog
  produzetka. Ako nije, to je pad hipoteze, izvijesti
  neuljepsano. (eq50/PASS50 deskriptivno.)
  Oblik: max pad susjednih razina (korak 0.25) po k s
  uparenim bootstrap CI; SD/PASS-po-ponavljanju/coverage
  kao u finom sweepu; bootstrap 95% CI za CF, Wilson za
  coverage i PASS stopu. Ne proglasavaj prolaz iz gole
  sredine bez CI i ograde.
  Ograde: okolinu/razine/gramatiku dao dizajner, korupcija
  simetricna, beam konfounder za k=12, CORR* ovisi o
  kriteriju, prijedlog nije kanon, stvarno izvedeno 200
  ponavljanja (ne modelirano).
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
                                      masks_of)
from test_a5_retention_ablation import search_r1, eval_pick, SIZE_PENALTY

REPS = 200
BEAMS = {8: 128, 12: 256}
PASS_CF, PASS_ACC = 0.80, 0.85
LEVELS = [6.0 + 0.25 * i for i in range(17)]  # 6.00..10.00
def vname(p):
    return f'CORR{p:.2f}'
VARIANTS = ['B60'] + [vname(p) for p in LEVELS]
# replikacije: (coverage, CF na 3 decimale) po k
REPLICATION = {
    8: {'B60': (196, 0.990), 'CORR6.00': (196, 0.975),
        'CORR8.00': (192, 0.878), 'CORR10.00': (184, 0.728)},
}
KNOWN_K16 = {'Acc85': 6.26, 'CF80': 6.97}  # fini sweep, za hipotezu
K12_B60_MIN_CF = 0.95

def gen_env_variants(k):
    """Bazni izvucaji po ponavljanju; varijante dijele
    common random numbers. Vraca listu dict varijanta ->
    (lit, ym, full, n)."""
    rng = random.Random(20261226)
    spur = list(range(2, 2 + k))
    out = []
    for _ in range(REPS):
        base = []
        for _ in range(80):
            a, c = rng.randrange(2), rng.randrange(2)
            lab = a ^ c
            u_spur = [rng.random() for _ in spur]
            u_noise = rng.random()
            u_flip = [rng.random(), rng.random()]
            base.append((a, c, lab, u_spur, u_noise, u_flip))
        def build(n, agree, noise, flip=0.0):
            X, y = [], []
            for a, c, lab, u_spur, u_noise, u_flip in base[:n]:
                x = [a, c] + [0] * k
                if flip:
                    if u_flip[0] < flip:
                        x[0] = 1 - x[0]
                    if u_flip[1] < flip:
                        x[1] = 1 - x[1]
                for idx, j in enumerate(spur):
                    x[j] = lab if u_spur[idx] < agree else 1 - lab
                yy = 1 - lab if u_noise < noise else lab
                X.append(x); y.append(yy)
            lit, ym, full = masks_of(X, y, 2 + k)
            return (lit, ym, full, n)
        out.append({vname(p): build(80, 0.60, M.LABEL_NOISE,
                                       flip=p / 100)
                    for p in LEVELS})
    return out

def run_rep(args):
    k, beam, d, envs = args
    spur = set(range(2, 2 + k))
    pool, archive, whitelist, generated, retained_r1, \
        first_hit, evaluated = search_r1(d, k, beam)
    clean = d['clean']
    # min-tie grupe svih maski, jednom za sve varijante
    state = {}  # mask -> [min_sz, {e: seq}]
    for seq, (mask, e, sz, err_a) in enumerate(archive):
        st = state.get(mask)
        if st is None:
            state[mask] = [sz, {e: seq}]
        elif sz < st[0]:
            st[0] = sz
            st[1] = {e: seq}
        elif sz == st[0] and e not in st[1]:
            st[1][e] = seq
    # maske sortirane po donjoj ogradi zavrsnog scorea
    masks_sorted = sorted(
        ((mask, sz, (mask ^ d['ym']).bit_count() / M.N_TRAIN, mp)
         for mask, (sz, mp) in state.items()),
        key=lambda t: t[2] / 2 + SIZE_PENALTY * t[1])
    env_all = dict(envs)
    lit_b, ym_b, full_b = d['envb']
    env_all['B60'] = (lit_b, ym_b, full_b, 80)
    res = {'generated': generated, 'evaluated': evaluated}
    for var in VARIANTS:
        lit_e, ym_e, full_e, n_e = env_all[var]
        memo = {}
        stab_cache = {}
        actual = [0]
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
        def stab(e, err_a, sz):
            s = stab_cache.get(id(e))
            if s is None:
                err_e = (mask_e(e) ^ ym_e).bit_count() / n_e
                s = (err_a + err_e) / 2 + SIZE_PENALTY * sz
                stab_cache[id(e)] = s
                actual[0] += 1
            return s
        # cista maska: rangiranje tie grupe po stability
        rank_equiv = None
        coverage = False
        best_s, best_seq, best_e = None, None, None
        if clean in state:
            csz, cmap = state[clean]
            cerr = (clean ^ d['ym']).bit_count() / M.N_TRAIN
            scored = sorted(
                ((stab(e, cerr, csz), seq, e)
                 for e, seq in cmap.items()),
                key=lambda t: (t[0], t[1]))
            best_s, best_seq, best_e = scored[0]
            coverage = bool(is_equiv(best_e))
            for i, (s, seq, e) in enumerate(scored):
                if is_equiv(e):
                    rank_equiv = i + 1
                    break
        # tocna zavrsna selekcija: maske po donjoj ogradi,
        # prekid kad ograda prelazi najbolji score
        for mask, sz, err_a, mp in masks_sorted:
            if mask == clean:
                continue
            if best_s is not None and \
                    err_a / 2 + SIZE_PENALTY * sz > best_s:
                break
            for e, seq in mp.items():
                s = stab(e, err_a, sz)
                if best_s is None or s < best_s or \
                        (s == best_s and seq < best_seq):
                    best_s, best_seq, best_e = s, seq, e
        ab, aa, cf = eval_pick(best_e, d)
        res[var] = {
            'coverage': coverage, 'rank_equiv': rank_equiv,
            'ab': ab, 'aa': aa, 'cf': cf,
            'equiv_pick': bool(is_equiv(best_e)),
            'spur_pick': bool(vars_of(best_e) & spur),
            'actual_evals': actual[0],
        }
    return res


def quantile(sorted_vals, q):
    if not sorted_vals:
        return float('nan')
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos); hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)

def summarize(k, beam, reps):
    gen = sum(r['generated'] for r in reps)
    print(f"\nk={k} BEAM={beam}: generated {gen}/{REPS}; "
          f"evaluacija pretrage sr. "
          f"{statistics.mean(r['evaluated'] for r in reps):.0f}")
    out = {}
    for var in VARIANTS:
        cov = sum(r[var]['coverage'] for r in reps)
        cfs = [r[var]['cf'] for r in reps]
        aas = [r[var]['aa'] for r in reps]
        cf_m = statistics.mean(cfs)
        cf_sd = statistics.pstdev(cfs)
        cf_var = statistics.pvariance(cfs)
        scfs = sorted(cfs)
        iqr = quantile(scfs, 0.75) - quantile(scfs, 0.25)
        aa_m = statistics.mean(aas)
        ab_m = statistics.mean(r[var]['ab'] for r in reps)
        lo, hi = M.bootstrap_ci(cfs, random.Random(999))
        wlo, whi = wilson(cov, REPS)
        pass_rep = sum(1 for cf, aa in zip(cfs, aas)
                       if cf >= PASS_CF and aa >= PASS_ACC)
        plo, phi = wilson(pass_rep, REPS)
        ranks = sorted(r[var]['rank_equiv'] for r in reps
                       if r[var]['rank_equiv'] is not None)
        med = ranks[len(ranks) // 2] if ranks else None
        verdict = ('PASS' if cf_m >= PASS_CF and aa_m >= PASS_ACC
                   else 'FAIL')
        eq = sum(r[var]['equiv_pick'] for r in reps)
        print(f"  {var:9s}: coverage {cov}/{REPS}={cov/REPS:.3f} "
              f"Wilson [{wlo:.3f}, {whi:.3f}]; survival "
              f"{cov}/{gen}={cov/gen if gen else 0:.3f}; "
              f"rang medijan {med}; Acc {ab_m:.3f}->{aa_m:.3f} "
              f"CF {cf_m:.3f} CI [{lo:.3f}, {hi:.3f}] {verdict}; "
              f"SD {cf_sd:.3f} var {cf_var:.4f} IQR {iqr:.3f}; "
              f"PASS/pon {pass_rep}/{REPS}={pass_rep/REPS:.3f} "
              f"Wilson [{plo:.3f}, {phi:.3f}]; "
              f"ekviv. {eq}/{REPS}, "
              f"spurious {sum(r[var]['spur_pick'] for r in reps)}/{REPS}; "
              f"evaluacija sr. "
              f"{statistics.mean(r[var]['actual_evals'] for r in reps):.0f}")
        out[var] = {'cf': cf_m, 'aa': aa_m, 'verdict': verdict,
                    'cov': cov, 'gen': gen, 'cfs': cfs,
                    'sd': cf_sd, 'var': cf_var, 'iqr': iqr,
                    'pass_rep': pass_rep, 'eq': eq}
    return out

def crossing(levels, vals, thresh):
    """Linearna interpolacija prvog pada kroz thresh."""
    if vals[0] < thresh:
        return f"<{levels[0]:.2f} (vec ispod na pocetku)"
    for i in range(len(levels) - 1):
        if vals[i] >= thresh and vals[i + 1] < thresh:
            if vals[i] == vals[i + 1]:
                return f"{levels[i]:.2f}"
            frac = (vals[i] - thresh) / (vals[i] - vals[i + 1])
            return f"{levels[i] + frac * (levels[i+1]-levels[i]):.2f}"
    return f">{levels[-1]:.2f} (nema prijelaza u rasponu)"

def crossing_num(levels, vals, thresh):
    """Numeric first downward crossing; None if outside range
    (with direction in crossing() string)."""
    if vals[0] < thresh:
        return None
    for i in range(len(levels) - 1):
        if vals[i] >= thresh and vals[i + 1] < thresh:
            if vals[i] == vals[i + 1]:
                return levels[i]
            frac = (vals[i] - thresh) / (vals[i] - vals[i + 1])
            return levels[i] + frac * (levels[i + 1] - levels[i])
    return None

def main():
    quick = '--quick' in sys.argv
    print(f"CORR*(k) sweep 6-10 korak 0.25 k=8/12 (A5 stability), {REPS} "
          f"ponavljanja po k, kriteriji zapisani prije pokretanja"
          + (" [QUICK: 2 ponavljanja]" if quick else ""))
    results = {}
    for k in (8, 12):
        beam = BEAMS[k]
        data = gen_data(k)
        envs = gen_env_variants(k)
        if quick:
            data, envs = data[:2], envs[:2]
        args = [(k, beam, d, e) for d, e in zip(data, envs)]
        with Pool(4) as p:
            reps = p.map(run_rep, args)
        if quick:
            for r in reps:
                print(k, 'gen', r['generated'],
                      {v: (r[v]['coverage'], round(r[v]['cf'], 3),
                           r[v]['rank_equiv']) for v in VARIANTS})
            continue
        results[k] = summarize(k, beam, reps)
        if k == 12:
            b60 = results[k]['B60']['cf']
            print(f"  Valjanost k=12 (novi k, nema sidra): B60 CF "
                  f"{b60:.3f} >= {K12_B60_MIN_CF} -> "
                  + ("OK" if b60 >= K12_B60_MIN_CF else
                     "NEUSPIJEH USPOREDIVOSTI (ne nalaz o CORR*)"))
        for var, (exp_cov, exp_cf) in REPLICATION.get(k, {}).items():
            got = results[k][var]
            ok = (got['cov'] == exp_cov
                  and round(got['cf'], 3) == exp_cf)
            print(f"  Replikacija {var} k={k}: coverage "
                  f"{got['cov']} (ocekivano {exp_cov}), CF "
                  f"{got['cf']:.3f} (ocekivano {exp_cf}) -> "
                  + ("OK" if ok else "ODSTUPANJE"))
            if not ok:
                sys.exit(1)
    if quick:
        return
    print("\nPresuda po kriteriju prije pokretanja:")
    for var in VARIANTS:
        print(f"{var}: " + "; ".join(
            f"k={k} {results[k][var]['verdict']} "
            f"CF {results[k][var]['cf']:.3f} Acc_after {results[k][var]['aa']:.3f} "
            f"SD {results[k][var]['sd']:.3f} "
            f"PASS/pon {results[k][var]['pass_rep']}/{REPS} survival "
            f"{results[k][var]['cov']}/{results[k][var]['gen']}"
            for k in (8, 12)))
    print("\nCORR*(k), oblik i pragovi (CORR6.00..CORR10.00, korak 0.25):")
    stars = {}
    for k in (8, 12):
        cfs = [results[k][vname(p)]['cf'] for p in LEVELS]
        aas = [results[k][vname(p)]['aa'] for p in LEVELS]
        sds = [results[k][vname(p)]['sd'] for p in LEVELS]
        covs = [results[k][vname(p)]['cov'] / REPS for p in LEVELS]
        eqs = [results[k][vname(p)]['eq'] / REPS for p in LEVELS]
        passr = [results[k][vname(p)]['pass_rep'] / REPS for p in LEVELS]
        verdicts = [results[k][vname(p)]['verdict'] for p in LEVELS]
        drops = [cfs[i] - cfs[i + 1] for i in range(len(LEVELS) - 1)]
        first_fail = next((LEVELS[i] for i, v in enumerate(verdicts)
                           if v == 'FAIL'), None)
        robust = [LEVELS[i] for i, v in enumerate(verdicts)
                  if v == 'PASS']
        stars[k] = {
            'Acc85': crossing_num(LEVELS, aas, 0.85),
            'CF80': crossing_num(LEVELS, cfs, 0.80),
            'eq50': crossing_num(LEVELS, eqs, 0.50),
            'PASS50': crossing_num(LEVELS, passr, 0.50),
        }
        print(f"k={k}: CF " + " -> ".join(f"{c:.3f}" for c in cfs))
        print(f"  Acc_after " + " -> ".join(f"{c:.3f}" for c in aas))
        print(f"  SD " + " -> ".join(f"{c:.3f}" for c in sds))
        print(f"  PASS/pon " + " -> ".join(f"{c:.3f}" for c in passr)
              + f"; ekviv.udio " + " -> ".join(f"{c:.3f}" for c in eqs)
              + f"; coverage " + " -> ".join(f"{c:.3f}" for c in covs))
        print(f"  verdicti {verdicts}; prvi FAIL "
              f"{('CORR%.2f' % first_fail) if first_fail is not None else 'nema u rasponu'}; "
              f"najvisa PASS razina "
              f"{('CORR%.2f' % max(robust)) if robust else 'nema'}")
        print(f"  CORR*_Acc85={crossing(LEVELS, aas, 0.85)}; "
              f"CORR*_CF80={crossing(LEVELS, cfs, 0.80)}; "
              f"CORR*_eq50={crossing(LEVELS, eqs, 0.50)}; "
              f"CORR*_PASS50={crossing(LEVELS, passr, 0.50)}")
        imax = max(range(len(drops)), key=lambda i: drops[i])
        a = results[k][vname(LEVELS[imax])]['cfs']
        b = results[k][vname(LEVELS[imax + 1])]['cfs']
        diffs = [x - y for x, y in zip(a, b)]
        lo, hi = M.bootstrap_ci(diffs, random.Random(999))
        print(f"  padovi susjednih razina CF: "
              + ", ".join(f"{LEVELS[i]:.2f}->{LEVELS[i+1]:.2f} {d:+.3f}"
                          for i, d in enumerate(drops)))
        print(f"  max pad {drops[imax]:+.3f} na CORR{LEVELS[imax]:.2f}"
              f"->CORR{LEVELS[imax+1]:.2f}, upareni bootstrap 95% CI "
              f"[{lo:+.3f}, {hi:+.3f}]")
        for i in range(len(LEVELS) - 1):
            a = results[k][vname(LEVELS[i])]['cfs']
            b = results[k][vname(LEVELS[i + 1])]['cfs']
            diffs = [x - y for x, y in zip(a, b)]
            lo, hi = M.bootstrap_ci(diffs, random.Random(999))
            print(f"    pad CORR{LEVELS[i]:.2f}->CORR{LEVELS[i+1]:.2f} "
                  f"{statistics.mean(diffs):+.3f} "
                  f"upareni CI [{lo:+.3f}, {hi:+.3f}]")
    robust_both = [p for p in LEVELS
                   if all(results[k][vname(p)]['verdict'] == 'PASS'
                          for k in (8, 12))]
    print(f"\nNajvisa razina PASS na oba k (8 i 12): "
          f"{('CORR%.2f' % max(robust_both)) if robust_both else 'nema'}")
    print(f"Poznati k=16 (fini sweep): Acc85 ~{KNOWN_K16['Acc85']:.2f}, "
          f"CF80 ~{KNOWN_K16['CF80']:.2f}, eq50 >8")
    k12_valid = results[12]['B60']['cf'] >= K12_B60_MIN_CF
    print(f"Valjanost k=12 B60 CF {results[12]['B60']['cf']:.3f} "
          f">= {K12_B60_MIN_CF}: {'DA' if k12_valid else 'NE - neuspjeh usporedivosti'}")
    mono = {}
    for crit in ('Acc85', 'CF80'):
        v8, v12, v16 = stars[8][crit], stars[12][crit], KNOWN_K16[crit]
        if v8 is None or v12 is None:
            mono[crit] = None
            print(f"Hipoteza monotonosti {crit}: k=8={v8} k=12={v12} "
                  f"k=16~{v16:.2f} -> nije brojcano odlucivo u rasponu "
                  f"(prijelaz izvan 6-10), ne proglasava se prolaz")
        else:
            mono[crit] = (v16 < v12 < v8)
            print(f"Hipoteza monotonosti {crit}: k=16 ~{v16:.2f} < "
                  f"k=12 {v12:.2f} < k=8 {v8:.2f} -> "
                  + ("DA" if mono[crit] else "NE"))
    if not k12_valid:
        print("PRESUDA: neuspjeh usporedivosti k=12 (B60), "
              "hipoteza se ne ocjenjuje kao nalaz o CORR*.")
    elif all(v is True for v in mono.values()):
        print("Hipoteza monotonosti CORR*(k) PODRZANA po kriteriju "
              "(Acc85 i CF80, uz beam konfounder ogradu).")
    elif any(v is False for v in mono.values()):
        print("Hipoteza monotonosti CORR*(k) NIJE PODRZANA po kriteriju.")
    else:
        print("Hipoteza monotonosti CORR*(k) NIJE ODLUCIVA u rasponu "
              "6-10 po kriteriju (prijelaz izvan raspona).")

if __name__ == '__main__':
    main()
