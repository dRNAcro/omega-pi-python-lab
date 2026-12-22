#!/usr/bin/env python3
"""
Beam sweep pri fiksnom k (A5 stability) - STVARNO, PRIJEDLOG,
nije kanon. 2026-12-15.

Motivacija: CF(K) test (a5-cf-k) mijesao je k (broj mamaca)
i BEAM (sirina pretrage) kao konfondere; Copilotovo pitanje
o optimalnoj SIRINI pretrage nije testirano u cistom obliku.
Ovaj test drzi k=8 fiksnim i sweepa BEAM.

OPERACIONALIZACIJA (zapisana prije punog pokretanja):
  Identican aparat kao CF(K) / 2D karta W x CORR: uvoz
  run_rep i gen_env_variants iz test_a5_cf_k (S-os,
  Y=A XOR C, mamci 90% trening / 10% nakon flipa,
  n_train=160, 5% suma, n_test=500, ROUNDS=3, MDL, R1
  pretraga, dedup slot po maski (MDL, stability-env,
  dolazak), m=1, bocni kanal, zavrsna selekcija min
  stability-env; druga okolina n=80, sum 5%, CRN seed
  20261226).
  Primarna grana: k=8 fiksno, BEAM u {32,64,128,256,512},
  200 ponavljanja po beamu. Isti trening podaci
  (gen_data(8)) i iste varijante okoline za SVE beamove,
  po indeksu ponavljanja: usporedba medu beamovima je
  UPARENA (paired bootstrap razlike po ponavljanju).
  Tocke: B60 (60,0) sidro, W65C4 (65,4), W70C3 (70,3)
  blizu granice, W70C6 (70,6) iza granice. Aparat usput
  racuna i W75C6 (75,6) bez dodatne pretrage; prijavljuje
  se kao sekundarna/dijagnosticka, izvan primarne presude.

KRITERIJI ZAPISANI PRIJE POKRETANJA (po tocki, primarne
tocke W65C4/W70C3/W70C6; B60 i W75C6 opisno):
  Replikacija beam128 iz 2D karte/CF(K), tocna (coverage,
  CF 3 decimale): B60 196/0.990, W65C4 195/0.954,
  W70C3 194/0.877, W70C6 171/0.548, W75C6 129/0.242.
  Odstupanje = test staje prije beam256/512, bez tumacenja.
  PASS po (beam,tocka): CF>=0.80 i Acc_after>=0.85.
  Unutarnji optimum beama postoji na tocki ako neki
  unutarnji beam (64/128/256) nadmasuje OBA susjeda za
  >0.02 CF (srednji CF).
  "Sirina pomaze" na tocki ako CF(512)-CF(32) >= +0.10
  uz upareni bootstrap 95% CI razlike iznad 0.
  "Sirina steti" ako CF(512)-CF(32) <= -0.10 uz CI ispod 0.
  Inace: plato / bez ucinka (po ovom kriteriju).
  Uz to: generated/coverage/survival/ekviv./spurious po
  (beam,tocka), bootstrap CI za CF, evaluacije pretrage
  po ponavljanju (cijena sirine), argmax beam*.
Ograda unaprijed: tocke/okolinu dao dizajner, korupcija
simetricna, epsilon netestiran; jedan k (8) u primarnoj
grani, zakljucci o sirini vrijede za taj k i aparat.

SEKUNDARNA GRANA (--k16, samo ako je jeftina; odluka po
pilotu cijene, kriteriji isti, opisna presuda):
  k=16, BEAM u {128,256,512,1024}, primarna tocka W70C3,
  replikacija beam512: coverage 165, CF 0.618 (2D karta).
  Upareno medu beamovima kao gore.
"""
import random, statistics, sys, time
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-k')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
import test_a5_cf_k as K
import test_a5_adversarial_izvan_xor as M
from test_a5_coverage_scaling import gen_data, wilson

REPS = 200
BEAMS_K8 = [32, 64, 128, 256, 512]
BEAMS_K16 = [128, 256, 512, 1024]
PRIMARY = ['W65C4', 'W70C3', 'W70C6']
VARIANTS = K.VARIANTS  # B60, W65C4, W70C3, W70C6, W75C6
PASS_CF, PASS_ACC = 0.80, 0.85
REPLICATION = {
    (8, 128): {'B60': (196, 0.990), 'W65C4': (195, 0.954),
               'W70C3': (194, 0.877), 'W70C6': (171, 0.548),
               'W75C6': (129, 0.242)},
    (16, 512): {'W70C3': (165, 0.618)},
}

def paired_ci(a, b, seed=999, nboot=2000):
    """Upareni bootstrap CI za mean(a)-mean(b), isti reps."""
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    boots = []
    for _ in range(nboot):
        boots.append(statistics.mean(rng.choice(diffs)
                                     for _ in diffs))
    boots.sort()
    return boots[int(0.025 * nboot)], boots[int(0.975 * nboot) - 1]

def run_branch(k, beams, quick=False):
    data = gen_data(k)
    envs = K.gen_env_variants(k)
    if quick:
        data, envs = data[:2], envs[:2]
    results = {}
    for beam in beams:
        t0 = time.time()
        args = [(k, beam, d, e) for d, e in zip(data, envs)]
        with Pool(4) as p:
            reps = p.map(K.run_rep, args)
        dt = time.time() - t0
        if quick:
            for r in reps:
                print(f"k={k} beam={beam} gen {r['generated']} "
                      f"eval {r['evaluated']}", 
                      {v: (r[v]['coverage'], round(r[v]['cf'], 3))
                       for v in VARIANTS})
            print(f"  [quick] k={k} beam={beam}: {dt:.1f}s "
                  f"za {len(reps)} ponavljanja")
            continue
        gen = sum(r['generated'] for r in reps)
        eval_m = statistics.mean(r['evaluated'] for r in reps)
        print(f"\nk={k} BEAM={beam}: generated {gen}/{REPS}; "
              f"evaluacija pretrage sr. {eval_m:.0f}/pon.; "
              f"vrijeme {dt:.0f}s")
        results[beam] = {'gen': gen, 'eval': eval_m, 'dt': dt}
        for var in VARIANTS:
            cov = sum(r[var]['coverage'] for r in reps)
            cfs = [r[var]['cf'] for r in reps]
            cf_m = statistics.mean(cfs)
            aa_m = statistics.mean(r[var]['aa'] for r in reps)
            ab_m = statistics.mean(r[var]['ab'] for r in reps)
            lo, hi = M.bootstrap_ci(cfs, random.Random(999))
            wlo, whi = wilson(cov, REPS)
            verdict = ('PASS' if cf_m >= PASS_CF
                       and aa_m >= PASS_ACC else 'FAIL')
            print(f"  {var:8s}: coverage {cov}/{REPS}="
                  f"{cov/REPS:.3f} Wilson [{wlo:.3f}, {whi:.3f}]; "
                  f"survival {cov}/{gen}="
                  f"{cov/gen if gen else 0:.3f}; "
                  f"Acc {ab_m:.3f}->{aa_m:.3f} CF {cf_m:.3f} "
                  f"CI [{lo:.3f}, {hi:.3f}] {verdict}; ekviv. "
                  f"{sum(r[var]['equiv_pick'] for r in reps)}/"
                  f"{REPS}, spurious "
                  f"{sum(r[var]['spur_pick'] for r in reps)}/"
                  f"{REPS}")
            results[beam][var] = {'cf': cf_m, 'aa': aa_m,
                                  'verdict': verdict, 'cov': cov,
                                  'cfs': cfs}
        for var, (exp_cov, exp_cf) in \
                REPLICATION.get((k, beam), {}).items():
            got = results[beam][var]
            ok = (got['cov'] == exp_cov
                  and round(got['cf'], 3) == exp_cf)
            print(f"  Replikacija {var} k={k} beam={beam}: "
                  f"coverage {got['cov']} (ocekivano {exp_cov}), "
                  f"CF {got['cf']:.3f} (ocekivano {exp_cf}) -> "
                  + ("OK" if ok else "ODSTUPANJE - STAJEM"))
            if not ok:
                sys.exit(1)
    return results

def verdicts(k, beams, results, primary):
    print(f"\n=== k={k}: CF(beam) po tocki (P=PASS) ===")
    print("tocka\\beam " + " ".join(f"{b:>12d}" for b in beams))
    for var in VARIANTS:
        row = []
        for b in beams:
            r = results[b][var]
            mark = 'P' if r['verdict'] == 'PASS' else '.'
            row.append(f"{r['cf']:.3f}{mark:>2s}     ")
        print(f"{var:10s}" + " ".join(row))
    print(f"\n=== k={k}: coverage(beam) po tocki ===")
    for var in VARIANTS:
        print(f"{var:10s}" + " ".join(
            f"{results[b][var]['cov']:>12d}" for b in beams))
    print(f"\n=== k={k}: cijena sirine ===")
    for b in beams:
        print(f"  beam {b:5d}: generated {results[b]['gen']}/"
              f"{REPS}, evaluacija/pon. "
              f"{results[b]['eval']:.0f}, vrijeme "
              f"{results[b]['dt']:.0f}s")
    print(f"\nPresuda po kriteriju prije pokretanja (k={k}):")
    for var in VARIANTS:
        cfs = [results[b][var]['cf'] for b in beams]
        bstar = beams[max(range(len(beams)),
                          key=lambda i: cfs[i])]
        interior = [beams[i] for i in range(1, len(beams) - 1)
                    if cfs[i] - cfs[i - 1] > 0.02
                    and cfs[i] - cfs[i + 1] > 0.02]
        d = cfs[-1] - cfs[0]
        dlo, dhi = paired_ci(results[beams[-1]][var]['cfs'],
                             results[beams[0]][var]['cfs'])
        if d >= 0.10 and dlo > 0:
            eff = "SIRINA POMAZE"
        elif d <= -0.10 and dhi < 0:
            eff = "SIRINA STETI"
        else:
            eff = "PLATO/BEZ UCINKA"
        tag = "primarna" if var in primary else "opisno"
        print(f"  {var} ({tag}): CF(beam) " +
              "/".join(f"{c:.3f}" for c in cfs) +
              f"; beam*={bstar}; unutarnji optimum: "
              f"{interior if interior else 'nema'}; "
              f"CF({beams[-1]})-CF({beams[0]}) {d:+.3f} "
              f"upareni CI [{dlo:+.3f}, {dhi:+.3f}]; {eff}")

def main():
    quick = '--quick' in sys.argv
    k16 = '--k16' in sys.argv
    print("Beam sweep pri fiksnom k (A5 stability), "
          f"{REPS} ponavljanja po beamu, kriteriji zapisani "
          "prije pokretanja" +
          (" [QUICK: 2 ponavljanja]" if quick else "") +
          (" [sekundarna grana k=16]" if k16 else ""))
    if k16:
        beams = BEAMS_K16
        if '--beams' in sys.argv:
            beams = [int(x) for x in
                     sys.argv[sys.argv.index('--beams') + 1]
                     .split(',')]
        res = run_branch(16, beams, quick)
        if not quick:
            verdicts(16, beams, res, ['W70C3'])
    else:
        beams = BEAMS_K8
        if '--beams' in sys.argv:
            beams = [int(x) for x in
                     sys.argv[sys.argv.index('--beams') + 1]
                     .split(',')]
        res = run_branch(8, beams, quick)
        if not quick:
            verdicts(8, beams, res, PRIMARY)

if __name__ == '__main__':
    main()
