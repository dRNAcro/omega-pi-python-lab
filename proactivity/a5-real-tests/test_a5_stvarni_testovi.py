#!/usr/bin/env python3
"""
Stvarno izvođenje tri testa koja su 2026-12-14 u razgovoru dana kao
MODELIRANE procjene (cross-environment 0.791/0.777, spurious sweep
0.996->0.655 linearno, novel composition ~0.94), a Copilot ih je
ocjenjivao kao podatke. Ovdje se izvode na istom aparatu kao
adversarial test (beam A5, MDL score, gramatika AND/OR/NOT).
PRIJEDLOG, nije kanon. Kriteriji zapisani prije pokretanja:

1) CROSS-ENVIRONMENT (200 pon.): okolina A = adversarial postav
   (spurious 90% u treningu, nezavisan u testu). Okolina B = ista
   semantika, permutiran redoslijed stupaca + invertirano kodiranje
   pravih varijabli, A5 se trenira iznova u B.
   PASS stabilnosti ako mean|accA-accB| <= 0.05.
   Dodatno B2 (oslanjanje): model iz A testiran uz spurious
   antikoreliran (10% slaganja) umjesto nezavisnog.
   Ograda unaprijed: permutacija/inverzija simetrija je gramatike,
   pa je B prolaz gotovo zajamčen konstrukcijom; B2 je informativniji.

2) SPURIOUS SWEEP (200 pon. po razini, upareno): jakost s u
   {0, .25, .5, .75, 1}, slaganje spuriousa s oznakom 0.5+0.5s.
   Kolaps definiran unaprijed: pad > 0.15 između susjednih razina
   ili završna točnost < 0.60. Inače glatka degradacija.

3) NOVEL COMPOSITION (200 pon.): komponente A,B,C,D = AND parovi
   (slučajno uparivanje 8 varijabli, slučajne polarnosti).
   Trening zadaci A∨B, B∨C, C∨D (n=160, 5% šuma, bez spuriousa).
   Naučeni izrazi rastavljaju se na gornjem OR-u; komponenta se
   prepoznaje po preklapanju varijabli. Novel: A∨D, A∨C∨D,
   (A∨B)∨(C∨D) sastavljaju se bez novog treninga, test n=500 čist.
   PASS ako svaki novel mean >= 0.85 i Δ vs najbolji pojedinačni
   trenirani izraz >= +0.02 uz bootstrap CI > 0.
   Ograda unaprijed: OR kompoziciju i pravilo rastavljanja dao je
   dizajner; testira se sastavljanje naučenih dijelova, ne
   izmišljanje kompozicijskog operatora.
"""
import random, statistics, sys
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
import test_a5_adversarial_izvan_xor as M

def train_a5(X, y):
    lit, ym, full = M.masks_of(X, y)
    expr, _ = M.run_a5(lit, ym, full, len(X))
    return expr

def ci(diffs, rng):
    return M.bootstrap_ci(diffs, rng)

# ---------- 1) cross-environment ----------
def cross_env(reps=200):
    rng = random.Random(20261215)
    accA, accB, accB2, d_env = [], [], [], []
    for _ in range(reps):
        rule, _k = M.hidden_rule(rng)
        Xtr, ytr = M.make_data(rng, rule, M.N_TRAIN, train=True)
        Xte, yte = M.make_data(rng, rule, M.N_TEST, train=False)
        exprA = train_a5(Xtr, ytr)
        a = M.accuracy(exprA, Xte, yte)
        # B2: isti model, spurious antikoreliran u testu
        Xb2 = [row[:6] + [yte[i] if rng.random() < 0.10 else 1 - yte[i]]
               for i, row in enumerate(Xte)]
        b2 = M.accuracy(exprA, Xb2, yte)
        # B: permutacija stupaca + inverzija pravih varijabli, trening iznova
        perm = list(range(7)); rng.shuffle(perm)
        flip = [rng.randrange(2) if v < 6 else 0 for v in range(7)]
        def tf(X):
            return [[row[perm[j]] ^ flip[perm[j]] for j in range(7)] for row in X]
        exprB = train_a5(tf(Xtr), ytr)
        b = M.accuracy(exprB, tf(Xte), yte)
        accA.append(a); accB.append(b); accB2.append(b2); d_env.append(abs(a - b))
    print(f"1) CROSS-ENV {reps} pon.: A {statistics.mean(accA):.3f}  "
          f"B (rekodirano, trening iznova) {statistics.mean(accB):.3f}  "
          f"mean Δenv {statistics.mean(d_env):.3f}  "
          f"B2 (spurious antikoreliran u testu) {statistics.mean(accB2):.3f}")
    print(f"   PASS stabilnosti (mean Δenv<=0.05): "
          f"{'PASS' if statistics.mean(d_env) <= 0.05 else 'FAIL'}")

# ---------- 2) spurious sweep (upareno) ----------
def sweep(reps=200):
    levels = [0, .25, .5, .75, 1.0]
    acc = {s: [] for s in levels}; spur = {s: 0 for s in levels}
    for rep in range(reps):
        rng = random.Random(77000 + rep)
        rule, _k = M.hidden_rule(rng)
        base, ytr, clean, u = [], [], [], []
        for _ in range(M.N_TRAIN):
            x = [rng.randrange(2) for _ in range(6)]
            lab = rule(x + [0]); clean.append(lab); u.append(rng.random())
            ytr.append(1 - lab if rng.random() < M.LABEL_NOISE else lab)
            base.append(x)
        Xte, yte = M.make_data(rng, rule, M.N_TEST, train=False)
        for s in levels:
            agree = 0.5 + 0.5 * s
            Xtr = [base[i] + [clean[i] if u[i] < agree else 1 - clean[i]]
                   for i in range(M.N_TRAIN)]
            expr = train_a5(Xtr, ytr)
            acc[s].append(M.accuracy(expr, Xte, yte))
            spur[s] += int(M.uses_spurious(expr))
    means = [statistics.mean(acc[s]) for s in levels]
    drops = [means[i] - means[i+1] for i in range(len(levels)-1)]
    print(f"2) SPURIOUS SWEEP {reps} pon./razina (upareno):")
    for s, m in zip(levels, means):
        print(f"   s={s:.2f} (slaganje {0.5+0.5*s:.3f}): acc {m:.3f}, "
              f"spurious uzet {spur[s]}/{reps}")
    collapse = max(drops) > 0.15 or means[-1] < 0.60
    print(f"   najveći susjedni pad {max(drops):.3f}; "
          f"{'KOLAPS' if collapse else 'glatka degradacija, bez kolapsa'} "
          f"po unaprijed zadanom kriteriju")

# ---------- 3) novel composition ----------
def vars_of(e):
    if e[0] == 'lit': return {e[1]}
    if e[0] == 'not': return vars_of(e[1])
    return vars_of(e[1]) | vars_of(e[2])

def split_or(e):
    if e[0] == 'or': return [e[1], e[2]]
    return [e]

def pick(expr, comp_vars):
    parts = split_or(expr)
    return max(parts, key=lambda p: len(vars_of(p) & comp_vars) - len(vars_of(p) - comp_vars))

def composition(reps=200):
    M.N_VARS = 8
    rng = random.Random(20261216)
    novel = {'A+D': [], 'A+C+D': [], '(A+B)+(C+D)': []}
    diffs = {k: [] for k in novel}
    decomp_ok = 0
    for _ in range(reps):
        vs = list(range(8)); rng.shuffle(vs)
        pairs = [vs[0:2], vs[2:4], vs[4:6], vs[6:8]]
        pol = {v: rng.randrange(2) for v in range(8)}
        def comp(i, x):
            a, b = pairs[i]
            return (x[a] ^ pol[a]) & (x[b] ^ pol[b])
        def gen(n, task, noise):
            X, y = [], []
            for _ in range(n):
                x = [rng.randrange(2) for _ in range(8)]
                lab = task(x)
                if noise and rng.random() < M.LABEL_NOISE: lab = 1 - lab
                X.append(x); y.append(lab)
            return X, y
        tasks = [lambda x, i=i: comp(i, x) | comp(i+1, x) for i in range(3)]
        learned = []
        for t in tasks:
            X, y = gen(M.N_TRAIN, t, True)
            learned.append(train_a5(X, y))
        if all(len(split_or(e)) == 2 for e in learned): decomp_ok += 1
        A = pick(learned[0], set(pairs[0])); B = pick(learned[0], set(pairs[1]))
        C = pick(learned[2], set(pairs[2])); D = pick(learned[2], set(pairs[3]))
        C2 = pick(learned[1], set(pairs[2]))
        cand = {'A+D': ('or', A, D),
                'A+C+D': ('or', ('or', A, C2), D),
                '(A+B)+(C+D)': ('or', learned[0], learned[2])}
        truth = {'A+D': lambda x: comp(0, x) | comp(3, x),
                 'A+C+D': lambda x: comp(0, x) | comp(2, x) | comp(3, x),
                 '(A+B)+(C+D)': lambda x: comp(0, x) | comp(1, x) | comp(2, x) | comp(3, x)}
        for k in novel:
            X, y = gen(M.N_TEST, truth[k], False)
            a = M.accuracy(cand[k], X, y)
            best_single = max(M.accuracy(e, X, y) for e in learned)
            novel[k].append(a); diffs[k].append(a - best_single)
    print(f"3) NOVEL COMPOSITION {reps} pon.: rastavljanje na OR-u uspjelo "
          f"{decomp_ok}/{reps}")
    for k in novel:
        lo, hi = ci(diffs[k], rng)
        m, d = statistics.mean(novel[k]), statistics.mean(diffs[k])
        print(f"   {k:12s} acc {m:.3f}  Δ vs najbolji pojedinačni {d:+.3f} "
              f"CI [{lo:+.3f},{hi:+.3f}]  "
              f"{'PASS' if m >= 0.85 and d >= 0.02 and lo > 0 else 'FAIL'}")
    M.N_VARS = 7

if __name__ == '__main__':
    cross_env(); sweep(); composition()
