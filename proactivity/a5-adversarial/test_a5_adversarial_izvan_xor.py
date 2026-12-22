#!/usr/bin/env python3
"""
A5 adversarial test izvan XOR obitelji — PRIJEDLOG, nije kanon.
Pripremljeno 2026-12-14 nakon Copilotova prijedloga (skaliranje / adversarial /
izvan XOR) i Danijelova odobrenja A5 potvrđen na G1-G4 (AR77).

Pitanje: preživljava li A5 (error-guided generacija novih reprezentacija)
kad (a) skriveno pravilo nije XOR ni parnost, (b) gramatika nema XOR
operator ni count primitiv, (c) trening ima 5% šuma u oznakama i
(d) postoji lažna korelacija: spurious značajka prati oznaku 90% u
treningu, a u testu je nezavisna (shortcut zamka).

Skrivena pravila (slučajan izbor šablone i varijabli po ponavljanju):
  MAJ3, EXACT2of4, ATLEAST3of4, (a&b)|(c&d), (a|b)&~c&d, (a&~b)|(~c&d)
Varijable: 6 pravih + 1 spurious. Trening n=160, test n=500 (čiste oznake).

Grane, isti budžet evaluacija i isti MDL score (train_err + 0.008*veličina):
  baseline : najbolji literal (bez generacije)
  A5       : beam search, kompozicija kandidata s AND/OR/NOT, vođen pogreškom
  random   : slučajna stabla iste gramatike, jednak broj evaluacija
  oracle   : pravo pravilo

Kriterij zapisan PRIJE pokretanja (isti kao A5-GEN):
  PASS ako A5 - max(baseline, random) >= +0.02 i bootstrap 95% CI > 0.
  Inače FAIL za ovu adversarial realizaciju.

Ograda unaprijed: gramatiku (AND/OR/NOT nad literalima) i šablone pravila
dao je dizajner. Test može srušiti tvrdnju "A5 radi i pod šumom i zamkom",
ali prolaz ne dokazuje izmišljanje primitiva izvan zadane gramatike.
"""
import random
import statistics

SEED = 20261214
REPS = 200
N_TRAIN, N_TEST = 160, 500
N_VARS = 7          # 6 pravih + spurious (indeks 6)
SPURIOUS = 6
LABEL_NOISE = 0.05
SPURIOUS_AGREE = 0.90
BEAM = 16
ROUNDS = 3
SIZE_PENALTY = 0.008

# izraz: ('lit', var, neg) | ('not', e) | ('and', e1, e2) | ('or', e1, e2)
def size(e):
    if e[0] == 'lit':
        return 1
    if e[0] == 'not':
        return 1 + size(e[1])
    return 1 + size(e[1]) + size(e[2])

def eval_mask(e, lit_masks, full):
    if e[0] == 'lit':
        m = lit_masks[e[1]]
        return (~m) & full if e[2] else m
    if e[0] == 'not':
        return (~eval_mask(e[1], lit_masks, full)) & full
    a = eval_mask(e[1], lit_masks, full)
    b = eval_mask(e[2], lit_masks, full)
    return a & b if e[0] == 'and' else a | b

def eval_rows(e, X):
    if e[0] == 'lit':
        return [1 - row[e[1]] if e[2] else row[e[1]] for row in X]
    if e[0] == 'not':
        return [1 - v for v in eval_rows(e[1], X)]
    a, b = eval_rows(e[1], X), eval_rows(e[2], X)
    if e[0] == 'and':
        return [x & y for x, y in zip(a, b)]
    return [x | y for x, y in zip(a, b)]

def hidden_rule(rng):
    vs = rng.sample(range(6), 4)
    a, b, c, d = vs
    kind = rng.randrange(6)
    def rule(x):
        va, vb, vc, vd = x[a], x[b], x[c], x[d]
        if kind == 0:   # MAJ3
            return int(va + vb + vc >= 2)
        if kind == 1:   # EXACT2of4
            return int(va + vb + vc + vd == 2)
        if kind == 2:   # ATLEAST3of4
            return int(va + vb + vc + vd >= 3)
        if kind == 3:
            return (va & vb) | (vc & vd)
        if kind == 4:
            return (va | vb) & (1 - vc) & vd
        return (va & (1 - vb)) | ((1 - vc) & vd)
    return rule, kind

def make_data(rng, rule, n, train):
    X, y = [], []
    for _ in range(n):
        x = [rng.randrange(2) for _ in range(6)] + [0]
        label = rule(x)
        if train:
            x[SPURIOUS] = label if rng.random() < SPURIOUS_AGREE else 1 - label
            if rng.random() < LABEL_NOISE:
                label = 1 - label
        else:
            x[SPURIOUS] = rng.randrange(2)
        X.append(x)
        y.append(label)
    return X, y

def masks_of(X, y):
    full = (1 << len(X)) - 1
    lit = []
    for v in range(N_VARS):
        m = 0
        for i, row in enumerate(X):
            if row[v]:
                m |= 1 << i
        lit.append(m)
    ym = 0
    for i, v in enumerate(y):
        if v:
            ym |= 1 << i
    return lit, ym, full

def score(mask, ym, n, e):
    err = bin(mask ^ ym).count('1') / n
    return err + SIZE_PENALTY * size(e)

def literals():
    return [('lit', v, neg) for v in range(N_VARS) for neg in (False, True)]

def run_a5(lit_masks, ym, full, n):
    pool = {}   # mask -> (score, expr)
    evaluated = 0
    def consider(e, mask):
        nonlocal evaluated
        evaluated += 1
        s = score(mask, ym, n, e)
        if mask not in pool or s < pool[mask][0]:
            pool[mask] = (s, e)
    for e in literals():
        consider(e, eval_mask(e, lit_masks, full))
    for _ in range(ROUNDS):
        beam = sorted(pool.items(), key=lambda kv: kv[1][0])[:BEAM]
        seeds = [(e, m) for m, (s, e) in beam]
        seeds += [(e, eval_mask(e, lit_masks, full)) for e in literals()]
        new = []
        for e, m in seeds:
            new.append((('not', e), (~m) & full))
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                e1, m1 = seeds[i]
                e2, m2 = seeds[j]
                new.append((('and', e1, e2), m1 & m2))
                new.append((('or', e1, e2), m1 | m2))
        for e, m in new:
            consider(e, m)
    best_mask, (best_score, best_expr) = min(pool.items(), key=lambda kv: kv[1][0])
    return best_expr, evaluated

def random_expr(rng, depth):
    if depth == 0 or rng.random() < 0.35:
        return ('lit', rng.randrange(N_VARS), rng.random() < 0.5)
    if rng.random() < 0.15:
        return ('not', random_expr(rng, depth - 1))
    op = 'and' if rng.random() < 0.5 else 'or'
    return (op, random_expr(rng, depth - 1), random_expr(rng, depth - 1))

def run_random(rng, lit_masks, ym, full, n, budget):
    best, best_s = None, 1e9
    for _ in range(budget):
        e = random_expr(rng, 3)
        s = score(eval_mask(e, lit_masks, full), ym, n, e)
        if s < best_s:
            best, best_s = e, s
    return best

def accuracy(expr, X, y):
    pred = eval_rows(expr, X)
    return sum(int(p == t) for p, t in zip(pred, y)) / len(y)

def uses_spurious(e):
    if e[0] == 'lit':
        return e[1] == SPURIOUS
    if e[0] == 'not':
        return uses_spurious(e[1])
    return uses_spurious(e[1]) or uses_spurious(e[2])

def bootstrap_ci(diffs, rng, B=2000):
    n = len(diffs)
    means = sorted(statistics.mean(diffs[rng.randrange(n)] for _ in range(n))
                   for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B)]

def main():
    rng = random.Random(SEED)
    acc = {'baseline': [], 'a5': [], 'random': [], 'oracle': []}
    diffs, spurious_use = [], {'a5': 0, 'random': 0, 'baseline': 0}
    for _ in range(REPS):
        rule, _kind = hidden_rule(rng)
        Xtr, ytr = make_data(rng, rule, N_TRAIN, train=True)
        Xte, yte = make_data(rng, rule, N_TEST, train=False)
        lit_masks, ym, full = masks_of(Xtr, ytr)

        base = min(literals(),
                   key=lambda e: score(eval_mask(e, lit_masks, full), ym, N_TRAIN, e))
        a5_expr, budget = run_a5(lit_masks, ym, full, N_TRAIN)
        rnd_expr = run_random(rng, lit_masks, ym, full, N_TRAIN, budget)

        for name, e in (('baseline', base), ('a5', a5_expr), ('random', rnd_expr)):
            acc[name].append(accuracy(e, Xte, yte))
            spurious_use[name] += int(uses_spurious(e))
        acc['oracle'].append(1.0)
        diffs.append(acc['a5'][-1] - max(acc['baseline'][-1], acc['random'][-1]))

    print(f"A5 adversarial izvan XOR-a, {REPS} ponavljanja, seed {SEED}")
    for name in ('baseline', 'a5', 'random', 'oracle'):
        print(f"{name:9s} test točnost {statistics.mean(acc[name]):.3f}")
    lo, hi = bootstrap_ci(diffs, rng)
    delta = statistics.mean(diffs)
    print(f"Δ A5 - max(baseline, random) = {delta:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]")
    print("spurious značajku koristi: " +
          ", ".join(f"{k} {v}/{REPS}" for k, v in spurious_use.items()))
    verdict = "PASS" if delta >= 0.02 and lo > 0 else "FAIL"
    print(f"Kriterij Δ>=+0.02 i CI>0: {verdict} (prijedlog, nije kanon)")

if __name__ == '__main__':
    main()
