"""Vektorizirani search, egzaktno ista semantika kao search_gen
(pool/state/generated/seq), samo brzi. Validacija u __main__."""
import numpy as np

MASK64 = (1 << 64) - 1


def _words(m):
    return [(m >> (64 * w)) & MASK64 for w in range(3)]


def _int(words):
    return int(words[0]) | (int(words[1]) << 64) | (int(words[2]) << 128)


def search_gen_fast(d, n_vars, beam, truth, ops, equiv_truth, n_train=160):
    lit, ym, full, clean = d['lit'], d['ym'], d['full'], d['clean']
    literals = [('lit', v, neg) for v in range(n_vars) for neg in (False, True)]
    lit_masks = [lit[v] if not neg else (~lit[v]) & full
                 for v in range(n_vars) for neg in (False, True)]
    pool, state = {}, {}
    evaluated = 0
    generated = False
    sp = 0.008
    full_w = np.array(_words(full), dtype=np.uint64)
    clean_w = np.array(_words(clean), dtype=np.uint64)

    def process(mask_words, sizes, seqs, expr_of):
        """mask_words [P,3] uint64; sizes/seqs [P]; expr_of(idx)->expr.
        Ažurira state/pool/generated egzaktno kao consider() u
        redoslijedu seq."""
        nonlocal generated
        if len(sizes) == 0:
            return
        void = np.ascontiguousarray(mask_words).view(
            np.dtype((np.void, mask_words.dtype.itemsize * 3))).ravel()
        uniq, inverse = np.unique(void, return_inverse=True)
        inverse = inverse.ravel()
        min_size = np.full(len(uniq), 10 ** 9, dtype=np.int64)
        np.minimum.at(min_size, inverse, sizes)
        # koji jedinstveni maskovi poboljšavaju state (min size <= postojeći)
        improving = []
        uniq_ints = []
        for u in range(len(uniq)):
            mw = np.frombuffer(uniq[u], dtype=np.uint64)
            mi = _int(mw)
            uniq_ints.append(mi)
            st = state.get(mi)
            if st is None or min_size[u] <= st[0]:
                improving.append(u)
        if not generated:
            cm = np.all(mask_words == clean_w, axis=1)
            if cm.any():
                for i in np.where(cm)[0]:
                    if equiv_truth(expr_of(int(i)), truth):
                        generated = True
                        break
        if not improving:
            return
        improving = np.array(improving)
        sel = np.isin(inverse, improving) & (sizes == min_size[inverse])
        idx = np.where(sel)[0]
        # grupiraj po masku, unutar grupe po seq
        order = idx[np.lexsort((seqs[idx], inverse[idx]))]
        cur_u = None
        group = []
        def flush(u, group):
            nonlocal generated
            if u is None or not group:
                return
            mi = uniq_ints[u]
            ms = int(min_size[u])
            exprs = [(expr_of(i), int(seqs[i])) for i in group]
            if mi == clean and not generated:
                for e, _s in exprs:
                    if equiv_truth(e, truth):
                        generated = True
                        break
            st = state.get(mi)
            if st is None or ms < st[0]:
                dd = {}
                for e, sq in exprs:
                    if e not in dd:
                        dd[e] = sq
                state[mi] = [ms, dd]
            elif ms == st[0]:
                for e, s in exprs:
                    if e not in st[1]:
                        st[1][e] = s
            # pool: score = err(mask) + sp*size, err ovisi samo o masku
            err_a = (mi ^ ym).bit_count() / n_train
            s_new = err_a + sp * ms
            cur = pool.get(mi)
            if cur is None or s_new < cur[0]:
                pool[mi] = (s_new, exprs[0][0], ms)
        for i in order:
            u = int(inverse[i])
            if u != cur_u:
                flush(cur_u, group)
                cur_u = u; group = [i]
            else:
                group.append(i)
        flush(cur_u, group)

    # literali
    mw = np.array([_words(m) for m in lit_masks], dtype=np.uint64)
    process(mw, np.ones(len(literals), dtype=np.int64),
            np.arange(len(literals), dtype=np.int64),
            lambda i: literals[i])
    evaluated = len(literals)
    binops = [op for op in ('and', 'or') if op in ops]
    for _round in range(3):
        beam_items = sorted(pool.items(), key=lambda kv: kv[1][0])[:beam]
        seeds = [(e, m, sz) for m, (s, e, sz) in beam_items]
        seeds += [(e, m, 1) for e, m in zip(literals, lit_masks)]
        n = len(seeds)
        seed_e = [s[0] for s in seeds]
        seed_w = np.array([_words(s[1]) for s in seeds], dtype=np.uint64)
        seed_sz = np.array([s[2] for s in seeds], dtype=np.int64)
        if 'not' in ops:
            not_w = (~seed_w) & full_w
            process(not_w, seed_sz + 1,
                    evaluated + np.arange(n, dtype=np.int64),
                    lambda i: ('not', seed_e[i]))
            evaluated += n
        if binops:
            ii, jj = np.triu_indices(n, 1)
            pair_seq_base = evaluated + np.arange(len(ii), dtype=np.int64) * len(binops)
            pair_sizes = seed_sz[ii] + seed_sz[jj] + 1
            for oi, op in enumerate(binops):
                if op == 'and':
                    pw = seed_w[ii] & seed_w[jj]
                else:
                    pw = seed_w[ii] | seed_w[jj]
                def expr_of(idx, op=op, ii=ii, jj=jj, seed_e=seed_e):
                    return (op, seed_e[ii[idx]], seed_e[jj[idx]])
                process(pw, pair_sizes, pair_seq_base + oi, expr_of)
            evaluated += len(ii) * len(binops)
    return pool, state, generated


def search_gen_v2(d, n_vars, beam, truth, ops, equiv_truth, n_train=160):
    """Ista semantika kao search_gen, optimiziran consider:
    maska s velicinom > state minimuma ne mijenja state/pool
    (score = err(mask)+sp*size), pa se err ne racuna."""
    lit, ym, full, clean = d['lit'], d['ym'], d['full'], d['clean']
    literals = [('lit', v, neg) for v in range(n_vars) for neg in (False, True)]
    lit_masks = [lit[v] if not neg else (~lit[v]) & full
                 for v in range(n_vars) for neg in (False, True)]
    pool, state = {}, {}
    evaluated = 0
    generated = False
    sp = 0.008
    state_get = state.get
    def consider(e, mask, sz):
        nonlocal evaluated, generated
        seq = evaluated; evaluated += 1
        if mask == clean and not generated and equiv_truth(e, truth):
            generated = True
        st = state_get(mask)
        if st is not None:
            if sz > st[0]:
                return
            if sz == st[0]:
                if e not in st[1]:
                    st[1][e] = seq
                return
            st[0] = sz; st[1] = {e: seq}
        else:
            state[mask] = [sz, {e: seq}]
        err_a = (mask ^ ym).bit_count() / n_train
        s = err_a + sp * sz
        cur = pool.get(mask)
        if cur is None or s < cur[0]:
            pool[mask] = (s, e, sz)
    for e, m in zip(literals, lit_masks):
        consider(e, m, 1)
    binops = [op for op in ('and', 'or') if op in ops]
    for _ in range(3):
        beam_items = sorted(pool.items(), key=lambda kv: kv[1][0])[:beam]
        seeds = [(e, m, sz) for m, (s, e, sz) in beam_items]
        seeds += [(e, m, 1) for e, m in zip(literals, lit_masks)]
        if 'not' in ops:
            for e, m, sz in seeds:
                consider(('not', e), (~m) & full, sz + 1)
        n = len(seeds)
        for i in range(n):
            e1, m1, s1 = seeds[i]
            for j in range(i + 1, n):
                e2, m2, s2 = seeds[j]
                sz = s1 + s2 + 1
                for op in binops:
                    if op == 'and':
                        consider((op, e1, e2), m1 & m2, sz)
                    else:
                        consider((op, e1, e2), m1 | m2, sz)
    return pool, state, generated


def search_gen_v3(d, n_vars, beam, truth, ops, equiv_truth, n_train=160):
    """Ista semantika kao search_gen; consider inliniran, izraz se
    gradi samo ako maska poboljsava state."""
    lit, ym, full, clean = d['lit'], d['ym'], d['full'], d['clean']
    literals = [('lit', v, neg) for v in range(n_vars) for neg in (False, True)]
    lit_masks = [lit[v] if not neg else (~lit[v]) & full
                 for v in range(n_vars) for neg in (False, True)]
    pool, state = {}, {}
    evaluated = 0
    generated = False
    sp = 0.008
    state_get = state.get
    pool_get = pool.get

    def consider(e, mask, sz):
        nonlocal evaluated, generated
        seq = evaluated; evaluated += 1
        if mask == clean and not generated and equiv_truth(e, truth):
            generated = True
        st = state_get(mask)
        if st is not None:
            if sz > st[0]:
                return
            if sz == st[0]:
                if e not in st[1]:
                    st[1][e] = seq
                return
            st[0] = sz; st[1] = {e: seq}
        else:
            state[mask] = [sz, {e: seq}]
        s = (mask ^ ym).bit_count() / n_train + sp * sz
        cur = pool_get(mask)
        if cur is None or s < cur[0]:
            pool[mask] = (s, e, sz)

    for e, m in zip(literals, lit_masks):
        consider(e, m, 1)
    binops = [op for op in ('and', 'or') if op in ops]
    for _ in range(3):
        beam_items = sorted(pool.items(), key=lambda kv: kv[1][0])[:beam]
        seeds = [(e, m, sz) for m, (s, e, sz) in beam_items]
        seeds += [(e, m, 1) for e, m in zip(literals, lit_masks)]
        if 'not' in ops:
            for e, m, sz in seeds:
                consider(('not', e), (~m) & full, sz + 1)
        n = len(seeds)
        for i in range(n):
            e1, m1, s1 = seeds[i]
            for j in range(i + 1, n):
                e2, m2, s2 = seeds[j]
                sz = s1 + s2 + 1
                for op in binops:
                    mask = (m1 & m2) if op == 'and' else (m1 | m2)
                    seq = evaluated; evaluated += 1
                    st = state_get(mask)
                    if st is not None and sz > st[0]:
                        continue
                    e = (op, e1, e2)
                    if mask == clean and not generated and equiv_truth(e, truth):
                        generated = True
                    if st is not None:
                        if sz == st[0]:
                            if e not in st[1]:
                                st[1][e] = seq
                            continue
                        st[0] = sz; st[1] = {e: seq}
                    else:
                        state[mask] = [sz, {e: seq}]
                    s = (mask ^ ym).bit_count() / n_train + sp * sz
                    cur = pool_get(mask)
                    if cur is None or s < cur[0]:
                        pool[mask] = (s, e, sz)
    return pool, state, generated
