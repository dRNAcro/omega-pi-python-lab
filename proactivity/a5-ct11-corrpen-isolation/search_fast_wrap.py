import ctypes, os
import numpy as np
_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'search_fast.so'))
_lib.sf_run.restype = ctypes.c_int
for _f in ('sf_nentries','sf_nnodes','sf_nclean','sf_total_reps'):
    getattr(_lib, _f).restype = ctypes.c_int
_V = ctypes.c_void_p
_lib.sf_run.argtypes = [_V, ctypes.c_int, _V, _V, _V, _V,
                        ctypes.c_double, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int]
_lib.sf_entries.argtypes = [_V] * 5
_lib.sf_reps.argtypes = [_V]
_lib.sf_nodes.argtypes = [_V] * 7
_lib.sf_clean.argtypes = [_V]

def _words(mask):
    return [(mask >> (64*i)) & ((1<<64)-1) for i in range(3)]

def search_fast(d, n_vars, beam, acorr, lam, rounds, ntrain):
    lit = np.array([_words(d['lit'][v]) for v in range(n_vars)],
                   dtype=np.uint64)
    ym = np.array(_words(d['ym']), dtype=np.uint64)
    full = np.array(_words(d['full']), dtype=np.uint64)
    clean = np.array(_words(d['clean']), dtype=np.uint64)
    ac = np.array(acorr, dtype=np.float64)
    ne = _lib.sf_run(lit.ctypes.data, n_vars, ym.ctypes.data,
                     full.ctypes.data, clean.ctypes.data,
                     ac.ctypes.data, ctypes.c_double(lam), beam,
                     rounds, ntrain)
    scores = np.empty(ne); minsz = np.empty(ne, dtype=np.int32)
    rep_off = np.empty(ne, dtype=np.int32)
    rep_cnt = np.empty(ne, dtype=np.int32)
    masks = np.empty((ne, 3), dtype=np.uint64)
    _lib.sf_entries(scores.ctypes.data, minsz.ctypes.data,
                    rep_off.ctypes.data, rep_cnt.ctypes.data,
                    masks.ctypes.data)
    treps = _lib.sf_total_reps()
    reps = np.empty(treps, dtype=np.int32)
    _lib.sf_reps(reps.ctypes.data)
    nn = _lib.sf_nnodes()
    node_arrs = [np.empty(nn, dtype=np.int32) for _ in range(7)]
    _lib.sf_nodes(*[a.ctypes.data for a in node_arrs])
    ncl = _lib.sf_nclean()
    clean_nodes = np.empty(ncl, dtype=np.int32)
    if ncl:
        _lib.sf_clean(clean_nodes.ctypes.data)
    _lib.sf_free()
    return scores, minsz, rep_off, rep_cnt, reps, node_arrs, clean_nodes, masks

def expr_of(node, node_arrs, cache):
    if node in cache:
        return cache[node]
    op, left, right, var, neg = (int(node_arrs[0][node]),
        int(node_arrs[1][node]), int(node_arrs[2][node]),
        int(node_arrs[3][node]), int(node_arrs[4][node]))
    if op == 0:
        e = ('lit', var, bool(neg))
    elif op == 3:
        e = ('not', expr_of(left, node_arrs, cache))
    elif op == 1:
        e = ('and', expr_of(left, node_arrs, cache),
             expr_of(right, node_arrs, cache))
    else:
        e = ('or', expr_of(left, node_arrs, cache),
             expr_of(right, node_arrs, cache))
    cache[node] = e
    return e
