#!/usr/bin/env python3
"""
Stabilnost kvoruma kroz vrijeme (A5 stability) - STVARNO,
PRIJEDLOG, nije kanon. 2026-12-15. Copilotov prijedlog nakon
kvorum RQ presude (dva rezima, gubitak koherentnog kvoruma):
mjeriti overlap(Q_t, Q_t+1) / Jaccard(Q_t, Q_t+1) kroz
iteracije/refleksije; stabilan kvorum -> PASS, nestabilan
-> FAIL.

VAZNA OPERACIONALIZACIJA (zapisana prije pokretanja):
  Izvorni aparat NEMA internu refleksiju kroz vrijeme niti
  eksplicitan kvorum/glasovanje: odluka je argmin
  stability-env scorea medju zadrzanim ST-1 pobjednicima
  (1 po maski), kvorum = zadrzani kandidati unutar eps=0.02
  od najboljeg scorea (ista definicija kao RQ test).
  "Vrijeme" se ovdje operacionalizira kao uzastopni
  NEOVISNI uzorci druge okoline (n=80) iz iste raspodjele
  (isti agree/CORR), T=8 koraka: t=0 izvorna okolina iz
  2D karte (replikacijsko sidro), t=1..7 svjezi uzorci
  (seedovi 20261228..., neovisni po k/ponavljanju/celiji/t).
  Svaki korak ponovno racuna stability scoreove, kvorum i
  izbor nad istom arhivom pretrage. To mjeri stabilnost
  kvoruma pod resamplingom okoline, NE internu refleksiju;
  ako hipoteza misli na refleksivnu dinamiku unutar
  sustava, ovaj test je ne testira izravno.
  QS (primarna) = srednji Jaccard clanova kvoruma po
  identitetu izraza preko 7 prijelaza. Sekundarno:
  Jaccard po trening maski, overlap koeficijent
  |presjek|/min(|Q_t|,|Q_t+1|), perzistencija vodje
  (isti izraz), Q i RQ kroz vrijeme.
  Prediktivni dio (bez curenja ishoda u signal):
  QS_early = srednji Jaccard prva 2 prijelaza (t0->t1,
  t1->t2) predvidja kasniji ishod t=3..7 (vecina
  ekvivalentnih izbora, srednji CF). Usporedba prediktora
  iz t=0: RQ i Q (negirani). Pooled preko celija je
  konfundiran tezinom celije, pa se prijavljuje i
  unutar-celije AUC/Spearman (gdje ima varijance ishoda).

DIZAJN:
  Identicam aparat kao 2D karta / RQ test: S-os,
  Y=A XOR C, k=8 BEAM=128, k=16 BEAM=512, mamci 90%
  trening / 10% nakon flipa, n_train=160, 5% suma,
  n_test=500, ROUNDS=3, R1 pretraga, ST-1 dedup
  (MDL, stability, dolazak), m=1, zavrsna selekcija
  argmin stability. 200 ponavljanja po k, isti podaci
  i t=0 okoline kao karta. Celije (agree/CORR) duz
  gradijenta robusnosti: CORR0 (60/0), W65C4, W70C3,
  W75C4, W85C4. T=8 koraka po celiji.
  Optimizacija (tocna, provjerena u --quick protiv
  izvornog RQ analyze): unutar maske kandidati iste
  funkcije (ista istinitosna tablica nad istim
  varijablama) imaju isti score u svakoj okolini, pa se
  zadrzava samo najraniji (min seq) po funkciji; pobjednik
  maske time se ne mijenja.

KRITERIJI ZAPISANI PRIJE POKRETANJA:
  Replikacija t=0 (coverage/CF, 3 decimale), odstupanje
    = test staje:
    k=8:  CORR0 196/0.990, W65C4 195/0.954,
          W70C3 194/0.877, W75C4 163/0.488, W85C4 74/0.071
    k=16: CORR0 197/0.994, W65C4 189/0.839,
          W70C3 165/0.618, W75C4 60/0.156, W85C4 0/0.032
  PASS celije: srednji CF>=0.80 i srednji Acc_after>=0.85
    (preko ponavljanja i koraka).
  Hipoteza "stabilan kvorum -> PASS" PODRZANA ako na
    oba k vrijedi sve:
    (a) pooled AUC(QS_early -> kasnija vecina ekviv.)
        >= 0.80;
    (b) pooled Spearman(QS, srednji CF) >= 0.70;
    (c) bin QS>=0.9 ima stopu ekviv. izbora barem 0.40
        visu od bina QS<0.5 (oba bina n>=100 rep-celija);
    (d) srednji QS u CORR0 visi je nego u W75C4 i W85C4.
  Ako (a)-(d) ne drze svi: prijaviti koji padaju;
  unutar-celije analize odlucuju je li QS signal unutar
  istog stresa ili samo proxy tezihe celije.
Ograde unaprijed: vrijeme=resampling okoline, ne
refleksija; kvorum je eps-operacionalizacija argmin
aparata; okolinu/celije/gramatiku/mamce dao dizajner;
beam raste s k; Jaccard identiteta izraza kod Q=1 svodi
se na perzistenciju vodje.
"""
import ctypes, os, pickle, random, statistics, subprocess, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-adversarial')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-cf-multi')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-coverage-scaling')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-retention')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-w-corr-map')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-quorum-rq')
import test_a5_adversarial_izvan_xor as M
from test_a5_cf_multi import vars_of
from test_a5_coverage_scaling import gen_data, is_equiv, masks_of
from test_a5_retention_ablation import search_r1, eval_pick, SIZE_PENALTY
import test_a5_w_corr_map as MAP
import test_a5_quorum_rq as QR

REPS = 200
T = 8
EPS = 0.02
CELLS = [(60, 0), (65, 4), (70, 3), (75, 4), (85, 4)]
CELL_NAMES = [MAP.cell_name(a, p) for a, p in CELLS]
REPLICATION = {
    8: {'CORR0': (196, 0.990), 'W65C4': (195, 0.954),
        'W70C3': (194, 0.877), 'W75C4': (163, 0.488),
        'W85C4': (74, 0.071)},
    16: {'CORR0': (197, 0.994), 'W65C4': (189, 0.839),
         'W70C3': (165, 0.618), 'W75C4': (60, 0.156),
         'W85C4': (0, 0.032)},
}

# ---------- tocna optimizacija: dedup po funkciji ----------
_LIT_SIG = {}

def _lit_sig(m, pos, neg):
    key = (m, pos, neg)
    s = _LIT_SIG.get(key)
    if s is None:
        block = 1 << pos
        unit = ((1 << block) - 1) << block
        s = 0
        for start in range(0, 1 << m, block << 1):
            s |= unit << start
        if neg:
            s = ((1 << (1 << m)) - 1) ^ s
        _LIT_SIG[key] = s
    return s

def _signature(e, vs):
    """Istinitosna tablica izraza nad varijablama vs."""
    pos = {v: i for i, v in enumerate(vs)}
    m = len(vs)
    full = (1 << (1 << m)) - 1
    def ev(x):
        if x[0] == 'lit':
            return _lit_sig(m, pos[x[1]], x[2])
        if x[0] == 'not':
            return full ^ ev(x[1])
        if x[0] == 'and':
            return ev(x[1]) & ev(x[2])
        return ev(x[1]) | ev(x[2])
    return ev(e)

def _program(e):
    """Postfiks program: lit kod v*2+neg, not=100, and=101,
    or=102."""
    out = []
    def rec(x):
        if x[0] == 'lit':
            out.append(x[1] * 2 + (1 if x[2] else 0))
        elif x[0] == 'not':
            rec(x[1]); out.append(100)
        elif x[0] == 'and':
            rec(x[1]); rec(x[2]); out.append(101)
        else:
            rec(x[1]); rec(x[2]); out.append(102)
    rec(e)
    return tuple(out)

def prepare_mask(mask, sz, mp, clean, spur):
    """Kandidati maske dedupirani po funkciji (min seq).
    Vraca listu (seq, e, prog, has_spur, equiv_flag)."""
    by_fn = {}
    for e, seq in mp.items():
        vs = tuple(sorted(vars_of(e)))
        key = (vs, _signature(e, vs))
        cur = by_fn.get(key)
        if cur is None or seq < cur[0]:
            by_fn[key] = (seq, e, vs)
    out = []
    for (vs, sig), (seq, e, vs2) in by_fn.items():
        equiv_flag = bool(mask == clean and is_equiv(e))
        out.append((seq, e, _program(e),
                    bool(set(vs) & spur), equiv_flag, vs, sig))
    return out

def eval_prog(prog, lit_flat, full):
    stack = []
    for tok in prog:
        if tok < 100:
            stack.append(lit_flat[tok])
        elif tok == 100:
            stack.append(full ^ stack.pop())
        elif tok == 101:
            b = stack.pop(); stack.append(stack.pop() & b)
        else:
            b = stack.pop(); stack.append(stack.pop() | b)
    return stack[0]

class CandidateTable:
    """Vektorizirana tocna evaluacija kandidata.
    Score je cjelobrojan: score*16000 = 50*ea_int +
    100*err_e_count + 128*sz (ea_int = greske na treningu
    od 160, err_e_count = greske u okolini od 80).
    err_e_count = total_pos + F.w, gdje je F istinitosna
    tablica kandidata (po varijablama izraza), a
    w[p] = neg[p]-pos[p] za uzorak dodjele p u okolini."""
    def __init__(self, state, clean, spur, ym):
        self.state = state
        self.clean = clean
        self.spur = spur
        self.ym = ym
        self.groups = {}   # vs -> [cand_idx list, sig list, F, idx_arr]
        self.e = []
        self.mask = []
        self.seq = []
        self.has_spur = []
        self.equiv = []
        self.ea_int = []
        self.sz = []
        self.prepared_masks = set()
        self._arrays_dirty = True

    def add_mask(self, mask):
        if mask in self.prepared_masks:
            return
        self.prepared_masks.add(mask)
        sz, mp = self.state[mask]
        ea_int = (mask ^ self.ym).bit_count()
        for seq, e, prog, has_spur, equiv_flag, vs, sig in \
                prepare_mask(mask, sz, mp, self.clean, self.spur):
            idx = len(self.e)
            self.e.append(e)
            self.mask.append(mask)
            self.seq.append(seq)
            self.has_spur.append(has_spur)
            self.equiv.append(equiv_flag)
            self.ea_int.append(ea_int)
            self.sz.append(sz)
            g = self.groups.get(vs)
            if g is None:
                g = self.groups[vs] = [[], [], None, None]
            g[0].append(idx)
            g[1].append(sig)
            g[2] = None
        self._arrays_dirty = True

    def err_counts(self, X, y):
        n = len(self.e)
        err = np.empty(n, dtype=np.int64)
        total_pos = int(y.sum())
        for vs, g in self.groups.items():
            m = len(vs)
            if g[2] is None:
                if m <= 6:
                    sigs = np.array(g[1], dtype=np.uint64)
                    shifts = np.arange(1 << m, dtype=np.uint64)
                    g[2] = ((sigs[:, None] >> shifts[None, :])
                            & 1).astype(np.int16)
                else:
                    g[2] = np.array(
                        [[(sig >> p) & 1 for p in range(1 << m)]
                         for sig in g[1]], dtype=np.int16)
                g[3] = np.array(g[0], dtype=np.int64)
            idx = X[:, list(vs)] @ (1 << np.arange(m))
            pos = np.bincount(idx[y == 1], minlength=1 << m)
            neg = np.bincount(idx[y == 0], minlength=1 << m)
            w = (neg - pos).astype(np.int16)
            err[g[3]] = total_pos + g[2].dot(w)
        return err

    def score_ints(self, X, y):
        if self._arrays_dirty:
            self._ea = np.array(self.ea_int, dtype=np.int64)
            self._sz = np.array(self.sz, dtype=np.int64)
            self._seq = np.array(self.seq, dtype=np.int64)
            self._arrays_dirty = False
        return (50 * self._ea + 100 * self.err_counts(X, y)
                + 128 * self._sz)

def analyze_t(k, d, state, masks_sorted, prepared, env,
              table=None, X=None, y=None):
    """Kvorum (eps) + izbor za jedan korak okoline."""
    spur = set(range(2, 2 + k))
    lit_e, ym_e, full_e, n_e = env
    lit_flat = [0] * (2 * (2 + k))
    for v in range(2 + k):
        lit_flat[2 * v] = lit_e[v]
        lit_flat[2 * v + 1] = full_e ^ lit_e[v]
    clean = d['clean']

    def winner(mask, sz, err_a):
        cand = None
        for seq, e, prog, has_spur, equiv_flag, vs, sig in prepared[mask]:
            err_e = (eval_prog(prog, lit_flat, full_e)
                     ^ ym_e).bit_count() / n_e
            s = (err_a + err_e) / 2 + SIZE_PENALTY * sz
            if cand is None or (s, seq) < (cand[0], cand[1]):
                cand = (s, seq, e, mask, has_spur, equiv_flag)
        return cand

    coverage = False
    best = None
    members = []
    if clean in state:
        sz = state[clean][0]
        err_a = (clean ^ d['ym']).bit_count() / M.N_TRAIN
        cand = winner(clean, sz, err_a)
        coverage = bool(cand[5])
        best = cand
        members.append(cand)
    if table is not None and X is not None and clean in state:
        # vektorizirani tocni put (vidi CandidateTable)
        init_int = int(round(best[0] * 16000))
        for mask, sz, err_a, mp in masks_sorted:
            bound_int = 50 * int(round(err_a * 160)) + 128 * sz
            if bound_int > init_int + 320:
                break
            table.add_mask(mask)
        scores = table.score_ints(X, y)
        keys = scores * 1000000 + table._seq
        order = np.argsort(keys, kind='stable')
        seen_masks = set()
        mem = []
        best_int = None
        for ci_ in order:
            s_int = int(scores[ci_])
            if best_int is not None and s_int > best_int + 320:
                break
            mask = table.mask[ci_]
            if mask in seen_masks:
                continue
            seen_masks.add(mask)
            if best_int is None:
                best_int = s_int
            mem.append((s_int / 16000, table.seq[ci_],
                        table.e[ci_], mask,
                        table.has_spur[ci_], table.equiv[ci_]))
        best = mem[0]
        dq = sum(1 for c in mem if c[4] and not c[5])
        ab, aa, cf = eval_pick(best[2], d)
        return {
            'coverage': coverage,
            'equiv_pick': bool(best[5]),
            'cf': cf, 'aa': aa, 'ab': ab,
            'Q': len(mem), 'DQ': dq, 'RQ': dq / len(mem),
            'exprs': {c[2] for c in mem},
            'masks': {c[3] for c in mem},
            'leader': best[2],
        }
    for mask, sz, err_a, mp in masks_sorted:
        if mask == clean:
            continue
        if best is not None and \
                err_a / 2 + SIZE_PENALTY * sz > best[0] + EPS:
            break
        cand = winner(mask, sz, err_a)
        if best is None or (cand[0], cand[1]) < (best[0], best[1]):
            best = cand
        if cand[0] <= best[0] + EPS:
            members.append(cand)
    mem = [c for c in members if c[0] <= best[0] + EPS]
    dq = sum(1 for c in mem if c[4] and not c[5])
    ab, aa, cf = eval_pick(best[2], d)
    return {
        'coverage': coverage,
        'equiv_pick': bool(best[5]),
        'cf': cf, 'aa': aa, 'ab': ab,
        'Q': len(mem), 'DQ': dq, 'RQ': dq / len(mem),
        'exprs': {c[2] for c in mem},
        'masks': {c[3] for c in mem},
        'leader': best[2],
    }

def fresh_env(k, rep, cell_idx, t, agree, corr):
    """Svjez uzorak druge okoline iste raspodjele kao
    celija karte (n=80, sum 5%, korupcija uzrocnih)."""
    seed = 202612280000 + k * 10**7 + rep * 1000 + cell_idx * 10 + t
    rng = random.Random(seed)
    spur = list(range(2, 2 + k))
    X, y = [], []
    for _ in range(80):
        a, c = rng.randrange(2), rng.randrange(2)
        lab = a ^ c
        u_spur = [rng.random() for _ in spur]
        u_noise = rng.random()
        u_flip = [rng.random(), rng.random()]
        x = [a, c] + [0] * k
        if corr:
            if u_flip[0] < corr:
                x[0] = 1 - x[0]
            if u_flip[1] < corr:
                x[1] = 1 - x[1]
        for idx, j in enumerate(spur):
            x[j] = lab if u_spur[idx] < agree else 1 - lab
        yy = 1 - lab if u_noise < M.LABEL_NOISE else lab
        X.append(x); y.append(yy)
    lit, ym, full = masks_of(X, y, 2 + k)
    return (lit, ym, full, 80), np.array(X, dtype=np.int64), \
        np.array(y, dtype=np.int64)

def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 1.0

_LIB = None
def _load_lib():
    global _LIB
    if _LIB is None:
        here = os.path.dirname(os.path.abspath(__file__))
        so = os.path.join(here, 'eval_candidates.so')
        if not os.path.exists(so):
            subprocess.run(['gcc', '-O3', '-shared', '-fPIC',
                            '-o', so,
                            os.path.join(here,
                                         'eval_candidates.c')],
                           check=True)
        _LIB = ctypes.CDLL(so)
        _LIB.eval_all.argtypes = [ctypes.c_void_p] * 3 + \
            [ctypes.c_int32] + [ctypes.c_void_p] * 2 + \
            [ctypes.c_uint64, ctypes.c_uint64,
             ctypes.c_void_p]
        _LIB.eval_all.restype = None
    return _LIB

class CTable:
    """Svi tie kandidati svih maski, kodirani kao postfiks
    programi; tocna evaluacija u C-u (eval_candidates.c).
    Score cjelobrojan: score*16000 = 50*ea_int +
    100*err_e_count + 128*sz."""
    def __init__(self, k, state, clean, ym):
        self.k = k
        tokens = bytearray()
        offsets, lengths = [], []
        self.e, self.mask, self.seq = [], [], []
        self.has_spur, self.equiv = [], []
        ea_list, sz_list, clean_idx = [], [], []
        for mask, (sz, mp) in state.items():
            ea_int = (mask ^ ym).bit_count()
            for e, seq in mp.items():
                offsets.append(len(tokens))
                has_spur = False
                stack = [(e, False)]
                while stack:
                    x, vis = stack.pop()
                    if x[0] == 'lit':
                        tokens.append(
                            x[1] * 2 + (1 if x[2] else 0))
                        if x[1] >= 2:
                            has_spur = True
                    elif vis:
                        tokens.append(100 if x[0] == 'not'
                                      else 101 if x[0] == 'and'
                                      else 102)
                    elif x[0] == 'not':
                        stack.append((x, True))
                        stack.append((x[1], False))
                    else:
                        stack.append((x, True))
                        stack.append((x[2], False))
                        stack.append((x[1], False))
                lengths.append(len(tokens) - offsets[-1])
                if mask == clean:
                    clean_idx.append(len(self.e))
                self.e.append(e)
                self.mask.append(mask)
                self.seq.append(seq)
                self.has_spur.append(has_spur)
                self.equiv.append(bool(mask == clean
                                       and is_equiv(e)))
                ea_list.append(ea_int)
                sz_list.append(sz)
        self.tokens = np.frombuffer(bytes(tokens),
                                    dtype=np.uint8).copy()
        self.offsets = np.array(offsets, dtype=np.int32)
        self.lengths = np.array(lengths, dtype=np.int32)
        self.seq_arr = np.array(self.seq, dtype=np.int64)
        self.ea_arr = np.array(ea_list, dtype=np.int64)
        self.sz_arr = np.array(sz_list, dtype=np.int64)
        self.clean_idx = np.array(clean_idx, dtype=np.int64)
        self.n = len(self.e)

    def score_ints(self, env):
        lit_e, ym_e, full_e, n_e = env
        lo = np.zeros(64, dtype=np.uint64)
        hi = np.zeros(64, dtype=np.uint64)
        mask64 = (1 << 64) - 1
        for v in range(2 + self.k):
            for neg, m in enumerate((lit_e[v],
                                     full_e ^ lit_e[v])):
                lo[2 * v + neg] = m & mask64
                hi[2 * v + neg] = m >> 64
        out = np.empty(self.n, dtype=np.int32)
        lib = _load_lib()
        lib.eval_all(self.tokens.ctypes.data,
                     self.offsets.ctypes.data,
                     self.lengths.ctypes.data,
                     self.n,
                     lo.ctypes.data, hi.ctypes.data,
                     ym_e & mask64, ym_e >> 64,
                     out.ctypes.data)
        return (50 * self.ea_arr + 100 * out.astype(np.int64)
                + 128 * self.sz_arr)

def analyze_c(k, d, table, env):
    """Tocan kvorum (eps) + izbor, C evaluacija.
    Poretka po float scoreu tocno kao izvorni aparat
    ((err_a+err_e)/2 + 0.008*sz, izjednacenje seq):
    cjelobrojni tocni poretka razlikovao se u 1/200
    ponavljanja (k=16 W70C3 rep117, float sum izjednacenih
    kandidata razlikuje se za ~1e-17 i mijenja vodju),
    pa se za replikaciju aparata koristi float poretka."""
    scores_int = table.score_ints(env)
    err_count = (scores_int - 50 * table.ea_arr
                 - 128 * table.sz_arr) // 100
    s_float = ((table.ea_arr / 160.0 + err_count / 80.0) / 2
               + SIZE_PENALTY * table.sz_arr)
    order = np.lexsort((table.seq_arr, s_float))
    seen_masks = set()
    mem = []
    best_s = None
    for ci_ in order:
        s_val = float(s_float[ci_])
        if best_s is not None and s_val > best_s + EPS:
            break
        mask = table.mask[ci_]
        if mask in seen_masks:
            continue
        seen_masks.add(mask)
        if best_s is None:
            best_s = s_val
        mem.append((s_val, table.seq[ci_],
                    table.e[ci_], mask,
                    table.has_spur[ci_], table.equiv[ci_]))
    best = mem[0]
    if len(table.clean_idx):
        sub = np.lexsort((table.seq_arr[table.clean_idx],
                          s_float[table.clean_idx]))
        ci_clean = table.clean_idx[int(sub[0])]
        coverage = bool(table.equiv[ci_clean])
    else:
        coverage = False
    dq = sum(1 for c in mem if c[4] and not c[5])
    ab, aa, cf = eval_pick(best[2], d)
    return {
        'coverage': coverage,
        'equiv_pick': bool(best[5]),
        'cf': cf, 'aa': aa, 'ab': ab,
        'Q': len(mem), 'DQ': dq, 'RQ': dq / len(mem),
        'exprs': {c[2] for c in mem},
        'masks': {c[3] for c in mem},
        'leader': best[2],
    }


def run_rep(args):
    k, rep, d, envs0, quick = args
    spur = set(range(2, 2 + k))
    pool, archive, whitelist, generated, retained_r1, \
        first_hit, evaluated = search_r1(d, k, MAP.BEAMS[k])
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
    # pripremi (dedup po funkciji) samo maske koje ikad mogu
    # uci u kvorum: donja ograda <= pocetni najbolji + eps
    # u najlaksem slucaju; sigurno: pripremi lazily po potrebi
    prepared = {}
    class Prep(dict):
        def __missing__(self, mask):
            sz, mp = state[mask]
            v = prepare_mask(mask, sz, mp, d['clean'], spur)
            self[mask] = v
            return v
    table = CTable(k, state, d['clean'], d['ym'])
    steps_n = 3 if quick else T
    res = {'generated': generated}
    for ci, (agree, corr) in enumerate(CELLS):
        name = CELL_NAMES[ci]
        steps = []
        for t in range(steps_n):
            env = envs0[name] if t == 0 else fresh_env(
                k, rep, ci, t, agree / 100, corr / 100)[0]
            steps.append(analyze_c(k, d, table, env))
        if quick:
            # validacija optimizacije protiv izvornog RQ analyze
            r0 = QR.analyze(k, d, state, masks_sorted,
                            envs0[name])
            mine = steps[0]
            assert mine['coverage'] == r0['coverage'], name
            assert mine['equiv_pick'] == r0['equiv_pick'], name
            assert abs(mine['cf'] - r0['cf']) < 1e-12, name
            assert mine['Q'] == r0[f'Q{EPS}'], (name, mine['Q'],
                                                 r0[f'Q{EPS}'])
            assert abs(mine['RQ'] - r0[f'RQ{EPS}']) < 1e-12, name
        trans = []
        for s0, s1 in zip(steps, steps[1:]):
            trans.append({
                'j_expr': jaccard(s0['exprs'], s1['exprs']),
                'j_mask': jaccard(s0['masks'], s1['masks']),
                'overlap': (len(s0['exprs'] & s1['exprs'])
                            / min(len(s0['exprs']),
                                  len(s1['exprs']))),
                'leader_same': bool(s0['leader'] == s1['leader']),
                'equiv_cur': s0['equiv_pick'],
                'equiv_next': s1['equiv_pick'],
            })
        late = steps[3:] if not quick else steps[1:]
        res[name] = {
            't0_coverage': steps[0]['coverage'],
            't0_cf': steps[0]['cf'],
            't0_equiv': steps[0]['equiv_pick'],
            't0_Q': steps[0]['Q'], 't0_RQ': steps[0]['RQ'],
            'qs': statistics.mean(x['j_expr'] for x in trans),
            'qs_early': statistics.mean(
                x['j_expr'] for x in trans[:2]),
            'qs_mask': statistics.mean(
                x['j_mask'] for x in trans),
            'overlap': statistics.mean(
                x['overlap'] for x in trans),
            'leader_same': statistics.mean(
                x['leader_same'] for x in trans),
            'equiv_all': statistics.mean(
                s['equiv_pick'] for s in steps),
            'equiv_late': statistics.mean(
                s['equiv_pick'] for s in late),
            'cf_all': statistics.mean(s['cf'] for s in steps),
            'cf_late': statistics.mean(s['cf'] for s in late),
            'aa_all': statistics.mean(s['aa'] for s in steps),
            'Q_mean': statistics.mean(s['Q'] for s in steps),
            'RQ_mean': statistics.mean(s['RQ'] for s in steps),
            'trans': trans,
            'equiv_by_t': [s['equiv_pick'] for s in steps],
            'cf_by_t': [s['cf'] for s in steps],
            'Q_by_t': [s['Q'] for s in steps],
        }
    return res

def main():
    quick = '--quick' in sys.argv
    t_start = time.time()
    print(f"Stabilnost kvoruma kroz vrijeme (A5 stability), "
          f"{REPS} ponavljanja po k, T={T}, kriteriji "
          f"zapisani prije pokretanja"
          + (" [QUICK: 2 ponavljanja, T=3, validacija]"
             if quick else ""))
    only = None
    for a in sys.argv:
        if a.startswith('--only='):
            only = int(a.split('=')[1])
    all_reps = {}
    for k in (8, 16):
        if only is not None and k != only:
            continue
        ckpt = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), f'checkpoint_k{k}.pkl')
        reps = []
        if not quick and os.path.exists(ckpt):
            with open(ckpt, 'rb') as f:
                reps = pickle.load(f)
            print(f"k={k}: ucitano iz checkpointa "
                  f"({len(reps)} ponavljanja)", flush=True)
        n = 2 if quick else REPS
        if len(reps) < n:
            data = gen_data(k)
            envs = MAP.gen_env_variants(k)
            # batch checkpoint: restart gubi najvise batch
            while len(reps) < n:
                batch = list(range(len(reps),
                                   min(n, len(reps) + 10)))
                args = [(k, rep, data[rep],
                         {name: envs[rep][name]
                          for name in CELL_NAMES},
                         quick) for rep in batch]
                with Pool(4) as p:
                    reps.extend(p.map(run_rep, args))
                if not quick:
                    tmp = ckpt + '.tmp'
                    with open(tmp, 'wb') as f:
                        pickle.dump(reps, f)
                    os.replace(tmp, ckpt)
                print(f"k={k}: {len(reps)}/{n} ponavljanja, "
                      f"{time.time()-t_start:.0f}s",
                      flush=True)
        all_reps[k] = reps
        print(f"k={k}: gotovo za {time.time()-t_start:.0f}s "
              f"(kumulativno)", flush=True)
        if quick:
            for r in reps:
                print(k, 'gen', r['generated'],
                      {v: (r[v]['t0_coverage'],
                           round(r[v]['t0_cf'], 3),
                           round(r[v]['qs'], 3),
                           r[v]['equiv_by_t'])
                       for v in CELL_NAMES})
            continue
        gen = sum(r['generated'] for r in reps)
        print(f"k={k} BEAM={MAP.BEAMS[k]}: generated {gen}/{REPS}")
        for var, (exp_cov, exp_cf) in REPLICATION[k].items():
            cov = sum(r[var]['t0_coverage'] for r in reps)
            cf = statistics.mean(r[var]['t0_cf'] for r in reps)
            ok = cov == exp_cov and round(cf, 3) == exp_cf
            print(f"  Replikacija {var}: coverage {cov} "
                  f"(ocekivano {exp_cov}), CF {cf:.3f} "
                  f"(ocekivano {exp_cf}) -> "
                  + ("OK" if ok else "ODSTUPANJE"))
            if not ok:
                sys.exit(1)
    if quick:
        print("Validacija optimizacije protiv RQ analyze: OK")
        return
    if only is not None:
        print(f"Samo k={only} izveden i checkpointan.")
        return
    verdict = {}
    for k in (8, 16):
        reps = all_reps[k]
        print(f"\n=== k={k} po celiji (T={T} koraka) ===")
        cell_qs = {}
        for name in CELL_NAMES:
            rows = [r[name] for r in reps]
            qs = [x['qs'] for x in rows]
            lo, hi = QR.boot_ci(qs)
            cf = statistics.mean(x['cf_all'] for x in rows)
            aa = statistics.mean(x['aa_all'] for x in rows)
            verdict_cell = ('PASS' if cf >= 0.80 and aa >= 0.85
                            else 'FAIL')
            cell_qs[name] = statistics.mean(qs)
            print(f"  {name:7s} QS {statistics.mean(qs):.3f} "
                  f"CI [{lo:.3f},{hi:.3f}] QS_mask "
                  f"{statistics.mean(x['qs_mask'] for x in rows):.3f} "
                  f"overlap "
                  f"{statistics.mean(x['overlap'] for x in rows):.3f} "
                  f"vodja_isti "
                  f"{statistics.mean(x['leader_same'] for x in rows):.3f} "
                  f"Q sr {statistics.mean(x['Q_mean'] for x in rows):.1f} "
                  f"RQ sr {statistics.mean(x['RQ_mean'] for x in rows):.3f} "
                  f"ekviv {statistics.mean(x['equiv_all'] for x in rows):.3f} "
                  f"CF {cf:.3f} Acc_after {aa:.3f} {verdict_cell}")
            print(f"          ekviv po t: " + " ".join(
                f"{statistics.mean(r[name]['equiv_by_t'][t] for r in reps):.3f}"
                for t in range(T))
                + " | Q po t: " + " ".join(
                f"{statistics.mean(r[name]['Q_by_t'][t] for r in reps):.1f}"
                for t in range(T)))
        # pooled rep-celija
        rows = [r[name] for r in reps for name in CELL_NAMES]
        late_maj = [1 if x['equiv_late'] >= 0.5 else 0
                    for x in rows]
        auc_qs = QR.auc([x['qs_early'] for x in rows], late_maj)
        auc_rq = QR.auc([-x['t0_RQ'] for x in rows], late_maj)
        auc_q = QR.auc([-x['t0_Q'] for x in rows], late_maj)
        auc_qs_all = QR.auc([x['qs'] for x in rows], late_maj)
        sp = QR.spearman([x['qs'] for x in rows],
                         [x['cf_all'] for x in rows])
        sp_early_cf = QR.spearman([x['qs_early'] for x in rows],
                                  [x['cf_late'] for x in rows])
        print(f"\n  Pooled ({len(rows)} rep-celija): "
              f"AUC(QS_early->kasnija vecina ekviv) {auc_qs:.3f}; "
              f"AUC(QS->isto) {auc_qs_all:.3f}; "
              f"AUC(-RQ_t0) {auc_rq:.3f}; AUC(-Q_t0) {auc_q:.3f}")
        print(f"  Spearman(QS, CF) {sp:.3f}; "
              f"Spearman(QS_early, CF_late) {sp_early_cf:.3f}")
        # binovi QS
        bins = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75),
                (0.75, 0.9), (0.9, 1.0001)]
        bin_stats = {}
        print("  Binovi QS (rep-celija):")
        for lo_b, hi_b in bins:
            part = [x for x in rows if lo_b <= x['qs'] < hi_b]
            if not part:
                print(f"    [{lo_b},{hi_b}) n=0")
                bin_stats[(lo_b, hi_b)] = (0, None)
                continue
            eq = statistics.mean(x['equiv_all'] for x in part)
            bin_stats[(lo_b, hi_b)] = (len(part), eq)
            print(f"    [{lo_b},{hi_b}) n={len(part):4d} "
                  f"ekviv {eq:.3f} CF "
                  f"{statistics.mean(x['cf_all'] for x in part):.3f} "
                  f"Q sr {statistics.mean(x['Q_mean'] for x in part):.1f} "
                  f"RQ sr {statistics.mean(x['RQ_mean'] for x in part):.3f}")
        hi_part = [x for x in rows if x['qs'] >= 0.9]
        lo_part = [x for x in rows if x['qs'] < 0.5]
        bin_diff = None
        if hi_part and lo_part:
            bin_diff = (statistics.mean(x['equiv_all']
                                        for x in hi_part)
                        - statistics.mean(x['equiv_all']
                                          for x in lo_part))
            print(f"  QS>=0.9 (n={len(hi_part)}) vs QS<0.5 "
                  f"(n={len(lo_part)}): razlika ekviv "
                  f"{bin_diff:+.3f}")
        # unutar celije
        print("  Unutar celije (QS_early -> kasnija vecina; "
              "Spearman QS-CF):")
        within_aucs = []
        for name in CELL_NAMES:
            crows = [r[name] for r in reps]
            lab = [1 if x['equiv_late'] >= 0.5 else 0
                   for x in crows]
            if 10 <= sum(lab) <= len(lab) - 10:
                a = QR.auc([x['qs_early'] for x in crows], lab)
                within_aucs.append(a)
                a_str = f"AUC {a:.3f} (poz {sum(lab)}/{len(lab)})"
            else:
                a_str = f"AUC n/a (poz {sum(lab)}/{len(lab)})"
            sp_c = QR.spearman([x['qs'] for x in crows],
                               [x['cf_all'] for x in crows])
            print(f"    {name:7s} {a_str}; Spearman {sp_c:.3f}")
        if within_aucs:
            print(f"    srednji unutar-celije AUC: "
                  f"{statistics.mean(within_aucs):.3f} "
                  f"({len(within_aucs)} celija)")
        # prijelazi pooled
        trans = [x for r in reps for name in CELL_NAMES
                 for x in r[name]['trans']]
        auc_trans = QR.auc([x['j_expr'] for x in trans],
                           [1 if x['equiv_next'] else 0
                            for x in trans])
        auc_trans_mask = QR.auc([x['j_mask'] for x in trans],
                                [1 if x['equiv_next'] else 0
                                 for x in trans])
        cur_eq = [x for x in trans if x['equiv_cur']]
        cur_ne = [x for x in trans if not x['equiv_cur']]
        print(f"  Prijelazi pooled ({len(trans)}): "
              f"AUC(J_expr->ekviv_next) {auc_trans:.3f}; "
              f"AUC(J_mask->ekviv_next) {auc_trans_mask:.3f}")
        print(f"    P(ekviv_next|ekviv_cur) "
              f"{statistics.mean(x['equiv_next'] for x in cur_eq):.3f} "
              f"(n={len(cur_eq)}); P(ekviv_next|neekviv_cur) "
              f"{statistics.mean(x['equiv_next'] for x in cur_ne):.3f} "
              f"(n={len(cur_ne)})")
        print(f"    sr J_expr kad je next ekviv "
              f"{statistics.mean(x['j_expr'] for x in trans if x['equiv_next']):.3f}, "
              f"kad nije "
              f"{statistics.mean(x['j_expr'] for x in trans if not x['equiv_next']):.3f}")
        crit = {
            'a_auc_early>=0.80': auc_qs >= 0.80,
            'b_spearman>=0.70': sp >= 0.70,
            'c_bin_diff': bool(bin_diff is not None
                               and len(hi_part) >= 100
                               and len(lo_part) >= 100
                               and bin_diff >= 0.40),
            'd_qs_order': bool(cell_qs['CORR0'] > cell_qs['W75C4']
                               and cell_qs['CORR0']
                               > cell_qs['W85C4']),
        }
        verdict[k] = crit
        print(f"  Kriteriji k={k}: {crit} -> "
              f"{'PODRZANO' if all(crit.values()) else 'NIJE PODRZANO'}")
    print("\nPresuda po kriterijima prije pokretanja:")
    for k in (8, 16):
        print(f"  k={k}: {verdict[k]}")
    print("  Hipoteza stabilan kvorum -> PASS: "
          + ("PODRZANA na oba k"
             if all(all(v.values()) for v in verdict.values())
             else "NIJE PODRZANA (vidi kriterije)"))
    print(f"Ukupno vrijeme: {time.time()-t_start:.0f}s")

if __name__ == '__main__':
    main()
