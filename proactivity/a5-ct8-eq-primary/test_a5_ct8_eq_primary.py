#!/usr/bin/env python3
"""
CT-8 EQ-primary - STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON.
Kanon ostaje REF v0.9.7. Nadovezuje se na CT-7d Rev A i AR141.
Svi kriteriji/estimandi/pragovi zapisani su PRIJE pune izvedbe.
Quick mode sluzi samo provjeri koda na 2 rep, nije rezultat.
CT-7d presude se retroaktivno ne mijenjaju.

STATICKI DIO:
 200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi base
 2026121800 (razliciti od CT-7d), upareni CRN preko
 okolina/arms/istina. AND2 primarna istina za generalizaciju,
 XOR2 sekundarna; rezultati se izvijestaju odvojeno.
 OLD mamci kopiraju oznaku agree=0.90; NEW kopiraju latentni
 Z neovisan o oznaci, P(Z=1)=P(y=1), agree=0.90. Eval BEFORE
 0.90/AFTER 0.10 prema oznaci; CF=acc_AFTER/acc_BEFORE.
 Arms OFF,VU_ONLY,RA_NOVU,RA_FULL + grid w_ups CT-7d.
 EQ primarni endpoint, CF i apsolutna AFTER tocnost sekundarni.
 Primarna Holm obitelj 6 (EQ): NEW AND2 FULL-NOVU k8/k16,
 NEW AND2 VU_ONLY-OFF k8/k16, OLD-NEW interakcija FULL-NOVU
 EQ k8/k16. Generalizacija prolazi samo ako NEW AND2
 DeltaEQ FULL-NOVU >=0.05 i donja 95% CI>0 na oba k.
 XOR2 ista mjera sekundarna, Holm obitelj 4 (FULL-NOVU i
 VU-OFF, k8/k16, NEW). Grid sekundarno Holm11 po
 istini/okolini/k/endpointu.

SAT:
 AND2 i XOR2, samo NEW primarno; OLD sat izostavljen unaprijed
 radi ukljucivanja obje istine i tri degradacijske osi (OLD
 staticka kontrola zadrzana). G=100, fiksni pool, svjezi train
 svaka generacija. Arms OFF,VU_ONLY,RA_NOVU,RA_FULL. QGate
 izostavljen (sekundaran). Celije: STAT noise0.05 n160 eps0.02;
 DEG-JAK label-noise 0.05->0.45 (PRIMARNA degradacijska celija
 za lead-lag); SAMPLE n160->20; QUORUM eps0.02->0.20.
 Nema tuninga degradacije na ovim seedovima; pilot nije radjen.

CF pragovi AR141: >=0.98 netaknuto, 0.95-0.98 stres,
 0.90-0.95 djelomican lom, <0.90 lom, <0.80 kolaps.
 tau_CF98/95/90: prvi t>=10 s 3 uzastopna CF ispod praga,
 samo ako je baseline mean CF gen0-9 >=0.98; inace floor/
 nedefiniran. Relativni tau sekundarno: 3 uzastopna
 CF-CF0<-0.05 odnosno <-0.10, CF0=mean gen0-9.
 Funkcionalni EQ lom primarno: tau_EQ prvi t>=10 gdje je
 rolling mean EQ[t:t+3]<0.5, samo ako baseline mean EQ
 gen0-9>=0.5; inace floor/nedefiniran (sustav nije bio
 funkcionalan). Apsolutna AFTER tocnost sekundarna.
 Statisticki lom sekundarno: tau_statEQ prvi t>=10 gdje je
 mean EQ[t:t+10] <= baseline_EQ-0.30 za 3 uzastopna prozora;
 nije primarni endpoint.

SPEKTAR/RIDI:
 C={CorrPen,VErr,VTransfer,Vups,VConPsi}, bez RA agregata.
 Shapley ishod EQ primarno, CF sekundarno, isti koalicijski
 pipeline kao CT-7d. S_i=|phi_i|/sum|phi|, predznaci zasebno,
 sum|phi|<1e-12 => S nedefiniran/oznacen. Primarni RIDI je
 sistemski full-universe RIDI iz S_eq. Arm RIDI sekundarno:
 restricted Shapley udjeli nad istim 5-komponentnim
 univerzumom (neaktivne phi=0) I kardinalno-neutralni omjer
 mean RIDI_arm / mean temporal-shuffle null RIDI_arm.
 H_S normaliziran log(5). RIDI=dTV^2.
 Nulli: temporal shuffle B=300, Dirichlet fit mean/var
 (alpha0=median_i[m_i(1-m_i)/max(v_i,1e-12)-1] clip
 [0.1,10000], alpha=max(m*alpha0,1e-3)) B=300, arm
 permutation sign-flip B=10000 za arm kontraste. RIDI marker
 samo ako mean RIDI ispod 2.5. percentila shuffle i Dirichlet
 nulla u primarnoj celiji na oba k i arm kontrasti pobijede
 arm-permutation uz Holm; inace deskriptivan.

LEAD-LAG/M5:
 Primarna istina XOR2 (EQ funkcionalan na pocetku), primarna
 celija DEG-JAK; AND2 i SAMPLE/QUORUM sekundarni. RIDI0=
 medijan RIDI[0:10], interpretabilan samo ako >95. percentil
 null medijana RIDI0 (veci od shuffle/Dirichlet pragova).
 tau_RIDI prvi t>=10 s 3 uzastopna RIDI<0.2*RIDI0.
 Lead prema tau_EQ i tau_CF95 zasebno. M5 prolaz samo ako
 u primarnoj celiji/istini na oba k, za barem jedan od dvaju
 unaprijed proglasenih ishoda (EQ primarno, CF95 sekundarno
 unutar M5), medijan lead>=5, P(lead>0)>=0.60 uz donju
 bootstrap CI>0.50 medju rep s oba dogadjaja, Holm sign
 test preko primarne obitelji 4 (2 ishoda x 2 k), I RIDI
 predikcija dogadjaja u (t,t+10] povrh trenutnog EQ/CF i
 H_S ima DeltaAUC>0 uz Holm u istoj obitelji. Event rate,
 n_both i cenzuriranje obvezno se izvijestaju. Sekundarne
 celije/istine Holm zasebno; barem jedna celija nije prolaz.
 UDI se ne racuna (nije definiran prije izvedbe).

Statistika upareni bootstrap 10000, CI, Holm. Artefakti:
 CF saturacija, pool_equiv, Q, uses_spur, Shapley
 degeneracije, RIDI null, event scarcity, floor baseline.
"""
import ctypes, itertools, json, math, os, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct7-ra-switchoff')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct5-corrpen-clock')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct4-motif-decomposition')
import test_a5_ct4_motif_decomposition as CT4
import test_a5_adversarial_izvan_xor as M

REPS, G = 200, 100
HERE = os.path.dirname(os.path.abspath(__file__))
GRID = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30]
TRUTHS = {'AND2': (lambda xc: xc[:, 0] & xc[:, 1], 0.25),
          'XOR2': (lambda xc: xc[:, 0] ^ xc[:, 1], 0.50)}
ENVS = ['OLD', 'NEW']
CELLS = ['STAT', 'DEG-JAK', 'SAMPLE', 'QUORUM']
ARMS = ['OFF', 'VU_ONLY', 'RA_NOVU', 'RA_FULL']
COMP = ['CorrPen', 'VErr', 'VTransfer', 'Vups', 'VConPsi']
POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.int64)
BASE_SEED = 2026121800
EPS0 = 0.02
VETO_MIN = 0.50
try:
    _PEN_LIB = ctypes.CDLL(os.path.join(HERE, 'penalty_fast.so'))
    _PEN_LIB.penalty_fast.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
        ctypes.c_void_p]
    _PEN_LIB.penalty_fast.restype = None
except OSError:
    _PEN_LIB = None


def wname(w):
    return f'W{w:g}'


# ---------------- data generation (fresh, paired CRN) ----------------
def base_draws(k, rep):
    rng = np.random.default_rng(BASE_SEED + 100000 * k + rep)
    d = {}
    d['xc_tr'] = rng.integers(0, 2, size=(M.N_TRAIN, 2))
    d['uz_tr'] = rng.random(M.N_TRAIN)
    d['ud_tr'] = rng.random((M.N_TRAIN, k))
    d['un_tr'] = rng.random(M.N_TRAIN)
    d['xc_env'] = rng.integers(0, 2, size=(80, 2))
    d['uz_env'] = rng.random(80)
    d['ud_env'] = rng.random((80, k))
    d['un_env'] = rng.random(80)
    d['uflip_env'] = rng.random((80, 2))
    for ph in ('before', 'after'):
        d[f'xc_{ph}'] = rng.integers(0, 2, size=(M.N_TEST, 2))
        d[f'uz_{ph}'] = rng.random(M.N_TEST)
        d[f'ud_{ph}'] = rng.random((M.N_TEST, k))
    return d


def make_X(xc, ud, target, agree):
    spur = np.where(ud < agree, target[:, None], 1 - target[:, None])
    return np.hstack([xc, spur]).astype(int)


def dataset(k, truth, env, dr):
    f, py = TRUTHS[truth]
    lab_tr = f(dr['xc_tr']); z_tr = (dr['uz_tr'] < py).astype(int)
    tgt_tr = lab_tr if env == 'OLD' else z_tr
    Xtr = make_X(dr['xc_tr'], dr['ud_tr'], tgt_tr, 0.90)
    ytr = np.where(dr['un_tr'] < M.LABEL_NOISE, 1 - lab_tr, lab_tr)
    # env B
    lab_env = f(dr['xc_env']); z_env = (dr['uz_env'] < py).astype(int)
    xc_env = np.where(dr['uflip_env'] < 0.04, 1 - dr['xc_env'], dr['xc_env'])
    tgt_env = lab_env if env == 'OLD' else z_env
    Xenv = make_X(xc_env, dr['ud_env'], tgt_env, 0.675)
    yenv = np.where(dr['un_env'] < M.LABEL_NOISE, 1 - lab_env, lab_env)
    evals = {}
    masks = {}
    for ph, agree in (('before', 0.90), ('after', 0.10)):
        lab = f(dr[f'xc_{ph}']); z = (dr[f'uz_{ph}'] < py).astype(int)
        X = make_X(dr[f'xc_{ph}'], dr[f'ud_{ph}'], lab, agree)
        Xz = make_X(dr[f'xc_{ph}'], dr[f'ud_{ph}'], z, agree)
        evals[ph] = (X, lab); evals[ph + '_z'] = (Xz, lab)
        masks[ph] = CT4.masks_of(X.tolist(), lab.tolist(), 2 + k)
    lit, ym, full = CT4.masks_of(Xtr.tolist(), ytr.tolist(), 2 + k)
    clean = 0
    for i, v in enumerate(lab_tr):
        if v:
            clean |= 1 << i
    d = {'lit': lit, 'ym': ym, 'full': full, 'clean': clean,
         'before': masks['before'], 'after': masks['after']}
    envB = CT4.masks_of(Xenv.tolist(), yenv.tolist(), 2 + k) + (80,)
    # decoy-label association diagnostic (train)
    spur = Xtr[:, 2:].astype(float); labf = lab_tr.astype(float)
    if spur.std() > 0 and labf.std() > 0:
        corr = np.array([np.corrcoef(spur[:, j], labf)[0, 1]
                         if spur[:, j].std() > 0 else 0.0
                         for j in range(k)])
        decoy_corr = float(np.mean(corr))
    else:
        decoy_corr = 0.0
    return d, envB, Xtr, ytr, evals, decoy_corr


# ---------------- vectorized pool evaluation ----------------
class BitPool:
    def __init__(self, cand, n_vars):
        self.n = len(cand); self.n_vars = n_vars
        ops, var, neg, ch1, ch2, depth = [], [], [], [], [], []
        self.roots = []
        for c in cand:
            self.roots.append(self._add(c['e'], ops, var, neg, ch1, ch2, depth))
        self.ops = np.array(ops); self.var = np.array(var)
        self.neg = np.array(neg, dtype=bool)
        self.ch1 = np.array(ch1); self.ch2 = np.array(ch2)
        self.depth = np.array(depth); self.roots = np.array(self.roots)
        self.by_depth = {}
        for dep in range(1, self.depth.max() + 1):
            idx = np.where(self.depth == dep)[0]
            self.by_depth[dep] = {op: idx[self.ops[idx] == op]
                                  for op in (1, 2, 3)
                                  if (self.ops[idx] == op).any()}
        self.lit_idx = np.where(self.ops == 0)[0]
        inc = np.zeros((self.n, n_vars))
        for i, c in enumerate(cand):
            for v in c['vars']:
                inc[i, v] = 1.0
        self.inc = inc
        self.nvar = np.array([max(c['nvar'], 1) for c in cand], dtype=float)
        self.equiv = np.array([c['equiv'] for c in cand], dtype=float)
        self.size = np.array([c['size'] for c in cand], dtype=float)
        self.seq = np.array([c['seq'] for c in cand])
        self.uses_spur = np.array([c['uses_spur'] for c in cand], dtype=float)
        self.errA0 = np.array([c['errA'] for c in cand], dtype=float)
        self.corrpen0 = np.array([c['corrpen'] for c in cand], dtype=float)
        self.seq_order = np.argsort(self.seq, kind='mergesort')

    def _add(self, e, ops, var, neg, ch1, ch2, depth):
        if e[0] == 'lit':
            ops.append(0); var.append(e[1]); neg.append(bool(e[2]))
            ch1.append(-1); ch2.append(-1); depth.append(0)
            return len(ops) - 1
        if e[0] == 'not':
            a = self._add(e[1], ops, var, neg, ch1, ch2, depth)
            ops.append(3); var.append(-1); neg.append(False)
            ch1.append(a); ch2.append(-1); depth.append(depth[a] + 1)
            return len(ops) - 1
        a = self._add(e[1], ops, var, neg, ch1, ch2, depth)
        b = self._add(e[2], ops, var, neg, ch1, ch2, depth)
        ops.append(1 if e[0] == 'and' else 2); var.append(-1); neg.append(False)
        ch1.append(a); ch2.append(b); depth.append(max(depth[a], depth[b]) + 1)
        return len(ops) - 1

    @staticmethod
    def pack_cols(X):
        """X [n,nvars] 0/1 -> uint64 [nvars,words], bit i = row i."""
        n, nv = X.shape
        words = (n + 63) // 64
        pad = np.zeros((nv, words * 64), dtype=np.uint8)
        pad[:, :n] = X.T.astype(np.uint8)
        packed = np.packbits(pad, axis=1, bitorder='little')
        return packed.view('<u8').reshape(nv, words)

    @staticmethod
    def pack_vec(y):
        n = len(y); words = (n + 63) // 64
        pad = np.zeros(words * 64, dtype=np.uint8); pad[:n] = y.astype(np.uint8)
        return np.packbits(pad, bitorder='little').view('<u8').reshape(words)

    def pred_words(self, X):
        n = len(X); words = (n + 63) // 64
        litw = self.pack_cols(X)
        full = np.full(words, np.uint64(0xFFFFFFFFFFFFFFFF))
        if n % 64:
            full[-1] = np.uint64((1 << (n % 64)) - 1)
        vals = np.zeros((len(self.ops), words), dtype=np.uint64)
        li = self.lit_idx
        vals[li] = litw[self.var[li]]
        ng = li[self.neg[li]]
        vals[ng] ^= full
        for dep, groups in self.by_depth.items():
            for op, idx in groups.items():
                if op == 1:
                    vals[idx] = vals[self.ch1[idx]] & vals[self.ch2[idx]]
                elif op == 2:
                    vals[idx] = vals[self.ch1[idx]] | vals[self.ch2[idx]]
                else:
                    vals[idx] = ~vals[self.ch1[idx]] & full
        return vals[self.roots]

    def err_corr(self, X, y, pred_w=None):
        n = len(y)
        if pred_w is None:
            pred_w = self.pred_words(X)
        yw = self.pack_vec(y)
        diff = (pred_w ^ yw).view(np.uint8)
        err = POP[diff].sum(axis=1) / n
        py = y.mean(); px = X.mean(axis=0)
        pxy = (X * y[:, None]).mean(axis=0)
        den = np.sqrt(px * (1 - px) * py * (1 - py))
        acorr = np.where(den > 0, np.abs((pxy - px * py) /
                                         np.where(den > 0, den, 1)), 0.0)
        corrpen = (self.inc @ acorr) / self.nvar
        return err, corrpen, pred_w


def pred_bool(pred_w, n):
    bits = np.unpackbits(pred_w.view(np.uint8), axis=1, bitorder='little')
    return bits[:, :n].astype(bool)


def ra_components(pred_w_q, y, size_q, size_min, size_max):
    """Exact CT-7 RA components, grouped by identical prediction
    pattern (VErr/VTransfer/VConPsi/penalty depend only on the
    pattern; Vups depends on individual size)."""
    q = len(size_q); n = len(y); h = n // 2
    v_ups = 1 - (size_q - size_min) / max(size_max - size_min, 1.0)
    uniq, inverse, counts = np.unique(pred_w_q, axis=0,
                                       return_inverse=True,
                                       return_counts=True)
    pb = pred_bool(uniq, n)
    v_err = (1 - (pb[:, :h] != y[:h]).mean(axis=1))[inverse]
    v_tr = (1 - (pb[:, h:] != y[h:]).mean(axis=1))[inverse]
    if q == 1:
        v_con = np.ones(1); pen = np.zeros(1)
    else:
        # Exact algebraic simplification of mean agreement with
        # other quorum members (same estimand as CT-7):
        # sum_s agree = n-ones + [2(a-ones)-(T-ones)]/(q-1),
        # a_i=sum_s p_i(s)*tot(s), T=sum_s tot(s), tot weighted
        # by pattern counts.
        ones = pb.sum(axis=1).astype(float)
        tot = counts.astype(float) @ pb.astype(float)
        a = pb.astype(np.float32) @ tot.astype(np.float32)
        v_con = ((n - ones + (2 * (a - ones) - (tot.sum() - ones)) / (q - 1)) / n)[inverse]
        if _PEN_LIB is not None:
            pen_uniq = np.empty(len(uniq), dtype=float)
            _PEN_LIB.penalty_fast(
                np.ascontiguousarray(uniq, dtype=np.uint64).ctypes.data,
                len(uniq), uniq.shape[1],
                np.ascontiguousarray(counts, dtype=np.int64).ctypes.data,
                q, n, pen_uniq.ctypes.data)
            pen = pen_uniq[inverse]
        else:
            xor = uniq[:, None, :] ^ uniq[None, :, :]
            dist = POP[xor.view(np.uint8)].sum(axis=2) / n
            rc = 2 * (1 - dist) - 1
            excess = np.maximum(0.0, rc - 0.70) / 0.30
            # subtract only the candidate itself (excess=1); duplicate
            # patterns from other candidates still count, as in CT-7.
            pen_uniq = (excess @ counts - 1.0) / (q - 1)
            pen = 0.10 * pen_uniq[inverse]
    return {'VErr': v_err, 'VTransfer': v_tr, 'Vups': v_ups,
            'VConPsi': v_con, 'penalty': pen}


def leader_idx(score, seq):
    return int(np.lexsort((seq, score))[0])


def pick_argmax(values, seq_q, veto=None):
    v = np.asarray(values, dtype=float).copy()
    if veto is not None:
        if veto.all():
            return None
        v = np.where(veto, -np.inf, v)
    return int(np.lexsort((seq_q, -v))[0])


def static_cell(pool, Xtr, ytr, cf, cf_z, acc_after=None, acc_before=None):
    score = pool.errA0 + 0.10 * pool.corrpen0
    j = int(pool.seq_order[np.argmin(score[pool.seq_order])])
    qidx = pool.seq_order[score[pool.seq_order] <= score[j] + EPS0]
    pred_w = pool.pred_words(Xtr)
    comp = ra_components(pred_w[qidx], ytr, pool.size[qidx],
                         float(pool.size.min()), float(pool.size.max()))
    seq_q = pool.seq[qidx]
    veto = comp['VConPsi'] < VETO_MIN
    base = 0.30 * comp['VErr'] + 0.25 * comp['VTransfer'] + 0.30 * comp['VConPsi']
    picks = {'OFF': j,
             'VU_ONLY': int(qidx[pick_argmax(comp['Vups'], seq_q)])}
    for w in GRID:
        p = pick_argmax(base + w * comp['Vups'] - comp['penalty'], seq_q, veto)
        picks[wname(w)] = j if p is None else int(qidx[p])
    picks['RA_NOVU'] = picks[wname(0.0)]
    picks['RA_FULL'] = picks[wname(0.15)]
    out = {'Q': int(len(qidx)), 'veto_rate': float(veto.mean()),
           'all_veto': float(veto.all()), 'leader': int(j), 'arms': {}}
    for arm, jj in picks.items():
        out['arms'][arm] = {
            'pick': int(jj), 'cf': float(cf[jj]), 'cf_z': float(cf_z[jj]),
            'acc_after': float(acc_after[jj]) if acc_after is not None else float('nan'),
            'acc_before': float(acc_before[jj]) if acc_before is not None else float('nan'),
            'equiv': float(pool.equiv[jj]), 'size': float(pool.size[jj]),
            'nvar': float(pool.nvar[jj]),
            'uses_spur': float(pool.uses_spur[jj]),
            'flip': float(jj != j)}
    return out


# ---------------- Shapley coalition pipeline ----------------
SUBSETS = list(range(32))
SHAP_W = {}
for s in range(32):
    r = bin(s).count('1')
    if r < 5:
        SHAP_W[s] = math.factorial(r) * math.factorial(5 - r - 1) / math.factorial(5)


def shapley(v, active=(0, 1, 2, 3, 4)):
    """v: dict/array over global coalition bitmask (bits=COMP idx).
    Restricted Shapley over active components; inactive phi=0."""
    phi = np.zeros(5)
    act = list(active); m = len(act)
    for i in act:
        tot = 0.0
        others = [a for a in act if a != i]
        for r in range(m):
            w = math.factorial(r) * math.factorial(m - r - 1) / math.factorial(m)
            for S in itertools.combinations(others, r):
                mask = sum(1 << a for a in S)
                tot += w * (v[mask | (1 << i)] - v[mask])
        phi[i] = tot
    return phi


def shares(phi):
    denom = np.abs(phi).sum()
    if denom < 1e-12:
        return np.full(5, np.nan), True
    return np.abs(phi) / denom, False


def coalition_state(pool, X, y, eps, cf, pred_w=None):
    err, corrpen, pred_w = pool.err_corr(X, y, pred_w)
    pick_by = np.empty(32, dtype=int)
    quorum_info = {}
    for corr_active in (0, 1):
        base_score = err + (0.10 * corrpen if corr_active else 0.0)
        j = int(pool.seq_order[np.argmin(base_score[pool.seq_order])])
        qidx = pool.seq_order[base_score[pool.seq_order] <= base_score[j] + eps]
        comp = ra_components(pred_w[qidx], y, pool.size[qidx],
                             float(pool.size.min()), float(pool.size.max()))
        # term columns for RA subsets bits [VErr,VTransfer,Vups,VConPsi]
        terms = np.column_stack([
            0.30 * comp['VErr'], 0.25 * comp['VTransfer'],
            0.15 * comp['Vups'], 0.30 * comp['VConPsi'] - comp['penalty']])
        subset_mat = np.array([[1.0 if (s >> b) & 1 else 0.0
                                for s in range(16)] for b in range(4)])
        scores = terms @ subset_mat
        veto = comp['VConPsi'] < VETO_MIN
        for s in range(16):
            if s == 0:
                pick_by[corr_active | (s << 1)] = j
                continue
            col = scores[:, s].copy()
            if (s >> 3) & 1:
                if veto.all():
                    pick_by[corr_active | (s << 1)] = j
                    continue
                col = np.where(veto, -np.inf, col)
            pick_by[corr_active | (s << 1)] = int(qidx[int(np.argmax(col))])
        quorum_info[corr_active] = {
            'j': j, 'qidx': qidx, 'comp': comp,
            'veto_rate': float(veto.mean())}
    v_cf = cf[pick_by]; v_eq = pool.equiv[pick_by]
    phi_cf = shapley(v_cf); phi_eq = shapley(v_eq)
    S_cf, undef_cf = shares(phi_cf); S_eq, undef_eq = shares(phi_eq)
    def entropy(S):
        if np.isnan(S).any():
            return np.nan
        p = S[S > 0]
        return float(-(p * np.log(p)).sum() / math.log(5))
    # influence-share in full CorrPen quorum
    qi = quorum_info[1]; qidx = qi['qidx']; comp = qi['comp']
    if len(qidx) >= 2:
        terms5 = np.column_stack([
            -0.10 * corrpen[qidx], 0.30 * comp['VErr'],
            0.25 * comp['VTransfer'], 0.15 * comp['Vups'],
            0.30 * comp['VConPsi'] - comp['penalty']])
        total = terms5.sum(axis=1)
        covs = ((terms5 - terms5.mean(axis=0))
                * (total - total.mean())[:, None]).mean(axis=0)
        denom = np.abs(covs).sum()
        S_inf = np.abs(covs) / denom if denom >= 1e-12 else np.full(5, np.nan)
    else:
        S_inf = np.full(5, np.nan)
    active_sets = {'OFF': (0,), 'VU_ONLY': (0, 3),
                   'RA_NOVU': (0, 1, 2, 4), 'RA_FULL': (0, 1, 2, 3, 4)}
    S_arm = {}; phi_arm = {}
    for arm, act in active_sets.items():
        ph = shapley(v_eq, act); phi_arm[arm] = ph
        S_arm[arm], _ = shares(ph)
    arm_pick = {'OFF': pick_by[1], 'VU_ONLY': pick_by[1 | (1 << 3)],
                'RA_NOVU': pick_by[1 | (1 << 1) | (1 << 2) | (1 << 4)],
                'RA_FULL': pick_by[31]}
    return {'pick_by': pick_by, 'arm_pick': arm_pick,
            'phi_cf': phi_cf, 'phi_eq': phi_eq, 'S_cf': S_cf, 'S_eq': S_eq,
            'H_cf': entropy(S_eq), 'H_eq': entropy(S_eq), 'S_inf': S_inf, 'S_arm': S_arm,
            'phi_arm': phi_arm, 'undef_cf': undef_cf, 'undef_eq': undef_eq,
            'Q_cp': int(len(quorum_info[1]['qidx'])),
            'Q_err': int(len(quorum_info[0]['qidx'])),
            'veto_rate': quorum_info[1]['veto_rate'],
            'shapley_sum_err': float(phi_eq.sum() - (v_eq[31] - v_eq[0])),
            'shapley_sum_err_cf': float(phi_cf.sum() - (v_cf[31] - v_cf[0]))}


def clock_rep(k, rep, pools, cfs, accs):
    """pools/cfs/accs: dict truth -> BitPool/cf/acc_after (NEW only)."""
    rng = np.random.default_rng(BASE_SEED + 900000 + 100000 * k + rep)
    xc = rng.integers(0, 2, size=(G, M.N_TRAIN, 2))
    uz = rng.random((G, M.N_TRAIN))
    ud = rng.random((G, M.N_TRAIN, k))
    un = rng.random((G, M.N_TRAIN))
    out = {}
    for truth in TRUTHS:
        f, py = TRUTHS[truth]
        pool = pools[truth]; cf = cfs[truth]; acc_after = accs[truth]
        X_by_gen = []; pred_by_gen = []
        for g in range(G):
            lab = f(xc[g]); z = (uz[g] < py).astype(int)
            X = make_X(xc[g], ud[g], z, 0.90)
            X_by_gen.append(X)
            pred_by_gen.append(pool.pred_words(X))
        for cell in CELLS:
            arm_cf = np.zeros((len(ARMS), G)); arm_eq = np.zeros((len(ARMS), G))
            arm_acc = np.zeros((len(ARMS), G))
            S = np.full((G, 5), np.nan); S_cf = np.full((G, 5), np.nan)
            S_inf = np.full((G, 5), np.nan)
            phi = np.zeros((G, 5)); phi_cf = np.zeros((G, 5))
            S_arm = np.full((len(ARMS), G, 5), np.nan)
            H = np.full(G, np.nan); Q = np.zeros(G); veto = np.zeros(G)
            undef = np.zeros(G); shap_err = np.zeros(G)
            for g in range(G):
                lab = f(xc[g])
                if cell == 'DEG-JAK':
                    noise = 0.05 + 0.40 * g / (G - 1)
                else:
                    noise = 0.05
                n_g = int(round(160 - 140 * g / (G - 1))) if cell == 'SAMPLE' else M.N_TRAIN
                X = X_by_gen[g][:n_g]
                y = np.where(un[g][:n_g] < noise, 1 - lab[:n_g], lab[:n_g])
                eps = 0.02 + 0.18 * g / (G - 1) if cell == 'QUORUM' else EPS0
                pred_w = pool.pred_words(X) if cell == 'SAMPLE' else pred_by_gen[g]
                st = coalition_state(pool, X, y, eps, cf, pred_w=pred_w)
                for ai, arm in enumerate(ARMS):
                    jj = st['arm_pick'][arm]
                    arm_cf[ai, g] = cf[jj]; arm_eq[ai, g] = pool.equiv[jj]
                    arm_acc[ai, g] = acc_after[jj]
                    S_arm[ai, g] = st['S_arm'][arm]
                S[g] = st['S_eq']; S_cf[g] = st['S_cf']; S_inf[g] = st['S_inf']
                phi[g] = st['phi_eq']; phi_cf[g] = st['phi_cf']
                H[g] = st['H_eq']; Q[g] = st['Q_cp']; veto[g] = st['veto_rate']
                undef[g] = float(st['undef_eq']); shap_err[g] = st['shapley_sum_err']
            pre = f'{truth}_{cell}'
            out[pre + '_arm_cf'] = arm_cf; out[pre + '_arm_eq'] = arm_eq
            out[pre + '_arm_acc'] = arm_acc
            out[pre + '_S'] = S; out[pre + '_S_cf'] = S_cf
            out[pre + '_S_inf'] = S_inf; out[pre + '_phi'] = phi
            out[pre + '_phi_cf'] = phi_cf; out[pre + '_S_arm'] = S_arm
            out[pre + '_H'] = H; out[pre + '_Q'] = Q
            out[pre + '_veto'] = veto; out[pre + '_undef'] = undef
            out[pre + '_shap_err'] = shap_err
    return out


def run_rep(args):
    k, rep = args
    dr = base_draws(k, rep)
    static = {}
    pools = {}; cfs = {}; accs = {}
    for truth in TRUTHS:
        static[truth] = {}
        for env in ENVS:
            d, envB, Xtr, ytr, evals, decoy_corr = dataset(k, truth, env, dr)
            cand, generated = CT4.build_candidates(k, d, envB, truth)
            pool = BitPool(cand, 2 + k)
            def acc(ph):
                X, y = evals[ph]
                err, _, _ = pool.err_corr(X, y)
                return 1 - err
            ab, aa = acc('before'), acc('after')
            cf = aa / np.where(ab > 0, ab, np.nan)
            abz, aaz = acc('before_z'), acc('after_z')
            cf_z = aaz / np.where(abz > 0, abz, np.nan)
            cell = static_cell(pool, Xtr, ytr, cf, cf_z, aa, ab)
            cell['generated'] = bool(generated)
            cell['pool_equiv'] = bool(pool.equiv.max() > 0.5)
            cell['pool_size'] = int(len(cand))
            cell['decoy_label_corr'] = float(decoy_corr)
            static[truth][env] = cell
            if env == 'NEW':
                pools[truth] = pool; cfs[truth] = cf; accs[truth] = aa
    clock = clock_rep(k, rep, pools, cfs, accs)
    return {'k': k, 'rep': rep, 'static': static, 'clock': clock}


# ---------------- statistics ----------------
def boot_diff(a, b, rng, B=10000):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    diff = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return {'d': float(a.mean() - b.mean()),
            'ci': [float(np.percentile(diff, 2.5)),
                   float(np.percentile(diff, 97.5))],
            'p': float(min(1.0, 2 * min((diff <= 0).mean(),
                                        (diff >= 0).mean())))}


def boot_mean_ci(a, rng, B=10000):
    a = np.asarray(a, dtype=float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    bm = a[idx].mean(axis=1)
    return [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]


def holm(pvals):
    return [float(x) for x in CT4.holm(list(pvals))]


def sanitize(o):
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def arm_arr(cells, arm, field):
    return np.array([c['arms'][arm][field] for c in cells], dtype=float)


def analyze_static(k, reps, rng):
    out = {}
    for truth in TRUTHS:
        out[truth] = {}
        for env in ENVS:
            cells = [r['static'][truth][env] for r in reps]
            co = {'generated_n': int(sum(c['generated'] for c in cells)),
                  'pool_equiv_n': int(sum(c['pool_equiv'] for c in cells)),
                  'pool_size_mean': float(np.mean([c['pool_size'] for c in cells])),
                  'Q_median': float(np.median([c['Q'] for c in cells])),
                  'Q_mean': float(np.mean([c['Q'] for c in cells])),
                  'veto_rate': float(np.mean([c['veto_rate'] for c in cells])),
                  'decoy_label_corr': float(np.mean(
                      [c['decoy_label_corr'] for c in cells])),
                  'arms': {}, 'diffs': {}}
            arms = ['OFF', 'VU_ONLY', 'RA_NOVU', 'RA_FULL'] + [wname(w) for w in GRID]
            for arm in arms:
                co['arms'][arm] = {
                    'cf': float(arm_arr(cells, arm, 'cf').mean()),
                    'cf_ci': boot_mean_ci(arm_arr(cells, arm, 'cf'), rng),
                    'cf_z': float(arm_arr(cells, arm, 'cf_z').mean()),
                    'acc_after': float(arm_arr(cells, arm, 'acc_after').mean()),
                    'acc_before': float(arm_arr(cells, arm, 'acc_before').mean()),
                    'equiv_n': int(arm_arr(cells, arm, 'equiv').sum()),
                    'equiv': float(arm_arr(cells, arm, 'equiv').mean()),
                    'size': float(arm_arr(cells, arm, 'size').mean()),
                    'uses_spur': float(arm_arr(cells, arm, 'uses_spur').mean()),
                    'flip': float(arm_arr(cells, arm, 'flip').mean())}
            for a, b in [('RA_FULL', 'RA_NOVU'), ('VU_ONLY', 'OFF'),
                         ('RA_FULL', 'OFF'), ('RA_NOVU', 'OFF'),
                         ('RA_FULL', 'VU_ONLY')]:
                for field in ('cf', 'equiv', 'acc_after'):
                    co['diffs'][f'{a}-{b}_{field}'] = boot_diff(
                        arm_arr(cells, a, field), arm_arr(cells, b, field), rng)
            # grid vs OFF + Holm family 11 per endpoint
            for field in ('cf', 'equiv'):
                ps = []
                for w in GRID:
                    st = boot_diff(arm_arr(cells, wname(w), field),
                                   arm_arr(cells, 'OFF', field), rng)
                    co['diffs'][f'{wname(w)}-OFF_{field}'] = st
                    ps.append(st['p'])
                for w, pa in zip(GRID, holm(ps)):
                    co['diffs'][f'{wname(w)}-OFF_{field}']['p_holm11'] = pa
            # saturation identical picks
            full_pick = np.array([c['arms']['RA_FULL']['pick'] for c in cells])
            co['identical_to_full'] = {
                wname(w): float(np.mean(
                    np.array([c['arms'][wname(w)]['pick'] for c in cells])
                    == full_pick)) for w in GRID}
            # retention
            off = arm_arr(cells, 'OFF', 'cf'); ref = arm_arr(cells, 'RA_FULL', 'cf')
            denom = float(ref.mean() - off.mean())
            denom_ci = boot_diff(ref, off, rng)['ci']
            ret_ok = denom >= 0.02 and denom_ci[0] > 0
            co['retention'] = {'denom': denom, 'denom_ci': denom_ci,
                               'defined': bool(ret_ok), 'arms': {}}
            if ret_ok:
                idx = rng.integers(0, len(cells), size=(10000, len(cells)))
                denom_b = ref[idx].mean(axis=1) - off[idx].mean(axis=1)
                for w in GRID:
                    a = arm_arr(cells, wname(w), 'cf')
                    ratio = (a[idx].mean(axis=1) - off[idx].mean(axis=1)) / denom_b
                    co['retention']['arms'][wname(w)] = {
                        'retention': float((a.mean() - off.mean()) / denom),
                        'ci': [float(np.percentile(ratio, 2.5)),
                               float(np.percentile(ratio, 97.5))]}
            out[truth][env] = co
    return out


def ridi_from_S(S):
    """S [...,G,5] -> RIDI [...,G-1], NaN where undefined."""
    d = np.diff(S, axis=-2)
    tv = 0.5 * np.nansum(np.abs(d), axis=-1)
    bad = np.isnan(S[..., :-1, :]).any(axis=-1) | np.isnan(S[..., 1:, :]).any(axis=-1)
    return np.where(bad, np.nan, tv ** 2)


def null_ridi(S, rng, B=300):
    """S [R,G,5]. Temporal shuffle + Dirichlet nulls.
    Returns dict with null mean-RIDI arrays and RIDI0 arrays."""
    R, Gg, _ = S.shape
    valid = ~np.isnan(S).any(axis=2)
    means_shuf = []; ridi0_shuf = []
    for _ in range(B):
        idx = np.argsort(rng.random((R, Gg)), axis=1)
        Ss = np.take_along_axis(S, idx[:, :, None], axis=1)
        rr = ridi_from_S(Ss)
        means_shuf.append(np.nanmean(rr))
        ridi0_shuf.append(np.nanmedian(np.nanmedian(rr[:, :10], axis=1)))
    flat = S[valid]
    m = flat.mean(axis=0); v = flat.var(axis=0)
    alpha0_raw = m * (1 - m) / np.maximum(v, 1e-12) - 1
    alpha0 = float(np.clip(np.median(alpha0_raw), 0.1, 10000.0))
    alpha = np.maximum(m * alpha0, 1e-3)
    means_dir = []; ridi0_dir = []
    for _ in range(B):
        gam = rng.gamma(shape=alpha, size=(R, Gg, 5))
        Sd = gam / gam.sum(axis=2, keepdims=True)
        # mask same undefined positions as observed for comparability
        Sd = np.where(valid[:, :, None], Sd, np.nan)
        rr = ridi_from_S(Sd)
        means_dir.append(np.nanmean(rr))
        ridi0_dir.append(np.nanmedian(np.nanmedian(rr[:, :10], axis=1)))
    return {'shuffle_mean': np.array(means_shuf),
            'dirichlet_mean': np.array(means_dir),
            'shuffle_ridi0': np.array(ridi0_shuf),
            'dirichlet_ridi0': np.array(ridi0_dir),
            'dirichlet_alpha': alpha, 'dirichlet_alpha0': alpha0,
            'S_mean': m, 'S_var': v}


def tau_first_3(cond, start=10):
    """cond [R,G] bool -> tau per rep, G if censored/never."""
    R, Gg = cond.shape
    tau = np.full(R, Gg, dtype=float)
    for t in range(start, Gg - 2):
        hit = cond[:, t] & cond[:, t + 1] & cond[:, t + 2]
        new = hit & (tau == Gg)
        tau[new] = t
    return tau


def paired_auc(a, b):
    return float(np.mean((a > b) + 0.5 * (a == b)))


def sign_flip_p(diff, rng, B=10000):
    diff = np.asarray(diff, dtype=float)
    obs = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(B, len(diff)))
    null = np.abs((signs * diff).mean(axis=1))
    return float((1 + (null >= obs).sum()) / (B + 1))


def logistic_fit(X, y, l2=1e-4, iters=100):
    X = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        z = X @ beta
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        W = p * (1 - p) + 1e-9
        grad = X.T @ (y - p) - l2 * beta
        hess = (X * W[:, None]).T @ X + l2 * np.eye(len(beta))
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def auc_score(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    pos = y > 0.5; npos = int(pos.sum()); nneg = int((~pos).sum())
    if npos == 0 or nneg == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    srt = s[order]
    # average ranks via unique boundaries (vectorized)
    _, first, counts = np.unique(srt, return_index=True, return_counts=True)
    avg_rank_sorted = np.repeat(first + (counts - 1) / 2.0, counts)
    ranks = np.empty(len(s)); ranks[order] = avg_rank_sorted
    return float((ranks[pos].sum() - npos * (npos - 1) / 2) / (npos * nneg))


def prediction_test(ridi, cf_full, H, tau_cf, rng, eq_full=None):
    """Grouped 5-fold CV by rep; event tau in (t,t+10].
    Features at t: RIDI[t-1] (known at t), CF[t], EQ[t], H[t]."""
    R = ridi.shape[0]
    rows = []
    for rep in range(R):
        for t in range(10, 90):
            if tau_cf[rep] <= t:
                continue
            if np.isnan(ridi[rep, t-1]) or np.isnan(H[rep, t]):
                continue
            rows.append((rep, t, float(t < tau_cf[rep] <= t + 10),
                         ridi[rep, t-1], cf_full[rep, t], H[rep, t],
                         eq_full[rep, t] if eq_full is not None else 0.0))
    if len(rows) < 100 or len(set(r[2] for r in rows)) < 2:
        return {'n': len(rows), 'defined': False}
    arr = np.array(rows, dtype=float)
    reps_id = arr[:, 0].astype(int); y = arr[:, 2]
    feats_base = arr[:, 4:7]; feats_full = arr[:, 3:7]
    def cv_auc(feats):
        pred = np.full(len(y), np.nan)
        folds = np.arange(R) % 5
        for fold in range(5):
            test_rep = folds == fold
            tr = ~test_rep[reps_id]; te = test_rep[reps_id]
            if len(set(y[tr])) < 2 or te.sum() == 0:
                continue
            mu = feats[tr].mean(axis=0); sd = feats[tr].std(axis=0)
            sd[sd == 0] = 1.0
            beta = logistic_fit((feats[tr] - mu) / sd, y[tr])
            Xte = np.column_stack([np.ones(te.sum()),
                                   (feats[te] - mu) / sd])
            pred[te] = 1 / (1 + np.exp(-np.clip(Xte @ beta, -30, 30)))
        ok = ~np.isnan(pred)
        return auc_score(y[ok], pred[ok]), pred
    auc_base, pred_base = cv_auc(feats_base)
    auc_full, pred_full = cv_auc(feats_full)
    # cluster bootstrap by rep for DeltaAUC (predictions fixed)
    deltas = []
    uniq = np.unique(reps_id)
    for _ in range(2000):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(reps_id == c)[0] for c in chosen])
        if len(set(y[idx])) < 2:
            continue
        deltas.append(auc_score(y[idx], pred_full[idx])
                      - auc_score(y[idx], pred_base[idx]))
    deltas = np.array(deltas)
    return {'n': int(len(rows)), 'events': int(y.sum()), 'defined': True,
            'auc_base_EQ_CF_H': float(auc_base), 'auc_full_RIDI_EQ_CF_H': float(auc_full),
            'delta_auc': float(auc_full - auc_base),
            'delta_auc_ci': [float(np.percentile(deltas, 2.5)),
                             float(np.percentile(deltas, 97.5))],
            'p': float(min(1.0, 2 * min((deltas <= 0).mean(),
                                        (deltas >= 0).mean())))}


def lead_stats(tau_event, tau_ridi, rng):
    both = (~np.isnan(tau_ridi)) & (tau_ridi < G - 1) & (tau_event < G)
    lead = tau_event[both] - tau_ridi[both]
    if len(lead) >= 10:
        idx = rng.integers(0, len(lead), size=(10000, len(lead)))
        p_lead = float(np.mean(lead > 0))
        p_ci = [float(np.percentile((lead[idx] > 0).mean(axis=1), 2.5)),
                float(np.percentile((lead[idx] > 0).mean(axis=1), 97.5))]
        npos = int((lead > 0).sum()); nneg = int((lead < 0).sum()); nn = npos + nneg
        if nn > 0:
            tail = sum(math.comb(nn, i) for i in range(npos, nn + 1)) / 2 ** nn
            p_sign = float(min(1.0, 2 * min(tail, 1 - tail + math.comb(nn, npos) / 2 ** nn)))
        else:
            p_sign = 1.0
        return {'n_both': int(len(lead)), 'median_lead': float(np.median(lead)),
                'mean_lead': float(np.mean(lead)), 'p_lead_pos': p_lead,
                'p_lead_pos_ci': p_ci, 'p_sign': p_sign}
    return {'n_both': int(len(lead)), 'median_lead': None, 'mean_lead': None,
            'p_lead_pos': None, 'p_lead_pos_ci': None, 'p_sign': 1.0}


def tau_rolling_below(x, thresh, baseline_min):
    """x [R,G]; first t>=10 rolling mean x[t:t+3]<thresh, only if
    baseline mean x[:,:10]>=baseline_min; else NaN floor."""
    R = x.shape[0]
    base = x[:, :10].mean(axis=1)
    roll = np.stack([x[:, t:t+3].mean(axis=1) for t in range(G - 2)], axis=1)
    tau = np.full(R, float(G))
    for t in range(10, G - 2):
        hit = (roll[:, t] < thresh) & (tau == G)
        tau[hit] = t
    tau = np.where(base >= baseline_min, tau, np.nan)
    return tau, base


def tau_sustained_drop(x, drop=0.30):
    """Statistical lom secondary: mean next10 <= baseline-drop for
    3 consecutive windows, t>=10; NaN if baseline<0.5."""
    R = x.shape[0]
    base = x[:, :10].mean(axis=1)
    win = np.stack([x[:, t:t+10].mean(axis=1) for t in range(G - 9)], axis=1)
    cond = win <= (base - drop)[:, None]
    tau = tau_first_3(cond)
    tau = np.where(base >= 0.5, tau, np.nan)
    return tau


def analyze_clock(k, reps, rng):
    out = {}
    for truth in TRUTHS:
        out[truth] = {}
        for cell in CELLS:
            pre = f'{truth}_{cell}'
            S = np.stack([r['clock'][pre + '_S'] for r in reps])
            S_cf = np.stack([r['clock'][pre + '_S_cf'] for r in reps])
            S_inf = np.stack([r['clock'][pre + '_S_inf'] for r in reps])
            S_arm = np.stack([r['clock'][pre + '_S_arm'] for r in reps])
            phi = np.stack([r['clock'][pre + '_phi'] for r in reps])
            arm_cf = np.stack([r['clock'][pre + '_arm_cf'] for r in reps])
            arm_eq = np.stack([r['clock'][pre + '_arm_eq'] for r in reps])
            arm_acc = np.stack([r['clock'][pre + '_arm_acc'] for r in reps])
            H = np.stack([r['clock'][pre + '_H'] for r in reps])
            Q = np.stack([r['clock'][pre + '_Q'] for r in reps])
            undef = np.stack([r['clock'][pre + '_undef'] for r in reps])
            shap_err = np.stack([r['clock'][pre + '_shap_err'] for r in reps])
            ridi = ridi_from_S(S)
            ridi_cf = ridi_from_S(S_cf)
            ridi_inf = ridi_from_S(S_inf)
            ridi_arm = np.stack([ridi_from_S(S_arm[:, ai]) for ai in range(4)], axis=1)
            nulls = null_ridi(S, rng, B=300)
            obs_mean_ridi = float(np.nanmean(ridi))
            null95_ridi0 = float(max(np.percentile(nulls['shuffle_ridi0'], 95),
                                     np.percentile(nulls['dirichlet_ridi0'], 95)))
            ridi0 = np.nanmedian(ridi[:, :10], axis=1)
            interpretable = ridi0 > null95_ridi0
            tau_ridi_raw = tau_first_3(
                np.where(np.isnan(ridi), False, ridi < 0.2 * ridi0[:, None]))
            tau_ridi = np.where(interpretable, tau_ridi_raw, np.nan)
            ai_full = ARMS.index('RA_FULL')
            cf_full = arm_cf[:, ai_full]; eq_full = arm_eq[:, ai_full]
            tau_eq, base_eq = tau_rolling_below(eq_full, 0.5, 0.5)
            tau_cf98, base_cf = tau_rolling_below(cf_full, 0.98, 0.98)
            tau_cf95, _ = tau_rolling_below(cf_full, 0.95, 0.98)
            tau_cf90, _ = tau_rolling_below(cf_full, 0.90, 0.98)
            tau_cf80, _ = tau_rolling_below(cf_full, 0.80, 0.98)
            tau_rel05, _ = tau_rolling_below(cf_full - base_cf[:, None], -0.05, -1e9)
            tau_rel10, _ = tau_rolling_below(cf_full - base_cf[:, None], -0.10, -1e9)
            # relative taus only meaningful if baseline CF>=0.98
            tau_rel05 = np.where(base_cf >= 0.98, tau_rel05, np.nan)
            tau_rel10 = np.where(base_cf >= 0.98, tau_rel10, np.nan)
            tau_stat = tau_sustained_drop(eq_full, 0.30)
            def event_frac(tau):
                valid = ~np.isnan(tau)
                return {'valid_frac': float(valid.mean()),
                        'event_frac_valid': float(np.mean(tau[valid] < G)) if valid.any() else None,
                        'event_n': int(np.sum(tau[valid] < G)) if valid.any() else 0,
                        'median_event': float(np.median(tau[valid & (tau < G)])) if np.any(valid & (tau < G)) else None}
            lead_eq = lead_stats(tau_eq, tau_ridi, rng)
            lead_cf95 = lead_stats(tau_cf95, tau_ridi, rng)
            pred_eq = prediction_test(ridi, cf_full, H, np.where(np.isnan(tau_eq), G, tau_eq), rng, eq_full=eq_full)
            pred_cf = prediction_test(ridi, cf_full, H, np.where(np.isnan(tau_cf95), G, tau_cf95), rng, eq_full=eq_full)
            # arm RIDI + cardinal-neutral null ratio
            mean_ridi_arm = np.nanmean(ridi_arm, axis=2)
            arm_null_ratio = {}
            for ai, arm in enumerate(ARMS):
                Sa = S_arm[:, ai]
                if np.isnan(Sa).all():
                    arm_null_ratio[arm] = None; continue
                null_means = []
                for _ in range(100):
                    idx = np.argsort(rng.random((Sa.shape[0], G)), axis=1)
                    Ss = np.take_along_axis(Sa, idx[:, :, None], axis=1)
                    null_means.append(np.nanmean(ridi_from_S(Ss)))
                nm = float(np.nanmean(null_means))
                arm_null_ratio[arm] = float(np.nanmean(ridi_arm[:, ai]) / nm) if nm > 0 else None
            mean_cf_arm = arm_cf.mean(axis=2); mean_eq_arm = arm_eq.mean(axis=2)
            mean_H = np.nanmean(H, axis=1)
            contrasts = {}
            for a, b in [('OFF', 'VU_ONLY'), ('OFF', 'RA_FULL'), ('VU_ONLY', 'RA_FULL')]:
                ai, bi = ARMS.index(a), ARMS.index(b)
                diff = mean_ridi_arm[:, ai] - mean_ridi_arm[:, bi]
                ok = ~np.isnan(diff); diff = diff[ok]
                dz = float(diff.mean() / diff.std(ddof=1)) if len(diff) > 1 and diff.std(ddof=1) > 0 else 0.0
                cov = np.column_stack([(mean_eq_arm[:, ai] - mean_eq_arm[:, bi])[ok],
                                       (mean_cf_arm[:, ai] - mean_cf_arm[:, bi])[ok],
                                       mean_H[ok]])
                cov_c = cov - cov.mean(axis=0)
                Xadj = np.column_stack([np.ones(ok.sum()), cov_c])
                try:
                    beta, *_ = np.linalg.lstsq(Xadj, diff, rcond=None)
                    idxb = rng.integers(0, len(diff), size=(2000, len(diff)))
                    intercepts = []
                    for ii in idxb:
                        bb, *_ = np.linalg.lstsq(Xadj[ii], diff[ii], rcond=None)
                        intercepts.append(bb[0])
                    intercepts = np.array(intercepts)
                    adj = {'intercept_centered': float(beta[0]),
                           'ci': [float(np.percentile(intercepts, 2.5)),
                                  float(np.percentile(intercepts, 97.5))]}
                except np.linalg.LinAlgError:
                    adj = {'intercept_centered': None, 'ci': None}
                contrasts[f'{a}-{b}'] = {
                    'mean_diff': float(diff.mean()) if len(diff) else None,
                    'paired_auc': paired_auc(mean_ridi_arm[ok, ai], mean_ridi_arm[ok, bi]) if ok.any() else None,
                    'dz': dz, 'p_perm': sign_flip_p(diff, rng) if len(diff) else 1.0,
                    'adjusted_centered': adj,
                    'structural': bool(a == 'OFF' or b == 'OFF')}
            cf_bands = {
                'ge_0.98': float(np.mean(cf_full >= 0.98)),
                '0.95_0.98': float(np.mean((cf_full >= 0.95) & (cf_full < 0.98))),
                '0.90_0.95': float(np.mean((cf_full >= 0.90) & (cf_full < 0.95))),
                '0.80_0.90': float(np.mean((cf_full >= 0.80) & (cf_full < 0.90))),
                'lt_0.80': float(np.mean(cf_full < 0.80))}
            co = {
                'arm_cf_mean': {arm: float(arm_cf[:, ai].mean()) for ai, arm in enumerate(ARMS)},
                'arm_eq_mean': {arm: float(arm_eq[:, ai].mean()) for ai, arm in enumerate(ARMS)},
                'arm_acc_after_mean': {arm: float(arm_acc[:, ai].mean()) for ai, arm in enumerate(ARMS)},
                'baseline_eq_mean': float(base_eq.mean()), 'baseline_cf_mean': float(base_cf.mean()),
                'cf_bands_ra_full': cf_bands,
                'Q_median': float(np.median(Q)), 'Q_mean': float(Q.mean()),
                'undef_rate': float(undef.mean()),
                'shapley_max_abs_sum_err': float(np.max(np.abs(shap_err))),
                'S_mean': [float(x) for x in np.nanmean(S, axis=(0, 1))],
                'phi_mean': [float(x) for x in phi.mean(axis=(0, 1))],
                'phi_sign_pos_rate': [float(x) for x in (phi > 0).mean(axis=(0, 1))],
                'H_mean': float(np.nanmean(H)),
                'ridi_mean': obs_mean_ridi, 'ridi_median': float(np.nanmedian(ridi)),
                'ridi_cf_mean': float(np.nanmean(ridi_cf)),
                'ridi_inf_mean': float(np.nanmean(ridi_inf)),
                'ridi_arm_mean': {arm: float(np.nanmean(ridi_arm[:, ai])) for ai, arm in enumerate(ARMS)},
                'ridi_arm_null_ratio': arm_null_ratio,
                'null': {
                    'shuffle_mean_p2_5': float(np.percentile(nulls['shuffle_mean'], 2.5)),
                    'shuffle_mean_p97_5': float(np.percentile(nulls['shuffle_mean'], 97.5)),
                    'dirichlet_mean_p2_5': float(np.percentile(nulls['dirichlet_mean'], 2.5)),
                    'dirichlet_mean_p97_5': float(np.percentile(nulls['dirichlet_mean'], 97.5)),
                    'dirichlet_alpha': [float(x) for x in nulls['dirichlet_alpha']],
                    'dirichlet_alpha0': float(nulls['dirichlet_alpha0']),
                    'null95_ridi0': null95_ridi0,
                    'beats_shuffle_low': bool(obs_mean_ridi < np.percentile(nulls['shuffle_mean'], 2.5)),
                    'beats_dirichlet_low': bool(obs_mean_ridi < np.percentile(nulls['dirichlet_mean'], 2.5))},
                'ridi0_median': float(np.nanmedian(ridi0)),
                'interpretable_frac': float(interpretable.mean()),
                'tau_ridi_event': event_frac(np.where(interpretable, tau_ridi_raw, np.nan)),
                'tau_eq': event_frac(tau_eq), 'tau_cf98': event_frac(tau_cf98),
                'tau_cf95': event_frac(tau_cf95), 'tau_cf90': event_frac(tau_cf90),
                'tau_cf80': event_frac(tau_cf80), 'tau_rel05': event_frac(tau_rel05),
                'tau_rel10': event_frac(tau_rel10), 'tau_stat_eq': event_frac(tau_stat),
                'lead_eq': lead_eq, 'lead_cf95': lead_cf95,
                'prediction_eq': pred_eq, 'prediction_cf95': pred_cf,
                'm4_contrasts': contrasts}
            out[truth][cell] = co
    return out



def main():
    quick = '--quick' in sys.argv
    analyze_only = '--analyze' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') else [8, 16]
    print('CT-8 EQ-primary, stvarno, prijedlog nije kanon, kriteriji prije pokretanja'
          + (' [QUICK]' if quick else ''), flush=True)
    if quick:
        for k in ks:
            reps = [run_rep((k, rep)) for rep in range(2)]
            for r in reps:
                print(k, r['rep'],
                      {t: {e: (round(r['static'][t][e]['arms']['RA_FULL']['cf'], 3),
                                r['static'][t][e]['arms']['RA_FULL']['equiv'],
                                r['static'][t][e]['Q'])
                           for e in ENVS} for t in TRUTHS},
                      'clock S mean XOR2_STAT',
                      np.nanmean(r['clock']['XOR2_STAT_S'], axis=0),
                      'shap err max',
                      float(np.max(np.abs(r['clock']['XOR2_STAT_shap_err']))))
        return
    if not analyze_only:
        for k in ks:
            chunk_dir = f'{HERE}/cache_k{k}'
            os.makedirs(chunk_dir, exist_ok=True)
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                for start in range(0, REPS, 10):
                    path = f'{chunk_dir}/chunk_{start:03d}.npz'
                    jpath = f'{chunk_dir}/chunk_{start:03d}.json'
                    if os.path.exists(path) and os.path.exists(jpath):
                        print(f'k={k} chunk {start} cache', flush=True)
                        continue
                    args = [(k, rep) for rep in range(start, min(start + 10, REPS))]
                    reps = p.map(run_rep, args)
                    arrays = {}
                    for r in reps:
                        for key, val in r['clock'].items():
                            arrays.setdefault(key, []).append(val)
                    arrays = {key: np.stack(val) for key, val in arrays.items()}
                    np.savez_compressed(path, **arrays)
                    json.dump([{'k': r['k'], 'rep': r['rep'],
                                'static': r['static']} for r in reps],
                              open(jpath, 'w'))
                    print(f'k={k} chunk {start} done', flush=True)
    # analyze
    results = {}
    for k in ks:
        reps = []
        for start in range(0, REPS, 10):
            stat = json.load(open(f'{HERE}/cache_k{k}/chunk_{start:03d}.json'))
            arr = np.load(f'{HERE}/cache_k{k}/chunk_{start:03d}.npz')
            for i, s in enumerate(stat):
                clock = {key: arr[key][i] for key in arr.files}
                reps.append({'k': k, 'rep': s['rep'], 'static': s['static'],
                             'clock': clock})
        reps.sort(key=lambda r: r['rep'])
        assert len(reps) == REPS
        rng = np.random.default_rng(BASE_SEED + 500000 + k)
        static = analyze_static(k, reps, rng)
        # interactions OLD-NEW (paired rep)
        interactions = {}
        for truth in TRUTHS:
            for field in ('cf', 'equiv', 'acc_after'):
                eff = {}
                for env in ENVS:
                    cells = [r['static'][truth][env] for r in reps]
                    eff[env] = (arm_arr(cells, 'RA_FULL', field)
                                - arm_arr(cells, 'RA_NOVU', field))
                interactions[f'{truth}_OLDminusNEW_{field}'] = boot_diff(
                    eff['OLD'], eff['NEW'], rng)
        clock = analyze_clock(k, reps, rng)
        results[k] = {'static': static, 'interactions': interactions,
                      'clock': clock}
        print(f'\n=== k={k} AND2 static ===')
        for env in ENVS:
            co = static['AND2'][env]
            print(env, 'gen', co['generated_n'], 'pool_eq', co['pool_equiv_n'],
                  'Qmed', co['Q_median'], 'decoy_corr',
                  round(co['decoy_label_corr'], 3),
                  {a: (round(co['arms'][a]['cf'], 3), co['arms'][a]['equiv_n'])
                   for a in ARMS},
                  'FULL-NOVU cf', co['diffs']['RA_FULL-RA_NOVU_cf'],
                  'eq', co['diffs']['RA_FULL-RA_NOVU_equiv'])
        print('interaction AND2 cf', interactions['AND2_OLDminusNEW_cf'])
        for truth in TRUTHS:
            for cell in CELLS:
                co = clock[truth][cell]
                print(k, truth, cell, 'armEQ',
                      {a: round(v, 3) for a, v in co['arm_eq_mean'].items()},
                      'armCF', {a: round(v, 3) for a, v in co['arm_cf_mean'].items()},
                      'RIDI', round(co['ridi_mean'], 5),
                      'null beats', co['null']['beats_shuffle_low'],
                      co['null']['beats_dirichlet_low'],
                      'tauEQ', co['tau_eq'], 'tauCF95', co['tau_cf95'],
                      'leadEQ', co['lead_eq'], 'leadCF95', co['lead_cf95'],
                      'predEQ dAUC', co['prediction_eq'].get('delta_auc'),
                      'predCF dAUC', co['prediction_cf95'].get('delta_auc'))
    if len(results) < 2:
        json.dump(sanitize(results), open(f'{HERE}/rezultati_ct8_partial.json', 'w'),
                  indent=1)
        return
    # Primary Holm family 6 (EQ, AND2 NEW + interaction)
    labels = []; ps = []
    for k in (8, 16):
        labels.append(f'k{k}_NEW_AND2_FULL-NOVU_EQ')
        ps.append(results[k]['static']['AND2']['NEW']['diffs']['RA_FULL-RA_NOVU_equiv']['p'])
    for k in (8, 16):
        labels.append(f'k{k}_NEW_AND2_VU-OFF_EQ')
        ps.append(results[k]['static']['AND2']['NEW']['diffs']['VU_ONLY-OFF_equiv']['p'])
    for k in (8, 16):
        labels.append(f'k{k}_AND2_interaction_EQ')
        ps.append(results[k]['interactions']['AND2_OLDminusNEW_equiv']['p'])
    holm_primary = dict(zip(labels, holm(ps)))
    # XOR2 secondary Holm 4
    labels_x = []; ps_x = []
    for k in (8, 16):
        for contrast in ('RA_FULL-RA_NOVU', 'VU_ONLY-OFF'):
            labels_x.append(f'k{k}_NEW_XOR2_{contrast}_EQ')
            ps_x.append(results[k]['static']['XOR2']['NEW']['diffs'][f'{contrast}_equiv']['p'])
    holm_xor = dict(zip(labels_x, holm(ps_x)))
    gen_pass = {}
    for truth in TRUTHS:
        gen_pass[truth] = bool(all(
            results[k]['static'][truth]['NEW']['diffs']['RA_FULL-RA_NOVU_equiv']['d'] >= 0.05
            and results[k]['static'][truth]['NEW']['diffs']['RA_FULL-RA_NOVU_equiv']['ci'][0] > 0
            for k in (8, 16)))
    # M4 arm contrasts Holm: truths x cells x k x pairs (secondary)
    m4_labels = []; m4_ps = []
    for truth in TRUTHS:
        for cell in CELLS:
            for k in (8, 16):
                for pair in ('OFF-VU_ONLY', 'OFF-RA_FULL', 'VU_ONLY-RA_FULL'):
                    m4_labels.append(f'{truth}_{cell}_k{k}_{pair}')
                    m4_ps.append(results[k]['clock'][truth][cell]['m4_contrasts'][pair]['p_perm'])
    m4_holm = dict(zip(m4_labels, holm(m4_ps)))
    # RIDI marker: primary XOR2 DEG-JAK null beats both k + VU-RA_FULL Holm
    marker_null = bool(all(
        results[k]['clock']['XOR2']['DEG-JAK']['null']['beats_shuffle_low']
        and results[k]['clock']['XOR2']['DEG-JAK']['null']['beats_dirichlet_low']
        for k in (8, 16)))
    marker_arm = bool(all(
        m4_holm[f'XOR2_DEG-JAK_k{k}_VU_ONLY-RA_FULL'] < 0.05 for k in (8, 16)))
    ridi_marker = bool(marker_null and marker_arm)
    # M5 primary XOR2 DEG-JAK, outcomes EQ/CF95, Holm family 4 sign + 4 prediction
    m5_labels = []; m5_ps = []; pred_ps = []
    for outcome, lead_key, pred_key in (('EQ', 'lead_eq', 'prediction_eq'),
                                        ('CF95', 'lead_cf95', 'prediction_cf95')):
        for k in (8, 16):
            m5_labels.append(f'XOR2_DEG-JAK_{outcome}_k{k}')
            m5_ps.append(results[k]['clock']['XOR2']['DEG-JAK'][lead_key]['p_sign'])
            pred_ps.append(results[k]['clock']['XOR2']['DEG-JAK'][pred_key].get('p', 1.0))
    m5_holm = dict(zip(m5_labels, holm(m5_ps)))
    pred_holm = dict(zip(m5_labels, holm(pred_ps)))
    m5 = {}
    for outcome, lead_key, pred_key in (('EQ', 'lead_eq', 'prediction_eq'),
                                        ('CF95', 'lead_cf95', 'prediction_cf95')):
        ok = True
        for k in (8, 16):
            co = results[k]['clock']['XOR2']['DEG-JAK']
            lead = co[lead_key]; pred = co[pred_key]
            ok &= bool(lead['median_lead'] is not None and lead['median_lead'] >= 5
                       and lead['p_lead_pos'] is not None and lead['p_lead_pos'] >= 0.60
                       and lead['p_lead_pos_ci'] is not None and lead['p_lead_pos_ci'][0] > 0.50
                       and m5_holm[f'XOR2_DEG-JAK_{outcome}_k{k}'] < 0.05
                       and pred.get('delta_auc') is not None and pred['delta_auc'] > 0
                       and pred_holm[f'XOR2_DEG-JAK_{outcome}_k{k}'] < 0.05)
        m5[outcome] = bool(ok)
    m5_pass = bool(m5['EQ'] or m5['CF95'])
    # Secondary lead-lag Holm (all truth/cell/outcome/k sign tests)
    sec_labels = []; sec_ps = []
    for truth in TRUTHS:
        for cell in CELLS:
            for outcome, lead_key in (('EQ', 'lead_eq'), ('CF95', 'lead_cf95')):
                for k in (8, 16):
                    sec_labels.append(f'{truth}_{cell}_{outcome}_k{k}')
                    sec_ps.append(results[k]['clock'][truth][cell][lead_key]['p_sign'])
    sec_holm = dict(zip(sec_labels, holm(sec_ps)))
    verdict = {'generalization_EQ_pass': gen_pass,
               'holm_primary_eq6': holm_primary, 'holm_xor2_eq4': holm_xor,
               'ridi_marker': ridi_marker, 'ridi_marker_null': marker_null,
               'ridi_marker_arm': marker_arm, 'holm_m4': m4_holm,
               'M5_primary_XOR2_DEG-JAK': m5, 'M5_pass': m5_pass,
               'holm_m5_sign_primary4': m5_holm,
               'holm_prediction_primary4': pred_holm,
               'holm_lead_secondary': sec_holm}
    print('=== CT-8 PRESUDA ===')
    print(json.dumps(sanitize(verdict), indent=1))
    json.dump(sanitize({'results': {str(k): v for k, v in results.items()},
                        'verdict': verdict}),
              open(f'{HERE}/rezultati_ct8.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
