#!/usr/bin/env python3
"""
CT-7d Rev A - STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON.
Kanon ostaje REF v0.9.7. Protokol:
~/workspace/proactivity/a5-ct7d-protocol/CT7d_protokol_za_Copilota_prijedlog.md
AR139/AR140. Svi kriteriji, estimandi, null modeli i pragovi
u ovom docstringu zapisani su PRIJE pokretanja pune izvedbe.
Quick mode sluzi samo provjeri koda/identiteta na 2 rep i ne
tumaci se kao rezultat.

DIZAJN A (generalizacija):
 200 ponavljanja po k, k=8 BEAM=128 / k=16 BEAM=512.
 AND2 primarno, XOR2 sekundarno. Faktorski OLD x NEW,
 svjezi seedovi (base 2026121700), upareni CRN preko
 okolina/arms/istina: isti kauzalni uzorci, Z uniforms,
 decoy uniforms i label-noise uniforms; mijenja se samo
 target koji mamci kopiraju.
 OLD train: mamci kopiraju cistu oznaku agree=0.90.
 NEW train: latentni Z neovisan o kauzalnim varijablama i
   oznaci, P(Z=1)=P(y=1) (XOR2 0.50, AND2 0.25), mamci
   kopiraju Z agree=0.90. Time su marginala mamaca i
   medusobna ovisnost mamaca ocuvane, asocijacija s
   oznakom uklonjena.
 EnvB (W67.5, za build_candidates/errB): OLD mamci kopiraju
   oznaku agree=0.675, NEW kopiraju Z agree=0.675; isti
   kauzalni flipovi 0.04 i label noise 0.05 kao CT-4.
 Primarni eval obje okoline: BEFORE mamci kopiraju oznaku
   0.90, AFTER 0.10; CF=acc_AFTER/acc_BEFORE.
 Sekundarni Z-eval: BEFORE_Z mamci kopiraju Z 0.90,
   AFTER_Z kopiraju Z 0.10; CF_Z analogno.
 Isti aparat: CorrPen errA+0.10*corrpen, eps-kvorum 0.02
 staticki, proxy RA tezine 0.30/0.25/w_ups/0.30, veto
 VConPsi<0.50, ConflictPenalty 0.10*mean max(0,RC-0.70)/0.30,
 tie-break seq. Grid w_ups {0,0.01,0.02,0.03,0.04,0.05,
 0.075,0.10,0.15,0.20,0.30}, bez renormalizacije.
 Arms OFF, VU_ONLY (argmax Vups, bez veta), RA_NOVU (w=0),
 RA_FULL (w=0.15) i cijeli grid.
 DeltaCF i DeltaEQ ko-primarni endpointi.
 Statistika: upareni bootstrap 10000 po k (isti rep indeks
 preko okolina/arms/istina). Primarna Holm obitelj 8 za
 DeltaCF: AND2 RA_FULL-RA_NOVU OLD/NEW x k (4), OLD-NEW
 interakcija ucinka po k (2), NEW VU_ONLY-OFF po k (2).
 Ista obitelj racuna se i za DeltaEQ kao ko-primarna
 provjera. Grid/XOR2 sekundarno, Holm unutar obitelji 11
 po istini/okolini/k/endpointu.

KRITERIJI A PRIJE POKRETANJA:
 M1 prolaz (intersection-union): NEW AND2 RA_FULL-RA_NOVU
   DeltaCF>=0.02, donja 95% CI>0 i DeltaEQ>0 na oba k.
   Artefakt: NEW DeltaCF 95% CI cijeli unutar [-0.02,0.02]
   na oba k I OLD-NEW interakcija >=0.05 barem na jednom k
   uz CI bez nule. Inace mjesovito/neodluceno.
 M2: w0cross (prvi grid w s mean DeltaCF(w-OFF)>=0, NEW
   AND2) definiran samo ako DeltaCF(w=0)<0; prolaz ako je
   u [0.02,0.05] na oba k. Bez anti-selekcije M2 ne prolazi.
 M3: NEW AND2 saturacija ako pri w=0.075 ili 0.10 izbori
   identicni w=0.15 u >=95% rep na oba k,
   |mean DeltaCF(w)-mean DeltaCF(0.15)|<=0.01 na oba k i
   dobitak w=0.20/0.30 prema 0.15 <=0.01 na oba k.
 Retention(w) samo ako nazivnik CF(0.15)-CF(OFF)>=0.02 i
   bootstrap CI nazivnika ne ukljucuje 0; inace NA.
 Sanity: svjezi OLD NIJE egzaktna replikacija CT-7c; OLD
   brojevi usporeduju se opisno s CT-7c sidrima. Identiteti
   W0=RA_NOVU i W0.15=RA_FULL moraju vrijediti po izboru.
   NEW decoy-label korelacija mora biti blizu 0, OLD visoka;
   generated/pool_equiv/Q/uses_spur/size prijavljuju se.

DIZAJN B (sat, RIDI):
 Primarni sat AND2 (XOR2 je sekundaran staticki; XOR2 sat se
 ne izvodi zbog Shapley troska - odstupanje prijavljeno
 unaprijed). G=100, fiksni pool iz pocetnog statickog train
 uzorka svake okoline, svaka generacija svjezi train n=160.
 Celije NEW: STAT (label noise 0.05, eps 0.02), DEG
 (label noise rampa 0.05->0.30, eps 0.02), QUORUM (label
 noise 0.05, eps rampa 0.02->0.10, Danijelov odabir).
 OLD STAT/DEG/QUORUM kontrola istim CRN izvlacenjima.
 Arms OFF, VU_ONLY, RA_NOVU, RA_FULL. QGate se ne ukljucuje
 (sekundaran po Rev A; odstupanje prijavljeno unaprijed).
 Spektar bez preklapanja C={CorrPen,VErr,VTransfer,Vups,
 VConPsi}; RA nije element spektra.
 Shapley primarni estimand: vrijednost koalicije S je CF
 kandidata kojeg pipeline izabere kad su aktivne samo
 komponente iz S. Pipeline: base=errA+(0.10*corrpen ako je
 CorrPen aktivan), lider argmin base tie seq, eps-kvorum
 oko lidera; ako nijedna RA komponenta nije aktivna bira se
 lider; inace argmax zbroja aktivnih clanova
 0.30*VErr+0.25*VTransfer+0.15*Vups+(0.30*VConPsi-penalty
 samo ako je VConPsi aktivan), veto samo ako je VConPsi
 aktivan, svi veto -> lider. Tako je {CorrPen}=OFF,
 {CorrPen,Vups}=VU_ONLY, {CorrPen,VErr,VTransfer,VConPsi}
 =RA_NOVU, puna koalicija=RA_FULL. phi Shapley za CF
 primarno i EQ sekundarno iz istih koalicijskih izbora.
 S_i=|phi_i|/sum|phi|, predznaci phi zasebno; sum|phi|<1e-12
 => S nedefiniran (NaN, oznaceno, bez imputacije).
 Influence-share robusnost: u punom CorrPen kvorumu clanovi
 [-0.10*corrpen,0.30*VErr,0.25*VTransfer,0.15*Vups,
 0.30*VConPsi-penalty], udio |Cov(clan,zbroj)|/sum|Cov|.
 RIDI(t)=d_TV(S(t),S(t+1))^2, t=0..98. H_S normaliziran
 s log(5). RIDI nije dokaz dijaloga; UDI se ne racuna.
 Null modeli obvezni, parametrizacija prije izvedbe:
  N1 temporal shuffle: permutacija vremena unutar rep,
     ista permutacija za sve komponente, B=300 simulacija
     cijelog dataseta (200 rep x G).
  N2 Dirichlet: po k/celiji/okolini fit na validnim S
     (rep x vrijeme): m=mean, v=var; alpha0=median_i
     [m_i(1-m_i)/max(v_i,1e-12)-1] clip [0.1,10000],
     alpha=max(m*alpha0,1e-3); B=300 nezavisnih dataseta.
  N3 arm permutation: sign-flip permutacija uparenih arm
     razlika unutar rep, B=10000, za M4 kontraste.
  RIDI je organizacijski marker samo ako je opazeni mean
  RIDI ispod 2.5. percentila N1 i N2 (strukturiranija
  temporalna kontinuiranost od iid nulla) i M4 kontrasti
  pobijede N3 uz Holm; inace deskriptivna metrika.
 RIDI0=medijan RIDI[0:10] po rep. tau_RIDI tumaci se samo
 za rep gdje je RIDI0 > 95. percentil null raspodjele
 medijana RIDI0 (N1 i N2, veci od dvaju pragova); inace
 tau_RIDI nedefiniran. tau_RIDI=prvi t>=10 s 3 uzastopna
 RIDI<0.2*RIDI0; tau_CF=prvi t>=10 s 3 uzastopna CF<0.95
 (RA_FULL primarno); cenzura G=100; tau_EQ sekundarno
 (3 uzastopna equiv=0).

KRITERIJI B PRIJE POKRETANJA:
 M4: RIDI razlikuje OFF/VU_ONLY/RA_FULL unutar NEW celije/k.
   Aktivni-set Shapley RIDI po arm racuna se iz istih
   koalicijskih vrijednosti (neaktivne komponente phi=0);
   OFF je strukturno degeneriran (samo CorrPen, RIDI=0) i
   razlika prema OFF NIJE dokaz. Formalni parni AUC/dz i
   Holm (NEW 3 celije x 2 k x 3 para=18, N3 p) prijavljuju
   se, ali M4 prolazi samo ako VU_ONLY-RA_FULL kontrast
   (jedini nestukturni par medju trazenima) ima parni
   AUC>=0.65 ili |dz|>=0.50, Holm p<0.05 i prilagodeni
   intercept razlike RIDI nakon DeltaCF/DeltaH_S bootstrap
   CI bez nule, u barem dvije NEW celije na oba k. Inace
   M4 ne prolazi / strukturno ogranicen.
 M5 strogo, DEG i QUORUM zasebno: prolaz po celiji samo
   ako na oba k medijan lead tau_CF-tau_RIDI>=5 i
   P(lead>0)>=0.60 uz donju bootstrap CI>0.50 medju rep s
   oba dogadaja, uz Holm preko 4 testa (2 celije x 2 k,
   sign test lead>0). Dodatno predikcija: RIDI(t) predvida
   tau_CF u (t,t+10] povrh CF(t)/H_S(t), grupni 5-fold CV
   po rep, DeltaAUC bootstrap po rep; prijavljuje se uz
   Holm, ali sam ne pretvara M5 pad u prolaz.
 Ograde: proxy RA; Shapley ovisi o pipeline definiciji
 koalicija; fiksni pool; svjezi uzorci bez evolucije poola;
 RIDI=TV^2; Dirichlet/shuffle nulli su modeli, ne istina;
 beam raste s k; CF eval i dalje ima mamce koji kopiraju
 oznaku u BEFORE/AFTER fazama.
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
CELLS = ['STAT', 'DEG', 'QUORUM']
ARMS = ['OFF', 'VU_ONLY', 'RA_NOVU', 'RA_FULL']
COMP = ['CorrPen', 'VErr', 'VTransfer', 'Vups', 'VConPsi']
POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.int64)
BASE_SEED = 2026121700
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


def static_cell(pool, Xtr, ytr, cf, cf_z):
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
        ph = shapley(v_cf, act); phi_arm[arm] = ph
        S_arm[arm], _ = shares(ph)
    arm_pick = {'OFF': pick_by[1], 'VU_ONLY': pick_by[1 | (1 << 3)],
                'RA_NOVU': pick_by[1 | (1 << 1) | (1 << 2) | (1 << 4)],
                'RA_FULL': pick_by[31]}
    return {'pick_by': pick_by, 'arm_pick': arm_pick,
            'phi_cf': phi_cf, 'phi_eq': phi_eq, 'S_cf': S_cf, 'S_eq': S_eq,
            'H_cf': entropy(S_cf), 'S_inf': S_inf, 'S_arm': S_arm,
            'phi_arm': phi_arm, 'undef_cf': undef_cf, 'undef_eq': undef_eq,
            'Q_cp': int(len(quorum_info[1]['qidx'])),
            'Q_err': int(len(quorum_info[0]['qidx'])),
            'veto_rate': quorum_info[1]['veto_rate'],
            'shapley_sum_err': float(phi_cf.sum() - (v_cf[31] - v_cf[0]))}


def clock_rep(k, rep, pools, cfs):
    """pools/cfs: dict env -> BitPool / cf array (AND2)."""
    rng = np.random.default_rng(BASE_SEED + 900000 + 100000 * k + rep)
    xc = rng.integers(0, 2, size=(G, M.N_TRAIN, 2))
    uz = rng.random((G, M.N_TRAIN))
    ud = rng.random((G, M.N_TRAIN, k))
    un = rng.random((G, M.N_TRAIN))
    f, py = TRUTHS['AND2']
    out = {}
    for env in ENVS:
        pool = pools[env]; cf = cfs[env]
        pred_by_gen = []
        X_by_gen = []
        for g in range(G):
            lab = f(xc[g]); z = (uz[g] < py).astype(int)
            tgt = lab if env == 'OLD' else z
            X = make_X(xc[g], ud[g], tgt, 0.90)
            X_by_gen.append(X)
            pred_by_gen.append(pool.pred_words(X))
        for cell in CELLS:
            arm_cf = np.zeros((len(ARMS), G)); arm_eq = np.zeros((len(ARMS), G))
            S = np.full((G, 5), np.nan); S_eq = np.full((G, 5), np.nan)
            S_inf = np.full((G, 5), np.nan)
            phi = np.zeros((G, 5)); phi_eq = np.zeros((G, 5))
            S_arm = np.full((len(ARMS), G, 5), np.nan)
            H = np.full(G, np.nan); Q = np.zeros(G); veto = np.zeros(G)
            undef = np.zeros(G); shap_err = np.zeros(G)
            for g in range(G):
                lab = f(xc[g])
                X = X_by_gen[g]
                if cell == 'DEG':
                    noise = 0.05 + 0.25 * g / (G - 1)
                else:
                    noise = 0.05
                y = np.where(un[g] < noise, 1 - lab, lab)
                eps = 0.02 + 0.08 * g / (G - 1) if cell == 'QUORUM' else EPS0
                st = coalition_state(pool, X, y, eps, cf,
                                     pred_w=pred_by_gen[g])
                for ai, arm in enumerate(ARMS):
                    jj = st['arm_pick'][arm]
                    arm_cf[ai, g] = cf[jj]; arm_eq[ai, g] = pool.equiv[jj]
                    S_arm[ai, g] = st['S_arm'][arm]
                S[g] = st['S_cf']; S_eq[g] = st['S_eq']; S_inf[g] = st['S_inf']
                phi[g] = st['phi_cf']; phi_eq[g] = st['phi_eq']
                H[g] = st['H_cf']; Q[g] = st['Q_cp']; veto[g] = st['veto_rate']
                undef[g] = float(st['undef_cf']); shap_err[g] = st['shapley_sum_err']
            pre = f'{env}_{cell}'
            out[pre + '_arm_cf'] = arm_cf; out[pre + '_arm_eq'] = arm_eq
            out[pre + '_S'] = S; out[pre + '_S_eq'] = S_eq
            out[pre + '_S_inf'] = S_inf; out[pre + '_phi'] = phi
            out[pre + '_phi_eq'] = phi_eq; out[pre + '_S_arm'] = S_arm
            out[pre + '_H'] = H; out[pre + '_Q'] = Q
            out[pre + '_veto'] = veto; out[pre + '_undef'] = undef
            out[pre + '_shap_err'] = shap_err
    return out


def run_rep(args):
    k, rep = args
    dr = base_draws(k, rep)
    static = {}
    pools = {}; cfs = {}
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
            cell = static_cell(pool, Xtr, ytr, cf, cf_z)
            cell['generated'] = bool(generated)
            cell['pool_equiv'] = bool(pool.equiv.max() > 0.5)
            cell['pool_size'] = int(len(cand))
            cell['decoy_label_corr'] = float(decoy_corr)
            static[truth][env] = cell
            if truth == 'AND2':
                pools[env] = pool; cfs[env] = cf
    clock = clock_rep(k, rep, pools, cfs)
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
                    'equiv_n': int(arm_arr(cells, arm, 'equiv').sum()),
                    'equiv': float(arm_arr(cells, arm, 'equiv').mean()),
                    'size': float(arm_arr(cells, arm, 'size').mean()),
                    'uses_spur': float(arm_arr(cells, arm, 'uses_spur').mean()),
                    'flip': float(arm_arr(cells, arm, 'flip').mean())}
            for a, b in [('RA_FULL', 'RA_NOVU'), ('VU_ONLY', 'OFF'),
                         ('RA_FULL', 'OFF'), ('RA_NOVU', 'OFF'),
                         ('RA_FULL', 'VU_ONLY')]:
                for field in ('cf', 'equiv'):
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
    ranks = np.empty(len(s)); srt = s[order]; i = 0
    r = np.empty(len(s))
    while i < len(s):
        j = i
        while j + 1 < len(s) and srt[j + 1] == srt[i]:
            j += 1
        r[i:j + 1] = 0.5 * (i + j) + 1; i = j + 1
    ranks[order] = r
    return float((ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def prediction_test(ridi, cf_full, H, tau_cf, rng):
    """Grouped 5-fold CV by rep; event tau_CF in (t,t+10]."""
    R = ridi.shape[0]
    rows = []
    for rep in range(R):
        for t in range(10, 90):
            if tau_cf[rep] <= t:
                continue
            if np.isnan(ridi[rep, t]) or np.isnan(H[rep, t]):
                continue
            rows.append((rep, t, float(t < tau_cf[rep] <= t + 10),
                         ridi[rep, t], cf_full[rep, t], H[rep, t]))
    if len(rows) < 100 or len(set(r[2] for r in rows)) < 2:
        return {'n': len(rows), 'defined': False}
    arr = np.array(rows, dtype=float)
    reps_id = arr[:, 0].astype(int); y = arr[:, 2]
    feats_base = arr[:, 4:6]; feats_full = arr[:, 3:6]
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
            'auc_base_CF_H': float(auc_base), 'auc_full_RIDI_CF_H': float(auc_full),
            'delta_auc': float(auc_full - auc_base),
            'delta_auc_ci': [float(np.percentile(deltas, 2.5)),
                             float(np.percentile(deltas, 97.5))],
            'p': float(min(1.0, 2 * min((deltas <= 0).mean(),
                                        (deltas >= 0).mean())))}


def analyze_clock(k, reps, rng):
    out = {}
    R = len(reps)
    for env in ENVS:
        out[env] = {}
        for cell in CELLS:
            pre = f'{env}_{cell}'
            S = np.stack([r['clock'][pre + '_S'] for r in reps])
            S_inf = np.stack([r['clock'][pre + '_S_inf'] for r in reps])
            S_arm = np.stack([r['clock'][pre + '_S_arm'] for r in reps])
            phi = np.stack([r['clock'][pre + '_phi'] for r in reps])
            arm_cf = np.stack([r['clock'][pre + '_arm_cf'] for r in reps])
            arm_eq = np.stack([r['clock'][pre + '_arm_eq'] for r in reps])
            H = np.stack([r['clock'][pre + '_H'] for r in reps])
            Q = np.stack([r['clock'][pre + '_Q'] for r in reps])
            undef = np.stack([r['clock'][pre + '_undef'] for r in reps])
            shap_err = np.stack([r['clock'][pre + '_shap_err'] for r in reps])
            ridi = ridi_from_S(S)
            ridi_inf = ridi_from_S(S_inf)
            ridi_arm = np.stack([ridi_from_S(S_arm[:, ai]) for ai in range(4)],
                                axis=1)  # R,arm,G-1
            nulls = null_ridi(S, rng, B=300)
            obs_mean_ridi = float(np.nanmean(ridi))
            null95_ridi0 = float(max(np.percentile(nulls['shuffle_ridi0'], 95),
                                     np.percentile(nulls['dirichlet_ridi0'], 95)))
            ridi0 = np.nanmedian(ridi[:, :10], axis=1)
            interpretable = ridi0 > null95_ridi0
            tau_ridi_raw = tau_first_3(
                np.where(np.isnan(ridi), False, ridi < 0.2 * ridi0[:, None]))
            tau_ridi = np.where(interpretable, tau_ridi_raw, np.nan)
            cf_full = arm_cf[:, ARMS.index('RA_FULL')]
            eq_full = arm_eq[:, ARMS.index('RA_FULL')]
            tau_cf = tau_first_3(cf_full < 0.95)
            tau_eq = tau_first_3(eq_full < 0.5)
            both = (~np.isnan(tau_ridi)) & (tau_ridi < G - 1) & (tau_cf < G)  # ridi has G-1 transitions; censor=G-1
            lead = tau_cf[both] - tau_ridi[both]
            if len(lead) >= 10:
                idx = rng.integers(0, len(lead), size=(10000, len(lead)))
                p_lead = float(np.mean(lead > 0))
                p_lead_ci = [float(np.percentile((lead[idx] > 0).mean(axis=1), 2.5)),
                             float(np.percentile((lead[idx] > 0).mean(axis=1), 97.5))]
                # exact sign test lead>0 vs lead<0 (ties excluded)
                npos = int((lead > 0).sum()); nneg = int((lead < 0).sum())
                nn = npos + nneg
                if nn > 0:
                    tail = sum(math.comb(nn, i) for i in range(npos, nn + 1)) / 2 ** nn
                    p_sign = float(min(1.0, 2 * min(tail, 1 - tail + math.comb(nn, npos) / 2 ** nn)))
                else:
                    p_sign = 1.0
                lead_stats = {'n_both': int(len(lead)),
                              'median_lead': float(np.median(lead)),
                              'mean_lead': float(np.mean(lead)),
                              'p_lead_pos': p_lead, 'p_lead_pos_ci': p_lead_ci,
                              'p_sign': p_sign}
            else:
                lead_stats = {'n_both': int(len(lead)), 'median_lead': None,
                              'mean_lead': None, 'p_lead_pos': None,
                              'p_lead_pos_ci': None, 'p_sign': 1.0}
            pred = prediction_test(ridi, cf_full, H, tau_cf, rng)
            # M4 arm contrasts (restricted RIDI), per-rep mean
            mean_ridi_arm = np.nanmean(ridi_arm, axis=2)  # R,arm
            mean_cf_arm = arm_cf.mean(axis=2); mean_H = np.nanmean(H, axis=1)
            contrasts = {}
            for a, b in [('OFF', 'VU_ONLY'), ('OFF', 'RA_FULL'),
                         ('VU_ONLY', 'RA_FULL')]:
                ai, bi = ARMS.index(a), ARMS.index(b)
                diff = mean_ridi_arm[:, ai] - mean_ridi_arm[:, bi]
                ok = ~np.isnan(diff)
                diff = diff[ok]
                dz = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0
                # adjusted intercept: diff_RIDI ~ 1 + diff_CF + H
                Xadj = np.column_stack([np.ones(ok.sum()),
                                        (mean_cf_arm[:, ai] - mean_cf_arm[:, bi])[ok],
                                        mean_H[ok]])
                try:
                    beta, *_ = np.linalg.lstsq(Xadj, diff, rcond=None)
                    idxb = rng.integers(0, len(diff), size=(2000, len(diff)))
                    intercepts = []
                    for ii in idxb:
                        try:
                            bb, *_ = np.linalg.lstsq(Xadj[ii], diff[ii], rcond=None)
                            intercepts.append(bb[0])
                        except np.linalg.LinAlgError:
                            pass
                    intercepts = np.array(intercepts)
                    adj = {'intercept': float(beta[0]),
                           'ci': [float(np.percentile(intercepts, 2.5)),
                                  float(np.percentile(intercepts, 97.5))]}
                except np.linalg.LinAlgError:
                    adj = {'intercept': None, 'ci': None}
                contrasts[f'{a}-{b}'] = {
                    'mean_diff': float(diff.mean()),
                    'paired_auc': paired_auc(mean_ridi_arm[ok, ai],
                                             mean_ridi_arm[ok, bi]),
                    'dz': dz, 'p_perm': sign_flip_p(diff, rng),
                    'adjusted': adj,
                    'structural': bool(a == 'OFF' or b == 'OFF')}
            co = {
                'arm_cf_mean': {arm: float(arm_cf[:, ai].mean())
                                for ai, arm in enumerate(ARMS)},
                'arm_eq_mean': {arm: float(arm_eq[:, ai].mean())
                                for ai, arm in enumerate(ARMS)},
                'Q_median': float(np.median(Q)), 'Q_mean': float(Q.mean()),
                'undef_rate': float(undef.mean()),
                'shapley_max_abs_sum_err': float(np.max(np.abs(shap_err))),
                'S_mean': [float(x) for x in np.nanmean(S, axis=(0, 1))],
                'phi_mean': [float(x) for x in phi.mean(axis=(0, 1))],
                'phi_sign_pos_rate': [float(x) for x in (phi > 0).mean(axis=(0, 1))],
                'H_mean': float(np.nanmean(H)),
                'ridi_mean': obs_mean_ridi,
                'ridi_median': float(np.nanmedian(ridi)),
                'ridi_inf_mean': float(np.nanmean(ridi_inf)),
                'ridi_arm_mean': {arm: float(np.nanmean(ridi_arm[:, ai]))
                                  for ai, arm in enumerate(ARMS)},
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
                'tau_ridi_event_frac': float(np.mean((~np.isnan(tau_ridi)) & (tau_ridi < G - 1))),
                'tau_cf_event_frac': float(np.mean(tau_cf < G)),
                'tau_eq_event_frac': float(np.mean(tau_eq < G)),
                'tau_ridi_median_event': (float(np.nanmedian(tau_ridi[tau_ridi < G - 1]))
                                          if np.any(tau_ridi < G - 1) else None),
                'tau_cf_median_event': (float(np.median(tau_cf[tau_cf < G]))
                                        if np.any(tau_cf < G) else None),
                'lead': lead_stats, 'prediction': pred,
                'm4_contrasts': contrasts}
            out[env][cell] = co
    return out


def main():
    quick = '--quick' in sys.argv
    analyze_only = '--analyze' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') else [8, 16]
    print('CT-7d Rev A, stvarno, prijedlog nije kanon, kriteriji prije pokretanja'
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
                      'clock S mean NEW_STAT',
                      np.nanmean(r['clock']['NEW_STAT_S'], axis=0),
                      'shap err max',
                      float(np.max(np.abs(r['clock']['NEW_STAT_shap_err']))))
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
            for field in ('cf', 'equiv'):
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
        for env in ENVS:
            for cell in CELLS:
                co = clock[env][cell]
                print(k, env, cell, 'armCF',
                      {a: round(v, 3) for a, v in co['arm_cf_mean'].items()},
                      'RIDI', round(co['ridi_mean'], 5),
                      'null beats', co['null']['beats_shuffle_low'],
                      co['null']['beats_dirichlet_low'],
                      'interp', round(co['interpretable_frac'], 3),
                      'lead', co['lead'], 'pred dAUC',
                      co['prediction'].get('delta_auc'))
    if len(results) < 2:
        json.dump(sanitize(results), open(f'{HERE}/rezultati_ct7d_reva_partial.json', 'w'),
                  indent=1)
        return
    # primary Holm family 8 (DeltaCF) + same for DeltaEQ
    fam_cf = []; fam_eq = []; labels = []
    for k in (8, 16):
        for env in ENVS:
            fam_cf.append(results[k]['static']['AND2'][env]['diffs']
                          ['RA_FULL-RA_NOVU_cf']['p'])
            fam_eq.append(results[k]['static']['AND2'][env]['diffs']
                          ['RA_FULL-RA_NOVU_equiv']['p'])
            labels.append(f'k{k}_{env}_FULL-NOVU')
    for k in (8, 16):
        fam_cf.append(results[k]['interactions']['AND2_OLDminusNEW_cf']['p'])
        fam_eq.append(results[k]['interactions']['AND2_OLDminusNEW_equiv']['p'])
        labels.append(f'k{k}_interaction')
    for k in (8, 16):
        fam_cf.append(results[k]['static']['AND2']['NEW']['diffs']
                      ['VU_ONLY-OFF_cf']['p'])
        fam_eq.append(results[k]['static']['AND2']['NEW']['diffs']
                      ['VU_ONLY-OFF_equiv']['p'])
        labels.append(f'k{k}_NEW_VU-OFF')
    holm_cf = dict(zip(labels, holm(fam_cf)))
    holm_eq = dict(zip(labels, holm(fam_eq)))
    # M1-M3
    m1_pass = True; artifact_ci = True; interaction_ok = False
    for k in (8, 16):
        dcf = results[k]['static']['AND2']['NEW']['diffs']['RA_FULL-RA_NOVU_cf']
        deq = results[k]['static']['AND2']['NEW']['diffs']['RA_FULL-RA_NOVU_equiv']
        m1_pass &= bool(dcf['d'] >= 0.02 and dcf['ci'][0] > 0 and deq['d'] > 0)
        artifact_ci &= bool(dcf['ci'][0] >= -0.02 and dcf['ci'][1] <= 0.02)
        inter = results[k]['interactions']['AND2_OLDminusNEW_cf']
        interaction_ok |= bool(inter['d'] >= 0.05 and inter['ci'][0] > 0)
    m1_artifact = bool(artifact_ci and interaction_ok)
    m2 = {}; m2_pass = True
    for k in (8, 16):
        co = results[k]['static']['AND2']['NEW']
        d0 = co['diffs']['W0-OFF_cf']['d']
        w0cross = None
        if d0 < 0:
            for w in GRID:
                if co['diffs'][f'{wname(w)}-OFF_cf']['d'] >= 0:
                    w0cross = w; break
        m2[str(k)] = {'delta_cf_w0': d0, 'w0cross': w0cross}
        m2_pass &= bool(w0cross is not None and 0.02 <= w0cross <= 0.05)
    m3 = {}; m3_pass = False
    for w in (0.075, 0.10):
        ok = True
        for k in (8, 16):
            co = results[k]['static']['AND2']['NEW']
            ident = co['identical_to_full'][wname(w)]
            ddiff = abs(co['diffs'][f'{wname(w)}-OFF_cf']['d']
                        - co['diffs']['RA_FULL-OFF_cf']['d'])
            gain_hi = max(co['diffs'][f'{wname(ww)}-OFF_cf']['d']
                          - co['diffs']['RA_FULL-OFF_cf']['d']
                          for ww in (0.20, 0.30))
            ok &= bool(ident >= 0.95 and ddiff <= 0.01 and gain_hi <= 0.01)
            m3[f'k{k}_w{w:g}'] = {'identical': ident, 'abs_delta_diff': ddiff,
                                  'max_gain_above_full': gain_hi}
        m3_pass |= ok
    # M4 Holm family NEW cells x k x pairs
    m4_labels = []; m4_ps = []
    for k in (8, 16):
        for cell in CELLS:
            for pair in ('OFF-VU_ONLY', 'OFF-RA_FULL', 'VU_ONLY-RA_FULL'):
                m4_labels.append(f'k{k}_{cell}_{pair}')
                m4_ps.append(results[k]['clock']['NEW'][cell]
                             ['m4_contrasts'][pair]['p_perm'])
    m4_holm = dict(zip(m4_labels, holm(m4_ps)))
    m4_cells_pass = {}
    for cell in CELLS:
        ok_both = True
        for k in (8, 16):
            con = results[k]['clock']['NEW'][cell]['m4_contrasts']['VU_ONLY-RA_FULL']
            adj_ci = con['adjusted']['ci']
            ok = bool((con['paired_auc'] >= 0.65 or con['paired_auc'] <= 0.35
                       or abs(con['dz']) >= 0.50)
                      and m4_holm[f'k{k}_{cell}_VU_ONLY-RA_FULL'] < 0.05
                      and adj_ci is not None
                      and (adj_ci[0] > 0 or adj_ci[1] < 0))
            ok_both &= ok
        m4_cells_pass[cell] = bool(ok_both)
    m4_pass = bool(sum(m4_cells_pass.values()) >= 2)
    # M5 Holm sign tests DEG/QUORUM x k; prediction Holm separately
    m5_labels = []; m5_ps = []; pred_ps = []
    for cell in ('DEG', 'QUORUM'):
        for k in (8, 16):
            m5_labels.append(f'{cell}_k{k}')
            m5_ps.append(results[k]['clock']['NEW'][cell]['lead']['p_sign'])
            pred_ps.append(results[k]['clock']['NEW'][cell]['prediction'].get('p', 1.0))
    m5_holm = dict(zip(m5_labels, holm(m5_ps)))
    pred_holm = dict(zip(m5_labels, holm(pred_ps)))
    m5 = {}
    for cell in ('DEG', 'QUORUM'):
        ok = True
        for k in (8, 16):
            lead = results[k]['clock']['NEW'][cell]['lead']
            ok &= bool(lead['median_lead'] is not None
                       and lead['median_lead'] >= 5
                       and lead['p_lead_pos'] is not None
                       and lead['p_lead_pos'] >= 0.60
                       and lead['p_lead_pos_ci'] is not None
                       and lead['p_lead_pos_ci'][0] > 0.50
                       and m5_holm[f'{cell}_k{k}'] < 0.05)
        m5[cell] = bool(ok)
    verdict = {'M1_pass': bool(m1_pass), 'M1_artifact': m1_artifact,
               'M2_pass': bool(m2_pass), 'M2': m2,
               'M3_pass': bool(m3_pass), 'M3': m3,
               'M4_pass': m4_pass, 'M4_cells_pass': m4_cells_pass,
               'M5': m5, 'holm_primary_cf': holm_cf, 'holm_primary_eq': holm_eq,
               'holm_m4': m4_holm, 'holm_m5_sign': m5_holm,
               'holm_prediction': pred_holm}
    print('\n=== PRESUDA M1-M5 ===')
    print(json.dumps(sanitize(verdict), indent=1))
    json.dump(sanitize({'results': {str(k): v for k, v in results.items()},
                        'verdict': verdict}),
              open(f'{HERE}/rezultati_ct7d_reva.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
