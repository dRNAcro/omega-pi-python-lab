#!/usr/bin/env python3
"""
CT-7 RA switch-off - STVARNO, PRIJEDLOG, nije kanon.
2026-12-16. Copilotov prijedlog lanca CorrPen->QGate->
Arbitraza->Stabilnost; CT-6 falsificirao Q-gate kariku
(CorrPen bez gatea bolji, DeltaCF +0.024/+0.054). CT-7:
relacijska arbitraza (RA) switch-off iznad CorrPen
selektora, dok se ceka Copilotova presuda na CT-6.

KLJUCNA REVIZIJA PRIJE DIZAJNA, ZAKLJUCANA:
 RA u CT-5/CT-6 aparatu NIJE postojao, kao ni Q-gate.
 Kanonska RA (REF v0.9.6) bira aktivne relacije:
 RV(r)=0.30*VErr+0.25*VTransfer+0.15*Vupsilon+0.30*VConPsi,
 RA=RV-ConflictPenalty, RC(i,j) u [-1,+1], klasteri
 RC>0.70 (kanonski primjer), VConPsi<ConPsi_rel_min
 eliminira (veto), RCR>=RCRmin. Numericke vrijednosti
 ConPsi_rel_min i RCRmin nisu u kanonskom zapisu koji
 imamo - ovdje dizajnerovi izbori, prijavljeni.
 Ovo je PROXY operacionalizacija, ne izravan test
 kanonske RA: mapiranje komponenti na aparat nije
 jednoznacno (kandidat = snop relacija, ne relacija).

OPERACIONALIZACIJA ZAKLJUCANA PRIJE POKRETANJA:
 Aparat CT-4/CT-5/CT-6: 200 ponavljanja po k, k=8
 BEAM=128 / k=16 BEAM=512, CORR=4, ista data/CRN
 (seedovi 20261224/20261226), nije svjeza potvrda.
 Bazni selektori na istom poolu: CP = errA+0.10*corrpen
 (X7_CORRPEN), REL = errB/2 (REL_B, pozitivna kontrola).
 RA sloj iznad baznog selektora: bazni selektor
 predlaze eps-kvorum Q_eps={i: score_i<=min+0.02}
 (isti eps kao Q-gate aparat); RA arbitrira UNUTAR
 kvoruma: bira argmax RA(i), tie-break seq. Bez RA
 sustav bira baznog vodju. Switch-off = CP+RA naspram
 CP bez RA. Nema fallbacka (za razliku od CT-6 gatea):
 RA ne moze abdicirati izvan kvoruma; jedini izlazi su
 veto/RCR odbijanje -> bazni vodja (stope prijavljene).
 Komponente RV, sve u [0,1], vise=bolje, PRIMARNO
 samo A-strana (da dobitak ne bude informacija iz
 okoline B koju CorrPen nema):
  VErr      = 1-err na prvoj polovici train uzorka A
  VTransfer = 1-err na drugoj polovici (split-half
              prijenos unutar A; proxy, ne cross-env)
  Vupsilon  = 1-(size-min_pool)/(max_pool-min_pool)
              (kompresija, pool-normalizirano)
  VConPsi   = srednje slaganje predikcije kandidata s
              predikcijama ostalih clanova kvoruma na
              train uzorku (konzistentnost/retrieval
              signal; |Q|=1 -> 1)
  ConflictPenalty = 0.10*mean_j max(0,RC_ij-0.70)/0.30,
              RC=2*slaganje-1 (skala 0.10 dizajnerova;
              napetost: VConPsi nagradjuje slaganje,
              kazna redundanciju - kanonska RA ima oboje)
  Veto: VConPsi<0.50 eliminira; ako svi veto, bazni
              vodja (stopa prijavljena).
 Varijante (staticki): CP_RA (primarno), CP_RA_RAND
  (RA vrijednosti permutirane unutar kvoruma, isti
  veto - slucajna arbitraza), CP_RA_INV (argmin RA,
  bez veta - invertirana arbitraza), CP_RA_B
  (VTransfer=1-errB okolina W67.5; INFORMACIJSKI
  KONFUNDIRANO, gornja granica, ne mehanizam),
  CP_RA_NOTR (VTransfer:=VErr, ablacija transfer
  signala uz iste tezine), REL_OFF, REL_RA, REL_RA_RAND
  (pozitivna kontrola: RA komponente iste, A-strana;
  dobitak REL+RA dijelom je A-informacija - prijavljeno).
 Celije staticki: XOR2 W67.5 (primarno, CP na stropu
  0.990/0.994) i AND2 W67.5 (stres: CP CF 0.912/0.755,
  kvorum velik, RA ima sto spasiti).
 SAT (XOR2, kao CT-5/CT-6): G=100 generacija svjezih
  train uzoraka (n=160), fiksni pool, CP score i RA
  komponente ponovno racunani po generaciji (split-
  half generacijskog uzorka, slaganje na njemu).
  Ruke DRIFT agree 0.90->0.99 (primarna, CT-5 CRN) i
  DRIFT2 0.90->0.999 (stres). Grupe: CP_OFF, CP_RA,
  CP_RA_RAND, CP_RA_INV, CP_RA_SWITCH50 (RA ON g<50,
  OFF od g=50), CP_RA_NORCR (ablacija RCR-a).
  RCR (samo sat): Jaccard skupova varijabli RA izbora
  i prethodnog izbora istog sustava >=0.50 (RCRmin
  dizajnerov), inace RA izbor odbijen -> bazni vodja
  te generacije (stopa prijavljena); g=0 bez ogranicenja.
  tau_sys=min(tau_CF [CF<0.95], tau_ID [vodja !=
  vlastiti g=0]), cenzurirano na G. Primarno sata:
  mean CF/ekviv preko generacija i tau_sys restricted
  mean. Engagement: flip rate (RA izbor != bazni vodja).
 Mehanizam: flipovi razvrstani (vodja ekviv -> RA
  ekviv / neekviv i obrnuto), srednje komponente
  vodje naspram RA izbora, veto/RCR stope.
 Statistika: upareni bootstrap 10000, Holm primarna
  obitelj 6: DeltaCF(CP_OFF-CP_RA) staticki XOR2,
  AND2, sat DRIFT meanCF; x2 k.
KRITERIJI PRIJE POKRETANJA:
 Replikacija tocna ili stani: generated 196/197;
  CP_OFF XOR2 CF/ekviv 0.990/196 i 0.994/197;
  REL_OFF 0.846/167 i 0.651/128; AND2 CP ekviv
  162/111, REL ekviv 96/51.
 ENGAGEMENT: flip rate CP_RA >=0.02 u barem jednoj
  od celija (XOR2 staticki, AND2 staticki, sat DRIFT)
  na oba k; inace RA proxy je no-op i presuda o RA
  je neodlucena (ne falsifikacija).
 KOLAPS bez RA (RA nuzna karika): tau_sys omjer
  OFF/RA <=0.5 (sat DRIFT) ILI staticki XOR2
  DeltaCF(CP_OFF-CP_RA)<=-0.10, na oba k.
 PREZIVLJAVANJE bez RA: CP_OFF CF>=0.90 primarno i
  neinferioran: donja granica CI DeltaCF(CP_OFF-CP_RA)
  >-0.02 staticki XOR2 i sat DRIFT meanCF, na oba k.
 RA POMAŽE (negdje): DeltaCF(CP_RA-CP_OFF)>=0.02 uz
  CI donju >0 na oba k u barem jednoj unaprijed
  proglasenoj stres celiji (AND2 staticki, DRIFT2
  meanCF) I specificnost tamo: CP_RA-CP_RA_RAND>=0.02
  i CP_RA-CP_RA_INV>=0.02. Dobitak samo u CP_RA_B
  pripisuje se informaciji okoline B, ne arbitrazi.
 POZITIVNA KONTROLA aparata: |DeltaCF(REL_RA-REL_OFF)|
  >=0.02 barem na jednom k (XOR2 staticki).
Ograde unaprijed: proxy mapiranje RA (kandidat nije
 relacija; split-half nije cross-context transfer;
 VConPsi konsenzus nije ConPsi retrieval index;
 ConPsi_rel_min/RCRmin/skala kazne dizajnerovi);
 mamci kopiraju oznaku (corrpen mehanizam); ista
 data/CRN nije svjeza potvrda; beam raste s k; strop
 CorrPena u primarnoj celiji; pool fiksan u satu.
"""
import json, os, random, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/'
                   'a5-ct5-corrpen-clock')
sys.path.insert(0, '/home/hatch/workspace/proactivity/'
                   'a5-ct4-motif-decomposition')
import test_a5_ct5_corrpen_clock as CT5
import test_a5_ct4_motif_decomposition as CT4
import test_a5_adversarial_izvan_xor as M

REPS, G, EPSQ = 200, 100, 0.02
VETO_MIN, RCR_MIN, PEN_SCALE, RC_CLUSTER = 0.50, 0.50, 0.10, 0.70
W_RV = (0.30, 0.25, 0.15, 0.30)  # VErr,VTransfer,Vups,VConPsi
HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_GROUPS = ['CP_OFF', 'CP_RA', 'CP_RA_RAND', 'CP_RA_INV',
                 'CP_RA_B', 'CP_RA_NOTR',
                 'REL_OFF', 'REL_RA', 'REL_RA_RAND']
CLOCK_GROUPS = ['CP_OFF', 'CP_RA', 'CP_RA_RAND', 'CP_RA_INV',
                'CP_RA_SWITCH50', 'CP_RA_NORCR']
ARMS = ['DRIFT', 'DRIFT2']
REPL = {8: {'gen': 196, 'CP': (0.990, 196),
            'REL': (0.846, 167), 'AND2_CP': 162,
            'AND2_REL': 96},
        16: {'gen': 197, 'CP': (0.994, 197),
             'REL': (0.651, 128), 'AND2_CP': 111,
             'AND2_REL': 51}}


class PoolEvalPred(CT5.PoolEval):
    """CT5.PoolEval.err_corr + predikcije kandidata.
    Kopija tijela err_corr (CT-5) s vracanjem pred
    bitsetova; quick mode provjerava jednakost err/
    corrpen s izvornim err_corr."""
    def err_corr_pred(self, X, y):
        n = len(y)
        words = (n + 63) // 64
        litw = np.zeros((self.n_vars, words), dtype=np.uint64)
        for v in range(self.n_vars):
            col = X[:, v].astype(bool)
            for w in range(words):
                seg = col[w * 64:(w + 1) * 64]
                litw[v, w] = int(sum(int(b) << i
                                     for i, b in enumerate(seg)))
        yw = np.zeros(words, dtype=np.uint64)
        for w in range(words):
            seg = y[w * 64:(w + 1) * 64]
            yw[w] = int(sum(int(b) << i
                            for i, b in enumerate(seg)))
        full = np.full(words, np.uint64(0xFFFFFFFFFFFFFFFF))
        if n % 64:
            full[-1] = np.uint64((1 << (n % 64)) - 1)
        vals = np.zeros((len(self.ops), words), dtype=np.uint64)
        li = self.lit_idx
        vals[li] = litw[self.var[li]]
        ng = li[self.neg[li]]
        vals[ng] ^= full
        for d, groups in self.by_depth.items():
            for op, idx in groups.items():
                if op == 1:
                    vals[idx] = vals[self.ch1[idx]] & \
                        vals[self.ch2[idx]]
                elif op == 2:
                    vals[idx] = vals[self.ch1[idx]] | \
                        vals[self.ch2[idx]]
                else:
                    vals[idx] = ~vals[self.ch1[idx]] & full
        pred = vals[self.roots]
        diff = (pred ^ yw).view(np.uint8)
        err = CT5.POP[diff].sum(axis=1) / n
        py = y.mean()
        px = X.mean(axis=0)
        pxy = (X * y[:, None]).mean(axis=0)
        den = np.sqrt(px * (1 - px) * py * (1 - py))
        acorr = np.where(den > 0,
                         np.abs((pxy - px * py) /
                                np.where(den > 0, den, 1)), 0.0)
        corrpen = (self.inc @ acorr) / self.nvar
        return err, corrpen, pred


def leader(score, seq):
    return int(np.lexsort((seq, score))[0])


def pred_bool_from_words(pred_words, n):
    """pred_words [q,words] uint64 -> bool [q,n], bit i =
    uzorak i (isti redoslijed kao err_corr litw)."""
    q, words = pred_words.shape
    bits = np.unpackbits(pred_words.view(np.uint8), axis=1,
                         bitorder='little')
    return bits[:, :n].astype(bool)


def ra_components(pred_q, y, size_q, size_pool_min,
                  size_pool_max, errB_q=None, notr=False):
    """RV komponente za clanove kvoruma.
    pred_q bool [q,n], y [n]. Vraca dict nizova duljine q
    + RA vrijednost. errB_q: ako zadan, VTransfer=1-errB
    (RA_B varijanta); notr: VTransfer:=VErr."""
    q, n = pred_q.shape
    h = n // 2
    err_h1 = (pred_q[:, :h] != y[:h]).mean(axis=1)
    err_h2 = (pred_q[:, h:] != y[h:]).mean(axis=1)
    v_err = 1 - err_h1
    if errB_q is not None:
        v_tr = 1 - np.asarray(errB_q, dtype=float)
    elif notr:
        v_tr = v_err.copy()
    else:
        v_tr = 1 - err_h2
    rng_size = max(size_pool_max - size_pool_min, 1.0)
    v_ups = 1 - (np.asarray(size_q, dtype=float)
                 - size_pool_min) / rng_size
    if q == 1:
        v_con = np.ones(1)
        pen = np.zeros(1)
    else:
        pf = pred_q.astype(float)
        # srednje slaganje s ostalima, bez samog sebe:
        # agree_i = mean_s [p_i*m_{-i} + (1-p_i)*(1-m_{-i})]
        tot = pf.sum(axis=0)
        m_oth = (tot[None, :] - pf) / (q - 1)
        agree = (pf * m_oth
                 + (1 - pf) * (1 - m_oth)).mean(axis=1)
        v_con = agree
        # kazna: treba parna slaganja; q velik samo AND2
        # (medijan 49/278) - matrica q x q prihvatljiva
        inter = pf @ pf.T
        ones = pf.sum(axis=1)
        agree_pair = (inter + (n - ones[:, None]
                               - ones[None, :] + inter)) / n
        rc = 2 * agree_pair - 1
        excess = np.maximum(0.0, rc - RC_CLUSTER) / 0.30
        np.fill_diagonal(excess, 0.0)
        pen = PEN_SCALE * excess.sum(axis=1) / (q - 1)
    rv = (W_RV[0] * v_err + W_RV[1] * v_tr
          + W_RV[2] * v_ups + W_RV[3] * v_con)
    return {'VErr': v_err, 'VTransfer': v_tr, 'Vups': v_ups,
            'VConPsi': v_con, 'penalty': pen, 'RV': rv,
            'RA': rv - pen}


def ra_pick(comp, seq_q, mode='RA', rng=None):
    """Indeks unutar kvoruma. RA/RAND: veto VConPsi<0.50;
    svi veto -> None (bazni vodja). INV: argmin, bez veta."""
    ra = comp['RA'].copy()
    if mode == 'RAND':
        ra = ra[rng.permutation(len(ra))]
    if mode == 'INV':
        return int(np.lexsort((seq_q, ra))[0]), False
    ok = comp['VConPsi'] >= VETO_MIN
    if not ok.any():
        return None, True
    ra_masked = np.where(ok, ra, -np.inf)
    return int(np.lexsort((seq_q, -ra_masked))[0]), False


def static_cell(score_base, seq, cf_cand, equiv, pred_all,
                y, size, errB, rng_seed, with_variants):
    """Sve staticke RA grupe za jedan bazni selektor.
    pred_all: funkcija idx->bool predikcije [len(idx),n]
    (staticki eval_mask po kandidatu kvoruma)."""
    j = leader(score_base, seq)
    qidx = np.where(score_base <= score_base[j] + EPSQ)[0]
    pred_q = pred_all(qidx)
    comp = ra_components(pred_q, y, size[qidx],
                         float(size.min()), float(size.max()))
    seq_q = seq[qidx]
    out = {'Q': int(len(qidx)), 'leader': int(j)}
    def row(pick_local):
        jj = j if pick_local is None else int(qidx[pick_local])
        return {'cf': float(cf_cand[jj]),
                'equiv': float(equiv[jj]),
                'flip': float(jj != j)}
    out['OFF'] = row(None)
    p_ra, all_veto = ra_pick(comp, seq_q, 'RA')
    out['RA'] = row(p_ra)
    out['all_veto'] = float(all_veto)
    out['veto_rate'] = float((comp['VConPsi'] < VETO_MIN).mean())
    rng = np.random.default_rng(rng_seed)
    p_rand, _ = ra_pick(comp, seq_q, 'RAND', rng)
    out['RA_RAND'] = row(p_rand)
    if with_variants:
        p_inv, _ = ra_pick(comp, seq_q, 'INV')
        out['RA_INV'] = row(p_inv)
        comp_b = ra_components(pred_q, y, size[qidx],
                               float(size.min()),
                               float(size.max()),
                               errB_q=errB[qidx])
        p_b, _ = ra_pick(comp_b, seq_q, 'RA')
        out['RA_B'] = row(p_b)
        comp_n = ra_components(pred_q, y, size[qidx],
                               float(size.min()),
                               float(size.max()), notr=True)
        p_n, _ = ra_pick(comp_n, seq_q, 'RA')
        out['RA_NOTR'] = row(p_n)
    # mehanizam: komponente vodje i RA izbora, flip vrsta
    jl = int(np.where(qidx == j)[0][0])
    out['comp_leader'] = {kk: float(comp[kk][jl])
                          for kk in ('VErr', 'VTransfer',
                                     'Vups', 'VConPsi',
                                     'penalty', 'RA')}
    if p_ra is not None:
        out['comp_ra'] = {kk: float(comp[kk][p_ra])
                          for kk in ('VErr', 'VTransfer',
                                     'Vups', 'VConPsi',
                                     'penalty', 'RA')}
        out['flip_kind'] = (f"{int(equiv[j] > 0.5)}->"
                            f"{int(equiv[qidx[p_ra]] > 0.5)}"
                            if qidx[p_ra] != j else 'none')
    else:
        out['comp_ra'] = out['comp_leader']
        out['flip_kind'] = 'none'
    return out


def run_rep(args):
    k, rep, d, env675, d_and, env_and = args
    cand, generated = CT4.build_candidates(k, d, env675,
                                           'XOR2')
    pe = PoolEvalPred(cand, 2 + k)
    seq = np.array([c['seq'] for c in cand])
    equiv = pe.equiv
    size = np.array([c['size'] for c in cand], dtype=float)
    errA = np.array([c['errA'] for c in cand])
    errB = np.array([c['errB'] for c in cand])
    corrpen = np.array([c['corrpen'] for c in cand])
    score_cp = errA + 0.10 * corrpen
    lit, ym, full = d['lit'], d['ym'], d['full']
    y_train = np.array([(ym >> i) & 1
                        for i in range(M.N_TRAIN)], dtype=bool)
    def pred_static(cands, lit_, full_):
        def f(idx):
            rows = []
            for i in idx:
                pm = M.eval_mask(cands[i]['e'], lit_, full_)
                rows.append([(pm >> t) & 1
                             for t in range(M.N_TRAIN)])
            return np.array(rows, dtype=bool)
        return f
    lit_b, ym_b, full_b = d['before']
    lit_a, ym_a, full_a = d['after']
    cf_cand = np.empty(len(cand))
    for i, c in enumerate(cand):
        pb = M.eval_mask(c['e'], lit_b, full_b)
        pa = M.eval_mask(c['e'], lit_a, full_a)
        ab = 1 - (pb ^ ym_b).bit_count() / M.N_TEST
        aa = 1 - (pa ^ ym_a).bit_count() / M.N_TEST
        cf_cand[i] = aa / ab if ab else np.nan
    out = {'generated': bool(generated),
           'pool_equiv': bool(equiv.max() > 0.5),
           'static': {}, 'clock': {}}
    # staticki XOR2
    cp = static_cell(score_cp, seq, cf_cand, equiv,
                     pred_static(cand, lit, full), y_train,
                     size, errB,
                     710000 + 1000 * k + rep, True)
    rel = static_cell(errB / 2, seq, cf_cand, equiv,
                      pred_static(cand, lit, full), y_train,
                      size, errB,
                      720000 + 1000 * k + rep, False)
    cell = {}
    for gname, src in (('CP_OFF', cp['OFF']),
                       ('CP_RA', cp['RA']),
                       ('CP_RA_RAND', cp['RA_RAND']),
                       ('CP_RA_INV', cp['RA_INV']),
                       ('CP_RA_B', cp['RA_B']),
                       ('CP_RA_NOTR', cp['RA_NOTR']),
                       ('REL_OFF', rel['OFF']),
                       ('REL_RA', rel['RA']),
                       ('REL_RA_RAND', rel['RA_RAND'])):
        cell[gname] = src
    cell['Q_CP'] = cp['Q']; cell['Q_REL'] = rel['Q']
    cell['veto_rate_cp'] = cp['veto_rate']
    cell['all_veto_cp'] = cp['all_veto']
    cell['comp_leader'] = cp['comp_leader']
    cell['comp_ra'] = cp['comp_ra']
    cell['flip_kind'] = cp['flip_kind']
    out['static']['XOR2'] = cell
    # staticki AND2 stres
    cand_a, gen_a = CT4.build_candidates(k, d_and, env_and,
                                         'AND2')
    seq_a = np.array([c['seq'] for c in cand_a])
    equiv_a = np.array([c['equiv'] for c in cand_a],
                       dtype=float)
    size_a = np.array([c['size'] for c in cand_a], dtype=float)
    errA_a = np.array([c['errA'] for c in cand_a])
    cp_a = np.array([c['corrpen'] for c in cand_a])
    errB_a = np.array([c['errB'] for c in cand_a])
    lit_and, ym_and, full_and = (d_and['lit'], d_and['ym'],
                                 d_and['full'])
    y_and = np.array([(ym_and >> i) & 1
                      for i in range(M.N_TRAIN)], dtype=bool)
    lb, yb, fb = d_and['before']; la, ya, fa = d_and['after']
    cf_a = np.empty(len(cand_a))
    for i, c in enumerate(cand_a):
        pb = M.eval_mask(c['e'], lb, fb)
        pa = M.eval_mask(c['e'], la, fa)
        ab = 1 - (pb ^ yb).bit_count() / M.N_TEST
        aa = 1 - (pa ^ ya).bit_count() / M.N_TEST
        cf_a[i] = aa / ab if ab else np.nan
    cp2 = static_cell(errA_a + 0.10 * cp_a, seq_a, cf_a,
                      equiv_a,
                      pred_static(cand_a, lit_and, full_and),
                      y_and, size_a, errB_a,
                      730000 + 1000 * k + rep, True)
    rel2 = static_cell(errB_a / 2, seq_a, cf_a, equiv_a,
                       pred_static(cand_a, lit_and, full_and),
                       y_and, size_a, errB_a,
                       740000 + 1000 * k + rep, False)
    cell = {}
    for gname, src in (('CP_OFF', cp2['OFF']),
                       ('CP_RA', cp2['RA']),
                       ('CP_RA_RAND', cp2['RA_RAND']),
                       ('CP_RA_INV', cp2['RA_INV']),
                       ('CP_RA_B', cp2['RA_B']),
                       ('CP_RA_NOTR', cp2['RA_NOTR']),
                       ('REL_OFF', rel2['OFF']),
                       ('REL_RA', rel2['RA']),
                       ('REL_RA_RAND', rel2['RA_RAND'])):
        cell[gname] = src
    cell['Q_CP'] = cp2['Q']; cell['Q_REL'] = rel2['Q']
    cell['veto_rate_cp'] = cp2['veto_rate']
    cell['all_veto_cp'] = cp2['all_veto']
    cell['comp_leader'] = cp2['comp_leader']
    cell['comp_ra'] = cp2['comp_ra']
    cell['flip_kind'] = cp2['flip_kind']
    cell['generated'] = bool(gen_a)
    out['static']['AND2'] = cell
    # sat: ista CRN izvlačenja kao CT-5/CT-6
    vars_list = [set(c['vars']) for c in cand]
    rng = random.Random(3100000 + 10000 * k + rep)
    draws = []
    for g in range(G):
        xc = np.array([[rng.randrange(2), rng.randrange(2)]
                       for _ in range(M.N_TRAIN)])
        u_spur = np.array([[rng.random() for _ in range(k)]
                           for _ in range(M.N_TRAIN)])
        u_noise = np.array([rng.random()
                            for _ in range(M.N_TRAIN)])
        draws.append((xc, u_spur, u_noise))
    for arm in ARMS:
        rows = []
        for g in range(G):
            if arm == 'DRIFT':
                agree = 0.90 + 0.09 * g / (G - 1)
            else:
                agree = 0.90 + 0.099 * g / (G - 1)
            xc, u_spur, u_noise = draws[g]
            lab = xc[:, 0] ^ xc[:, 1]
            spur = np.where(u_spur < agree,
                            lab[:, None], 1 - lab[:, None])
            X = np.hstack([xc, spur]).astype(float)
            y = np.where(u_noise < M.LABEL_NOISE,
                         1 - lab, lab).astype(float)
            err, cpen, pred_w = pe.err_corr_pred(X, y)
            score = err + 0.10 * cpen
            j = leader(score, seq)
            qidx = np.where(score <= score[j] + EPSQ)[0]
            pred_q = pred_bool_from_words(pred_w[qidx],
                                          M.N_TRAIN)
            comp = ra_components(pred_q, y.astype(bool),
                                 size[qidx], float(size.min()),
                                 float(size.max()))
            rows.append({'j': j, 'qidx': qidx, 'comp': comp})
        # grupe: stanje prethodnog izbora po grupi (RCR)
        curves = {grp: {'cf': [], 'equiv': [], 'flip': [],
                        'id': [], 'rcr_rej': []}
                  for grp in CLOCK_GROUPS}
        leader0 = {}
        prev_vars = {grp: None for grp in CLOCK_GROUPS}
        rng_rand = np.random.default_rng(
            750000 + 1000 * k + rep
            + (0 if arm == 'DRIFT' else 500))
        for g, r in enumerate(rows):
            j, qidx, comp = r['j'], r['qidx'], r['comp']
            seq_q = seq[qidx]
            p_ra, _ = ra_pick(comp, seq_q, 'RA')
            p_rand, _ = ra_pick(comp, seq_q, 'RAND', rng_rand)
            p_inv, _ = ra_pick(comp, seq_q, 'INV')
            def resolve(pick_local, use_rcr, grp):
                """-> (indeks kandidata, rcr_odbijen)"""
                if pick_local is None:
                    return j, 0.0
                jj = int(qidx[pick_local])
                if use_rcr and prev_vars[grp] is not None:
                    a, b = vars_list[jj], prev_vars[grp]
                    jac = (len(a & b) / len(a | b)
                           if (a | b) else 1.0)
                    if jac < RCR_MIN:
                        return j, 1.0
                return jj, 0.0
            picks = {}
            picks['CP_OFF'] = (j, 0.0)
            picks['CP_RA'] = resolve(p_ra, True, 'CP_RA')
            picks['CP_RA_NORCR'] = resolve(p_ra, False,
                                           'CP_RA_NORCR')
            picks['CP_RA_RAND'] = resolve(p_rand, True,
                                          'CP_RA_RAND')
            picks['CP_RA_INV'] = (int(qidx[p_inv]), 0.0)
            picks['CP_RA_SWITCH50'] = (
                resolve(p_ra, True, 'CP_RA_SWITCH50')
                if g < 50 else (j, 0.0))
            for grp in CLOCK_GROUPS:
                jj, rej = picks[grp]
                if g == 0:
                    leader0[grp] = jj
                cur = curves[grp]
                cur['cf'].append(float(cf_cand[jj]))
                cur['equiv'].append(float(equiv[jj]))
                cur['flip'].append(float(jj != j))
                cur['id'].append(float(jj == leader0[grp]))
                cur['rcr_rej'].append(rej)
                prev_vars[grp] = vars_list[jj]
        taus = {}
        for grp in CLOCK_GROUPS:
            cur = curves[grp]
            def first(cond):
                idx = [g for g, v in enumerate(cond) if v]
                return idx[0] if idx else G
            t_cf = first([v < 0.95 for v in cur['cf']])
            t_id = first([v < 0.5 for v in cur['id']])
            taus[grp] = {'tau_CF': t_cf, 'tau_ID': t_id,
                         'tau_sys': min(t_cf, t_id),
                         'mean_cf': float(np.mean(cur['cf'])),
                         'mean_equiv': float(
                             np.mean(cur['equiv'])),
                         'flip_rate': float(
                             np.mean(cur['flip'])),
                         'rcr_rej_rate': float(
                             np.mean(cur['rcr_rej']))}
        out['clock'][arm] = {
            'taus': taus,
            'q_median': float(np.median(
                [len(r['qidx']) for r in rows]))}
    return out


def boot_diff(a, b, rng, B=10000):
    a = np.array(a, dtype=float); b = np.array(b, dtype=float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    diff = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return (float(a.mean() - b.mean()),
            [float(np.percentile(diff, 2.5)),
             float(np.percentile(diff, 97.5))],
            float(min(1.0, 2 * min((diff <= 0).mean(),
                                   (diff >= 0).mean()))))


def boot_ci(vals, rng, B=10000):
    a = np.array(vals, dtype=float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    bm = a[idx].mean(axis=1)
    return [float(np.percentile(bm, 2.5)),
            float(np.percentile(bm, 97.5))]


def analyze(k, reps, rng):
    gen = sum(r['generated'] for r in reps)
    assert gen == REPL[k]['gen'], ('gen', gen)
    for gname, key in (('CP_OFF', 'CP'), ('REL_OFF', 'REL')):
        rows = [r['static']['XOR2'][gname] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in rows])), 3),
               int(sum(x['equiv'] for x in rows)))
        assert got == REPL[k][key], (gname, got)
    for gname, key in (('CP_OFF', 'AND2_CP'),
                       ('REL_OFF', 'AND2_REL')):
        eq = int(sum(r['static']['AND2'][gname]['equiv']
                     for r in reps))
        assert eq == REPL[k][key], (gname, eq)
    print(f"\n=== k={k} replikacije OK ===", flush=True)
    out = {'k': k, 'static': {}, 'clock': {}}
    for cell_name in ('XOR2', 'AND2'):
        cells = [r['static'][cell_name] for r in reps]
        co = {'groups': {}}
        print(f"-- staticki {cell_name} --")
        for grp in STATIC_GROUPS:
            rows = [c[grp] for c in cells]
            cf = [x['cf'] for x in rows]
            summ = {'cf': float(np.mean(cf)),
                    'cf_ci': boot_ci(cf, rng),
                    'equiv': float(np.mean(
                        [x['equiv'] for x in rows])),
                    'flip': float(np.mean(
                        [x['flip'] for x in rows]))}
            co['groups'][grp] = summ
            print(f"{grp:<12} CF {summ['cf']:.3f} "
                  f"CI[{summ['cf_ci'][0]:.3f},"
                  f"{summ['cf_ci'][1]:.3f}] "
                  f"ekviv {summ['equiv']:.3f} "
                  f"flip {summ['flip']:.3f}")
        co['Q_CP_median'] = float(np.median(
            [c['Q_CP'] for c in cells]))
        co['Q_REL_median'] = float(np.median(
            [c['Q_REL'] for c in cells]))
        co['veto_rate_cp'] = float(np.mean(
            [c['veto_rate_cp'] for c in cells]))
        co['all_veto_cp'] = float(np.mean(
            [c['all_veto_cp'] for c in cells]))
        kinds = {}
        for c in cells:
            kinds[c['flip_kind']] = kinds.get(
                c['flip_kind'], 0) + 1
        co['flip_kinds'] = kinds
        co['comp_leader'] = {
            kk: float(np.mean([c['comp_leader'][kk]
                               for c in cells]))
            for kk in cells[0]['comp_leader']}
        co['comp_ra'] = {
            kk: float(np.mean([c['comp_ra'][kk]
                               for c in cells]))
            for kk in cells[0]['comp_ra']}
        print(f"Q medijan CP {co['Q_CP_median']:.0f} "
              f"REL {co['Q_REL_median']:.0f} "
              f"veto_rate {co['veto_rate_cp']:.3f} "
              f"all_veto {co['all_veto_cp']:.3f}")
        print(f"flip vrste (vodja_ekviv->RA_ekviv): {kinds}")
        print("komponente vodja:",
              {kk: round(v, 3)
               for kk, v in co['comp_leader'].items()})
        print("komponente RA   :",
              {kk: round(v, 3)
               for kk, v in co['comp_ra'].items()})
        co['diffs'] = {}
        for a, b in (('CP_OFF', 'CP_RA'), ('CP_RA', 'CP_OFF'),
                     ('CP_RA', 'CP_RA_RAND'),
                     ('CP_RA', 'CP_RA_INV'),
                     ('CP_RA_B', 'CP_OFF'),
                     ('CP_RA_B', 'CP_RA'),
                     ('CP_RA_NOTR', 'CP_OFF'),
                     ('REL_RA', 'REL_OFF'),
                     ('REL_RA', 'REL_RA_RAND')):
            d, ci, p = boot_diff(
                [c[a]['cf'] for c in cells],
                [c[b]['cf'] for c in cells], rng)
            co['diffs'][f'{a}-{b}'] = {'d': d, 'ci': ci, 'p': p}
            print(f"  DeltaCF {a}-{b} {d:+.3f} "
                  f"CI[{ci[0]:+.3f},{ci[1]:+.3f}] p {p:.4f}")
        out['static'][cell_name] = co
    for arm in ARMS:
        ao = {'groups': {}}
        print(f"-- sat {arm} --")
        for grp in CLOCK_GROUPS:
            taus = [r['clock'][arm]['taus'][grp] for r in reps]
            summ = {
                'tau_sys_mean': float(np.mean(
                    [t['tau_sys'] for t in taus])),
                'tau_sys_ci': boot_ci(
                    [t['tau_sys'] for t in taus], rng),
                'tau_CF_mean': float(np.mean(
                    [t['tau_CF'] for t in taus])),
                'tau_ID_mean': float(np.mean(
                    [t['tau_ID'] for t in taus])),
                'censored': float(np.mean(
                    [t['tau_sys'] >= G for t in taus])),
                'mean_cf': float(np.mean(
                    [t['mean_cf'] for t in taus])),
                'mean_cf_ci': boot_ci(
                    [t['mean_cf'] for t in taus], rng),
                'mean_equiv': float(np.mean(
                    [t['mean_equiv'] for t in taus])),
                'flip_rate': float(np.mean(
                    [t['flip_rate'] for t in taus])),
                'rcr_rej_rate': float(np.mean(
                    [t['rcr_rej_rate'] for t in taus]))}
            ao['groups'][grp] = summ
            print(f"{grp:<16} tau_sys {summ['tau_sys_mean']:6.2f} "
                  f"cens {summ['censored']:.3f} "
                  f"meanCF {summ['mean_cf']:.3f} "
                  f"ekviv {summ['mean_equiv']:.3f} "
                  f"flip {summ['flip_rate']:.3f} "
                  f"rcr_rej {summ['rcr_rej_rate']:.3f}")
        ao['diffs'] = {}
        for a, b in (('CP_OFF', 'CP_RA'), ('CP_RA', 'CP_OFF'),
                     ('CP_RA', 'CP_RA_RAND'),
                     ('CP_RA', 'CP_RA_INV'),
                     ('CP_RA', 'CP_RA_NORCR'),
                     ('CP_RA_SWITCH50', 'CP_RA')):
            d, ci, p = boot_diff(
                [r['clock'][arm]['taus'][a]['mean_cf']
                 for r in reps],
                [r['clock'][arm]['taus'][b]['mean_cf']
                 for r in reps], rng)
            ao['diffs'][f'{a}-{b}'] = {'d': d, 'ci': ci, 'p': p}
            print(f"  Delta meanCF {a}-{b} {d:+.3f} "
                  f"CI[{ci[0]:+.3f},{ci[1]:+.3f}] p {p:.4f}")
        a = np.array([r['clock'][arm]['taus']['CP_OFF']
                      ['tau_sys'] for r in reps], dtype=float)
        b = np.array([r['clock'][arm]['taus']['CP_RA']
                      ['tau_sys'] for r in reps], dtype=float)
        idx = rng.integers(0, len(a), size=(10000, len(a)))
        ratio = a[idx].mean(axis=1) / b[idx].mean(axis=1)
        ao['tau_ratio_OFF_RA'] = float(a.mean() / b.mean())
        ao['tau_ratio_ci'] = [float(np.percentile(ratio, 2.5)),
                              float(np.percentile(ratio, 97.5))]
        print(f"  tau omjer OFF/RA {ao['tau_ratio_OFF_RA']:.3f} "
              f"CI[{ao['tau_ratio_ci'][0]:.3f},"
              f"{ao['tau_ratio_ci'][1]:.3f}]")
        out['clock'][arm] = ao
    return out


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('CT-7 RA switch-off, 200 ponavljanja po k, '
          'kriteriji prije pokretanja, prijedlog nije kanon'
          + (' [QUICK]' if quick else ''), flush=True)
    results = {}
    for k in ks:
        data = CT4.gen_data_n(k, 'XOR2')
        env675 = CT4.gen_env_n(k, 'XOR2')
        data_and = CT4.gen_data_n(k, 'AND2')
        env_and = CT4.gen_env_n(k, 'AND2')
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], env675[rep],
                 data_and[rep], env_and[rep])
                for rep in range(n)]
        if quick:
            # provjera err_corr_pred == err_corr
            cand, _ = CT4.build_candidates(k, data[0],
                                           env675[0], 'XOR2')
            pe = PoolEvalPred(cand, 2 + k)
            rng_q = np.random.default_rng(1)
            X = rng_q.integers(0, 2, size=(160, 2 + k)
                               ).astype(float)
            y = rng_q.integers(0, 2, size=160).astype(float)
            e1, c1 = pe.err_corr(X, y)
            e2, c2, pw = pe.err_corr_pred(X, y)
            assert np.allclose(e1, e2) and np.allclose(c1, c2)
            pb = pred_bool_from_words(pw, 160)
            assert np.allclose((pb != y.astype(bool)).mean(axis=1),
                               e2)
            print(f'k={k} err_corr_pred provjera OK, '
                  f'pool {len(cand)}', flush=True)
            with Pool(2) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, r['generated'],
                      r['static']['XOR2']['CP_OFF'],
                      r['static']['XOR2']['CP_RA'],
                      r['static']['AND2']['CP_RA'],
                      r['clock']['DRIFT']['taus']['CP_RA'])
            continue
        cache = f'{HERE}/cache_ct7_k{k}.json'
        reps = json.load(open(cache)) if os.path.exists(cache) \
            else []
        print(f'Cache k={k}: {len(reps)}/{REPS}', flush=True)
        with Pool(int(os.environ.get('POOL_N', '4'))) as p:
            while len(reps) < REPS:
                chunk = args[len(reps):len(reps) + 10]
                reps.extend(p.map(run_rep, chunk))
                json.dump(reps, open(cache, 'w'))
                print(f'Napredak k={k}: {len(reps)}/{REPS}',
                      flush=True)
        rng = np.random.default_rng(20861716 + k)
        results[k] = analyze(k, reps, rng)
    if quick or len(results) < 2:
        return
    fam = []
    for k in (8, 16):
        fam.append((k, 'static_XOR2',
                    results[k]['static']['XOR2']['diffs']
                    ['CP_OFF-CP_RA']['p']))
        fam.append((k, 'static_AND2',
                    results[k]['static']['AND2']['diffs']
                    ['CP_OFF-CP_RA']['p']))
        fam.append((k, 'clock_DRIFT',
                    results[k]['clock']['DRIFT']['diffs']
                    ['CP_OFF-CP_RA']['p']))
    padj = CT4.holm([p for _, _, p in fam])
    holm_out = {f'k{k}/{name}': pa
                for (k, name, _), pa in zip(fam, padj)}
    print('\nHolm primarna obitelj (6):',
          {kk: round(v, 4) for kk, v in holm_out.items()})
    def sd(k, cell, key):
        return results[k]['static'][cell]['diffs'][key]
    def cd(k, arm, key):
        return results[k]['clock'][arm]['diffs'][key]
    engagement = all(
        results[k]['static']['XOR2']['groups']['CP_RA']['flip']
        >= 0.02
        or results[k]['static']['AND2']['groups']['CP_RA']['flip']
        >= 0.02
        or results[k]['clock']['DRIFT']['groups']['CP_RA']
        ['flip_rate'] >= 0.02
        for k in (8, 16))
    collapse = all(
        results[k]['clock']['DRIFT']['tau_ratio_OFF_RA'] <= 0.5
        or sd(k, 'XOR2', 'CP_OFF-CP_RA')['d'] <= -0.10
        for k in (8, 16))
    survive = all(
        results[k]['static']['XOR2']['groups']['CP_OFF']['cf']
        >= 0.90
        and sd(k, 'XOR2', 'CP_OFF-CP_RA')['ci'][0] > -0.02
        and cd(k, 'DRIFT', 'CP_OFF-CP_RA')['ci'][0] > -0.02
        for k in (8, 16))
    def helps(cell_fn):
        return all(
            cell_fn(k, 'CP_RA-CP_OFF')['d'] >= 0.02
            and cell_fn(k, 'CP_RA-CP_OFF')['ci'][0] > 0
            and cell_fn(k, 'CP_RA-CP_RA_RAND')['d'] >= 0.02
            and cell_fn(k, 'CP_RA-CP_RA_INV')['d'] >= 0.02
            for k in (8, 16))
    ra_helps_and2 = helps(lambda k, key: sd(k, 'AND2', key))
    ra_helps_drift2 = helps(lambda k, key: cd(k, 'DRIFT2', key))
    pos_control = any(
        abs(sd(k, 'XOR2', 'REL_RA-REL_OFF')['d']) >= 0.02
        for k in (8, 16))
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print('ENGAGEMENT (flip>=0.02 negdje, oba k):', engagement)
    print('KOLAPS bez RA (RA nuzna):', collapse)
    print('PREZIVLJAVANJE bez RA:', survive)
    print('RA POMAŽE AND2:', ra_helps_and2,
          '| DRIFT2:', ra_helps_drift2)
    print('POZITIVNA KONTROLA REL+RA efekt:', pos_control)
    json.dump({'results': results, 'holm': holm_out,
               'engagement': engagement,
               'collapse': collapse, 'survive': survive,
               'ra_helps_and2': ra_helps_and2,
               'ra_helps_drift2': ra_helps_drift2,
               'pos_control': pos_control},
              open(f'{HERE}/rezultati_ct7_ra_switchoff.json',
                   'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
