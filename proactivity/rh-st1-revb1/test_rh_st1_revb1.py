#!/usr/bin/env python3
"""
RH-ST1 Rev B.1 - STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON.
Kanon ostaje REF v0.9.7. AR145-AR149. Sve definicije/kriteriji
zakljucani su u ovom docstringu PRIJE pune izvedbe; quick mode
(2 rep) sluzi samo provjeri koda, nije rezultat. Cilj je
falsificirati indikator C_dev, ne dokazati pacemaker. Bez H
intervencije.

APARAT (preuzet iz CT-8 sata, Rev B.1 operacionalizacija):
 Kandidatski pool gradi se jednom po (rep,istina,okolina) iz
 pocetnog statickog dataseta (train n=160, label-noise 0.05,
 OLD mamci kopiraju oznaku agree=0.90, NEW mamci kopiraju
 latentni Z neovisan o oznaci P(Z=1)=P(y=1) agree=0.90) beam
 generacijom CT-4 aparata (k8 BEAM128, k16 BEAM512) i zatim je
 FIKSAN kroz svih G=100 generacija svih celija tog repa.
 Svaka generacija svjezi train uzorak n=160 (SAMPLE: prvih n_g
 redaka istog uzorka) iz istih CRN drawova preko celija.
 Eval BEFORE agree=0.90 / AFTER agree=0.10 prema oznaci;
 CF(c)=acc_AFTER/acc_BEFORE, EQ(c)=ekvivalencija kandidata.
 Ranking score = errA + 0.10*corrpen (errA train greska,
 corrpen prosjek |corr| varijabli kandidata s y), lider =
 argmin, tie-break manji seq. Kvorum = kandidati sa score <=
 lider+eps, eps=0.02 osim QUORUM celije eps 0.02->0.20 linearno.
 RA komponente u kvorumu (CT-7 tocne formule): VErr=1-err prva
 polovica traina, VTransfer=1-err druga polovica,
 Vups=1-(size-size_min_pool)/(size_max_pool-size_min_pool),
 VConPsi=prosjecno slaganje predikcija s ostalim clanovima
 kvoruma, penalty=0.10*mean_{drugi} max(0,RC-0.70)/0.30,
 RC=2*slaganje-1. RA score=0.30 VErr+0.25 VTransfer+0.15 Vups
 +0.30 VConPsi-penalty; veto VConPsi<0.50; RA_FULL pick =
 argmax RA score medju ne-veto (svi veto -> lider), tie seq.
 c_ref = RA_FULL pick, fiksiran prije ablacija.

s_A I MAX-MARGIN FUNKCIONAL:
 Komponente N=[CorrPen,VErr,VTransfer,Vups,VConPsi], clanovi
 s_A(c)=sum_{i in A} term_i(c) nad kandidatima kvoruma:
  term_CorrPen = -0.10*corrpen(c)
  term_VErr = +0.30*VErr(c); term_VTransfer=+0.25*VTransfer(c)
  term_Vups = +0.15*Vups(c)
  term_VConPsi = +0.30*VConPsi(c)-penalty(c)
 v_t(A)=s_A(c_ref)-max_{c!=c_ref u kvorumu} s_A(c), v_t(empty)=0; Q=1 => v=0 (guard, quick provjera).
 Samo trening informacije; EQ/CF ne ulaze u C_dev.
 phi = tocan Shapley v nad 5 komponenti.
 E*_redist: restriktirana podigra v^(-i)(A)=v(A), A subset
 N\\{i}; phi_j^(-i) Shapley podigre; d_j=phi_j^(-i)-phi_j,
 dbar=prosjek d_j preko j!=i;
 E*=(1/5)sum_i [sum_{j!=i}|d_j-dbar|/(sum_{j!=i}|phi_j|+1e-12)].
 Guard: nazivnik<1e-9 prijavljen (udio generacija).
 S_cov(t): rolling W=10 (t>=9; prije NaN),
  sum_{i!=j}Cov_W(phi_i,phi_j)/sum_i Var_W(phi_i), populacijske
  kovarijance; nazivnik<1e-12 => S_cov=0 i flag. Dekompozicija
  Var_W(margina v(N)) i sum Var_W(phi) spremljena; kontrola
  prediktivne vrijednosti same Var_W(margina) sekundarno.
 Qorg=log(1+n_active)*Hq, n_active |phi_i|>0.05 sum|phi|,
 Hq normalizirana entropija udjela |phi_i| (log 5).
 z=[S_cov,E*_redist,Qorg]. R1: R_switch = udio LOO uklanjanja
 j gdje se rival argmax s_{N\\j} razlikuje od rivala punog
 skupa; interaction = prosjek |Shapley interaction index|
 preko 10 parova (tocna formula); udio generacija E*==0
 (tol 1e-15) i Var(E*) po celiji; degeneracija E*=0 u >50%
 generacija primarne celije => celija nevaljana, prijavljeno,
 ne falsifikacija.

PILOT I C_dev:
 Neovisni STAT pilot, odvojeni seedovi, 100 ponavljanja/k,
 AND2/XOR2 x OLD/NEW, G=100, STAT dinamika. Referenca mu0,
 Sigma0 z vektora (t=9..99) po (k,istina,okolina),
 lambda=max(0.10*trace(Sigma0)/3,1e-12), inverzija pinv ako singularno (guard zapisan nakon quick provjere koda, prije pune izvedbe),
 C_dev=Mahalanobis(z;mu0,Sigma0+lambda I).
 Prag alarma po (k,istina,okolina) kalibriran na stopu alarma
 po ponavljanju: bira se prag iz mreze pilot C_dev vrijednosti
 koji minimizira |udio pilot repova s 3 uzastopna C_dev>prag
 (t>=10) - 0.10|, tie veci prag. Nesigurnost kalibracije
 prijavljena (Wilson CI stope). Smjerni C=(z-score zbroj po
 pilotu)/3 samo sekundarno.

TEST:
 200 ponavljanja/k, svjezi seedovi razliciti od pilota i CT-8,
 G=100. Primarne celije AND2/XOR2 x OLD/NEW x DEG/SAMPLE x
 rampa A/B x k = 32 celije. Rampa A L=t/(G-1); B L=0 t<40,
 0.5 40<=t<70, 1 t>=70. DEG label-noise=0.05+0.25L primijenjen
 na svjezi uzorak svake generacije (flip po un<L-noise).
 SAMPLE n_g=round(160-140L), noise 0.05. STAT noise0.05 n160
 eps0.02 L=0 kontrola. QUORUM eps=0.02+0.18t/(G-1), noise0.05,
 sekundarno. R2 zdrava adaptacija: noise0.05 n160 eps0.02;
 od t>=50 decoy agree 0.90->0.70 i sinonimna grammar zamjena
 = ciklicka permutacija decoy stupaca za 1; alarm prozor t>=50
 naspram STAT istog prozora; celije AND2/XOR2 x OLD/NEW x k.
 tau_EQ prva t>=10 s EQ_{t-2}=EQ_{t-1}=EQ_t=0 (EQ RA_FULL
 picka). tau_Cdev prva t>=10 s C_dev>prag 3 uzastopno.
 Lead primarno bezuvjetan: P_early=#(tau_Cdev<tau_EQ)/
 #(tau_EQ identificiran) po stratumu k x rampa pooled preko
 podcelija, kolaps bez alarma promašaj; kriterij >=0.60 i
 donja bootstrap CI>0.50. Medijan lead uvjetan sekundarno.
 Celije/repovi kolabirani prije t=10 (tau_EQ nemoguc po
 definiciji; EQ=0 sve t<10) prijavljeni zasebno.

LANDMARK / PRIMARNI ESTIMAND:
 Landmark vremena t=10,15,...,85, horizont 10, at-risk
 tau_EQ>t ili bez kolapsa; ishod tau_EQ u (t,t+10].
 Značajke u t: logQ=log(max(Q,1)), RIDI=dTV(S_t,S_{t-1})^2,
 S_t=|phi_t|/sum|phi_t| (sum<1e-12 => uniformno, flag),
 L(t), t; X0=[logQ,RIDI,L,t], X1=X0+C_dev(t).
 Model logisticka regresija L2=1e-4, standardizacija po train
 skupu, split po repovima: train rep<100, test rep>=100.
 DeltaAUC po podceliji na test repovima; podcelija s <5
 dogadjaja ili <5 nedogadjaja u testu iskljucena i prijavljena;
 stratum s <4 definirane podcelije neodlucen.
 theta_{k,r}=makroprosjek DeltaAUC preko 8 podcelija
 AND2/XOR2 x OLD/NEW x DEG/SAMPLE (jednake tezine).
 Bootstrap po cijelim test repovima B=2000 (predikcije fiksne),
 p za H0 theta<=0.02 = udio bootstrap theta<=0.02, Holm4.
 Strogi prolaz: sva 4 stratuma theta>=0.02 i Holm p<0.05,
 plus lead kriterij sva 4 stratuma, STAT lazni alarm <=20%
 pooled, R2 alarm <=STAT+20pp i R2 EQ kolaps <=20%.
 Oracle X=[logQ,RIDI,L,t,EQ_t,CF_t] vs +C_dev sekundarno.
 R3 transfer: landmark model treniran na rampi A train
 repovima, testiran na rampi B test repovima i obrnuto,
 DeltaAUC makro po k, bez podesavanja.

F1-F5:
 F1 nema lead (P_early<0.60 ili CI ne iskljucuje 0.50).
 F2 DeltaAUC~0 (theta<0.02 ili Holm p>=0.05; sirok CI =
 neodluceno, ne falsificirano).
 F3 |corr(C_dev,logQ)|>0.95 pooled primarno i theta<0.02.
 F4 nestabilnost: prolaz ne vrijedi na oba k/rampa ili
 transfer DeltaAUC<0 u bilo kojem smjeru/k.
 F5 rezidualni relacijski null B=20: objekt
 Z_i(t)=(phi_i(t),{phi_i^(-j)(t):j!=i}); svaki skalar
 rezidualiziran linearnom regresijom na [1,L(t)] po trajektoriji,
 reziduali kruzno pomaknuti zajednickim pomakom po komponenti i
 (pomak uniforman 11..89, neovisan po i/rep/celija), trend
 vracen; rekonstrukcija phi_null, E*_null, S_cov_null,
 Qorg_null, C_dev_null istim pilot referencama; landmark
 DeltaAUC_null istim splitom/modelom; kriterij
 DeltaAUC_real-median(DeltaAUC_null)>0 po stratumu i
 randomizacijski p=(1+#(null>=real))/(B+1) prijavljen;
 F5 pada ako medijan null >= real u bilo kojem stratumu.
"""
import itertools, json, math, os, sys, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct8-eq-primary')
import test_a5_ct8_eq_primary as C8
CT4 = C8.CT4; M = C8.M

HERE = os.path.dirname(os.path.abspath(__file__))
G = 100
TRUTHS = C8.TRUTHS
ENVS = ['OLD', 'NEW']
CELLS = ['STAT', 'DEG-A', 'DEG-B', 'SAMPLE-A', 'SAMPLE-B', 'QUORUM', 'R2']
PILOT_REPS, TEST_REPS = 100, 200
PILOT_BASE, TEST_BASE = 2026126000, 2026127000
EPS0 = 0.02

# Shapley / LOO / interaction linear operators on v[32]
def _shap_mat(active):
    act = list(active); m = len(act)
    Mx = np.zeros((5, 32))
    for i in act:
        others = [a for a in act if a != i]
        for r in range(m):
            w = math.factorial(r) * math.factorial(m - r - 1) / math.factorial(m)
            for S in itertools.combinations(others, r):
                mask = sum(1 << a for a in S)
                Mx[i, mask | (1 << i)] += w
                Mx[i, mask] -= w
    return Mx

SHAP_MAT = _shap_mat(range(5))
LOO_MAT = np.stack([_shap_mat([a for a in range(5) if a != i])
                    for i in range(5)])  # [removed i, component j, mask]
PAIRS = list(itertools.combinations(range(5), 2))
INT_MAT = np.zeros((len(PAIRS), 32))
for pi, (i, j) in enumerate(PAIRS):
    others = [a for a in range(5) if a not in (i, j)]
    for r in range(4):
        w = math.factorial(r) * math.factorial(3 - r) / math.factorial(4)
        for S in itertools.combinations(others, r):
            mask = sum(1 << a for a in S)
            INT_MAT[pi, mask | (1 << i) | (1 << j)] += w
            INT_MAT[pi, mask | (1 << i)] -= w
            INT_MAT[pi, mask | (1 << j)] -= w
            INT_MAT[pi, mask] += w
SUBSET_MAT = np.array([[1.0 if (s >> b) & 1 else 0.0
                        for s in range(32)] for b in range(5)])


def draws(base, k, rep):
    rng = np.random.default_rng(base + 100000 * k + rep)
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
    # clock draws
    d['xc'] = rng.integers(0, 2, size=(G, M.N_TRAIN, 2))
    d['uz'] = rng.random((G, M.N_TRAIN))
    d['ud'] = rng.random((G, M.N_TRAIN, k))
    d['un'] = rng.random((G, M.N_TRAIN))
    return d


def gen_state(pool, X, y, eps, cf):
    err, corrpen, pred_w = pool.err_corr(X, y)
    rank = err + 0.10 * corrpen
    order = pool.seq_order
    j = int(order[np.argmin(rank[order])])
    qidx = order[rank[order] <= rank[j] + eps]
    comp = C8.ra_components(pred_w[qidx], y, pool.size[qidx],
                            float(pool.size.min()), float(pool.size.max()))
    terms = np.column_stack([
        -0.10 * corrpen[qidx], 0.30 * comp['VErr'],
        0.25 * comp['VTransfer'], 0.15 * comp['Vups'],
        0.30 * comp['VConPsi'] - comp['penalty']])
    ra = terms[:, 1:].sum(axis=1)
    veto = comp['VConPsi'] < C8.VETO_MIN
    if veto.all():
        ref_pos = int(np.where(qidx == j)[0][0]) if j in qidx else 0
    else:
        ref_pos = C8.pick_argmax(ra, pool.seq[qidx], veto)
    ref = int(qidx[ref_pos])
    scores = terms @ SUBSET_MAT          # [Q,32]
    rival_scores = scores.copy()
    rival_scores[ref_pos, :] = -np.inf
    rival_pos = np.argmax(rival_scores, axis=0)
    if len(qidx) == 1:
        v = np.zeros(32); rival_pos = np.zeros(32, dtype=int)
    else:
        v = scores[ref_pos] - rival_scores[rival_pos, np.arange(32)]
        v[0] = 0.0
    phi = SHAP_MAT @ v
    loo = np.einsum('ijm,m->ij', LOO_MAT, v)   # loo[removed, comp]
    # E*_redist
    e_terms = []
    guard = 0
    for i in range(5):
        js = [j2 for j2 in range(5) if j2 != i]
        d = loo[i, js] - phi[js]
        denom = np.abs(phi[js]).sum()
        if denom < 1e-9:
            guard += 1
        e_terms.append(np.abs(d - d.mean()).sum() / (denom + 1e-12))
    e_star = float(np.mean(e_terms))
    # Qorg
    aphi = np.abs(phi); tot = aphi.sum()
    if tot < 1e-12:
        shares = np.full(5, 0.2); n_active = 0; hq = 1.0
    else:
        shares = aphi / tot
        n_active = int((aphi > 0.05 * tot).sum())
        p = shares[shares > 0]
        hq = float(-(p * np.log(p)).sum() / math.log(5))
    qorg = math.log1p(n_active) * hq
    # rival switch LOO
    full_rival = rival_pos[31]
    switches = [rival_pos[31 ^ (1 << i)] != full_rival for i in range(5)]
    inter = float(np.abs(INT_MAT @ v).mean())
    return {
        'phi': phi, 'loo': loo, 'eq': float(pool.equiv[ref]),
        'cf': float(cf[ref]), 'Q': int(len(qidx)),
        'margin': float(v[31]), 'e_star': e_star, 'qorg': qorg,
        'shares': shares, 'r_switch': float(np.mean(switches)),
        'interaction': inter, 'guard': guard,
        'uses_spur': float(pool.uses_spur[ref]),
        'veto_rate': float(veto.mean())}


def ramp_L(cell, t):
    if cell.endswith('-A'):
        return t / (G - 1)
    if cell.endswith('-B'):
        return 0.0 if t < 40 else (0.5 if t < 70 else 1.0)
    return 0.0


def trajectory(k, truth, env, cell, pool, cf, dr):
    f, py = TRUTHS[truth]
    phi = np.zeros((G, 5)); loo = np.zeros((G, 5, 5))
    eq = np.zeros(G); cfv = np.zeros(G); Q = np.zeros(G)
    margin = np.zeros(G); e_star = np.zeros(G); qorg = np.zeros(G)
    shares = np.zeros((G, 5)); rsw = np.zeros(G); inter = np.zeros(G)
    guard = np.zeros(G); Larr = np.zeros(G); spur = np.zeros(G)
    for t in range(G):
        L = ramp_L(cell, t); Larr[t] = L
        lab = f(dr['xc'][t]); z = (dr['uz'][t] < py).astype(int)
        tgt = lab if env == 'OLD' else z
        agree = 0.90
        if cell == 'R2' and t >= 50:
            agree = 0.70
        X = C8.make_X(dr['xc'][t], dr['ud'][t], tgt, agree)
        if cell == 'R2' and t >= 50 and k > 1:
            X = X.copy(); X[:, 2:] = np.roll(X[:, 2:], 1, axis=1)
        if cell.startswith('DEG'):
            noise = 0.05 + 0.25 * L; n_g = M.N_TRAIN
        elif cell.startswith('SAMPLE'):
            noise = 0.05; n_g = int(round(160 - 140 * L))
        else:
            noise = 0.05; n_g = M.N_TRAIN
        eps = 0.02 + 0.18 * t / (G - 1) if cell == 'QUORUM' else EPS0
        y = np.where(dr['un'][t][:n_g] < noise, 1 - lab[:n_g], lab[:n_g])
        st = gen_state(pool, X[:n_g], y, eps, cf)
        phi[t] = st['phi']; loo[t] = st['loo']; eq[t] = st['eq']
        cfv[t] = st['cf']; Q[t] = st['Q']; margin[t] = st['margin']
        e_star[t] = st['e_star']; qorg[t] = st['qorg']
        shares[t] = st['shares']; rsw[t] = st['r_switch']
        inter[t] = st['interaction']; guard[t] = st['guard']
        spur[t] = st['uses_spur']
    # S_cov rolling W=10 + decomposition
    s_cov = np.full(G, np.nan); var_m = np.full(G, np.nan)
    sum_var = np.full(G, np.nan); s_guard = np.zeros(G)
    for t in range(9, G):
        W = phi[t - 9:t + 1]
        var_i = W.var(axis=0)
        denom = var_i.sum()
        var_m[t] = margin[t - 9:t + 1].var()
        sum_var[t] = denom
        if denom < 1e-12:
            s_cov[t] = 0.0; s_guard[t] = 1
        else:
            s_cov[t] = var_m[t] / denom - 1.0
    z = np.column_stack([s_cov, e_star, qorg])
    ridi = np.full(G, np.nan)
    if G > 1:
        tv = 0.5 * np.abs(np.diff(shares, axis=0)).sum(axis=1)
        ridi[1:] = tv ** 2
    return {'phi': phi.astype(np.float32), 'loo': loo.astype(np.float32),
            'eq': eq, 'cf': cfv, 'Q': Q, 'margin': margin,
            'e_star': e_star, 'qorg': qorg, 's_cov': s_cov, 'z': z,
            'var_margin': var_m, 'sum_var_phi': sum_var,
            'ridi': ridi, 'logQ': np.log(np.maximum(Q, 1)),
            'r_switch': rsw, 'interaction': inter, 'guard': guard,
            's_guard': s_guard, 'L': Larr, 'uses_spur': spur}


def run_rep(args):
    kind, k, rep = args
    base = PILOT_BASE if kind == 'pilot' else TEST_BASE
    dr = draws(base, k, rep)
    out = {}
    for truth in TRUTHS:
        for env in ENVS:
            d, envB, Xtr, ytr, evals, dc = C8.dataset(k, truth, env, dr)
            cand, generated = CT4.build_candidates(k, d, envB, truth)
            pool = C8.BitPool(cand, 2 + k)
            def acc(ph):
                X, y = evals[ph]
                err, _, _ = pool.err_corr(X, y)
                return 1 - err
            ab, aa = acc('before'), acc('after')
            cf = aa / np.where(ab > 0, ab, np.nan)
            cells = ['STAT'] if kind == 'pilot' else CELLS
            for cell in cells:
                tr = trajectory(k, truth, env, cell, pool, cf, dr)
                tr['pool_equiv'] = float(pool.equiv.max() > 0.5)
                tr['pool_size'] = int(len(cand))
                out[f'{truth}_{env}_{cell}'] = tr
    return kind, k, rep, out


def collect(kind, k, reps, procs=4):
    cache = os.path.join(HERE, f'cache_{kind}_k{k}.npz')
    if os.path.exists(cache):
        data = np.load(cache)
        if int(data['reps']) == reps:
            return {key: data[key] for key in data.files if key != 'reps'}
    tasks = [(kind, k, r) for r in range(reps)]
    results = {}
    with Pool(procs) as pool:
        for i, (kd, kk, rep, out) in enumerate(
                pool.imap_unordered(run_rep, tasks, chunksize=2)):
            results[rep] = out
            if (i + 1) % 20 == 0:
                print(f'{kind} k{k}: {i+1}/{reps} rep', flush=True)
    # stack
    stacked = {}
    keys = list(results[0].keys())
    for key in keys:
        for field in results[0][key]:
            arr = np.stack([np.asarray(results[r][key][field])
                            for r in range(reps)])
            stacked[f'{key}|{field}'] = arr
    np.savez_compressed(cache, reps=reps, **stacked)
    return stacked


def get(data, truth, env, cell, field):
    return data[f'{truth}_{env}_{cell}|{field}']


# ---------------- pilot reference / C_dev ----------------
def pilot_reference(pilot, k):
    refs = {}
    for truth in TRUTHS:
        for env in ENVS:
            z = get(pilot, truth, env, 'STAT', 'z')[:, 9:, :].reshape(-1, 3)
            z = z[np.isfinite(z).all(axis=1)]
            mu = z.mean(axis=0); cov = np.cov(z.T)
            lam = max(0.10 * np.trace(cov) / 3, 1e-12)
            inv = np.linalg.pinv(cov + lam * np.eye(3))
            refs[(truth, env)] = {'mu': mu, 'cov': cov, 'lam': lam,
                                   'inv': inv, 'sd': z.std(axis=0)}
    return refs


def c_dev_of(z, ref):
    d = z - ref['mu']
    q = np.einsum('...i,ij,...j->...', d, ref['inv'], d)
    return np.sqrt(np.maximum(q, 0))


def alarm_tau(cdev, thr, start=10):
    """cdev [R,G] -> tau first t>=start 3 consecutive >thr, G if none."""
    R, Gg = cdev.shape
    tau = np.full(R, Gg, dtype=float)
    cond = cdev > thr
    for t in range(start, Gg - 2):
        hit = cond[:, t] & cond[:, t + 1] & cond[:, t + 2]
        tau[hit & (tau == Gg)] = t
    return tau


def calibrate_thresholds(pilot, refs, k):
    thr = {}; info = {}
    for truth in TRUTHS:
        for env in ENVS:
            z = get(pilot, truth, env, 'STAT', 'z')
            cd = c_dev_of(z, refs[(truth, env)])
            grid = np.unique(np.nanpercentile(cd[:, 9:], np.linspace(50, 99.9, 200)))
            best = None
            for cand in grid:
                rate = float(np.mean(alarm_tau(cd, cand) < G))
                score = (abs(rate - 0.10), -cand)
                if best is None or score < best[0]:
                    best = (score, float(cand), rate)
            thr[(truth, env)] = best[1]
            n = cd.shape[0]; x = int(round(best[2] * n))
            # Wilson CI
            ph = x / n; den = 1 + 1.96 ** 2 / n
            cen = (ph + 1.96 ** 2 / (2 * n)) / den
            half = 1.96 * math.sqrt(ph * (1 - ph) / n + 1.96 ** 2 / (4 * n * n)) / den
            info[f'{truth}_{env}'] = {'thr': best[1], 'pilot_alarm_rate': best[2],
                                      'wilson_ci': [cen - half, cen + half],
                                      'mu': refs[(truth, env)]['mu'].tolist(),
                                      'lam': float(refs[(truth, env)]['lam'])}
    return thr, info


def tau_eq_of(eq):
    """eq [R,G] -> tau first t>=10 eq[t-2..t]==0; G if none.
    Also collapsed_before_10 flag eq[:10] all zero."""
    R, Gg = eq.shape
    tau = np.full(R, Gg, dtype=float)
    for t in range(10, Gg):
        hit = (eq[:, t] == 0) & (eq[:, t - 1] == 0) & (eq[:, t - 2] == 0)
        tau[hit & (tau == Gg)] = t
    return tau


# ---------------- landmark ----------------
LANDMARKS = list(range(10, 86, 5))

def landmark_rows(data, refs, thr, k, truth, env, cell, cdev_override=None):
    eq = get(data, truth, env, cell, 'eq')
    cf = get(data, truth, env, cell, 'cf')
    logQ = get(data, truth, env, cell, 'logQ')
    ridi = get(data, truth, env, cell, 'ridi')
    L = get(data, truth, env, cell, 'L')
    var_m = get(data, truth, env, cell, 'var_margin')
    if cdev_override is not None:
        cdev = cdev_override
    else:
        cdev = c_dev_of(get(data, truth, env, cell, 'z'), refs[(truth, env)])
    teq = tau_eq_of(eq)
    rows = []
    R = eq.shape[0]
    for rep in range(R):
        for t in LANDMARKS:
            if teq[rep] <= t:
                continue
            if not np.isfinite(cdev[rep, t]):
                continue
            y = float(t < teq[rep] <= t + 10)
            rows.append([rep, t, y, logQ[rep, t],
                         0.0 if not np.isfinite(ridi[rep, t]) else ridi[rep, t],
                         L[rep, t], float(t), cdev[rep, t],
                         eq[rep, t], cf[rep, t],
                         0.0 if not np.isfinite(var_m[rep, t]) else var_m[rep, t]])
    return np.array(rows, dtype=float) if rows else np.zeros((0, 11))


def fit_predict(rows_tr, rows_te, cols):
    ytr = rows_tr[:, 2]
    if len(set(ytr.tolist())) < 2 or len(rows_te) == 0:
        return np.full(len(rows_te), np.nan)
    Xtr = rows_tr[:, cols]; Xte = rows_te[:, cols]
    mu = Xtr.mean(axis=0); sd = Xtr.std(axis=0); sd[sd == 0] = 1.0
    beta = C8.logistic_fit((Xtr - mu) / sd, ytr)
    Xd = np.column_stack([np.ones(len(rows_te)), (Xte - mu) / sd])
    return 1 / (1 + np.exp(-np.clip(Xd @ beta, -30, 30)))


def delta_auc_cell(rows_tr, rows_te, cols0, cols1):
    y = rows_te[:, 2]
    if y.sum() < 5 or (1 - y).sum() < 5:
        return None
    p0 = fit_predict(rows_tr, rows_te, cols0)
    p1 = fit_predict(rows_tr, rows_te, cols1)
    if np.isnan(p0).any() or np.isnan(p1).any():
        return None
    return {'delta': float(C8.auc_score(y, p1) - C8.auc_score(y, p0)),
            'auc0': float(C8.auc_score(y, p0)),
            'auc1': float(C8.auc_score(y, p1)),
            'y': y, 'p0': p0, 'p1': p1, 'rep': rows_te[:, 0].astype(int),
            'n': int(len(y)), 'events': int(y.sum())}


COLS0 = [3, 4, 5, 6]          # logQ,RIDI,L,t
COLS1 = [3, 4, 5, 6, 7]       # +C_dev
COLS_OR0 = [3, 4, 5, 6, 8, 9]
COLS_OR1 = [3, 4, 5, 6, 8, 9, 7]
COLS_VM = [3, 4, 5, 6, 10]    # +Var margin control


def split_rows(rows, train_reps):
    if len(rows) == 0:
        return rows, rows
    tr = rows[np.isin(rows[:, 0], list(train_reps))]
    te = rows[~np.isin(rows[:, 0], list(train_reps))]
    return tr, te


def stratum_analysis(test, refs, thr, k, ramp, rng,
                     cdev_overrides=None, transfer_from=None):
    """Returns theta, subcells, bootstrap thetas."""
    sub = {}
    for truth in TRUTHS:
        for env in ENVS:
            for regime in ('DEG', 'SAMPLE'):
                cell = f'{regime}-{ramp}'
                rows = landmark_rows(
                    test, refs, thr, k, truth, env, cell,
                    None if cdev_overrides is None else
                    cdev_overrides.get((truth, env, cell)))
                if transfer_from is not None:
                    rows_src = landmark_rows(
                        test, refs, thr, k, truth, env,
                        f'{regime}-{transfer_from}',
                        None if cdev_overrides is None else
                        cdev_overrides.get((truth, env, f'{regime}-{transfer_from}')))
                    tr, _ = split_rows(rows_src, range(100))
                    _, te = split_rows(rows, range(100))
                else:
                    tr, te = split_rows(rows, range(100))
                res = delta_auc_cell(tr, te, COLS0, COLS1)
                sub[f'{truth}_{env}_{regime}'] = res
    defined = {s: r for s, r in sub.items() if r is not None}
    if len(defined) < 4:
        return {'theta': None, 'subcells': sub, 'boot': None,
                'n_defined': len(defined)}
    theta = float(np.mean([r['delta'] for r in defined.values()]))
    # bootstrap test reps (predictions fixed), macro over defined
    boot = []
    test_reps = np.arange(100, 200)
    for _ in range(2000):
        chosen = rng.choice(test_reps, size=len(test_reps), replace=True)
        deltas = []
        ok = True
        for r in defined.values():
            idx = np.concatenate([np.where(r['rep'] == c)[0]
                                  for c in chosen
                                  if (r['rep'] == c).any()])
            if len(set(r['y'][idx].tolist())) < 2:
                ok = False; break
            deltas.append(C8.auc_score(r['y'][idx], r['p1'][idx])
                          - C8.auc_score(r['y'][idx], r['p0'][idx]))
        if ok:
            boot.append(float(np.mean(deltas)))
    boot = np.array(boot)
    return {'theta': theta, 'subcells': sub, 'boot': boot,
            'n_defined': len(defined),
            'ci': [float(np.percentile(boot, 2.5)),
                   float(np.percentile(boot, 97.5))],
            'p_le_002': float(np.mean(boot <= 0.02))}


def lead_stratum(test, refs, thr, k, ramp, rng):
    n_coll = 0; n_early = 0; leads = []; per_rep = []
    for truth in TRUTHS:
        for env in ENVS:
            for regime in ('DEG', 'SAMPLE'):
                cell = f'{regime}-{ramp}'
                eq = get(test, truth, env, cell, 'eq')
                cdev = c_dev_of(get(test, truth, env, cell, 'z'),
                                refs[(truth, env)])
                teq = tau_eq_of(eq)
                tc = alarm_tau(cdev, thr[(truth, env)])
                for rep in range(eq.shape[0]):
                    if teq[rep] < G:
                        early = float(tc[rep] < teq[rep])
                        per_rep.append((f'{truth}_{env}_{regime}', rep, early,
                                        float(teq[rep] - tc[rep])
                                        if tc[rep] < G else None))
                        n_coll += 1; n_early += early
                        if tc[rep] < G:
                            leads.append(teq[rep] - tc[rep])
    p_early = n_early / n_coll if n_coll else float('nan')
    # bootstrap reps within subcells
    boot = []
    cells = sorted(set(c for c, _, _, _ in per_rep))
    by_cell = {c: [e for cc, _, e, _ in per_rep if cc == c] for c in cells}
    # resample rep ids 0..199 per subcell using early/missing structure
    early_mat = {}
    for truth in TRUTHS:
        for env in ENVS:
            for regime in ('DEG', 'SAMPLE'):
                cell = f'{regime}-{ramp}'
                eq = get(test, truth, env, cell, 'eq')
                cdev = c_dev_of(get(test, truth, env, cell, 'z'),
                                refs[(truth, env)])
                teq = tau_eq_of(eq); tc = alarm_tau(cdev, thr[(truth, env)])
                early_mat[f'{truth}_{env}_{cell}'] = np.where(teq < G,
                                           (tc < teq).astype(float), np.nan)
    for _ in range(2000):
        num = 0.0; den = 0
        for cell, arr in early_mat.items():
            idx = rng.integers(0, len(arr), size=len(arr))
            vals = arr[idx]; vals = vals[np.isfinite(vals)]
            num += vals.sum(); den += len(vals)
        if den:
            boot.append(num / den)
    boot = np.array(boot)
    return {'n_collapses': int(n_coll), 'n_early': int(n_early),
            'p_early': float(p_early),
            'p_early_ci': [float(np.percentile(boot, 2.5)),
                           float(np.percentile(boot, 97.5))],
            'median_lead_conditional': float(np.median(leads)) if leads else None,
            'n_both': int(len(leads))}


# ---------------- F5 null ----------------
def f5_cdev_null(test, refs, k, rng):
    """One null realization: overrides dict (truth,env,cell)->cdev_null
    for primary cells."""
    overrides = {}
    for truth in TRUTHS:
        for env in ENVS:
            for regime in ('DEG', 'SAMPLE'):
                for ramp in ('A', 'B'):
                    cell = f'{regime}-{ramp}'
                    phi = get(test, truth, env, cell, 'phi').astype(float)
                    loo = get(test, truth, env, cell, 'loo').astype(float)
                    L = get(test, truth, env, cell, 'L')[0]
                    R = phi.shape[0]
                    # Z_i(t) object: [R,G,5(comp i),5] element0=phi_i,
                    # element j (j!=i)=phi_i^(-j)
                    Z = np.zeros((R, G, 5, 5))
                    for i in range(5):
                        Z[:, :, i, i] = phi[:, :, i]
                        for j in range(5):
                            if j != i:
                                Z[:, :, i, j] = loo[:, :, j, i]
                    # residualize vs [1,L]
                    Xd = np.column_stack([np.ones(G), L])
                    coef = np.einsum('dg,rgc->drc', np.linalg.pinv(Xd),
                                     Z.reshape(R, G, 25))
                    trend = np.einsum('td,drc->rtc', Xd, coef).reshape(R, G, 5, 5)
                    resid = Z - trend
                    shifts = rng.integers(11, 90, size=(R, 5))
                    t_idx = (np.arange(G)[None, :, None]
                             - shifts[:, None, :]) % G   # [R,G,5]
                    resid_shift = np.empty_like(resid)
                    for i in range(5):
                        resid_shift[:, :, i, :] = np.take_along_axis(
                            resid[:, :, i, :],
                            t_idx[:, :, i][:, :, None], axis=1)
                    Zn = trend + resid_shift
                    phi_n = np.stack([Zn[:, :, i, i] for i in range(5)], axis=2)
                    loo_n = np.zeros_like(loo)
                    for j in range(5):
                        for i in range(5):
                            if i != j:
                                loo_n[:, :, j, i] = Zn[:, :, i, j]
                    # E*_redist null
                    e_star = np.zeros((R, G))
                    for i in range(5):
                        js = [j for j in range(5) if j != i]
                        d = loo_n[:, :, i, :][:, :, js] - phi_n[:, :, js]
                        denom = np.abs(phi_n[:, :, js]).sum(axis=2)
                        e_star += (np.abs(d - d.mean(axis=2, keepdims=True)).sum(axis=2)
                                   / (denom + 1e-12)) / 5
                    # Qorg null
                    aphi = np.abs(phi_n); tot = aphi.sum(axis=2)
                    shares = np.where(tot[:, :, None] < 1e-12, 0.2,
                                      aphi / np.maximum(tot[:, :, None], 1e-12))
                    n_active = (aphi > 0.05 * tot[:, :, None]).sum(axis=2)
                    p = np.where(shares > 0, shares, 1.0)
                    hq = -(np.where(shares > 0, shares * np.log(p), 0)).sum(axis=2) / math.log(5)
                    qorg = np.log1p(n_active) * hq
                    # S_cov null rolling
                    s_cov = np.full((R, G), np.nan)
                    margin_n = phi_n.sum(axis=2)
                    for t in range(9, G):
                        W = phi_n[:, t - 9:t + 1, :]
                        denom = W.var(axis=1).sum(axis=1)
                        var_m = margin_n[:, t - 9:t + 1].var(axis=1)
                        s_cov[:, t] = np.where(denom < 1e-12, 0.0,
                                               var_m / np.maximum(denom, 1e-12) - 1)
                    z_n = np.stack([s_cov, e_star, qorg], axis=2)
                    overrides[(truth, env, cell)] = c_dev_of(
                        z_n, refs[(truth, env)])
    return overrides


def sanitize(o):
    return C8.sanitize(o)


def main():
    quick = '--quick' in sys.argv
    pilot_reps = 2 if quick else PILOT_REPS
    test_reps = 2 if quick else TEST_REPS
    rng = np.random.default_rng(2026128000)
    results = {'quick': quick, 'strata': {}, 'lead': {}, 'transfer': {},
               'pilot': {}, 'controls': {}, 'diagnostics': {}, 'f5': {}}
    thetas = {}; pvals = []
    for k in (8, 16):
        t0 = time.time()
        pilot = collect('pilot', k, pilot_reps)
        print(f'pilot k{k} done {time.time()-t0:.0f}s', flush=True)
        refs = pilot_reference(pilot, k)
        thr, pinfo = calibrate_thresholds(pilot, refs, k)
        results['pilot'][f'k{k}'] = pinfo
        test = collect('test', k, test_reps)
        print(f'test k{k} done {time.time()-t0:.0f}s', flush=True)
        # strata + lead + transfer
        for ramp in ('A', 'B'):
            sa = stratum_analysis(test, refs, thr, k, ramp, rng)
            key = f'k{k}_{ramp}'
            thetas[key] = sa['theta']
            pvals.append(sa['p_le_002'] if sa['theta'] is not None else 1.0)
            results['strata'][key] = {
                'theta': sa['theta'], 'ci': sa.get('ci'),
                'p_le_002': sa.get('p_le_002'),
                'n_defined': sa['n_defined'],
                'subcells': {s: (None if r is None else
                                 {kk: r[kk] for kk in
                                  ('delta', 'auc0', 'auc1', 'n', 'events')})
                             for s, r in sa['subcells'].items()}}
            results['lead'][key] = lead_stratum(test, refs, thr, k, ramp, rng)
            other = 'B' if ramp == 'A' else 'A'
            tr = stratum_analysis(test, refs, thr, k, ramp, rng,
                                  transfer_from=other)
            results['transfer'][f'{other}->{ramp}_k{k}'] = {
                'theta': tr['theta'], 'ci': tr.get('ci'),
                'n_defined': tr['n_defined']}
        # oracle + var-margin secondary per stratum (pooled subcell macro)
        for ramp in ('A', 'B'):
            for name, cols0, cols1 in [('oracle', COLS_OR0, COLS_OR1),
                                       ('var_margin', COLS0, COLS_VM)]:
                deltas = []
                for truth in TRUTHS:
                    for env in ENVS:
                        for regime in ('DEG', 'SAMPLE'):
                            rows = landmark_rows(test, refs, thr, k, truth,
                                                 env, f'{regime}-{ramp}')
                            trr, tee = split_rows(rows, range(100))
                            r = delta_auc_cell(trr, tee, cols0, cols1)
                            if r is not None:
                                deltas.append(r['delta'])
                results['strata'][f'k{k}_{ramp}'][name + '_theta'] = \
                    float(np.mean(deltas)) if deltas else None
        # controls STAT / R2 / QUORUM
        ctrl = {}
        for cell in ('STAT', 'R2', 'QUORUM'):
            alarms = []; collapses = []; alarms50 = []
            for truth in TRUTHS:
                for env in ENVS:
                    eq = get(test, truth, env, cell, 'eq')
                    cdev = c_dev_of(get(test, truth, env, cell, 'z'),
                                    refs[(truth, env)])
                    tc = alarm_tau(cdev, thr[(truth, env)])
                    teq = tau_eq_of(eq)
                    alarms.append(tc < G)
                    alarms50.append((tc >= 50) & (tc < G))
                    collapses.append(teq < G)
            ctrl[cell] = {
                'alarm_rate': float(np.concatenate(alarms).mean()),
                'alarm_rate_t50': float(np.concatenate(alarms50).mean()),
                'eq_collapse_rate': float(np.concatenate(collapses).mean())}
        results['controls'][f'k{k}'] = ctrl
        # diagnostics primary cells
        diag = {}
        corr_vals = []
        for truth in TRUTHS:
            for env in ENVS:
                for regime in ('DEG', 'SAMPLE'):
                    for ramp in ('A', 'B'):
                        cell = f'{regime}-{ramp}'
                        e = get(test, truth, env, cell, 'e_star')
                        cdev = c_dev_of(get(test, truth, env, cell, 'z'),
                                        refs[(truth, env)])
                        logQ = get(test, truth, env, cell, 'logQ')
                        ok = np.isfinite(cdev[:, 9:]).ravel()
                        corr_vals.append(np.corrcoef(
                            cdev[:, 9:].ravel()[ok],
                            logQ[:, 9:].ravel()[ok])[0, 1])
                        diag[f'{truth}_{env}_{cell}'] = {
                            'e_zero_share': float(np.mean(np.abs(e) <= 1e-15)),
                            'e_var': float(np.var(e)),
                            'r_switch_mean': float(get(test, truth, env, cell,
                                                       'r_switch').mean()),
                            'interaction_mean': float(get(
                                test, truth, env, cell, 'interaction').mean()),
                            'guard_share': float(np.mean(
                                get(test, truth, env, cell, 'guard') > 0)),
                            'eq_mean': float(get(test, truth, env, cell,
                                                 'eq').mean()),
                            'pool_equiv_rate': float(get(
                                test, truth, env, cell, 'pool_equiv').mean())}
        results['diagnostics'][f'k{k}'] = diag
        results['diagnostics'][f'k{k}_corr_cdev_logQ_mean'] = \
            float(np.mean(corr_vals))
        # F5 null B=20 (quick: 2)
        B = 2 if quick else 20
        null_thetas = {f'k{k}_{r}': [] for r in ('A', 'B')}
        for b in range(B):
            overrides = f5_cdev_null(test, refs, k, rng)
            for ramp in ('A', 'B'):
                sa = stratum_analysis(test, refs, thr, k, ramp, rng,
                                      cdev_overrides=overrides)
                if sa['theta'] is not None:
                    null_thetas[f'k{k}_{ramp}'].append(sa['theta'])
            print(f'F5 k{k} {b+1}/{B}', flush=True)
        for ramp in ('A', 'B'):
            key = f'k{k}_{ramp}'
            nt = np.array(null_thetas[key])
            real = thetas[key]
            results['f5'][key] = {
                'null_thetas': nt.tolist(),
                'null_median': float(np.median(nt)) if len(nt) else None,
                'real_theta': real,
                'diff_real_minus_null_median':
                    float(real - np.median(nt)) if real is not None and len(nt) else None,
                'rand_p': float((1 + np.sum(nt >= real)) / (len(nt) + 1))
                if real is not None and len(nt) else None}
    # Holm4 over strata in order k8A,k8B,k16A,k16B
    order = ['k8_A', 'k8_B', 'k16_A', 'k16_B']
    holm_p = C8.holm(pvals)
    for key, hp in zip(order, holm_p):
        results['strata'][key]['p_holm4'] = hp
    # verdict
    strata_pass = all(
        results['strata'][key]['theta'] is not None
        and results['strata'][key]['theta'] >= 0.02
        and results['strata'][key]['p_holm4'] < 0.05 for key in order)
    lead_pass = all(results['lead'][key]['p_early'] >= 0.60
                    and results['lead'][key]['p_early_ci'][0] > 0.50
                    for key in order)
    stat_pass = all(results['controls'][f'k{k}']['STAT']['alarm_rate'] <= 0.20
                    for k in (8, 16))
    r2_pass = all(
        results['controls'][f'k{k}']['R2']['alarm_rate_t50']
        <= results['controls'][f'k{k}']['STAT']['alarm_rate_t50'] + 0.20
        and results['controls'][f'k{k}']['R2']['eq_collapse_rate'] <= 0.20
        for k in (8, 16))
    transfer_ok = all(v['theta'] is not None and v['theta'] >= 0
                      for v in results['transfer'].values())
    f5_ok = all(results['f5'][key]['diff_real_minus_null_median'] is not None
                and results['f5'][key]['diff_real_minus_null_median'] > 0
                for key in order)
    results['verdict'] = {
        'strata_pass': bool(strata_pass), 'lead_pass': bool(lead_pass),
        'stat_pass': bool(stat_pass), 'r2_pass': bool(r2_pass),
        'transfer_ok': bool(transfer_ok), 'f5_ok': bool(f5_ok),
        'overall_pass': bool(strata_pass and lead_pass and stat_pass
                             and r2_pass and transfer_ok and f5_ok)}
    with open(os.path.join(HERE, 'rezultati_rh_st1_revb1.json'), 'w') as fh:
        json.dump(sanitize(results), fh, indent=1)
    lines = []
    lines.append(f"RH-ST1 Rev B.1 quick={quick} verdict={results['verdict']}")
    for key in order:
        s = results['strata'][key]; ld = results['lead'][key]
        lines.append(
            f"{key}: theta={s['theta']} CI={s['ci']} Holm p={s['p_holm4']} "
            f"oracle={s.get('oracle_theta')} varmargin={s.get('var_margin_theta')} "
            f"P_early={ld['p_early']:.3f} CI={ld['p_early_ci']} "
            f"n_coll={ld['n_collapses']} med_lead_cond={ld['median_lead_conditional']}")
    lines.append(f"transfer={results['transfer']}")
    lines.append(f"controls={results['controls']}")
    lines.append(f"f5={ {k: {kk: vv for kk, vv in v.items() if kk != 'null_thetas'} for k, v in results['f5'].items()} }")
    lines.append(f"pilot={results['pilot']}")
    txt = '\n'.join(str(x) for x in lines)
    print(txt)
    with open(os.path.join(HERE, 'rezultati_rh_st1_revb1.txt'), 'w') as fh:
        fh.write(txt + '\n')


if __name__ == '__main__':
    main()
