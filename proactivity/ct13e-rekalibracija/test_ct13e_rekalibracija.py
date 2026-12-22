#!/usr/bin/env python3
"""
CT-13E rekalibracija laznog odbacivanja i snage.
STVARNO IZVEDENO NA CACHEU PILOTA, PRIJEDLOG, NIJE KANON.
Kanon REF v0.9.7. Kontekst: AR173 zakljucani kriteriji,
AR174 uvjetni GO tek nakon nove kalibracije, AR175-AR177
CT-13-H13 zatvoren kao neidentificirano (razdvojivost
mehanizama se ovdje NE presudjuje; ONE-SELECTOR ostaje
protuprimjer). Ovo NIJE novi empirijski test: nema novih
poolova, samo resampling/sinteticki pomaci na pilot cacheu
(ct13-reve-pilot/cache_k8.json, cache_k16.json, 200 rep/k).

ZAKLJUCANI KRITERIJI (AR173, ne mijenjaju se):
detekcija = 95% CI iskljucuje 0; materijalnost |I_QS|>=0.05
uz CI95 bez nule; stroga materijalnost = cijeli CI95 izvan
+-0.05; ekvivalencija TOST +-0.02 (90% CI unutar).
Ciljevi detekcije: a=0 lazno odbacivanje <=5%, a=0.05
snaga >=80%, a=0.10 >=90%, a=0.20 >=95%.

POPRAVCI PREMA PILOT KALIBRACIJI (revizija nalazi 2,3,4,8):
1. Isti CI postupak u kalibraciji i presudi: percentilni
   cluster bootstrap, B=1000 po vanjskoj replikaciji
   (pilot kalibracija: normalna aproksimacija). Uz to tocna
   enumeracija (B->beskonacno, FFT konvolucija) istog
   bootstrapa kao provjera unutarnje MC pogreske.
2. Joint-rep resampling primaran i u vanjskom generiranju
   sintetickih skupova i u unutarnjem CI-ju: isti rep
   indeks unutar k preko 8 stratuma (dijeljeni drawovi),
   makro jednake tezine 16 stratuma. Nezavisni-stratum
   bootstrap izvijesten kao osjetljivost na istim vanjskim
   skupovima. Dodatno: dizajn-osjetljivost s vanjskim
   nezavisnim generiranjem (kao da potvrdni dizajn ukloni
   dijeljenje drawova svjezim seedovima po stratumu).
3. Heterogeni sinteticki obrasci uz homogeni (amplitude su
   SINTETICKE, ne empirijski nalazi): (a) homogeni +a;
   (b) predznak po okolini +a OLD/-a NEW i obrnuto (makro
   0); (c) koncentriran: samo AND2 NEW stratumi (2/16),
   svaki +8a, makro a; (d) empirijski obrazac: pomak
   proporcionalan pilot sredinama stratuma, skaliran na
   makro a (cisti predznak ima sredinu 0: 7+,7-,2 nule, pa
   se skalira obrazac predznaka i relativnih velicina).
   Centriranje unutar stratuma kao u pilotu: sinteticki
   I = centrirani empirijski I resampliran + pomak stratuma.
4. R=4000 vanjskih replikacija; svaka stopa s Wilson 95%
   MC intervalom, ne gola tocka.
5. Nesigurnost varijance pilota: skaliranje centriranih I
   faktorom gornje 95% chi-kvadrat granice df=199 po
   stratumu (istodobno, konzervativno) i Satterthwaite
   efektivni df za makro varijancu; a=0 i a=0.05 (+0.02,
   0.10 kontekst), homogeni obrazac.
6. Nezavisan preracun empirijskog I_QS iz cachea i
   reprodukcija pilot CI-ja istim rng slijedom; joint-rep
   CI za empirijski I_QS (MC B=2000 pilot slijed, B=50000
   svjezi seed, tocna enumeracija).

MATEMATICKA NAPOMENA (provjerena brute-force podskupom):
uz aditivni konstantni pomak po stratumu, makro procjena
i bootstrap CI pomaknu se tocno za makro pomak, pa snaga
makro presude ovisi samo o makro amplitudi, ne o rasporedu
pomaka po stratumima. Heterogenost zato u ovoj
kalibraciji ulazi kroz (i) ponistavanje u makrou (obrazac
b) i (ii) interpretaciju/ostvarivost, ne kroz razlicitu
snagu pri istom makrou. Isto: skaliranje varijance pri
a=0 ne mijenja predznak CI-ja, pa je lazno odbacivanje
invarijantno na faktor skaliranja uz iste drawove.
"""
import json, math, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(os.path.dirname(HERE), 'ct13-reve-pilot')
TRUTHS = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
ENVS = ['OLD', 'NEW']
REPS = 200
R = 4000          # vanjske replikacije
B = 1000          # unutarnji bootstrap po replikaciji
LEVELS = [0.0, 0.02, 0.05, 0.10, 0.20]
SEED_OUTER_JOINT = 2026170001
SEED_INNER_JOINT = 2026170002
SEED_INNER_INDEP = 2026170003
SEED_OUTER_INDEP = 2026170004
SEED_EMPIRICAL = 2026170005
SEED_BRUTE = 2026170006
SEED_EXACT_LARGE = 2026170007
R_EXACT = 20000   # tocna enumeracija, za ostrinu laznog odbacivanja
PILOT_BASE = 2026146000


def load_X():
    """Nezavisno parsiranje cachea; X (16,200) I_QS(CP)."""
    X, keys = [], []
    for k in (8, 16):
        reps = json.load(open(os.path.join(PILOT, f'cache_k{k}.json')))
        reps = sorted(reps, key=lambda r: r['rep'])
        assert len(reps) == REPS and [r['rep'] for r in reps] == list(range(REPS))
        for e in ENVS:
            for t in TRUTHS:
                keys.append(f'k{k}_{e}_{t}')
                X.append([(r['cells'][e][t]['CP_Q1_S1'] - r['cells'][e][t]['CP_Q1_S0'])
                          - (r['cells'][e][t]['CP_Q0_S1'] - r['cells'][e][t]['CP_Q0_S0'])
                          for r in reps])
    return keys, np.array(X, float)


def wilson(count, n, z=1.959964):
    if n == 0:
        return [float('nan')] * 2
    p = count / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, cen - half), min(1.0, cen + half)]


def verdict_flags(est, Q):
    """est (R,), Q (R,4)=[lo95,lo90,hi90,hi95]."""
    lo, lo90, hi90, hi = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
    det = (lo > 0) | (hi < 0)
    return {
        'detekcija': det,
        'materijalni': det & (np.abs(est) >= 0.05),
        'stroga_materijalnost': (lo > 0.05) | (hi < -0.05),
        'ekvivalencija': (lo90 > -0.02) & (hi90 < 0.02),
    }


def rates(est, Q, shift=0.0, scale=1.0):
    """Stope presuda za makro pomak `shift` i skaliranje
    centriranog dijela faktorom `scale` (varijancna osjetljivost)."""
    e = shift + scale * est
    Qs = shift + scale * Q
    out = {}
    for name, flags in verdict_flags(e, Qs).items():
        c = int(flags.sum()); n = len(flags)
        out[name] = {'count': c, 'R': n, 'rate': c / n,
                     'wilson95': wilson(c, n)}
    return out


def fmt_rate(d):
    return (f"{d['rate']:.4f} [{d['wilson95'][0]:.4f},{d['wilson95'][1]:.4f}]"
            f" ({d['count']}/{d['R']})")


def exact_quantiles(phi, macro_mean, N):
    """Tocna enumeracija bootstrap raspodjele: phi (R,N)
    karakteristicna funkcija ukupnog cjelobrojnog zbroja S;
    boot makro = S/(16*200) - macro_mean. Kvantili inverzna
    CDF (najmanji x s CDF>=q)."""
    pmf = np.roll(np.fft.ifft(phi, axis=1).real, N // 2, axis=1)
    cdf = np.cumsum(pmf, axis=1)
    Q = np.empty((phi.shape[0], 4))
    for j, q in enumerate((0.025, 0.05, 0.95, 0.975)):
        idx = np.argmax(cdf >= q, axis=1)
        Q[:, j] = (idx - N // 2) / (16 * REPS) - macro_mean
    return Q


def exact_indep_Q(Y, macro_mean, N=512):
    """Y (R,16,200) cjelobrojne I vrijednosti vanjskog skupa.
    Nezavisni-stratum bootstrap, tocna enumeracija.
    N=512: ukupni zbroj SD~18, repovi izvan +-256 (14 SD)
    zanemarivi; validirano prema N=8192 u main()."""
    w = np.exp(-2j * np.pi * np.arange(N) / N)
    Q = []
    for s in range(0, Y.shape[0], 250):
        y = Y[s:s + 250]
        cnt = np.stack([(y == v).sum(2) for v in (-1, 0, 1)], axis=2) / REPS
        ph = cnt[:, :, 0:1] / w + cnt[:, :, 1:2] + cnt[:, :, 2:3] * w
        with np.errstate(divide='ignore', invalid='ignore'):
            phi = np.prod(np.exp(REPS * np.log(ph)), axis=1)
        Q.append(exact_quantiles(phi, macro_mean, N))
    return np.concatenate(Q)


def exact_joint_Q(colsum_int_list, macro_mean, N=512):
    """colsum_int_list: [C8 (R,200), C16 (R,200)] cjelobrojni
    zbrojevi po rep stupcu unutar k. Joint-rep bootstrap,
    tocna enumeracija."""
    w = np.exp(-2j * np.pi * np.arange(N) / N)
    Rr = colsum_int_list[0].shape[0]
    Q = []
    for s in range(0, Rr, 500):
        phi = np.ones((min(500, Rr - s), N), complex)
        for C in colsum_int_list:
            y = C[s:s + 500]
            vals = np.unique(y).astype(int)
            cnt = np.stack([(y == v).sum(1) for v in vals], axis=1) / REPS
            ph = sum(cnt[:, i:i + 1] * w ** int(v) for i, v in enumerate(vals))
            with np.errstate(divide='ignore', invalid='ignore'):
                phi = phi * np.exp(REPS * np.log(ph))
        Q.append(exact_quantiles(phi, macro_mean, N))
    return np.concatenate(Q)


def shift_vector(pattern, a, m, macro):
    """Sinteticki pomak po stratumu; makro = mean(pomak)."""
    old = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], float)
    if pattern == 'homogeni':
        return np.full(16, a)
    if pattern == 'okolina_OLD_plus_NEW_minus':
        return a * (2 * old - 1)
    if pattern == 'okolina_NEW_plus_OLD_minus':
        return -a * (2 * old - 1)
    if pattern == 'koncentriran_AND2_NEW':
        v = np.zeros(16); v[[4, 12]] = 8 * a; return v
    if pattern == 'empirijski_proporcionalan':
        return a * m / macro
    raise ValueError(pattern)


PATTERNS = ['homogeni', 'okolina_OLD_plus_NEW_minus',
            'okolina_NEW_plus_OLD_minus', 'koncentriran_AND2_NEW',
            'empirijski_proporcionalan']


def main():
    keys, X = load_X()
    assert set(np.unique(X)) <= {-1.0, 0.0, 1.0}, np.unique(X)
    m = X.mean(axis=1); macro = float(m.mean())
    Xc = X - m[:, None]
    c8, c16 = Xc[:8].sum(0), Xc[8:].sum(0)          # centrirani zbrojevi stupaca
    C8, C16 = X[:8].sum(0), X[8:].sum(0)            # cjelobrojni zbrojevi
    se_indep = float(np.sqrt((X.var(1, ddof=1) / REPS).sum()) / 16)
    se_joint = float(np.sqrt(C8.var(ddof=1) / REPS + C16.var(ddof=1) / REPS) / 16)
    res = {'design': {'R_outer': R, 'B_inner': B, 'reps_per_k': REPS,
                      'levels_synthetic_a': LEVELS, 'strata': keys,
                      'seeds': {'outer_joint': SEED_OUTER_JOINT,
                                'inner_joint': SEED_INNER_JOINT,
                                'inner_indep': SEED_INNER_INDEP,
                                'outer_indep_sensitivity': SEED_OUTER_INDEP,
                                'empirical_largeB': SEED_EMPIRICAL,
                                'brute_verification': SEED_BRUTE}},
           'stratum_means': {keys[s]: float(m[s]) for s in range(16)},
           'stratum_vars': {keys[s]: float(X[s].var(ddof=1)) for s in range(16)}}
    print('CT-13E rekalibracija, stvarno na cacheu pilota, prijedlog nije kanon')
    print(f'R={R} B={B} reps/k={REPS} stratuma=16')
    print(f'empirijski makro I_QS={macro:+.6f} SE_indep={se_indep:.6f} '
          f'SE_joint={se_joint:.6f} omjer_var_joint/indep={(se_joint/se_indep)**2:.4f}')
    for s in range(16):
        print(f'  {keys[s]} mean={m[s]:+.4f} var={X[s].var(ddof=1):.4f}')
    and2new = float((m[4] + m[12]) / 16)
    print(f'doprinos AND2_NEW makrou={and2new:+.4f} od makro {macro:+.4f}; '
          f'makro bez AND2_NEW (14 stratuma)={(m.sum()-m[4]-m[12])/14:+.4f}')
    res['empirical'] = {'macro_I_QS': macro, 'se_indep': se_indep,
                        'se_joint': se_joint,
                        'var_ratio_joint_over_indep': (se_joint / se_indep) ** 2,
                        'and2new_contribution_to_macro': and2new,
                        'macro_without_and2new_14strata':
                            float((m.sum() - m[4] - m[12]) / 14)}

    # ---- 6. reprodukcija pilot CI-ja istim rng slijedom ----
    rng = np.random.default_rng(PILOT_BASE + 777000)
    idx = rng.integers(0, REPS, size=(2000, 16, REPS))       # I_CP nezavisni
    boot = np.zeros(2000)
    for s in range(16):
        boot += X[s][idx[:, s, :]].mean(axis=1) / 16
    ci_indep_pilot = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    for _ in range(6):  # I_OFF, ONE x3, dS_Q0, dS_Q1 summarize pozivi
        rng.integers(0, REPS, size=(2000, 16, REPS))
    i8 = rng.integers(0, REPS, size=(2000, REPS))
    i16 = rng.integers(0, REPS, size=(2000, REPS))
    boot_j = (X[:8].sum(0)[i8].mean(1) + X[8:].sum(0)[i16].mean(1)) / 16
    ci_joint_pilot = [float(np.percentile(boot_j, 2.5)), float(np.percentile(boot_j, 97.5))]
    print(f'pilot reprodukcija: est={macro:+.4f} CI95_indep=[{ci_indep_pilot[0]:+.4f},'
          f'{ci_indep_pilot[1]:+.4f}] (pilot +0.0381 [+0.0269,+0.0491]) '
          f'CI95_joint=[{ci_joint_pilot[0]:+.4f},{ci_joint_pilot[1]:+.4f}] '
          f'(pilot [0.0269,0.0497])')
    res['empirical']['pilot_rng_replication'] = {
        'ci95_indep_B2000': ci_indep_pilot, 'ci95_joint_B2000': ci_joint_pilot}

    # empirijski CI: veliki B svjezi seed + tocna enumeracija
    rng = np.random.default_rng(SEED_EMPIRICAL); BL = 50000
    boots = []
    for s in range(0, BL, 10000):
        a8 = rng.integers(0, REPS, size=(10000, REPS), dtype=np.int32)
        a16 = rng.integers(0, REPS, size=(10000, REPS), dtype=np.int32)
        boots.append((C8[a8].mean(1) + C16[a16].mean(1)) / 16)
    boot_j = np.concatenate(boots)
    q_joint_mc = np.percentile(boot_j, [2.5, 5, 95, 97.5])
    p_plus = (X == 1).mean(1); p_minus = (X == -1).mean(1)
    nplus = rng.binomial(REPS, p_plus[None, :], size=(BL, 16))
    nminus = rng.binomial(REPS - nplus, (p_minus / (1 - p_plus))[None, :])
    boot_i = ((nplus - nminus).sum(1) / REPS - m.sum()) / 16 + macro
    q_indep_mc = np.percentile(boot_i, [2.5, 5, 95, 97.5])
    # tocna enumeracija empirijskog skupa (centrirano pa +macro)
    Qe_joint = exact_joint_Q([C8[None, :], C16[None, :]], macro)[0] + macro
    Qe_indep = exact_indep_Q(X[None].astype(np.int8), macro)[0] + macro
    Qe_joint_8192 = exact_joint_Q([C8[None, :], C16[None, :]], macro, N=8192)[0] + macro
    Qe_indep_8192 = exact_indep_Q(X[None].astype(np.int8), macro, N=8192)[0] + macro
    fft_val = float(max(np.abs(Qe_joint - Qe_joint_8192).max(),
                        np.abs(Qe_indep - Qe_indep_8192).max()))
    print(f'empirijski CI95 joint MC B={BL} [{q_joint_mc[0]:+.4f},{q_joint_mc[3]:+.4f}] '
          f'tocno [{Qe_joint[0]:+.4f},{Qe_joint[3]:+.4f}] CI90 tocno '
          f'[{Qe_joint[1]:+.4f},{Qe_joint[2]:+.4f}]')
    print(f'empirijski CI95 indep MC B={BL} [{q_indep_mc[0]:+.4f},{q_indep_mc[3]:+.4f}] '
          f'tocno [{Qe_indep[0]:+.4f},{Qe_indep[3]:+.4f}] CI90 tocno '
          f'[{Qe_indep[1]:+.4f},{Qe_indep[2]:+.4f}]')
    print(f'FFT N=512 vs N=8192 max razlika kvantila (empirijski)={fft_val:.2e}')
    res['empirical']['ci_largeB_and_exact'] = {
        'joint_mc_B50000_q': [float(x) for x in q_joint_mc],
        'indep_mc_B50000_q': [float(x) for x in q_indep_mc],
        'joint_exact_q': [float(x) for x in Qe_joint],
        'indep_exact_q': [float(x) for x in Qe_indep],
        'fft_N512_vs_N8192_max_quantile_diff_empirical': fft_val}

    # ---- vanjsko generiranje: joint-rep primarno ----
    rng = np.random.default_rng(SEED_OUTER_JOINT)
    idx8 = rng.integers(0, REPS, size=(R, REPS))
    idx16 = rng.integers(0, REPS, size=(R, REPS))
    A, D = c8[idx8], c16[idx16]
    est = (A.mean(1) + D.mean(1)) / 16          # centrirano, makro 0 u ocekivanju
    Y = np.empty((R, 16, REPS), dtype=np.int8)  # cjelobrojne I vrijednosti
    Y[:, :8] = X[:8][:, idx8].transpose(1, 0, 2)
    Y[:, 8:] = X[8:][:, idx16].transpose(1, 0, 2)
    print(f'vanjski joint: est mean={est.mean():+.6f} sd={est.std(ddof=1):.6f} '
          f'(SE_joint pilot={se_joint:.6f})')

    # unutarnji joint bootstrap MC B=1000 (literalno resampliranje stupaca)
    rng = np.random.default_rng(SEED_INNER_JOINT)
    Q_joint_mc = np.empty((R, 4))
    for s in range(0, R, 50):
        ii8 = rng.integers(0, REPS, size=(50, B, REPS), dtype=np.int32)
        ii16 = rng.integers(0, REPS, size=(50, B, REPS), dtype=np.int32)
        boot = (np.take_along_axis(A[s:s + 50, None, :], ii8, axis=2).mean(2)
                + np.take_along_axis(D[s:s + 50, None, :], ii16, axis=2).mean(2)) / 16
        Q_joint_mc[s:s + 50] = np.percentile(boot, [2.5, 5, 95, 97.5], axis=1).T
    # unutarnji nezavisni bootstrap MC B=1000: multinomialni brojevi
    # vrijednosti -1/0/1 = tocno ista raspodjela kao resampliranje
    # poolova unutar stratuma (I iz cachea samo -1,0,1; assert gore).
    rng = np.random.default_rng(SEED_INNER_INDEP)
    pp = (Y == 1).mean(2); pm = (Y == -1).mean(2)
    Q_indep_mc = np.empty((R, 4))
    for s in range(0, R, 100):
        nplus = rng.binomial(REPS, pp[s:s + 100, None, :], size=(100, B, 16))
        with np.errstate(divide='ignore', invalid='ignore'):
            q = np.where(pp[s:s + 100] < 1, pm[s:s + 100] / (1 - pp[s:s + 100]), 0.0)
        nminus = rng.binomial(REPS - nplus, q[:, None, :])
        boot = ((nplus - nminus).sum(2) / REPS - m.sum()) / 16
        Q_indep_mc[s:s + 100] = np.percentile(boot, [2.5, 5, 95, 97.5], axis=1).T
    # tocne enumeracije na istim vanjskim skupovima
    Q_joint_ex = exact_joint_Q([C8[idx8], C16[idx16]], macro)
    Q_indep_ex = exact_indep_Q(Y, macro)
    del Y
    print(f'srednja sirina CI95: joint MC={np.mean(Q_joint_mc[:,3]-Q_joint_mc[:,0]):.4f} '
          f'joint tocno={np.mean(Q_joint_ex[:,3]-Q_joint_ex[:,0]):.4f} '
          f'indep MC={np.mean(Q_indep_mc[:,3]-Q_indep_mc[:,0]):.4f} '
          f'indep tocno={np.mean(Q_indep_ex[:,3]-Q_indep_ex[:,0]):.4f}')

    # unutarnja MC pogreska: MC B=1000 vs tocna enumeracija
    mc_err = {}
    for nm, Qmc, Qex in (('joint', Q_joint_mc, Q_joint_ex),
                         ('indep', Q_indep_mc, Q_indep_ex)):
        flips = {}
        for a in (0.0, 0.05):
            f_mc = verdict_flags(est + a, Qmc + a)
            f_ex = verdict_flags(est + a, Qex + a)
            flips[str(a)] = {k: float((f_mc[k] != f_ex[k]).mean()) for k in f_mc}
        mc_err[nm] = {'mean_abs_quantile_diff': float(np.abs(Qmc - Qex).mean()),
                      'max_abs_quantile_diff': float(np.abs(Qmc - Qex).max()),
                      'verdict_flip_rate_B1000_vs_exact': flips}
        print(f'unutarnja MC pogreska {nm}: srednja |dQ|={mc_err[nm]["mean_abs_quantile_diff"]:.5f} '
              f'max |dQ|={mc_err[nm]["max_abs_quantile_diff"]:.5f} '
              f'flip detekcije a=0 {flips["0.0"]["detekcija"]:.4f} '
              f'a=0.05 {flips["0.05"]["detekcija"]:.4f}')
    res['inner_mc_error_B1000_vs_exact'] = mc_err
    res['ci95_width_mean'] = {
        'joint_mc': float(np.mean(Q_joint_mc[:, 3] - Q_joint_mc[:, 0])),
        'joint_exact': float(np.mean(Q_joint_ex[:, 3] - Q_joint_ex[:, 0])),
        'indep_mc': float(np.mean(Q_indep_mc[:, 3] - Q_indep_mc[:, 0])),
        'indep_exact': float(np.mean(Q_indep_ex[:, 3] - Q_indep_ex[:, 0]))}
    res['outer_est_sd_joint'] = float(est.std(ddof=1))

    # ---- homogeni obrazac: primarni joint MC + osjetljivosti ----
    res['homogeni'] = {}
    for nm, Q in (('joint_mc_primarni', Q_joint_mc), ('indep_mc', Q_indep_mc),
                  ('joint_exact', Q_joint_ex), ('indep_exact', Q_indep_ex)):
        res['homogeni'][nm] = {str(a): rates(est, Q, shift=a) for a in LEVELS}
        print(f'-- homogeni, {nm} (sinteticki a) --')
        for a in LEVELS:
            r = res['homogeni'][nm][str(a)]
            print(f" a={a:.2f} det={fmt_rate(r['detekcija'])} "
                  f"mat={fmt_rate(r['materijalni'])} "
                  f"stroga={fmt_rate(r['stroga_materijalnost'])} "
                  f"ekv={fmt_rate(r['ekvivalencija'])}")

    # ---- heterogeni obrasci (joint MC primarni) ----
    res['obrasci_joint_mc'] = {}
    for pat in PATTERNS:
        res['obrasci_joint_mc'][pat] = {}
        print(f'-- obrazac {pat} (sinteticki, joint MC) --')
        for a in LEVELS[1:]:
            v = shift_vector(pat, a, m, macro)
            r = rates(est, Q_joint_mc, shift=float(v.mean()))
            res['obrasci_joint_mc'][pat][str(a)] = {
                'shift_by_stratum': [float(x) for x in v],
                'macro_shift': float(v.mean()), 'rates': r}
            print(f" a={a:.2f} makro_pomak={v.mean():+.4f} "
                  f"raspon_pomaka=[{v.min():+.3f},{v.max():+.3f}] "
                  f"det={fmt_rate(r['detekcija'])} mat={fmt_rate(r['materijalni'])} "
                  f"stroga={fmt_rate(r['stroga_materijalnost'])} "
                  f"ekv={fmt_rate(r['ekvivalencija'])}")

    # ---- brute-force provjera invarijantnosti na podskupu ----
    rng = np.random.default_rng(SEED_BRUTE); Rb = 50
    b8 = rng.integers(0, REPS, size=(Rb, REPS)); b16 = rng.integers(0, REPS, size=(Rb, REPS))
    Yc = np.empty((Rb, 16, REPS))
    Yc[:, :8] = Xc[:8][:, b8].transpose(1, 0, 2)
    Yc[:, 8:] = Xc[8:][:, b16].transpose(1, 0, 2)
    ii8 = rng.integers(0, REPS, size=(Rb, B, REPS), dtype=np.int32)
    ii16 = rng.integers(0, REPS, size=(Rb, B, REPS), dtype=np.int32)

    def boot_Q(Yv):
        cs8, cs16 = Yv[:, :8].sum(1), Yv[:, 8:].sum(1)
        boot = (np.take_along_axis(cs8[:, None, :], ii8, axis=2).mean(2)
                + np.take_along_axis(cs16[:, None, :], ii16, axis=2).mean(2)) / 16
        return np.percentile(boot, [2.5, 5, 95, 97.5], axis=1).T

    Qbase = boot_Q(Yc); brute = {}
    for pat in PATTERNS:
        for a in (0.05, 0.20):
            v = shift_vector(pat, a, m, macro)
            Qp = boot_Q(Yc + v[None, :, None])
            brute[f'{pat}_a{a}'] = float(np.abs(Qp - (Qbase + v.mean())).max())
    print('brute provjera pomaka (max |Q_obrazac-(Q_baza+makro)|):',
          {k: f'{v:.2e}' for k, v in brute.items()})
    res['brute_verification_shift_invariance'] = {'Rb': Rb, 'B': B,
                                                  'max_abs_diff': brute}

    # ---- nesigurnost varijance pilota ----
    chi_lo = float(stats.chi2.ppf(0.05, REPS - 1))
    f_stratum = math.sqrt((REPS - 1) / chi_lo)
    v8, v16 = C8.var(ddof=1), C16.var(ddof=1)
    df_eff = float((v8 + v16) ** 2 / ((v8 ** 2 + v16 ** 2) / (REPS - 1)))
    f_macro = math.sqrt(df_eff / float(stats.chi2.ppf(0.05, df_eff)))
    print(f'varijanca: chi2_0.05,199={chi_lo:.2f} f_stratum={f_stratum:.4f} '
          f'(var x{f_stratum**2:.4f}); Satterthwaite df_eff={df_eff:.1f} '
          f'f_macro={f_macro:.4f} (var x{f_macro**2:.4f})')
    Qp = boot_Q(f_stratum * Yc + 0.05)
    brute_f = float(np.abs(Qp - (0.05 + f_stratum * Qbase)).max())
    print(f'brute provjera skaliranja varijance max razlika={brute_f:.2e}')
    res['variance_uncertainty'] = {
        'chi2_005_df199': chi_lo, 'f_stratum_df199': f_stratum,
        'satterthwaite_df_eff_macro': df_eff, 'f_macro': f_macro,
        'brute_scaling_max_abs_diff': brute_f, 'rates_joint_mc': {}}
    for nm, f in (('f_stratum', f_stratum), ('f_macro', f_macro)):
        res['variance_uncertainty']['rates_joint_mc'][nm] = {
            str(a): rates(est, Q_joint_mc, shift=a, scale=f)
            for a in (0.0, 0.02, 0.05, 0.10)}
        print(f'-- napuhana varijanca {nm} f={f:.4f}, homogeni, joint MC --')
        for a in (0.0, 0.02, 0.05, 0.10):
            r = res['variance_uncertainty']['rates_joint_mc'][nm][str(a)]
            print(f" a={a:.2f} det={fmt_rate(r['detekcija'])} "
                  f"mat={fmt_rate(r['materijalni'])} ekv={fmt_rate(r['ekvivalencija'])}")

    # ---- dizajn-osjetljivost: vanjsko nezavisno generiranje ----
    rng = np.random.default_rng(SEED_OUTER_INDEP)
    idx_all = rng.integers(0, REPS, size=(R, 16, REPS))
    Y2 = np.empty((R, 16, REPS), dtype=np.int8)
    for s in range(16):
        Y2[:, s] = X[s][idx_all[:, s]]
    est2 = Y2.mean(axis=(1, 2)) - macro
    Q2_indep = exact_indep_Q(Y2, macro)
    Q2_joint = exact_joint_Q([Y2[:, :8].sum(1), Y2[:, 8:].sum(1)], macro)
    del Y2, idx_all
    res['design_sensitivity_outer_indep_exact'] = {
        'outer_est_sd': float(est2.std(ddof=1)),
        'inner_indep': {str(a): rates(est2, Q2_indep, shift=a)
                        for a in (0.0, 0.02, 0.05)},
        'inner_joint': {str(a): rates(est2, Q2_joint, shift=a)
                        for a in (0.0, 0.02, 0.05)}}
    print(f"dizajn-osjetljivost vanjsko nezavisno: est sd={est2.std(ddof=1):.6f}")
    for nm in ('inner_indep', 'inner_joint'):
        for a in (0.0, 0.02, 0.05):
            r = res['design_sensitivity_outer_indep_exact'][nm][str(a)]
            print(f" {nm} a={a:.2f} det={fmt_rate(r['detekcija'])} "
                  f"ekv={fmt_rate(r['ekvivalencija'])}")

    # ---- dodatna mreza amplituda za odluku o n (sinteticki) ----
    grid = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10]
    res['amplitude_grid_joint_mc'] = {str(a): rates(est, Q_joint_mc, shift=a)
                                      for a in grid}
    print('-- mreza amplituda homogeni joint MC (sinteticki) --')
    for a in grid:
        r = res['amplitude_grid_joint_mc'][str(a)]
        print(f" a={a:.3f} det={fmt_rate(r['detekcija'])} "
              f"mat={fmt_rate(r['materijalni'])} "
              f"stroga={fmt_rate(r['stroga_materijalnost'])} "
              f"ekv={fmt_rate(r['ekvivalencija'])}")
    n_req = REPS * (se_joint * (1.959964 + 0.841621) / 0.05) ** 2
    res['n_projection'] = {
        'reps_per_k_for_80pct_detection_a005_normal_approx_jointSE': float(n_req),
        'note': 'projekcija uz fiksnu pilot varijancu; ne preporuka za smanjenje n'}
    print(f'n projekcija (normalna aproks., joint SE): rep/k za 80% detekcije '
          f'a=0.05 ~ {n_req:.1f} (pilot n=200)')

    # ---- tocna enumeracija R=20000: ostrina laznog odbacivanja ----
    rng = np.random.default_rng(SEED_EXACT_LARGE)
    j8 = rng.integers(0, REPS, size=(R_EXACT, REPS))
    j16 = rng.integers(0, REPS, size=(R_EXACT, REPS))
    estL = (c8[j8].mean(1) + c16[j16].mean(1)) / 16
    QL_joint = exact_joint_Q([C8[j8], C16[j16]], macro)
    YL = np.empty((R_EXACT, 16, REPS), dtype=np.int8)
    YL[:, :8] = X[:8][:, j8].transpose(1, 0, 2)
    YL[:, 8:] = X[8:][:, j16].transpose(1, 0, 2)
    QL_indep = exact_indep_Q(YL, macro)
    del YL, j8, j16
    res['exact_large_R20000'] = {
        'R': R_EXACT, 'seed': SEED_EXACT_LARGE,
        'outer_est_sd': float(estL.std(ddof=1)),
        'joint_exact': {str(a): rates(estL, QL_joint, shift=a) for a in LEVELS},
        'indep_exact': {str(a): rates(estL, QL_indep, shift=a) for a in LEVELS}}
    print(f'-- tocna enumeracija R={R_EXACT}, homogeni (sinteticki a) --')
    for nm in ('joint_exact', 'indep_exact'):
        for a in LEVELS:
            r = res['exact_large_R20000'][nm][str(a)]
            print(f" {nm} a={a:.2f} det={fmt_rate(r['detekcija'])} "
                  f"mat={fmt_rate(r['materijalni'])} "
                  f"stroga={fmt_rate(r['stroga_materijalnost'])} "
                  f"ekv={fmt_rate(r['ekvivalencija'])}")

    # ---- presuda prema zakljucanim ciljevima (homogeni, joint MC) ----
    h = res['homogeni']['joint_mc_primarni']
    targets = {'a0_lazno_odbacivanje_max_0.05': h['0.0']['detekcija'],
               'a005_snaga_min_0.80': h['0.05']['detekcija'],
               'a010_snaga_min_0.90': h['0.1']['detekcija'],
               'a020_snaga_min_0.95': h['0.2']['detekcija']}
    res['targets_homogeni_joint_mc'] = targets
    print('CILJEVI homogeni joint MC:',
          {k: fmt_rate(v) for k, v in targets.items()})

    json.dump(res, open(os.path.join(HERE, 'rezultati_ct13e_rekalibracija.json'), 'w'),
              indent=1)
    print('DONE')


if __name__ == '__main__':
    main()
