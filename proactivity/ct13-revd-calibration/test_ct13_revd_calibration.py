#!/usr/bin/env python3
"""
CT-13 Rev D kalibracija interakcija na stvarnoj Z distribuciji.
STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7.
Sinteticke amplitude jasno oznacene, NISU empirijski nalazi.
Bez EQ tuninga, bez mijenjanja praga 0.05.

DIZAJN ZAKLJUCAN PRIJE IZVEDBE:
- Stvarna Z distribucija: stratum Z sredine (zpool, 11
  predselekcijskih statistika bez equiv) iz Rev D pilota cachea
  (200 rep/k, k8/k16, AND2/XOR2/ANDOR4/ORAND4, OLD/NEW,
  identicni poolovi), parne polovice repova even/odd,
  16 stratuma k x okolina x istina, celije P OFF/CP x Q Q0/Q1.
- Sinteticki DeltaS = f(Z) + (Q-0.5)*a*sign(score) + sum,
  f(Z)=0.30*tanh(score), score standardizirani linearni sazetak
  zpool s fiksnim tezinama [1,-0.5,0.5,0...]/norma (isti kao
  Rev D sinteticke kontrole), a u {0,0.02,0.05,0.10,0.20,0.30}.
- Sum: iid normalan, sigma = SD empirijskih reziduala DeltaS
  modela iz Rev D pilota (poolani cross+local reziduali glavnog
  kriterija na stvarnim podacima), izracunat formulom u kodu
  prije sintetickih ishoda; sluzi samo kalibraciji skale suma,
  ne biranju amplitude/praga/presude.
- 200 sintetickih replikacija po amplitudi, isti bazni sum
  preko amplituda unutar replikacije (upareno).
- Glavni kriterij isti kao Rev D: cross-transfer MAE M0
  DeltaS Q0<->Q1 (treniraj jedna polovica/Q, testiraj druga
  polovica/drugi Q, sve simetricne kombinacije) minus lokalni
  MAE isti rep-split unutar iste Q realizacije.
  Odbacivanje invarijantnosti: diff>0.05 I refit bootstrap CI
  iskljucuje 0. Podrzana: |diff|<=0.02 I CI unutar [-0.02,0.02].
  Inace neidentificirano/mjesovito. Prag 0.05 ne mijenja se.
- Refit bootstrap: cluster bootstrap 16 stratuma s vracanjem,
  B=500, isti resamplirani stratumi primijenjeni na obje
  polovice i sve P/Q celije; ridge (lambda=1, standardizacija
  train) ponovno fitan na svakom bootstrap uzorku (hat-matrica
  tocno reproducira refit jer je predikcija linearna u y).
  Isti bootstrap skup indeksa za sve replikacije/amplitude
  (Monte Carlo korelacija prijavljena kao ograda).
- Mjeri se formalna snaga odbacivanja po amplitudi, lazno
  odbacivanje pri a=0, udio podrzane zone, neidentificirano,
  raspodjela diff, cross/local MAE i sirine CI.
- AR171 dodatna evaluacija (ne mijenja izvorni kriterij
  retroaktivno, prijavljuje se odvojeno): strozi kriterij
  neinvarijantnosti CI95 donja granica diff>0.05;
  invarijantnost 90% CI unutar (-0.02,+0.02) uz
  MAE_local<=0.10; ciljevi snage a0.05>=80%, a0.10>=90%,
  a0.20>=95%, lazno odbacivanje a0<=5%.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct13-revd-pilot')
import test_ct13_revd_pilot as R

HERE = os.path.dirname(os.path.abspath(__file__))
AMPS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30]
SEED = 2026146000

def hat_matrix(Xtr, Xte):
    """Predikcija ridge modela kao H @ ytr (tocan refit)."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    A = np.hstack([(Xtr - mu) / sd, np.ones((len(Xtr), 1))])
    B = np.hstack([(Xte - mu) / sd, np.ones((len(Xte), 1))])
    pen = np.eye(A.shape[1]); pen[-1, -1] = 0.0
    return B @ np.linalg.solve(A.T @ A + 1.0 * pen, A.T)

def main():
    quick = '--quick' in sys.argv
    nrep = 5 if quick else 200
    B = 20 if quick else 500
    print('CT-13 Rev D kalibracija, stvarna Z, prijedlog nije kanon'
          + (' [QUICK]' if quick else ''), flush=True)
    reps = {k: json.load(open(f'/home/hatch/workspace/proactivity/'
                              f'ct13-revd-pilot/cache_k{k}.json'))
            for k in (8, 16)}
    halves = []
    for par in (0, 1):
        dS, _ = R.stratum_cells(reps, par)
        halves.append(dS)
    strata = sorted(set((c['k'], c['env'], c['truth'])
                        for c in halves[0]))
    assert len(strata) == 16
    # Z[h,s,:], empirijski delta[h,s,p,q]
    Z = np.zeros((2, 16, 11)); emp = np.zeros((2, 16, 2, 2))
    for h in (0, 1):
        for c in halves[h]:
            s = strata.index((c['k'], c['env'], c['truth']))
            p = 0 if c['P'] == 'OFF' else 1
            q = 0 if c['Q'] == 'Q0' else 1
            Z[h, s] = c['z']; emp[h, s, p, q] = c['delta']
    # sigma iz empirijskih reziduala glavnog kriterija (formula
    # zakljucana, prije sintetickih ishoda)
    crit = R.criterion(halves[0], halves[1])
    resid = np.array(crit['cross_resid'] + crit['local_resid'])
    sigma = float(resid.std(ddof=1))
    print(f'empirijski cross/local MAE {crit["cross_mae"]:.4f}/'
          f'{crit["local_mae"]:.4f} diff {crit["diff"]:+.4f} '
          f'sigma_rezid {sigma:.4f}', flush=True)
    # f(Z), sign po stratumu iz sredine polovica
    Zm = Z.mean(0)
    Zs = (Zm - Zm.mean(0)) / np.maximum(Zm.std(0), 1e-9)
    w = np.zeros(11); w[0] = 1.0; w[1] = -0.5; w[2] = 0.5
    w /= np.linalg.norm(w)
    score = Zs @ w
    f = 0.30 * np.tanh(score)
    sign = np.where(score >= 0, 1.0, -1.0)
    # sinteticki y[amp,rep,h,s,p,q], isti sum preko amplituda
    rng = np.random.default_rng(SEED)
    noise = rng.normal(0, sigma, size=(nrep, 2, 16, 2, 2))
    Y = np.zeros((len(AMPS), nrep, 2, 16, 2, 2))
    for ai, a in enumerate(AMPS):
        inter = np.zeros((16, 2, 2))
        for q in (0, 1):
            inter[:, :, q] = (q - 0.5) * a * sign[:, None]
        Y[ai] = f[None, None, :, None, None] + inter[None, None] + noise
    # transferi: (h_train, q_train, q_test, vrsta)
    transfers = []
    for h in (0, 1):
        for qa in (0, 1):
            for qb in (0, 1):
                transfers.append((h, qa, qb,
                                  'cross' if qa != qb else 'local'))
    def diffs_for(idx):
        """diff/cross/local za sve amp/rep uz stratum uzorak idx."""
        maes = {}
        for (h, qa, qb, kind) in transfers:
            Xtr = np.repeat(Z[h, idx], 2, axis=0)       # s,p
            Xte = np.repeat(Z[1 - h, idx], 2, axis=0)
            H = hat_matrix(Xtr, Xte)
            ytr = np.take(Y[:, :, h], idx, axis=2)[:, :, :, :, qa].reshape(len(AMPS), nrep, 32)
            yte = np.take(Y[:, :, 1 - h], idx, axis=2)[:, :, :, :, qb].reshape(len(AMPS), nrep, 32)
            pred = ytr @ H.T
            maes.setdefault(kind, []).append(
                np.abs(pred - yte).mean(axis=2))
        cross = np.mean(maes['cross'], axis=0)
        local = np.mean(maes['local'], axis=0)
        return cross - local, cross, local
    diff, cross, local = diffs_for(np.arange(16))
    # refit cluster bootstrap
    rngb = np.random.default_rng(SEED + 1000)
    boot = np.zeros((B, len(AMPS), nrep))
    for b in range(B):
        idx = rngb.integers(0, 16, 16)
        boot[b] = diffs_for(idx)[0]
        if (b + 1) % 100 == 0:
            print(f'bootstrap {b+1}/{B}', flush=True)
    lo = np.quantile(boot, 0.025, axis=0)
    hi = np.quantile(boot, 0.975, axis=0)
    lo90 = np.quantile(boot, 0.05, axis=0)
    hi90 = np.quantile(boot, 0.95, axis=0)
    rows = []
    for ai, a in enumerate(AMPS):
        d, l, u = diff[ai], lo[ai], hi[ai]
        reject = (d > 0.05) & (l > 0)
        support = (np.abs(d) <= 0.02) & (l >= -0.02) & (u <= 0.02)
        strict_reject = l > 0.05
        strict_support = ((lo90[ai] > -0.02) & (hi90[ai] < 0.02)
                          & (local[ai] <= 0.10))
        rows.append({
            'amplitude': a,
            'cross_mae_mean': float(cross[ai].mean()),
            'local_mae_mean': float(local[ai].mean()),
            'diff_mean': float(d.mean()), 'diff_sd': float(d.std(ddof=1)),
            'diff_q10_q50_q90': [float(np.quantile(d, q))
                                 for q in (0.1, 0.5, 0.9)],
            'ci_width_mean': float((u - l).mean()),
            'ci_width_median': float(np.median(u - l)),
            'power_reject_formal': float(reject.mean()),
            'point_reject_diff_gt_005': float((d > 0.05).mean()),
            'supported': float(support.mean()),
            'unidentified': float((~reject & ~support).mean()),
            'strict_power_reject_ci95_lower_gt_005': float(strict_reject.mean()),
            'strict_supported_90ci_local_le_010': float(strict_support.mean()),
            'strict_unidentified': float((~strict_reject & ~strict_support).mean()),
            'local_mae_le_010_share': float((local[ai] <= 0.10).mean()),
        })
        print(rows[-1], flush=True)
    results = {
        'design': {'reps_per_amplitude': nrep, 'bootstrap_B': B,
                   'amplitudes': AMPS, 'seed': SEED,
                   'sigma_resid_empirical': sigma,
                   'empirical_cross_mae': crit['cross_mae'],
                   'empirical_local_mae': crit['local_mae'],
                   'empirical_diff': crit['diff'],
                   'znames_pool': R.M.ZPOOL,
                   'synthetic': True},
        'rows': rows,
    }
    print(json.dumps(results, indent=1, ensure_ascii=False))
    if not quick:
        json.dump(results, open(f'{HERE}/rezultati_ct13_revd_calibration.json', 'w'),
                  indent=1, ensure_ascii=False)
        with open(f'{HERE}/rezultati_ct13_revd_calibration.txt', 'w') as fh:
            fh.write(json.dumps(results, indent=1, ensure_ascii=False))

if __name__ == '__main__':
    main()
