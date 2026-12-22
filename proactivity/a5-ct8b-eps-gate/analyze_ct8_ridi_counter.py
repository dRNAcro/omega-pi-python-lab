#!/usr/bin/env python3
"""
CT-8b RIDI kontraprimjeri + skrivene varijable (dopunski rez,
prijedlog, nije kanon). Analiza CT-8 cachea; kriteriji ovog reza
zapisani prije pokretanja ove analize, ali podaci su CT-8 podaci
ciji su agregati vec vidjeni - eksploratorno, ne potvrdno.
Cilj: pokusati srusiti RIDI, ne spasiti ga.
- Kvadranti: RIDI top-kvartil unutar celije, a EQ/CF stabilni
  sljedecih 10 gen (rolling EQ pad <0.1 i CF>=0.98) vs RIDI
  bottom-kvartil uz EQ lom u sljedecih 10 gen.
- Korelacija RIDI[t-1] s promjenom rolling EQ/CF za 10 gen.
- Block-shuffle null (blok 10, cuva autokorelaciju) za mean RIDI.
- Skrivena varijabla Q(t): predikcija EQ loma u (t,t+10]
  povrh RIDI/CF/EQ/H (grouped 5-fold CV, cluster bootstrap).
"""
import json, os, sys
import numpy as np
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct8-eq-primary')
import test_a5_ct8_eq_primary as CT8

HERE = os.path.dirname(os.path.abspath(__file__))
CT8DIR = '/home/hatch/workspace/proactivity/a5-ct8-eq-primary'


def load(k):
    reps = []
    for start in range(0, 200, 10):
        arr = np.load(f'{CT8DIR}/cache_k{k}/chunk_{start:03d}.npz')
        for i in range(10):
            reps.append({key: arr[key][i] for key in arr.files})
    return reps


def main():
    rng = np.random.default_rng(2026121901)
    out = {}
    for k in (8, 16):
        reps = load(k); out[str(k)] = {}
        for truth in ('AND2', 'XOR2'):
            out[str(k)][truth] = {}
            for cell in CT8.CELLS:
                pre = f'{truth}_{cell}'
                S = np.stack([r[pre + '_S'] for r in reps])
                arm_eq = np.stack([r[pre + '_arm_eq'] for r in reps])
                arm_cf = np.stack([r[pre + '_arm_cf'] for r in reps])
                H = np.stack([r[pre + '_H'] for r in reps])
                Q = np.stack([r[pre + '_Q'] for r in reps])
                eq = arm_eq[:, 3]; cf = arm_cf[:, 3]
                ridi = CT8.ridi_from_S(S)  # R,G-1, ridi[t]=TV(S[t],S[t+1])^2
                # quadrant at time t=10..89, ridi known = ridi[t-1]
                rows = []
                for rep in range(200):
                    for t in range(10, 90):
                        if np.isnan(ridi[rep, t - 1]):
                            continue
                        eq_now = eq[rep, t:t + 3].mean()
                        eq_next = eq[rep, t + 7:t + 10].mean()
                        cf_next = cf[rep, t + 7:t + 10].mean()
                        rows.append((ridi[rep, t - 1], eq_next - eq_now,
                                     cf_next, eq_next))
                rows = np.array(rows)
                if len(rows):
                    q75, q25 = np.quantile(rows[:, 0], [0.75, 0.25])
                    hi = rows[:, 0] >= q75; lo = rows[:, 0] <= q25
                    stable = (rows[:, 1] >= -0.1) & (rows[:, 2] >= 0.98)
                    lom = rows[:, 3] < 0.5
                    quad = {'n': int(len(rows)),
                            'hi_ridi_stable_rate': float(stable[hi].mean()),
                            'lo_ridi_stable_rate': float(stable[lo].mean()),
                            'hi_ridi_lom_rate': float(lom[hi].mean()),
                            'lo_ridi_lom_rate': float(lom[lo].mean()),
                            'corr_ridi_deq': float(np.corrcoef(rows[:, 0], rows[:, 1])[0, 1]),
                            'corr_ridi_cfnext': float(np.corrcoef(rows[:, 0], rows[:, 2])[0, 1])}
                else:
                    quad = {'n': 0}
                # block shuffle null mean RIDI
                obs = float(np.nanmean(ridi))
                block_means = []
                R, G = S.shape[0], S.shape[1]
                nblocks = G // 10
                for _ in range(200):
                    Sb = np.empty_like(S)
                    for rep in range(R):
                        blocks = [S[rep, b * 10:(b + 1) * 10] for b in range(nblocks)]
                        order = rng.permutation(nblocks)
                        Sb[rep] = np.vstack([blocks[o] for o in order])
                    block_means.append(np.nanmean(CT8.ridi_from_S(Sb)))
                block_means = np.array(block_means)
                # Q hidden variable prediction EQ lom
                tau_eq, base_eq = CT8.tau_rolling_below(eq, 0.5, 0.5)
                tau_use = np.where(np.isnan(tau_eq), CT8.G, tau_eq)
                pred_base = CT8.prediction_test(ridi, cf, H, tau_use, rng, eq_full=eq)
                # prediction with Q: hack via H replaced by logQ in full model is
                # not comparable; do direct CV here
                rows2 = []
                for rep in range(200):
                    if np.isnan(tau_eq[rep]):
                        continue
                    for t in range(10, 90):
                        if tau_use[rep] <= t or np.isnan(ridi[rep, t - 1]) or np.isnan(H[rep, t]):
                            continue
                        rows2.append((rep, float(t < tau_use[rep] <= t + 10),
                                      ridi[rep, t - 1], cf[rep, t], H[rep, t],
                                      eq[rep, t], np.log1p(Q[rep, t])))
                if len(rows2) >= 100 and len(set(r[1] for r in rows2)) == 2:
                    arr = np.array(rows2); y = arr[:, 1]; reps_id = arr[:, 0].astype(int)
                    def cv(F):
                        pred = np.full(len(y), np.nan); folds = np.arange(200) % 5
                        for fold in range(5):
                            te = folds[reps_id] == fold; tr = ~te
                            if len(set(y[tr])) < 2:
                                continue
                            mu, sd = F[tr].mean(0), F[tr].std(0); sd[sd == 0] = 1
                            beta = CT8.logistic_fit((F[tr] - mu) / sd, y[tr])
                            Xte = np.column_stack([np.ones(te.sum()), (F[te] - mu) / sd])
                            pred[te] = 1 / (1 + np.exp(-np.clip(Xte @ beta, -30, 30)))
                        ok = ~np.isnan(pred)
                        return CT8.auc_score(y[ok], pred[ok]), pred
                    auc_noq, pred_noq = cv(arr[:, 2:6])
                    auc_q, pred_q = cv(arr[:, 2:7])
                    deltas = []
                    uniq = np.unique(reps_id)
                    for _ in range(1000):
                        chosen = rng.choice(uniq, size=len(uniq), replace=True)
                        idx = np.concatenate([np.where(reps_id == c)[0] for c in chosen])
                        if len(set(y[idx])) < 2:
                            continue
                        deltas.append(CT8.auc_score(y[idx], pred_q[idx])
                                      - CT8.auc_score(y[idx], pred_noq[idx]))
                    deltas = np.array(deltas)
                    q_pred = {'n': int(len(y)), 'events': int(y.sum()),
                              'auc_ridi_cf_h_eq': float(auc_noq),
                              'auc_plus_logQ': float(auc_q),
                              'delta_auc_Q': float(auc_q - auc_noq),
                              'delta_ci': [float(np.percentile(deltas, 2.5)),
                                           float(np.percentile(deltas, 97.5))]}
                else:
                    q_pred = {'defined': False, 'n': int(len(rows2))}
                co = {'ridi_mean': obs, 'quadrant': quad,
                      'block_null_mean_p2_5': float(np.percentile(block_means, 2.5)),
                      'block_null_mean_p97_5': float(np.percentile(block_means, 97.5)),
                      'beats_block_low': bool(obs < np.percentile(block_means, 2.5)),
                      'prediction_ridi': pred_base, 'q_hidden': q_pred}
                out[str(k)][truth][cell] = co
                print(k, truth, cell, 'RIDI', round(obs, 4),
                      'blockbeats', co['beats_block_low'], 'quad', quad,
                      'Qpred', q_pred, flush=True)
    json.dump(CT8.sanitize(out), open(f'{HERE}/rezultati_ridi_counter.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
