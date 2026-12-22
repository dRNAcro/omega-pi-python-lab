#!/usr/bin/env python3
"""Generira hrvatski izvjestaj (prijedlog) iz rezultati_ct12a_dquorum.json."""
import json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, 'rezultati_ct12a_dquorum.json')))
CONSTR = ['A_OLD', 'B_SWAP', 'B_RANKINV', 'B_PERM']
TRUTHS = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
EPS = ['0.01', '0.02', '0.05']

def f(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 'nedef.'
    return f'{x:+.{nd}f}'

def ci(v):
    if v is None or any(isinstance(x, float) and math.isnan(x) for x in v):
        return 'nedef.'
    return f'[{v[0]:+.3f}, {v[1]:+.3f}]'

L = []
L.append('# CT-12A D_quorum post-hoc revizija — izvještaj (prijedlog)')
L.append('')
L.append('**Status: PRIJEDLOG, nije kanon. Kanon ostaje REF v0.9.7.** '
         'Stvarno izvedeno 2026-12-17 na istim pilot seedovima '
         '(BASE=2026127000, 100 rep/k, k8/k16, istine AND2/XOR2/ANDOR4/ORAND4), '
         'regeneracijom istih poolova; samo signalne konstrukcije A_OLD, '
         'B_SWAP, B_RANKINV, B_PERM na istom poolu. Bez ikakvog EQ ON/OFF '
         'ishoda i bez biranja konstrukcija po ishodu. Kriteriji i definicije '
         'zaključani su u docstringu koda prije pune izvedbe.')
L.append('')
L.append('## Definicije (zaključane prije izvedbe)')
L.append('')
L.append('- **Primarno:** D_quorum(eps) = E[CP | equiv u OFF kvorumu] − '
         'E[CP | non-equiv u OFF kvorumu], OFF kvorum = errA ≤ min(errA)+eps, '
         'eps ∈ {0.01, 0.02, 0.05}. Nedefinirano bez ekvivalenta ili bez '
         'neekvivalenta u kvorumu; ne imputira se, prijavljuje se udio '
         'definiranih repova. Makro = sredina preko istina sredina preko '
         'definiranih repova.')
L.append('- **Sekundarno dijagnostički:** D_rival = CP najboljeg ekvivalenta '
         'po errA − CP najboljeg neekvivalenta po errA (cijeli pool); '
         'D_ON(eps) = isti D unutar ON-score kvoruma '
         '(score = errA + 0.10·CP, score ≤ min(score)+eps; kvorum ovisi o '
         'konstrukciji).')
L.append('- **Gate prijedlog za Rev B (post-hoc):** B_SWAP inverzija u '
         'kvorumu stoji ako makro D_quorum A<0<B_SWAP na oba k za sva tri '
         'eps, D_quorum definiran u sve 4 istine i predznak invertiran '
         '(A<0<B_SWAP) u ≥3/4 istina za svaki k/eps. Potvrda traži svježe '
         'seedove.')
L.append('- **Bootstrap:** resampliranje repova unutar k, isti indeksi za sve '
         'istine i konstrukcije (upareno A vs B na istom poolu), B=10000, '
         'percentilni 95% CI. Gate je kriterij predznaka na točkastim '
         'procjenama, ne obitelj p-testova, pa Holm nije primijenjen; CI su '
         'deskriptivni/post-hoc.')
L.append('')
L.append('## Replikacijsko sidro (D_CP cijelog poola, makro)')
L.append('')
L.append('| konstrukcija | k | pilot | regenerirano | razlika |')
L.append('|---|---|---|---|---|')
for name in CONSTR:
    for k in (8, 16):
        a = d['anchor'][f'{name}_k{k}']
        L.append(f"| {name} | {k} | {a['expected']:+.3f} | {a['got']:+.4f} | "
                 f"{a['diff']:+.4f} |")
L.append('')
L.append('Sidro reproducira unutar zaokruživanja (|razlika| ≤ 0.0005) na '
         'svim konstrukcijama/k — regenerirani poolovi su isti pilot poolovi.')
L.append('')
L.append('## Primarni rezultat: makro D_quorum s 95% CI')
L.append('')
L.append('| k | eps | A_OLD [CI] | B_SWAP [CI] | B_RANKINV [CI] | B_PERM [CI] | '
         'upareno B_SWAP−A [CI] | doza \\|B_SWAP/A\\| kvorum (pool) | gate |')
L.append('|---|---|---|---|---|---|---|---|---|')
for k in (8, 16):
    for eps in EPS:
        m = d['macro'][f'd_quorum_eps{eps}_k{k}']
        g = d['gate'][f'k{k}_eps{eps}']
        dose = g['dose_ratios']['B_SWAP']
        L.append(f"| {k} | {eps} | {f(m['A_OLD']['macro'])} {ci(m['A_OLD']['ci95'])} "
                 f"| {f(m['B_SWAP']['macro'])} {ci(m['B_SWAP']['ci95'])} "
                 f"| {f(m['B_RANKINV']['macro'])} {ci(m['B_RANKINV']['ci95'])} "
                 f"| {f(m['B_PERM']['macro'])} {ci(m['B_PERM']['ci95'])} "
                 f"| {f(m['B_SWAP']['paired_diff_vs_A'])} "
                 f"{ci(m['B_SWAP']['paired_diff_vs_A_ci95'])} "
                 f"| {dose['quorum']:.3f} ({dose['pool']:.3f}) "
                 f"| {'PROLAZ' if g['pass'] else 'PAD'} "
                 f"({g['n_truths_inverted']}/{g['n_truths_defined']} istina) |")
L.append('')
L.append('B_PERM kontrola je ~0 na svim k/eps (svi CI sadrže 0), kako se '
         'očekivalo. Omjer doza u kvorumu praktički je jednak omjeru cijelog '
         'poola (k8 ≈0.51, k16 ≈0.36): asimetrija doze iz pilot revizije '
         'ostaje i unutar kvoruma.')
L.append('')
L.append('## Po istini: D_quorum, veličina kvoruma i definiranost')
L.append('')
L.append('Definiranost je ista za sve konstrukcije (OFF kvorum ne ovisi o CP). '
         'Q = prosječna veličina kvoruma, nEq = prosječan broj ekvivalenata '
         'u kvorumu.')
L.append('')
for k in (8, 16):
    L.append(f'### k{k}')
    L.append('')
    L.append('| istina | eps | Q | nEq | definiranost | A_OLD | B_SWAP | '
             'B_RANKINV | B_PERM |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for t in TRUTHS:
        c = d['cells'][f'k{k}_{t}']
        for eps in EPS:
            q = c['quorum'][eps]; dq = c['d_quorum'][eps]
            L.append(f"| {t} | {eps} | {q['q_size_mean']:.0f} | "
                     f"{q['n_eq_mean']:.1f} | {dq['A_OLD']['defined_frac']:.2f} "
                     f"| {f(dq['A_OLD']['mean'])} | {f(dq['B_SWAP']['mean'])} "
                     f"| {f(dq['B_RANKINV']['mean'])} | {f(dq['B_PERM']['mean'])} |")
    L.append('')
L.append('## Sekundarna dijagnostika')
L.append('')
L.append('### D_rival (najbolji ekvivalent vs najbolji neekvivalent, cijeli pool)')
L.append('')
L.append('| k | A_OLD [CI] | B_SWAP [CI] | B_RANKINV [CI] | B_PERM [CI] |')
L.append('|---|---|---|---|---|')
for k in (8, 16):
    m = d['macro'][f'd_rival_k{k}']
    L.append(f"| {k} | " + ' | '.join(
        f"{f(m[n]['macro'])} {ci(m[n]['ci95'])}" for n in CONSTR) + ' |')
L.append('')
L.append('Inverzija je vidljiva i na samom vrhu OFF rankinga, ne samo u '
         'prosjeku kvoruma.')
L.append('')
L.append('### D_ON (unutar ON-score kvoruma) — čitati uz definiranost')
L.append('')
L.append('| k | eps | A_OLD (def.) | B_SWAP (def.) | B_RANKINV (def.) | '
         'B_PERM (def.) |')
L.append('|---|---|---|---|---|---|')
for k in (8, 16):
    for eps in EPS:
        m = d['macro'][f'd_on_eps{eps}_k{k}']
        row = []
        for n in CONSTR:
            deff = sum(d['cells'][f'k{k}_{t}']['d_on'][eps][n]['defined_frac']
                       for t in TRUTHS) / 4
            row.append(f"{f(m[n]['macro'])} ({deff:.2f})")
        L.append(f"| {k} | {eps} | " + ' | '.join(row) + ' |')
L.append('')
L.append('Makro D_ON prosječuje samo istine u kojima je definiran (def. = '
         'prosječan udio definiranih repova preko istina).')
L.append('')
L.append('Definiranost D_ON jako ovisi o konstrukciji jer ON kvorum ovisi o '
         'CP: pod B_SWAP/B_RANKINV ekvivalenti nose visok CP pa ih kazna '
         'izbacuje iz uskog ON kvoruma (k16, eps=0.01: definiranost 0.00 u '
         'sve 4 istine — D_ON nedefiniran, ne nula). To je samo po sebi znak '
         'da mehanizam „vidi" invertiranu kaznu, ali D_ON vrijednosti među '
         'konstrukcijama uvjetovane su na različitim podskupovima repova i '
         'nisu izravno usporedive. Na eps=0.05, gdje je definiranost visoka '
         'svugdje, inverzija je vidljiva i u ON kvorumu.')
L.append('')
L.append('## Presuda po zaključanom gate prijedlogu')
L.append('')
overall = d['gate']['overall_pass']
L.append(f"**Gate prijedlog: {'PROLAZ' if overall else 'PAD'}** (post-hoc na "
         'pilot seedovima). Makro D_quorum A<0<B_SWAP na oba k za sva tri '
         'eps, predznak invertiran u 4/4 istina na svakom k/eps, B_PERM ~0.')
L.append('')
L.append('### Ograde — zašto je ovo slabiji nalaz nego što prolaz sugerira')
L.append('')
L.append('1. **Kvorum pri eps=0.02/0.05 jedva sužava pool.** errA je '
         'diskretan s velikim izjednačenjima na minimumu: eps=0.02 kvorum '
         'sadrži ~54–76% poola, eps=0.05 praktički cijeli pool. Zato je '
         'D_quorum ≈ D_CP gotovo tautološki na tim eps — prolaz tamo ne '
         'dokazuje da mehanizam vidi inverziju na margini selekcije.')
L.append('2. **eps=0.01 je informativniji, ali uvjetovan.** Kvorum je tada '
         'znatno manji (k8: Q≈24–35; k16: Q≈100–206), inverzija i dalje '
         'stoji u svim istinama, ali definiranost pada (k8: 0.75–0.91; '
         'k16: 0.29–0.54) — procjena je uvjetovana na repovima u kojima '
         'ekvivalent uopće ulazi u kvorum. U kvorumu je prosječno samo '
         '~0.5–2 ekvivalenta, pa D nose 1–2 kandidata naspram stotina '
         'neekvivalenata.')
L.append('3. **Isti pilot seedovi** — nije svježa replikacija; gate je '
         'post-hoc prijedlog za Rev B i potvrda traži svježe seedove.')
L.append('4. **B_SWAP je oracle signalna intervencija** (zna uzročne '
         'varijable); inverzija je ugrađena konstrukcijom i nije nalaz. '
         'Pitanje je bilo samo vidi li je mehanizam unutar kvoruma — odgovor: '
         'da na razini prosjeka kvoruma i vrha rankinga (D_rival), uz '
         'ograde 1–2. Podatkovna ostvarivost B time nije riješena.')
L.append('5. Aparatski rezultat: beam pool, proxy RA, dizajnerove istine. '
         'Bez EQ ON/OFF ishoda — ništa ovdje ne govori o učinku CorrPena na '
         'selekciju u B, samo o predznaku signala unutar kvoruma.')
L.append('')
L.append('Prijedlog za Rev B: D_quorum gate ima smisla zadržati, ali na '
         'eps=0.01 (ili uz eksplicitan uvjet definiranosti), jer su '
         'eps=0.02/0.05 u ovom aparatu gotovo cijeli pool; uz to prijaviti '
         'definiranost i Q/pool udio uz svaki D_quorum.')
L.append('')
L.append('## Copy-ready dopuna za Copilota')
L.append('')
L.append('```text')
L.append('DOPUNA CT-12A (prijedlog, nije kanon; kanon REF v0.9.7): post-hoc '
         'revizija D_quorum, stvarno izvedena na istim pilot seedovima '
         '(BASE=2026127000, 100 rep/k, k8/k16, AND2/XOR2/ANDOR4/ORAND4), '
         'regeneracijom istih poolova, samo signalne konstrukcije na istom '
         'poolu, bez EQ ON/OFF ishoda.')
# makro linije za copy-ready
for k in (8, 16):
    for eps in EPS:
        m = d['macro'][f'd_quorum_eps{eps}_k{k}']
        g = d['gate'][f'k{k}_eps{eps}']
        L.append(f"k{k} eps={eps}: D_quorum makro A={f(m['A_OLD']['macro'])} "
                 f"B_SWAP={f(m['B_SWAP']['macro'])} "
                 f"B_RANKINV={f(m['B_RANKINV']['macro'])} "
                 f"B_PERM={f(m['B_PERM']['macro'])}; invertirano "
                 f"{g['n_truths_inverted']}/4 istina; doza |B_SWAP/A| kvorum "
                 f"{g['dose_ratios']['B_SWAP']['quorum']:.2f} vs pool "
                 f"{g['dose_ratios']['B_SWAP']['pool']:.2f}.")
L.append('Replikacijsko sidro: D_CP cijelog poola reproducira pilot unutar '
         'zaokruzivanja na svim konstrukcijama/k (A -0.376/-0.402, B_SWAP '
         '+0.193/+0.145, B_RANKINV +0.229/+0.190, B_PERM +0.008/-0.006).')
L.append('Gate prijedlog (A<0<B_SWAP makro na oba k, sva tri eps, >=3/4 '
         'istina): PROLAZ, 4/4 istina svugdje, B_PERM ~0 (CI sadrze 0). '
         'Bootstrap preko repova (upareno, B=10000) 95% CI za B_SWAP '
         'D_quorum iskljucuju 0 na svim k/eps.')
L.append('OGRADE: (1) eps=0.02/0.05 kvorum je ~54-100% poola (diskretan '
         'errA, velika izjednacenja), pa je D_quorum~D_CP tamo gotovo '
         'tautoloski; (2) eps=0.01 kvorum je manji i inverzija stoji, ali '
         'definiranost pada (k8 0.75-0.91, k16 0.29-0.54), procjena '
         'uvjetovana na repovima s ekvivalentom u kvorumu, u kvorumu '
         'prosjecno 0.5-2 ekvivalenta; (3) isti pilot seedovi, nije svjeza '
         'replikacija, potvrda trazi svjeze seedove; (4) B_SWAP oracle '
         'signalna intervencija, inverzija ugradena konstrukcijom nije '
         'nalaz; (5) aparatski rezultat, beam pool, proxy RA, dizajnerove '
         'istine; bez EQ ishoda.')
L.append('Prijedlog za Rev B: D_quorum gate zadrzati na eps=0.01 uz '
         'eksplicitnu definiranost i Q/pool udio, jer su eps=0.02/0.05 u '
         'ovom aparatu gotovo cijeli pool. Sekundarno: D_rival (vrh OFF '
         'rankinga) takodjer invertiran; D_ON na uskom eps nedefiniran pod '
         'B (kazna izbacuje ekvivalente iz ON kvoruma), na eps=0.05 '
         'invertiran.')
L.append('```')
L.append('')
L.append('## Datoteke')
L.append('')
L.append('- `test_a5_ct12a_dquorum.py` — kod, kriteriji zaključani u docstringu')
L.append('- `rezultati_ct12a_dquorum.txt` — sirovi izlaz')
L.append('- `rezultati_ct12a_dquorum.json` — agregati, CI, gate i zapisi po repu')
L.append('- `cache_reps100.json` — cache zapisa po repu (regenerirani poolovi '
         'sažeti po repu)')
L.append('- `make_report.py` — generator ovog izvještaja iz JSON-a')
L.append('')

out = os.path.join(HERE, 'A5_ct12a_dquorum_izvjestaj_prijedlog.md')
open(out, 'w').write('\n'.join(L))
print(out)
