"""Meta-EC (REF v0.9.5) acceptance probe — literal spec vs safeguarded proposal.

Literal instantiation (assumptions declared, because spec leaves them open):
  binary signals from the stated conditions, w_i = 0.25, theta = (0.25, 0.50, 0.75),
  MEI >= theta3 -> GOAL-REVIEW immediately (as pseudocode says).
Safeguarded proposal:
  + residual-error gate (stagnation counts only if Err > Err_min),
  + persistence: decision level must repeat Kwin=4 windows before acting
    (canonical AGA-S value), hysteresis band 0.05 on de-escalation,
  + escalation ladder: a level may rise by at most one step per failed attempt
    at the current level (no direct jump to GOAL-REVIEW),
  + complexity renamed c (kappa is knowledge since REF v0.5.9).
"""
import random
random.seed(20261214)

W = (0.25, 0.25, 0.25, 0.25)
TH = (0.25, 0.50, 0.75)
LEVELS = ["STAY", "LOCAL-EXPLORE", "GRAMMAR-EXPLORE", "GOAL-REVIEW"]

def mei(sig, w=W):
    return sum(wi * si for wi, si in zip(w, sig))

def literal(sig, w=W, th=TH):
    m = mei(sig, w)
    if m < th[0]: return 0
    if m < th[1]: return 1
    if m < th[2]: return 2
    return 3

# signals: (StagnErr, StagnUpsilon, TransferLoss, ComplexityPressure)
scenarios = {
    "AT-ME01 zdravo ucenje (Err pada, upsilon raste)": ((0,0,0,0), 0),
    "AT-ME02 lokalna stagnacija, visok Err":          ((1,1,0,0), 1),
    "AT-ME03 rijesen optimum (nizak Err, sve mirno)": ((1,1,0,0), 0),
    "AT-ME04 samo pad transfera (drift)":             ((0,0,1,0), 1),
    "AT-ME05 bloat slozenosti bez koristi":            ((1,1,0,1), 1),
    "AT-ME06 svi signali odjednom":                    ((1,1,1,1), 1),
}
print("== Doslovna specifikacija (binarni signali, w=0.25, theta=.25/.50/.75) ==")
for name, (sig, expected) in scenarios.items():
    lvl = literal(sig)
    verdict = "PASS" if lvl == expected else "FAIL"
    print(f"{name}: MEI={mei(sig):.2f} -> {LEVELS[lvl]} (ocekivano najvise {LEVELS[expected]}) {verdict}")

# AT-ME07: oscillation at a threshold, no hysteresis/persistence in spec
flips = 0; prev = None; decisions = []
for t in range(200):
    # MEI hovers around theta2=0.50 with measurement noise on one signal
    sig = (1, 1 if random.random() < 0.5 else 0, 0, 0)
    lvl = literal(sig); decisions.append(lvl)
    if prev is not None and lvl != prev: flips += 1
    prev = lvl
print(f"AT-ME07 oscilacija uz prag (200 prozora, sum na jednom signalu): "
      f"{flips} promjena odluke LOCAL<->GRAMMAR, bez histereze/perzistencije "
      f"{'FAIL' if flips > 5 else 'PASS'}")

# AT-ME08: false trigger rate in healthy learning under measurement noise.
# True dErr = -0.01 (learning), noise sd 0.01, eps_Err = 0.005 -> often |dErr|<eps.
false_stagn = sum(1 for _ in range(10000)
                  if abs(random.gauss(-0.01, 0.01)) < 0.005) / 10000
print(f"AT-ME08 zdravo ucenje + sum mjerenja: lazna StagnErr u {false_stagn:.1%} prozora "
      f"(binarni uvjet bez z-praga)")

# AT-ME09: implementer divergence — same state, plausible weights/thresholds
state = (1, 0, 1, 0)
variants = {
    "w jednake, theta .25/.50/.75": literal(state),
    "w=(.4,.2,.3,.1), theta .3/.55/.8": literal(state, (.4,.2,.3,.1), (.3,.55,.8)),
    "w=(.1,.1,.6,.2), theta .2/.4/.6": literal(state, (.1,.1,.6,.2), (.2,.4,.6)),
    "w=(.5,.3,.1,.1), theta .35/.6/.85": literal(state, (.5,.3,.1,.1), (.35,.6,.85)),
}
for k, v in variants.items():
    print(f"AT-ME09 isto stanje {state}, {k}: {LEVELS[v]}")
print(f"AT-ME09 raspon odluka za isto stanje: {min(variants.values())}..{max(variants.values())} "
      f"{'FAIL (w/theta/eps/T nisu kanonski)' if len(set(variants.values()))>1 else 'PASS'}")

print("AT-ME10 oznaka kappa: REF v0.5.9 kappa=I(Omega_hat;Ybuduce) znanje, "
      "Meta-EC M4 kappa=slozenost opisa; Delta-kappa>0 znaci suprotno u dvije definicije FAIL")

# ---- Safeguarded proposal on the same scenarios ----
print("\n== Prijedlog sa zastitama (Err-gate, Kwin=4, ljestvica eskalacije) ==")
def safeguarded(sig, err_level, err_min=0.05, attempts_failed=0):
    s = list(sig)
    if err_level <= err_min:
        s[0] = s[1] = 0          # stagnacija na optimumu nije problem
    lvl = literal(tuple(s))
    return min(lvl, 1 + attempts_failed) if lvl > 0 else 0  # jedan korak po neuspjehu

cases = [
    ("rijesen optimum", (1,1,0,0), 0.01, 0),
    ("lokalna stagnacija, visok Err, prvi pokusaj", (1,1,0,0), 0.40, 0),
    ("bloat, prvi pokusaj", (1,1,0,1), 0.40, 0),
    ("svi signali, nakon 2 neuspjela niza pokusaja", (1,1,1,1), 0.40, 2),
]
for name, sig, err, att in cases:
    print(f"{name}: -> {LEVELS[safeguarded(sig, err, attempts_failed=att)]}")

# persistence Kwin=4 against the AT-ME07 noise stream
random.seed(20261214)
raw = [literal((1, 1 if random.random() < 0.5 else 0, 0, 0)) for _ in range(200)]
acted, run_lvl, run_len, flips2 = 1, None, 0, 0
for lvl in raw:
    run_len = run_len + 1 if lvl == run_lvl else 1
    run_lvl = lvl
    if run_len >= 4 and lvl != acted:
        acted = lvl; flips2 += 1
print(f"AT-ME07 s perzistencijom Kwin=4: {flips2} promjena provedene odluke "
      f"(naspram {flips} bez zastite)")
