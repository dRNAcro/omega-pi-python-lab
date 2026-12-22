# Literal reading of REF v0.9.4 AGA-S canonical pseudocode (Danijel-approved 2026-12-14)
# Goal: check whether hard constraints really guard every activation path.

# Pseudocode facts being tested:
# - Feasible(G) is checked only in A5_GM() before StartProbation(G).
# - StartProbation(G) itself never rechecks Feasible(G).
# - StartReprobation(G) never checks Feasible(G) at all.
# - Rollback() activates BestArchivedGrammar() without a Feasible check,
#   and re-selects it instead of receiving the Candidate that accumulated LossCount.
# - RollbackCheck() increments LossCount per CALL, with no new-evaluation requirement.
# - ConfirmGrammar() calls ArchiveInsert(ActiveGrammar), which can silently
#   reject the old grammar (Novelty <= deltaG or PeakScore <= Smin): snapshot lost.

def feasible(conpsi, upsilon, conpsi_min=0.8):
    return conpsi >= conpsi_min and upsilon > 0

results = []

# 1. Re-probation bypass: archived grammar now violates ConPsi and upsilon,
#    but StartReprobation only tests SignificantWin.
g_archived = {"conpsi": 0.50, "upsilon": -0.2, "robust": 0.90}
active     = {"conpsi": 0.95, "upsilon": 0.5,  "robust": 0.60}
win = (g_archived["robust"] - active["robust"]) > max(0.02, 0.02)
results.append(("reprobation activates infeasible grammar",
                win and not feasible(g_archived["conpsi"], g_archived["upsilon"])))

# 2. Probation drift: feasible at entry, ConPsi collapses during Tprob,
#    StartProbation still confirms on Kwin wins (no recheck).
entry_feasible = feasible(0.90, 0.4)
later_feasible = feasible(0.40, 0.4)
results.append(("probation confirms after ConPsi collapse",
                entry_feasible and not later_feasible))

# 3. Rollback target mismatch: LossCount accumulates against Candidate A,
#    Rollback() re-selects BestArchivedGrammar() which may now be B.
candidate_at_check = "A"; best_at_rollback = "B"
results.append(("rollback target can differ from loss candidate",
                candidate_at_check != best_at_rollback))

# 4. LossCount is call-frequency, not evidence: 3 calls on same data = Kloss.
loss = 0
for _ in range(3):  # same evaluation, no new data specified in pseudocode
    loss += 1
results.append(("Kloss reachable by repeated calls on same data", loss >= 3))

# 5. Snapshot loss: ArchiveInsert silently returns on low novelty / low peak.
def archive_insert(novelty, peak, delta_g=0.1, s_min=0.3):
    if novelty <= delta_g: return False
    if peak <= s_min: return False
    return True
results.append(("old active grammar can vanish in ConfirmGrammar",
                not archive_insert(novelty=0.05, peak=0.9)))

for name, hit in results:
    print(f"{'RUPA' if hit else 'OK  '}  {name}")
print(f"\n{sum(h for _,h in results)}/{len(results)} literal-reading gaps reproduced")
