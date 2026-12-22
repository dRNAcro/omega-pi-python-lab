"""Human-like Ω-Π agent.

Not FIFO. The agent has:
- identity core Phi_I (values vector) that must stay continuous
- episodic memory with emotional salience
- semantic self-model Omega-hat, consolidated during 'sleep'
- forgetting Xi: releases low-salience, low-identity traces
- insight Upsilon: restructures self-model when lived experience
  persistently contradicts it, while protecting identity core
- organizational time tau: accumulated self-change

Life: each step offers choices (opportunities). Each choice has a
values vector and external reward. Environment reward structure shifts
mid-life. Metrics: wellbeing (reward + identity alignment), identity
continuity, adaptation after shift, memory burden.
"""
import math
import random
import statistics

DIMS = 4  # e.g. creativity, closeness, freedom, security
STEPS = 800
SHIFT = 400
EPISODIC_CAP = 80

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return math.sqrt(dot(a, a)) or 1.0

def normalize(a):
    n = norm(a)
    return [x / n for x in a]

class HumanAgent:
    def __init__(self, kind):
        self.kind = kind  # 'omega', 'fifo', 'rigid'
        self.identity = normalize([0.8, 0.5, 0.6, -0.2])  # Phi_I core values
        self.self_model = self.identity[:]                  # Omega-hat
        self.episodic = []   # dicts: values, reward, salience, identity_rel, age
        self.semantic = [0.0] * DIMS
        self.tau = 0.0
        self.insights = 0
        self.mismatch_history = []

    def choose(self, options):
        best, best_score = None, -1e9
        for values, reward in options:
            if self.kind == "omega":
                alignment = dot(normalize(values), self.self_model)
                identity_fit = dot(normalize(values), self.identity)
                score = reward + 1.2 * alignment + 0.8 * identity_fit
            elif self.kind == "fifo":
                # recent-reward driven: values ignored except recent memory echo
                recent = self.episodic[-10:]
                echo = statistics.mean([dot(normalize(values), e["values"]) for e in recent]) if recent else 0
                score = reward + 0.3 * echo
            else:  # rigid: fixed early identity, never updates self-model
                score = reward + 1.2 * dot(normalize(values), self.identity)
            if score > best_score:
                best, best_score = (values, reward), score
        return best

    def experience(self, values, reward, t):
        alignment = dot(normalize(values), self.identity)
        emotion = reward - 0.5 + 0.5 * alignment
        salience = abs(emotion) * (0.5 + max(0.0, alignment))
        self.episodic.append({
            "values": normalize(values), "reward": reward,
            "salience": salience, "identity_rel": max(0.0, alignment), "age": 0,
        })
        for e in self.episodic:
            e["age"] += 1
        # mismatch between self-model and lived values
        mismatch = 1 - dot(normalize(values), self.self_model)
        self.mismatch_history.append(mismatch)
        wellbeing = reward + 0.7 * alignment
        if t % 50 == 49:
            self.sleep()
        self.forget()
        self.maybe_insight()
        return wellbeing, alignment

    def sleep(self):
        """Consolidation: episodic -> semantic self-model."""
        if self.kind != "omega" or not self.episodic:
            return
        weights = [e["salience"] + 0.1 for e in self.episodic]
        total = sum(weights)
        semantic = [sum(w * e["values"][i] for w, e in zip(weights, self.episodic)) / total
                    for i in range(DIMS)]
        old = self.self_model[:]
        # self-model moves toward lived semantic pattern, identity anchors it
        blended = [0.55 * old[i] + 0.30 * semantic[i] + 0.15 * self.identity[i] for i in range(DIMS)]
        self.self_model = normalize(blended)
        self.tau += math.sqrt(sum((a - b) ** 2 for a, b in zip(self.self_model, old)))
        self.semantic = semantic

    def forget(self):
        while len(self.episodic) > EPISODIC_CAP:
            if self.kind == "omega":
                # Xi: release low salience + low identity relevance; protect core
                idx = min(range(len(self.episodic)),
                          key=lambda i: self.episodic[i]["salience"]
                          + 1.5 * self.episodic[i]["identity_rel"]
                          - 0.002 * self.episodic[i]["age"])
                self.episodic.pop(idx)
            elif self.kind == "fifo":
                self.episodic.pop(0)
            else:  # rigid keeps oldest identity-forming episodes, drops newest overflow
                self.episodic.pop()

    def maybe_insight(self):
        if self.kind != "omega" or len(self.mismatch_history) < 80:
            return
        recent = statistics.mean(self.mismatch_history[-80:])
        if recent > 0.55:
            # Upsilon: restructure self-model toward recent lived pattern,
            # but identity core moves only slightly (continuity protected)
            recent_eps = self.episodic[-40:]
            if not recent_eps:
                return
            pattern = normalize([statistics.mean([e["values"][i] for e in recent_eps])
                                 for i in range(DIMS)])
            old = self.self_model[:]
            self.self_model = normalize([0.4 * old[i] + 0.6 * pattern[i] for i in range(DIMS)])
            self.identity = normalize([0.92 * self.identity[i] + 0.08 * pattern[i]
                                       for i in range(DIMS)])
            # Xi with insight: release traces contradicting new organization
            self.episodic = [e for e in self.episodic
                             if dot(e["values"], self.self_model) > -0.2
                             or e["identity_rel"] > 0.6]
            self.insights += 1
            self.tau += math.sqrt(sum((a - b) ** 2 for a, b in zip(self.self_model, old)))
            self.mismatch_history = []

def run(kind, seed):
    random.seed(seed)
    agent = HumanAgent(kind)
    identity_start = agent.identity[:]
    wellbeing, alignments = [], []
    for t in range(STEPS):
        options = []
        for _ in range(3):
            values = [random.gauss(0, 1) for _ in range(DIMS)]
            # environment rewards security early, creativity/freedom later
            env = [0.2, 0.3, 0.0, 1.0] if t < SHIFT else [1.0, 0.2, 0.8, -0.3]
            reward = 0.5 + 0.35 * dot(normalize(values), normalize(env)) + random.gauss(0, 0.15)
            options.append((values, reward))
        values, reward = agent.choose(options)
        wb, al = agent.experience(values, reward, t)
        wellbeing.append(wb)
        alignments.append(al)
    continuity = dot(normalize(identity_start), normalize(agent.identity))
    return {
        "kind": kind,
        "wellbeing": statistics.mean(wellbeing),
        "wellbeing_late": statistics.mean(wellbeing[SHIFT + 200:]),
        "adaptation": statistics.mean(wellbeing[SHIFT:SHIFT + 100]),
        "identity_continuity": continuity,
        "alignment": statistics.mean(alignments),
        "insights": agent.insights,
        "tau": agent.tau,
        "memory": len(agent.episodic),
    }

if __name__ == "__main__":
    for kind in ["omega", "fifo", "rigid"]:
        runs = [run(kind, seed) for seed in range(30)]
        def m(key):
            return statistics.mean(r[key] for r in runs)
        print(f"{kind:6s} wellbeing={m('wellbeing'):.3f} late={m('wellbeing_late'):.3f} "
              f"adapt={m('adaptation'):.3f} continuity={m('identity_continuity'):.3f} "
              f"alignment={m('alignment'):.3f} insights={m('insights'):.1f} "
              f"tau={m('tau'):.2f} memory={m('memory'):.0f}")
