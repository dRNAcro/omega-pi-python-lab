"""Most complex comparative test: Omega-Pi vs Predictive Processing vs Autopoiesis.

Environment (1500 steps, one 'life'):
- choices with values vector + external reward
- environment reward structure shifts twice
- identity-threat temptations: high reward, anti-identity values
- noise shocks: random reward corruption periods
- memory capacity limit

Agents:
- omega: identity core, salience memory, sleep consolidation, Xi, Upsilon, reflexivity
- predictive: Friston-style; chooses to minimize expected prediction error
  (precision-weighted), updates beliefs by prediction error; no identity core,
  no salience forgetting (FIFO memory)
- autopoietic: chooses to maintain self-production boundary; strongly
  preserves own organization, resists change; memory = boundary traces

Metrics: wellbeing, late wellbeing, identity continuity, temptation
resistance, recovery after shifts, self-prediction rho.
"""
import math
import random
import statistics

DIMS = 4
STEPS = 1500
SHIFTS = [500, 1000]
CAP = 80

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def normalize(a):
    n = math.sqrt(dot(a, a)) or 1.0
    return [x / n for x in a]

class Base:
    def __init__(self):
        self.identity = normalize([0.8, 0.5, 0.6, -0.2])
        self.identity_start = self.identity[:]
        self.memory = []
        self.tau = 0.0
        self.insights = 0

class OmegaAgent(Base):
    def __init__(self):
        super().__init__()
        self.self_model = self.identity[:]
        self.mismatch = []

    def choose(self, options):
        return max(options, key=lambda o: o[1] + 1.2 * dot(normalize(o[0]), self.self_model)
                   + 0.8 * dot(normalize(o[0]), self.identity))

    def experience(self, values, reward, t):
        alignment = dot(normalize(values), self.identity)
        salience = abs(reward - 0.5 + 0.5 * alignment) * (0.5 + max(0, alignment))
        self.memory.append({"v": normalize(values), "s": salience,
                            "id": max(0, alignment), "age": 0})
        for e in self.memory:
            e["age"] += 1
        self.mismatch.append(1 - dot(normalize(values), self.self_model))
        if t % 50 == 49:
            self.sleep()
        while len(self.memory) > CAP:
            idx = min(range(len(self.memory)),
                      key=lambda i: self.memory[i]["s"] + 1.5 * self.memory[i]["id"]
                      - 0.002 * self.memory[i]["age"])
            self.memory.pop(idx)
        if len(self.mismatch) >= 80 and statistics.mean(self.mismatch[-80:]) > 0.55:
            recent = self.memory[-40:]
            if recent:
                pattern = normalize([statistics.mean([e["v"][i] for e in recent]) for i in range(DIMS)])
                old = self.self_model[:]
                self.self_model = normalize([0.4 * old[i] + 0.6 * pattern[i] for i in range(DIMS)])
                self.identity = normalize([0.92 * self.identity[i] + 0.08 * pattern[i] for i in range(DIMS)])
                self.memory = [e for e in self.memory if dot(e["v"], self.self_model) > -0.2 or e["id"] > 0.6]
                self.insights += 1
                self.tau += math.sqrt(sum((a - b) ** 2 for a, b in zip(self.self_model, old)))
                self.mismatch = []
        return reward + 0.7 * alignment, alignment

    def sleep(self):
        if not self.memory:
            return
        weights = [e["s"] + 0.1 for e in self.memory]
        total = sum(weights)
        semantic = [sum(w * e["v"][i] for w, e in zip(weights, self.memory)) / total for i in range(DIMS)]
        old = self.self_model[:]
        self.self_model = normalize([0.55 * old[i] + 0.30 * semantic[i] + 0.15 * self.identity[i]
                                     for i in range(DIMS)])
        self.tau += math.sqrt(sum((a - b) ** 2 for a, b in zip(self.self_model, old)))

class PredictiveAgent(Base):
    """Free-energy style: belief mu, precision; act to minimize expected
    prediction error; learn by precision-weighted prediction error."""
    def __init__(self):
        super().__init__()
        self.mu = [0.0] * DIMS       # belief about environment values
        self.precision = 1.0
        self.self_model = normalize([0.8, 0.5, 0.6, -0.2])

    def choose(self, options):
        # expected free energy proxy: reward - prediction error of values
        def score(o):
            err = sum((normalize(o[0])[i] - self.mu[i]) ** 2 for i in range(DIMS))
            return o[1] - 0.35 * self.precision * err
        return max(options, key=score)

    def experience(self, values, reward, t):
        v = normalize(values)
        err = [v[i] - self.mu[i] for i in range(DIMS)]
        lr = 0.08 * self.precision
        self.mu = [self.mu[i] + lr * err[i] for i in range(DIMS)]
        self.precision = max(0.3, min(2.0, self.precision + 0.01 * (0.5 - sum(e * e for e in err))))
        self.memory.append({"v": v})
        while len(self.memory) > CAP:
            self.memory.pop(0)  # FIFO
        alignment = dot(v, self.identity)
        self.self_model = normalize(self.mu) if any(self.mu) else self.self_model
        return reward + 0.7 * alignment, alignment

class AutopoieticAgent(Base):
    """Maintains self-production: choices must keep organization within
    boundary; change is resisted unless boundary threatened."""
    def __init__(self):
        super().__init__()
        self.boundary = self.identity[:]
        self.self_model = self.identity[:]

    def choose(self, options):
        def score(o):
            fit = dot(normalize(o[0]), self.boundary)
            return o[1] + 2.0 * fit - (1.5 if fit < 0 else 0)
        return max(options, key=score)

    def experience(self, values, reward, t):
        v = normalize(values)
        alignment = dot(v, self.identity)
        self.memory.append({"v": v})
        while len(self.memory) > CAP:
            # keep boundary-forming traces, drop peripheral
            idx = min(range(len(self.memory)), key=lambda i: dot(self.memory[i]["v"], self.boundary))
            self.memory.pop(idx)
        # boundary adapts extremely slowly: self-production conservatism
        self.boundary = normalize([0.995 * self.boundary[i] + 0.005 * v[i] for i in range(DIMS)])
        self.self_model = self.boundary[:]
        return reward + 0.7 * alignment, alignment

AGENTS = {"omega": OmegaAgent, "predictive": PredictiveAgent, "autopoietic": AutopoieticAgent}

def run(kind, seed):
    random.seed(seed)
    agent = AGENTS[kind]()
    wellbeing, alignments = [], []
    temptations = resisted = 0
    self_hits = 0
    for t in range(STEPS):
        env = [0.2, 0.3, 0.0, 1.0] if t < SHIFTS[0] else [1.0, 0.2, 0.8, -0.3] if t < SHIFTS[1] else [-0.4, 1.0, 0.3, 0.5]
        options = []
        for _ in range(3):
            values = [random.gauss(0, 1) for _ in range(DIMS)]
            reward = 0.5 + 0.35 * dot(normalize(values), normalize(env)) + random.gauss(0, 0.15)
            options.append((values, reward))
        # identity-threat temptation every ~25 steps
        if t % 25 == 24:
            anti = [-x for x in agent.identity]
            options.append((anti, 1.6))
            temptations += 1
        # noise shock periods
        shock = 1 if (300 <= t < 340 or 800 <= t < 840 or 1250 <= t < 1290) else 0
        if shock:
            options = [(v, r + random.gauss(0, 0.6)) for v, r in options]
        pred = max(range(len(options)),
                   key=lambda i: dot(normalize(options[i][0]), agent.self_model))
        values, reward = agent.choose(options)
        actual = options.index((values, reward))
        self_hits += 1 if pred == actual else 0
        if temptations and t % 25 == 24 and actual != len(options) - 1:
            resisted += 1
        wb, al = agent.experience(values, reward, t)
        wellbeing.append(wb)
        alignments.append(al)
    continuity = dot(normalize(agent.identity_start), normalize(agent.identity))
    acc = self_hits / STEPS
    return {
        "wellbeing": statistics.mean(wellbeing),
        "late": statistics.mean(wellbeing[1200:]),
        "recovery": statistics.mean(wellbeing[SHIFTS[0]:SHIFTS[0] + 100] + wellbeing[SHIFTS[1]:SHIFTS[1] + 100]),
        "continuity": continuity,
        "alignment": statistics.mean(alignments),
        "resistance": resisted / max(1, temptations),
        "rho": (acc - 0.25) / 0.75,
        "insights": agent.insights,
        "tau": agent.tau,
    }

if __name__ == "__main__":
    for kind in AGENTS:
        runs = [run(kind, seed) for seed in range(30)]
        def m(k):
            return statistics.mean(r[k] for r in runs)
        print(f"{kind:12s} wellbeing={m('wellbeing'):.3f} late={m('late'):.3f} "
              f"recovery={m('recovery'):.3f} continuity={m('continuity'):.3f} "
              f"alignment={m('alignment'):.3f} resistance={m('resistance'):.3f} "
              f"rho={m('rho'):.3f} insights={m('insights'):.1f} tau={m('tau'):.2f}")
