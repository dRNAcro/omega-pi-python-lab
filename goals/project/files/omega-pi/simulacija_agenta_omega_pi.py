"""Ω-Π agent simulation: memory m, forgetting Xi, insight Upsilon.

Environment: binary prediction from 6 features. The true rule changes
twice (concept drift). Agent keeps weighted memory traces of past
examples, predicts by weighted vote, consolidates surprising examples,
forgets by policy, and restructures (insight) when recent error is high
and free potential is sufficient.

Policies compared:
  rigid   - never forgets, never restructures
  random  - random forgetting, no insight
  omega   - utility-based Xi + Upsilon restructuring
"""
import math
import random
import statistics

random.seed(42)

N_FEATURES = 6
CAPACITY = 60
STEPS = 900
RULES = [
    [1.2, -0.8, 0.5, 0.0, 0.0, 0.0],    # rule A: features 0,1,2 matter
    [0.0, 0.0, 0.0, 1.1, -0.9, 0.6],   # rule B: features 3,4,5 matter
    [-1.0, 0.7, 0.0, 0.8, 0.0, -0.5],  # rule C: mixed
]
SHIFT_AT = [300, 600]

def true_label(x, rule):
    s = sum(w * v for w, v in zip(rule, x))
    p = 1 / (1 + math.exp(-2.5 * s))
    return 1 if random.random() < p else 0

class Agent:
    def __init__(self, policy):
        self.policy = policy
        self.memory = []          # dicts: x, y, weight, utility, age
        self.attention = [1.0] * N_FEATURES  # representation; insight changes it
        self.insights = 0
        self.tau = 0.0
        self.recent_errors = []
        self.buffer = []  # recent (x,y) for validating insight
        self.identity = 1.0       # preserved if restructuring keeps core traces

    def predict(self, x):
        if not self.memory:
            return random.randint(0, 1)
        score = 0.0
        for tr in self.memory:
            dist = sum(self.attention[i] * (x[i] - tr["x"][i]) ** 2 for i in range(N_FEATURES))
            w = tr["weight"] * math.exp(-dist)
            score += w if tr["y"] == 1 else -w
        return 1 if score >= 0 else 0

    def sector_weights(self):
        # linear weights: memory = sum trace weights, free = unused capacity
        mem = sum(tr["weight"] for tr in self.memory)
        free = max(0.0, CAPACITY - len(self.memory)) + 5.0
        active = 10.0
        total = active + mem + free
        return {
            "omega": math.log(active / total * 3),
            "m": math.log(mem / total * 3) if mem > 0 else float("-inf"),
            "pi_f": math.log(free / total * 3),
            "mem_lin": mem, "free_lin": free,
        }

    def consolidate(self, x, y, surprise):
        self.memory.append({"x": x, "y": y, "weight": 0.5 + surprise,
                            "utility": surprise, "age": 0})
        self.tau += 0.05 + 0.1 * surprise

    def forget(self):
        if self.policy == "rigid":
            # still must respect hard capacity: drop oldest silently (costly)
            while len(self.memory) > CAPACITY:
                self.memory.pop(0)
            return
        while len(self.memory) > CAPACITY:
            if self.policy == "random":
                self.memory.pop(random.randrange(len(self.memory)))
            elif self.policy == "omega2":
                # Xi v2: utility per age; old low-utility traces released first
                idx = min(range(len(self.memory)),
                          key=lambda i: self.memory[i]["utility"] / (1 + 0.01 * self.memory[i]["age"]))
                self.memory.pop(idx)
            else:  # omega: Xi releases lowest utility, protects identity core
                idx = min(range(len(self.memory)),
                          key=lambda i: self.memory[i]["utility"] - 0.001 * self.memory[i]["age"])
                self.memory.pop(idx)
            self.tau += 0.03

    def maybe_insight(self):
        if self.policy not in ("omega", "omega2") or len(self.recent_errors) < 40:
            return
        err = statistics.mean(self.recent_errors[-40:])
        free = self.sector_weights()["free_lin"]
        if err > 0.38 and free > 3:
            # Upsilon: re-estimate feature relevance from memory,
            # release traces that contradict the new representation.
            relevance = []
            for i in range(N_FEATURES):
                ones = [tr["x"][i] for tr in self.memory if tr["y"] == 1]
                zeros = [tr["x"][i] for tr in self.memory if tr["y"] == 0]
                if ones and zeros:
                    relevance.append(abs(statistics.mean(ones) - statistics.mean(zeros)))
                else:
                    relevance.append(0.0)
            mx = max(relevance) or 1.0
            old_attention = self.attention[:]
            target = [0.2 + 2.0 * r / mx for r in relevance]
            if self.policy == "omega2":
                # Upsilon v2: validate on recent buffer; accept only if upsilon > 0
                candidate = [0.5 * a + 0.5 * b for a, b in zip(old_attention, target)]
                def buffer_acc(att):
                    saved = self.attention
                    self.attention = att
                    ok = sum(1 for bx, by in self.buffer if self.predict(bx) == by)
                    self.attention = saved
                    return ok / max(1, len(self.buffer))
                if buffer_acc(candidate) < buffer_acc(old_attention):
                    self.recent_errors = self.recent_errors[-20:]
                    return
                self.attention = candidate
                self.memory.sort(key=lambda tr: tr["utility"] / (1 + 0.01 * tr["age"]))
                drop = len(self.memory) // 8
            else:
                self.attention = target
                self.memory.sort(key=lambda tr: tr["utility"])
                drop = len(self.memory) // 4
            self.memory = self.memory[drop:]
            # upsilon: error drop proxy + attention shift magnitude
            shift = math.sqrt(sum((a - b) ** 2 for a, b in zip(self.attention, old_attention)))
            self.insights += 1
            self.tau += shift
            self.recent_errors = []
        self.buffer = []  # recent (x,y) for validating insight

    def step(self, x, y):
        self.buffer.append((x, y))
        self.buffer = self.buffer[-60:]
        pred = self.predict(x)
        error = 0 if pred == y else 1
        self.recent_errors.append(error)
        # update utilities: traces agreeing with outcome gain utility
        for tr in self.memory:
            tr["age"] += 1
            tr["utility"] = 0.98 * tr["utility"] + (0.05 if tr["y"] == y else -0.02)
        surprise = 1.0 if error else 0.15
        if error or random.random() < 0.25:
            self.consolidate(x, y, surprise)
        self.forget()
        self.maybe_insight()
        return error

def run(policy, seed):
    random.seed(seed)
    agent = Agent(policy)
    errors = []
    snapshots = []
    for t in range(STEPS):
        rule = RULES[0] if t < SHIFT_AT[0] else RULES[1] if t < SHIFT_AT[1] else RULES[2]
        x = [random.choice([-1.0, 1.0]) for _ in range(N_FEATURES)]
        y = true_label(x, rule)
        errors.append(agent.step(x, y))
        if t % 100 == 99:
            sw = agent.sector_weights()
            snapshots.append((t + 1, 1 - statistics.mean(errors[-100:]),
                              sw["m"], sw["pi_f"], agent.tau, agent.insights))
    # accuracy in last 100 steps of each regime + recovery after shifts
    def acc(a, b):
        return 1 - statistics.mean(errors[a:b])
    return {
        "policy": policy,
        "acc_A": acc(200, 300), "acc_B": acc(500, 600), "acc_C": acc(800, 900),
        "recover_B": acc(300, 400), "recover_C": acc(600, 700),
        "overall": acc(0, STEPS),
        "insights": agent.insights, "tau": agent.tau,
        "final_m": agent.sector_weights()["m"],
        "final_pi_f": agent.sector_weights()["pi_f"],
        "snapshots": snapshots,
    }

if __name__ == "__main__":
    for policy in ["rigid", "random", "omega", "omega2"]:
        runs = [run(policy, seed) for seed in range(20)]
        def mean(key):
            return statistics.mean(r[key] for r in runs)
        print(f"{policy:7s} overall={mean('overall'):.3f} "
              f"A={mean('acc_A'):.3f} B={mean('acc_B'):.3f} C={mean('acc_C'):.3f} "
              f"recoverB={mean('recover_B'):.3f} recoverC={mean('recover_C'):.3f} "
              f"insights={mean('insights'):.1f} tau={mean('tau'):.1f} "
              f"m={mean('final_m'):.2f} Pi_f={mean('final_pi_f'):.2f}")
    print("\nomega agent trajectory (seed 42): step acc m Pi_f tau insights")
    for row in run("omega", 42)["snapshots"]:
        print(row[0], f"{row[1]:.2f}", f"{row[2]:.2f}", f"{row[3]:.2f}", f"{row[4]:.1f}", row[5])
