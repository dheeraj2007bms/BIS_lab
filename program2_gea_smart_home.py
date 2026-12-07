import random

print("Name: Pannuru Dheeraj Reddy  USN: 1BF24CS210")
random.seed(21)

# ---------------- Problem definition ----------------
SLOTS = ["6-7", "7-8", "8-9", "9-10", "10-11", "11-12", "12-1", "1-2"]   # 6 AM to 2 PM
T = len(SLOTS)
TARIFF = [4.5, 5.0, 7.5, 8.5, 9.0, 8.0, 6.0, 5.5]     # Rs per kWh (time-of-day price P_t)

APPLIANCES = ["AC", "Heater", "Washer", "Lights"]
RATING = {"AC": 1.5, "Heater": 2.0, "Washer": 0.5, "Lights": 0.3}       # kW
# user comfort / appliance requirements
ALLOWED = {"AC": range(4, 8), "Heater": range(0, 3),
           "Washer": range(0, 8), "Lights": range(0, 3)}               # allowed slots
HOURS_NEEDED = {"AC": 2, "Heater": 1, "Washer": 2, "Lights": 2}
LOAD_LIMIT = 2.5                                                        # kW
LAMBDA = 25                                                             # weight of comfort penalty

# ---------------- GEA parameters ----------------
POP_SIZE = 40
N_GENES = len(APPLIANCES) * T                    # 4 appliances x 8 slots = 32 genes
CROSSOVER_RATE = 0.85
MUTATION_RATE = 0.03
GENERATIONS = 80


def random_chromosome():
    """Each gene = ON/OFF state of one appliance in one time slot."""
    return [random.randint(0, 1) for _ in range(N_GENES)]


def gene_expression(chrom):
    """Translate the genotype into the actual appliance operating schedule.
    A gene in a slot that is not allowed for that appliance is not expressed (stays OFF)."""
    schedule = {}
    for a_idx, app in enumerate(APPLIANCES):
        genes = chrom[a_idx * T:(a_idx + 1) * T]
        schedule[app] = [g if t in ALLOWED[app] else 0 for t, g in enumerate(genes)]
    return schedule


def load_profile(schedule):
    return [sum(RATING[a] * schedule[a][t] for a in APPLIANCES) for t in range(T)]


def energy_cost(schedule):
    """C = sum_t P_t * E_t"""
    return sum(p * e for p, e in zip(TARIFF, load_profile(schedule)))


def comfort_penalty(schedule):
    shortfall = sum(abs(sum(schedule[a]) - HOURS_NEEDED[a]) for a in APPLIANCES)
    overload = sum(1 for e in load_profile(schedule) if e > LOAD_LIMIT)
    return shortfall + overload


def objective(chrom):
    """F = C + lambda * P_comfort"""
    s = gene_expression(chrom)
    return energy_cost(s) + LAMBDA * comfort_penalty(s)


def fitness(chrom):
    return 1 / (1 + objective(chrom))


def roulette_wheel(population, fits):
    r = random.uniform(0, sum(fits))
    acc = 0.0
    for chrom, f in zip(population, fits):
        acc += f
        if acc >= r:
            return chrom
    return population[-1]


def crossover(a, b):
    if random.random() < CROSSOVER_RATE:
        cut = random.randint(1, N_GENES - 1)
        return a[:cut] + b[cut:], b[:cut] + a[cut:]
    return a[:], b[:]


def mutation(chrom):
    return [1 - g if random.random() < MUTATION_RATE else g for g in chrom]


def bits(lst):
    return "".join(map(str, lst))


def run_gea():
    population = [random_chromosome() for _ in range(POP_SIZE)]

    # selection probabilities of the first few chromosomes (as in the worked example)
    fits = [fitness(c) for c in population]
    print("Sample chromosomes of generation 0:")
    print("Chrom  AC       Heater   Washer   Lights    Fitness   Prob")
    for k in range(4):
        g = population[k]
        print(f"S{k + 1:<5d}" + " ".join(bits(g[i * T:(i + 1) * T]) for i in range(4))
              + f"  {fits[k]:.5f}  {100 * fits[k] / sum(fits[:4]):5.1f}%")
    print()

    best = max(population, key=fitness)[:]
    for gen in range(1, GENERATIONS + 1):
        fits = [fitness(c) for c in population]
        children = [best[:]]
        while len(children) < POP_SIZE:
            c1, c2 = crossover(roulette_wheel(population, fits), roulette_wheel(population, fits))
            children += [mutation(c1), mutation(c2)]
        population = children[:POP_SIZE]
        cand = max(population, key=fitness)
        if fitness(cand) > fitness(best):
            best = cand[:]
        if gen % 10 == 0:
            s = gene_expression(best)
            print(f"Generation {gen:2d} | Cost = Rs {energy_cost(s):6.2f} | "
                  f"Penalty = {comfort_penalty(s)} | Fitness = {fitness(best):.6f}")
    return best


if __name__ == "__main__":
    best = run_gea()
    sched = gene_expression(best)
    load = load_profile(sched)

    print("\nOptimal schedule (1 = ON, 0 = OFF, slots 6 AM - 2 PM):")
    for a in APPLIANCES:
        print(f"  {a:7s}: {bits(sched[a])}")

    print(f"\n{'Slot':7s}{'Rs/kWh':>7s}" + "".join(f"{a:>8s}" for a in APPLIANCES)
          + f"{'Load kW':>9s}{'Cost Rs':>9s}")
    for t in range(T):
        print(f"{SLOTS[t]:7s}{TARIFF[t]:7.1f}" + "".join(f"{sched[a][t]:8d}" for a in APPLIANCES)
              + f"{load[t]:9.1f}{TARIFF[t] * load[t]:9.2f}")

    print(f"\nEnergy cost : Rs {energy_cost(sched):.2f}")
    print(f"Penalty     : {comfort_penalty(sched)}")
    print(f"Fitness     : {fitness(best):.6f}")
