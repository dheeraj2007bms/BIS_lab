import random

print("Name: Pannuru Dheeraj Reddy  USN: 1BF24CS210")
random.seed(10)

# ---------------- Problem definition (0/1 knapsack) ----------------
WEIGHTS = [2, 1, 3, 2, 4, 5, 3, 1]          # kg
VALUES = [12, 10, 20, 15, 25, 30, 18, 8]
CAPACITY = 10                                # kg
N = len(WEIGHTS)                             # chromosome length = number of items

# ---------------- GA parameters ----------------
POP_SIZE = 6
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1                          # probability of flipping each bit
GENERATIONS = 100
TOURNAMENT_SIZE = 2


def total_weight(chrom):
    return sum(w for w, bit in zip(WEIGHTS, chrom) if bit)


def total_value(chrom):
    return sum(v for v, bit in zip(VALUES, chrom) if bit)


def fitness(chrom):
    """Fitness = total value of included items, or 0 if the bag is over capacity."""
    return total_value(chrom) if total_weight(chrom) <= CAPACITY else 0


def create_individual():
    """1 -> item included, 0 -> item not included."""
    return [random.randint(0, 1) for _ in range(N)]


def tournament_selection(population):
    """Pick a few individuals at random; the fittest one becomes a parent."""
    contestants = random.sample(population, TOURNAMENT_SIZE)
    return max(contestants, key=fitness)


def single_point_crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, N - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1[:], p2[:]


def bit_mutation(chrom):
    return [1 - b if random.random() < MUTATION_RATE else b for b in chrom]


def show(chrom):
    return "[" + ", ".join(map(str, chrom)) + "]"


def genetic_algorithm():
    population = [create_individual() for _ in range(POP_SIZE)]
    print("Initial population:")
    for k, ind in enumerate(population, 1):
        status = "OK" if total_weight(ind) <= CAPACITY else "over limit"
        print(f"  {k}: {show(ind)}  weight = {total_weight(ind):2d} kg  "
              f"value = {total_value(ind):3d}  fitness = {fitness(ind):3d}  ({status})")
    print()
    best = max(population, key=fitness)[:]

    for gen in range(1, GENERATIONS + 1):
        new_population = [best[:]]                   # elitism: keep the best bag
        while len(new_population) < POP_SIZE:
            p1 = tournament_selection(population)
            p2 = tournament_selection(population)
            c1, c2 = single_point_crossover(p1, p2)
            new_population += [bit_mutation(c1), bit_mutation(c2)]
        population = new_population[:POP_SIZE]

        current = max(population, key=fitness)
        improved = fitness(current) > fitness(best)
        if improved:
            best = current[:]
        if gen <= 3 or improved or gen % 20 == 0:
            print(f"Gen {gen:3d} | best value = {fitness(best):3d} | "
                  f"weight = {total_weight(best):2d}/{CAPACITY} | {show(best)}")
    return best


if __name__ == "__main__":
    print("Item  Weight  Value")
    for i in range(N):
        print(f"{i + 1:4d}{WEIGHTS[i]:8d}{VALUES[i]:7d}")
    print(f"Knapsack capacity = {CAPACITY} kg\n")

    best = genetic_algorithm()
    chosen = [i + 1 for i, b in enumerate(best) if b]
    print(f"\nBest chromosome : {show(best)}")
    print(f"Items selected  : {chosen}")
    print(f"Total weight    : {total_weight(best)} / {CAPACITY} kg")
    print(f"Total value     : {total_value(best)}")
