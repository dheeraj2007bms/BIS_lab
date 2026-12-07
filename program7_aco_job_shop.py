import random

print("Name: Pannuru Dheeraj Reddy  USN: 1BF24CS210")
random.seed(17)

# ---------------- Problem definition: pharmaceutical job shop ----------------
MACHINES = ["Mixer", "Granulator", "Dryer", "Compressor", "Coater", "Packer"]
# every medicine (job) is a fixed sequence of operations: (machine, processing time in h)
JOBS = {
    "J1 Paracetamol": [("Mixer", 2), ("Granulator", 3), ("Dryer", 4),
                       ("Compressor", 2), ("Coater", 3), ("Packer", 2)],
    "J2 Ibuprofen":   [("Mixer", 4), ("Dryer", 2), ("Granulator", 3),
                       ("Compressor", 3), ("Packer", 2), ("Coater", 2)],
    "J3 Vitamin-C":   [("Granulator", 5), ("Mixer", 3), ("Compressor", 2),
                       ("Dryer", 3), ("Coater", 4), ("Packer", 3)],
}
JOB_NAMES = list(JOBS)
OPS = [(j, k) for j in range(len(JOB_NAMES)) for k in range(len(JOBS[JOB_NAMES[j]]))]
START = (-1, -1)                       # virtual start node for the pheromone matrix

# ---------------- ACO parameters ----------------
N_ANTS = 10
ITERATIONS = 60
ALPHA = 1          # importance of pheromone
BETA = 2           # importance of heuristic (eta = 1 / processing time)
RHO = 0.1          # evaporation rate
Q = 60             # pheromone deposit constant
TAU0 = 1.0


def proc_time(op):
    j, k = op
    return JOBS[JOB_NAMES[j]][k][1]


def machine_of(op):
    j, k = op
    return JOBS[JOB_NAMES[j]][k][0]


def build_schedule(sequence):
    """Place the operations in the given order, each as early as possible: an operation
    may use an idle gap on its machine if the gap is long enough.
    Returns the makespan C_max and the start/finish time of every operation."""
    job_ready = [0] * len(JOB_NAMES)
    busy = {m: [] for m in MACHINES}             # (start, finish) intervals on each machine
    timetable = []
    for op in sequence:
        j, _ = op
        m, p = machine_of(op), proc_time(op)
        start = job_ready[j]
        for s, f in sorted(busy[m]):             # first gap that fits
            if start + p <= s:
                break
            start = max(start, f)
        busy[m].append((start, start + p))
        job_ready[j] = start + p
        timetable.append((op, m, start, start + p))
    return max(job_ready), timetable


def construct(pheromone):
    """One ant builds a schedule: at each step only the next operation of every job is
    eligible, and one is chosen with p_i = tau_i^alpha eta_i^beta / sum_j tau_j^alpha eta_j^beta."""
    next_op = [0] * len(JOB_NAMES)
    prev, sequence = START, []
    while len(sequence) < len(OPS):
        eligible = [(j, next_op[j]) for j in range(len(JOB_NAMES))
                    if next_op[j] < len(JOBS[JOB_NAMES[j]])]
        weights = [pheromone[(prev, op)] ** ALPHA * (1 / proc_time(op)) ** BETA
                   for op in eligible]
        op = random.choices(eligible, weights)[0]
        sequence.append(op)
        next_op[op[0]] += 1
        prev = op
    return sequence


def worked_example():
    print("Selection probability of the first operations (tau = 1, alpha = 1, beta = 2):")
    print("Operation   Time   eta     weight    probability")
    first = [(j, 0) for j in range(len(JOB_NAMES))]
    w = [(1 / proc_time(op)) ** BETA for op in first]
    for op, wt in zip(first, w):
        print(f"J{op[0] + 1}O1       {proc_time(op):4d}   1/{proc_time(op)}    {wt:.4f}"
              f"    {100 * wt / sum(w):6.2f} %")
    print()


def ant_colony():
    nodes = [START] + OPS
    pheromone = {(a, b): TAU0 for a in nodes for b in OPS if a != b}
    best_seq, best_cmax = None, float("inf")

    for it in range(1, ITERATIONS + 1):
        solutions = []
        for _ in range(N_ANTS):
            seq = construct(pheromone)
            cmax, _ = build_schedule(seq)
            solutions.append((cmax, seq))
            if cmax < best_cmax:
                best_seq, best_cmax = seq, cmax

        for key in pheromone:                                  # evaporation
            pheromone[key] *= (1 - RHO)                        # tau_new = (1 - rho) tau_old
        it_cmax, it_seq = min(solutions)
        for cmax, seq in ((it_cmax, it_seq), (best_cmax, best_seq)):
            prev = START                                       # deposit: delta tau = Q / Cmax
            for op in seq:                                     # (iteration-best and best ant)
                pheromone[(prev, op)] += Q / cmax
                prev = op

        if it <= 3 or it % 10 == 0:
            avg = sum(c for c, _ in solutions) / N_ANTS
            print(f"Iteration {it:2d} | iteration best Cmax = {min(solutions)[0]:2d} h | "
                  f"average = {avg:5.1f} h | best so far = {best_cmax} h")
    return best_seq, best_cmax


if __name__ == "__main__":
    for name, ops in JOBS.items():
        print(f"{name:15s}: " + " -> ".join(f"{m}({t})" for m, t in ops))
    loads = {m: sum(t for ops in JOBS.values() for mm, t in ops if mm == m) for m in MACHINES}
    lower = max(max(loads.values()), max(sum(t for _, t in ops) for ops in JOBS.values()))
    print(f"Lower bound on makespan = {lower} h\n")

    worked_example()
    best_seq, best_cmax = ant_colony()
    _, table = build_schedule(best_seq)

    print("\nBest schedule found:")
    print(f"{'Machine':11s} Operations (job: start-finish h)")
    for m in MACHINES:
        row = sorted((s, f, op) for op, mm, s, f in table if mm == m)
        print(f"{m:11s} " + "  ".join(f"J{op[0] + 1}:{s:2d}-{f:2d}" for s, f, op in row))
    print(f"\nMinimum makespan Cmax = {best_cmax} h")
    print(f"Fitness = 1 / Cmax    = {1 / best_cmax:.4f}")
