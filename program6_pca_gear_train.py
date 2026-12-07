import numpy as np

print("Name: Pannuru Dheeraj Reddy  USN: 1BF24CS210")
rng = np.random.default_rng(6)

# ---------------- Problem definition: gear train design ----------------
# x1, x2, x3, x4 = number of teeth on the four gears (integers 12 ... 60)
TARGET = 1 / 6.931
LOW, HIGH = 12, 60


def fitness(x):
    """f(x) = (1/6.931 - (x2 * x3) / (x1 * x4))^2   (to be minimised)."""
    x1, x2, x3, x4 = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    return (TARGET - (x2 * x3) / (x1 * x4)) ** 2


# ---------------- Parallel Cellular Algorithm parameters ----------------
GRID = 10                 # 10 x 10 grid -> 100 cells, each cell holds one gear design
MAX_ITER = 200
MUTATION_RATE = 0.10      # chance of a random tooth change (keeps diversity)
# von Neumann neighbourhood: the cells above, left, right and below (C2, C4, C6, C8)
NEIGHBOURS = [(-1, 0), (0, -1), (0, 1), (1, 0)]


def step(cells, cell_fit):
    """One synchronous (parallel) update: every cell looks at its 4 neighbours in the
    previous state, builds a candidate x_new = x_cur + r (x_nb - x_cur) from each, and keeps
    the best candidate if it is better than itself."""
    best_cells, best_fit = cells.copy(), cell_fit.copy()
    for dy, dx in NEIGHBOURS:
        nb = np.roll(np.roll(cells, dy, axis=0), dx, axis=1)        # neighbour of every cell
        r = rng.random(cells.shape)
        cand = np.rint(cells + r * (nb - cells))
        mutate = rng.random(cells.shape) < MUTATION_RATE
        cand[mutate] = rng.integers(LOW, HIGH + 1, mutate.sum())
        cand = np.clip(cand, LOW, HIGH)
        cand_fit = fitness(cand)
        better = cand_fit < best_fit
        best_cells[better] = cand[better]
        best_fit[better] = cand_fit[better]
    return best_cells, best_fit


def worked_example():
    print("Worked example: cell C5 and its neighbours (r = 0.5)")
    c5 = np.array([20, 30, 40, 50], float)
    nbs = {"C2": [30, 40, 50, 60], "C4": [25, 35, 45, 55],
           "C6": [40, 30, 20, 50], "C8": [15, 25, 35, 45]}
    print(f"  C5 = {c5.astype(int).tolist()}  f = {fitness(c5):.3e}")
    for name, nb in nbs.items():
        cand = c5 + 0.5 * (np.array(nb) - c5)
        print(f"  using {name}: candidate = {cand.tolist()}  f = {fitness(cand):.3e}")
    print()


def parallel_cellular():
    cells = rng.integers(LOW, HIGH + 1, (GRID, GRID, 4)).astype(float)
    cell_fit = fitness(cells)
    g = np.unravel_index(np.argmin(cell_fit), cell_fit.shape)
    best, best_fit = cells[g].copy(), cell_fit[g]
    print(f"Initial best: {best.astype(int).tolist()}  f = {best_fit:.4e}")

    for it in range(1, MAX_ITER + 1):
        cells, cell_fit = step(cells, cell_fit)
        g = np.unravel_index(np.argmin(cell_fit), cell_fit.shape)
        if cell_fit[g] < best_fit:
            best, best_fit = cells[g].copy(), cell_fit[g]
        if it % 25 == 0:
            print(f"Iteration {it:3d} | best gears = {best.astype(int).tolist()} | "
                  f"f = {best_fit:.4e} | mean f of grid = {cell_fit.mean():.4e}")
    return best.astype(int), best_fit


if __name__ == "__main__":
    worked_example()
    best, best_fit = parallel_cellular()
    x1, x2, x3, x4 = best
    print(f"\nBest gear configuration [x1, x2, x3, x4] : {best.tolist()}")
    print(f"Minimum fitness value                     : {best_fit:.4e}")
    print(f"Actual gear ratio (x2 x3)/(x1 x4)         : {x2 * x3 / (x1 * x4):.6f}")
    print(f"Target gear ratio 1/6.931                 : {TARGET:.6f}")
