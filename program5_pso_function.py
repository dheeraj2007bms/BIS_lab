import numpy as np

print("Name: Pannuru Dheeraj Reddy  USN: 1BF24CS210")
rng = np.random.default_rng(5)


# ---------------- Objective functions ----------------
def sphere(x):
    """f(x, y) = x^2 + y^2   (minimum 0 at (0, 0))."""
    return float(np.sum(x ** 2))


def four_var(x):
    """f(x) = x1^2 + x2^2 + x3^2 + x4^2 - 4 x1 x2 + 2 x2 x3 - 3 x3 x4 + 5 sin(x1 x2)."""
    x1, x2, x3, x4 = x
    return float(x1 ** 2 + x2 ** 2 + x3 ** 2 + x4 ** 2 - 4 * x1 * x2 + 2 * x2 * x3
                 - 3 * x3 * x4 + 5 * np.sin(x1 * x2))


# ---------------- PSO parameters ----------------
N_PARTICLES = 20
ITERATIONS = 100
W = 0.7          # inertia weight
C1 = 1.5         # cognitive coefficient
C2 = 1.5         # social coefficient


def pso(f, dim, low, high, report_every=10):
    x = rng.uniform(low, high, (N_PARTICLES, dim))                 # random positions
    v = rng.uniform(-1, 1, (N_PARTICLES, dim)) * (high - low) * 0.1  # random velocities
    p_best = x.copy()                                               # pbest = current positions
    p_val = np.array([f(p) for p in x])
    g_idx = int(np.argmin(p_val))
    g_best, g_val = p_best[g_idx].copy(), p_val[g_idx]              # gbest = best particle
    v_max = 0.2 * (high - low)

    for it in range(1, ITERATIONS + 1):
        r1 = rng.random((N_PARTICLES, dim))
        r2 = rng.random((N_PARTICLES, dim))
        # v_new = w v_old + c1 r1 (pbest - x) + c2 r2 (gbest - x)
        v = W * v + C1 * r1 * (p_best - x) + C2 * r2 * (g_best - x)
        v = np.clip(v, -v_max, v_max)
        x = np.clip(x + v, low, high)

        vals = np.array([f(p) for p in x])
        better = vals < p_val
        p_best[better], p_val[better] = x[better], vals[better]
        if p_val.min() < g_val:
            g_idx = int(np.argmin(p_val))
            g_best, g_val = p_best[g_idx].copy(), p_val[g_idx]

        if it % report_every == 0:
            print(f"  Iteration {it:3d} | gbest = [" + ", ".join(f"{c:8.4f}" for c in g_best)
                  + f"] | f = {g_val:.6f}")
    return g_best, g_val


if __name__ == "__main__":
    print(f"Particles = {N_PARTICLES}, iterations = {ITERATIONS}, "
          f"w = {W}, c1 = {C1}, c2 = {C2}\n")

    print("Case 1: f(x, y) = x^2 + y^2,  -10 <= x, y <= 10")
    best, val = pso(sphere, 2, -10.0, 10.0, report_every=20)
    print(f"Best position        : [{best[0]:.6f}, {best[1]:.6f}]")
    print(f"Minimum function val : {val:.10f}\n")

    print("Case 2: f(x) = x1^2 + x2^2 + x3^2 + x4^2 - 4x1x2 + 2x2x3 - 3x3x4 + 5 sin(x1x2),"
          "  -5 <= xi <= 5")
    best, val = pso(four_var, 4, -5.0, 5.0, report_every=20)
    print("Best position        : [" + ", ".join(f"{c:.4f}" for c in best) + "]")
    print(f"Minimum function val : {val:.4f}")
