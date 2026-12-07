import random

print("Name: Pannuru Dheeraj Reddy  USN: 1BF24CS210")
random.seed(7)

# ---------------- Problem definition ----------------
# The forest is a 10 km trail with a lake at the 7 km mark. Each criterion was scored
# (0 to 1) at every 1 km marker; between markers the score is linearly interpolated.
LOWER, UPPER = 0.0, 10.0
WEIGHTS = {"Scenery": 30, "Water": 25, "Safety": 25, "Access": 10, "Shade": 10}
MARKERS = {
    #           0 km  1     2     3     4     5     6     7     8     9     10 km
    "Scenery": [0.55, 0.65, 0.80, 0.84, 0.88, 0.92, 0.95, 1.00, 0.95, 0.90, 0.85],
    "Water":   [0.30, 0.45, 0.70, 0.74, 0.78, 0.84, 0.92, 1.00, 0.90, 0.82, 0.65],
    "Safety":  [0.95, 0.93, 0.90, 0.90, 0.91, 0.93, 0.96, 1.00, 0.88, 0.82, 0.75],
    "Access":  [1.00, 0.82, 0.60, 0.62, 0.66, 0.72, 0.82, 0.90, 0.72, 0.62, 0.45],
    "Shade":   [0.35, 0.60, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.86, 0.80, 0.70],
}


def interpolate(values, x):
    k = min(int(x), 9)
    frac = x - k
    return values[k] + frac * (values[k + 1] - values[k])


def criteria(x):
    return {name: interpolate(vals, x) for name, vals in MARKERS.items()}


def fitness(x):
    """F(x) = w1*S + w2*W + w3*H + w4*A + w5*C   (out of 100)."""
    c = criteria(x)
    return sum(WEIGHTS[k] * c[k] for k in WEIGHTS)


# ---------------- GWO parameters ----------------
N_FRIENDS = 5
MAX_ITER = 30
INITIAL = [2.0, 4.0, 6.0, 8.0, 9.0]      # first campsite chosen by each friend (km)


def rank_leaders(pos):
    order = sorted(range(len(pos)), key=lambda i: fitness(pos[i]), reverse=True)
    return order[0], order[1], order[2]       # alpha, beta, delta


def gwo():
    X = INITIAL[:]
    print("Friend  Location  Scenery  Water  Safety  Access  Shade  F(x)")
    for i, x in enumerate(X, 1):
        c = criteria(x)
        print(f"{i:4d}  {x:6.2f} km  {c['Scenery']:6.2f} {c['Water']:6.2f} {c['Safety']:7.2f}"
              f" {c['Access']:7.2f} {c['Shade']:6.2f} {fitness(x):6.2f}")

    a_i, b_i, d_i = rank_leaders(X)
    alpha, beta, delta = X[a_i], X[b_i], X[d_i]
    print(f"\nalpha = Friend {a_i + 1} ({fitness(alpha):.2f}), beta = Friend {b_i + 1} "
          f"({fitness(beta):.2f}), delta = Friend {d_i + 1} ({fitness(delta):.2f})\n")
    alpha_owner = a_i + 1

    for t in range(MAX_ITER):
        a = 2 * (1 - t / MAX_ITER)                     # a decreases linearly from 2 to 0
        for i in range(N_FRIENDS):
            candidates = []
            for leader in (alpha, beta, delta):
                r1, r2 = random.random(), random.random()
                A = 2 * a * r1 - a
                C = 2 * r2
                D = abs(C * leader - X[i])             # D = |C . X_leader - X|
                candidates.append(leader - A * D)      # X1, X2, X3
            X[i] = min(max(sum(candidates) / 3, LOWER), UPPER)   # X(t+1) = (X1+X2+X3)/3

        # update alpha, beta, delta (keep the best campsites seen so far)
        pool = [(fitness(x), x, i + 1) for i, x in enumerate(X)]
        pool += [(fitness(alpha), alpha, alpha_owner), (fitness(beta), beta, 0),
                 (fitness(delta), delta, 0)]
        pool.sort(reverse=True)
        (fa, alpha, alpha_owner), (fb, beta, _), (fd, delta, _) = pool[0], pool[1], pool[2]

        if t < 5 or (t + 1) % 5 == 0:
            print(f"Iteration {t + 1:2d} | positions: " + ", ".join(f"{x:5.2f}" for x in X)
                  + f" | alpha = {alpha:.3f} km (F = {fa:.2f})")
    return alpha, alpha_owner


if __name__ == "__main__":
    best, owner = gwo()
    c = criteria(best)
    print(f"\nBest campsite (alpha, found by Friend {owner})")
    print(f"Best location : {best:.3f} km along the trail")
    print("Scores        : " + ", ".join(f"{k} {v:.2f}" for k, v in c.items()))
    print(f"Fitness score : {fitness(best):.2f} / 100")
