import math
import numpy as np

print("Name: Pannuru Dheeraj Reddy  USN: 1BF24CS210")
rng = np.random.default_rng(4)

# ---------------- Problem definition ----------------
LATITUDE = 12.97            # Bengaluru (degrees north)
AREA = 1.0                  # panel area A (m^2)
DT = 1.0                    # time step (h)
DAYS = [15 + 30.4 * m for m in range(12)]      # one representative day per month
HOURS = np.arange(6.5, 18.5, 1.0)                # solar time 6:30 ... 17:30
TILT_RANGE = (0.0, 90.0)                         # theta: 0 = flat, 90 = vertical
AZIMUTH_RANGE = (0.0, 360.0)                     # phi: 0 = north, 90 = east, 180 = south


def sun_positions():
    """Sun elevation, sun azimuth and clear-sky irradiance G(t) for every time step."""
    lat = math.radians(LATITUDE)
    out = []
    for n in DAYS:
        decl = math.radians(23.45 * math.sin(math.radians(360 * (284 + n) / 365)))
        for h in HOURS:
            hour_angle = math.radians(15 * (h - 12))
            sin_el = (math.sin(lat) * math.sin(decl)
                      + math.cos(lat) * math.cos(decl) * math.cos(hour_angle))
            if sin_el <= 0.05:
                continue
            el = math.asin(sin_el)
            cos_az = (math.sin(decl) - sin_el * math.sin(lat)) / (math.cos(el) * math.cos(lat))
            az = math.degrees(math.acos(max(-1.0, min(1.0, cos_az))))   # from north
            if hour_angle > 0:
                az = 360 - az                                           # afternoon -> west
            air_mass = 1 / sin_el
            G = 1361 * 0.7 ** (air_mass ** 0.678)                       # W/m^2 (clear sky)
            out.append((el, math.radians(az), G))
    return out


SUN = sun_positions()


def energy(theta, phi):
    """F(theta, phi) = sum_t G(t) * cos(gamma(t, theta, phi)) * A * dt   (kWh per year)."""
    th, ph = math.radians(theta), math.radians(phi)
    total = 0.0
    for el, az, G in SUN:
        cos_gamma = (math.sin(el) * math.cos(th)
                     + math.cos(el) * math.sin(th) * math.cos(az - ph))
        if cos_gamma > 0:
            total += G * cos_gamma * AREA * DT
    return total * 365 / len(DAYS) / 1000


# ---------------- Cuckoo Search parameters ----------------
N_NESTS = 25
PA = 0.25                   # probability that a host bird discovers an alien egg
ALPHA = 0.01                # step-size scale
BETA = 1.5                  # Levy exponent
MAX_ITER = 100
LOW = np.array([TILT_RANGE[0], AZIMUTH_RANGE[0]])
HIGH = np.array([TILT_RANGE[1], AZIMUTH_RANGE[1]])


def levy_flight(size):
    """Levy distributed steps using Mantegna's algorithm."""
    sigma = (math.gamma(1 + BETA) * math.sin(math.pi * BETA / 2)
             / (math.gamma((1 + BETA) / 2) * BETA * 2 ** ((BETA - 1) / 2))) ** (1 / BETA)
    u = rng.normal(0, sigma, size)
    v = rng.normal(0, 1, size)
    return u / np.abs(v) ** (1 / BETA)


def clip(nest):
    nest[0] = np.clip(nest[0], *TILT_RANGE)
    nest[1] = nest[1] % 360
    return nest


def cuckoo_search():
    nests = rng.uniform(LOW, HIGH, (N_NESTS, 2))       # tilt = rand(0, 90), azimuth = rand(0, 360)
    fit = np.array([energy(*n) for n in nests])
    best_i = int(np.argmax(fit))
    best, best_fit = nests[best_i].copy(), fit[best_i]
    print(f"Initial best nest: tilt = {best[0]:6.2f} deg, azimuth = {best[1]:6.2f} deg, "
          f"energy = {best_fit:7.2f} kWh/m2/yr\n")

    for it in range(1, MAX_ITER + 1):
        # a) new solutions by Levy flights around the current nests
        for i in range(N_NESTS):
            step = ALPHA * levy_flight(2) * (nests[i] - best) + ALPHA * levy_flight(2) * (HIGH - LOW)
            new = clip(nests[i] + step)
            f_new = energy(*new)
            j = rng.integers(N_NESTS)                  # b, c) compare with a random nest
            if f_new > fit[j]:
                nests[j], fit[j] = new, f_new

        # d, e) a fraction pa of the worst nests is abandoned and rebuilt
        n_abandon = int(PA * N_NESTS)
        worst = np.argsort(fit)[:n_abandon]
        for w in worst:
            a, b = rng.integers(N_NESTS, size=2)
            nests[w] = clip(nests[w] + rng.random() * (nests[a] - nests[b]))
            fit[w] = energy(*nests[w])

        # f) update the best solution
        i = int(np.argmax(fit))
        if fit[i] > best_fit:
            best, best_fit = nests[i].copy(), fit[i]
        if it % 10 == 0:
            print(f"Iteration {it:3d} | tilt = {best[0]:6.2f} deg | azimuth = {best[1]:6.2f} deg"
                  f" | energy = {best_fit:7.2f} kWh/m2/yr")
    return best, best_fit


if __name__ == "__main__":
    print(f"Location latitude = {LATITUDE} N, panel area = {AREA} m2, "
          f"{N_NESTS} nests, pa = {PA}, alpha = {ALPHA}, beta = {BETA}\n")
    best, best_fit = cuckoo_search()
    flat = energy(0, 180)
    print(f"\nOptimal tilt angle   : {best[0]:.2f} deg")
    print(f"Optimal orientation  : {best[1]:.2f} deg (180 deg = facing south)")
    print(f"Maximum energy       : {best_fit:.2f} kWh per m2 per year")
    print(f"Flat panel energy    : {flat:.2f} kWh per m2 per year")
    print(f"Gain over flat panel : {100 * (best_fit - flat) / flat:.2f} %")
