"""3D Monte Carlo simulation of water molecules in a lunar cave (fixed version).

Outputs (in <CAVE_LENGTH>m/):
  1. summary   : 3D_<L>m_1stinc_10^<num>_Knu_fixed.csv
                 Counts, total_distances  (one row per molecule)
  2. trace     : 3D_<L>m_1stinc_10^<num>_Knu_fixed_hist.csv
                 particle_id, adsorption_count, adsorption_x
                 (same format as the old making_csv script; adsorption_count starts at 0
                  = the initial site on the hole bottom)
  3. steady    : 3D_<L>m_steady_state_hist_fixed.csv
                 bin_left, bin_right, n_adsorptions
                 (all adsorption sites of all molecules binned in x; proportional to the
                  steady-state distribution under continuous supply, Reviewer 1 comment 1)

Changes from the original scripts:
  - Escape through the hole is decided from the wall that was hit, not by an exact float
    comparison (the original recorded a spurious adsorption at the hole for ~25 % of the
    escaping molecules).
  - total_distances is the total flight path length [m] (the original stored Counts).
  - Independent random stream per molecule.
"""
import numpy as np
import os
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------------- Simulation parameters ----------------
CAVE_LENGTH = 1000          # half length L [m] (cave spans -L .. +L)
NUM_MOLECULES = 10000        # molecules per loop
TOTAL_SIMULATIONS = 100      # loops
CAVE_WIDTH = 100             # D [m]
CAVE_HEIGHT = 60             # h [m]
HOLE_RADIUS = CAVE_WIDTH / 2
MAX_WORKERS = 22

# Initial positions on the hole bottom
#   False: r ~ U(0, D/2)       (same as the original code; denser toward the centre)
#   True : r = (D/2) sqrt(U)   (uniform per unit area of the hole bottom)
UNIFORM_PER_AREA = False

# Trace output (for Figure 2)
#   None          : write every adsorption (same as the old making_csv script; very large
#                   for long caves, ~6e8 rows for L/D = 100 and 1e6 molecules)
#   list of ints  : write only these adsorption_count values, e.g. [0, 1, 2, 3, 87, 435, 870]
TRACE_COUNTS = None

# Steady-state histogram
N_BINS = 40

# ---------------- Geometry / flight ----------------
FLOOR, CEILING, Y_PLUS, Y_MINUS, X_PLUS, X_MINUS = range(6)


def emission_direction(face, phi, psi):
    """Unit velocity for cosine-law emission (same convention as the original code).
    psi: elevation from the wall, sin^2(psi) ~ U(0, 1); phi: azimuth."""
    cp, sp = np.cos(phi), np.sin(phi)
    cs, ss = np.cos(psi), np.sin(psi)
    if face == FLOOR:
        return cp * cs, sp * cs, ss
    if face == CEILING:
        return -cp * cs, -sp * cs, -ss
    if face == Y_PLUS:
        return -cp * cs, -ss, sp * cs
    if face == Y_MINUS:
        return cp * cs, ss, sp * cs
    if face == X_PLUS:
        return -ss, cp * cs, sp * cs
    if face == X_MINUS:
        return ss, -cp * cs, sp * cs
    raise ValueError(face)


def next_wall(x, y, z, vx, vy, vz):
    """Flight time (= distance, |v| = 1) to the next wall and the wall that is hit."""
    def t_to(p, v, lo, hi):
        if v > 0:
            return (hi - p) / v
        if v < 0:
            return (p - lo) / -v
        return np.inf
    tx = t_to(x, vx, -CAVE_LENGTH, CAVE_LENGTH)
    ty = t_to(y, vy, -CAVE_WIDTH / 2, CAVE_WIDTH / 2)
    tz = t_to(z, vz, 0.0, CAVE_HEIGHT)
    t = min(tx, ty, tz)
    if t == tz:
        face = CEILING if vz > 0 else FLOOR
    elif t == ty:
        face = Y_PLUS if vy > 0 else Y_MINUS
    else:
        face = X_PLUS if vx > 0 else X_MINUS
    return t, face


def snap_to_wall(x, y, z, face):
    """Place the molecule exactly on the wall it hit (removes round-off)."""
    if face == FLOOR:
        z = 0.0
    elif face == CEILING:
        z = float(CAVE_HEIGHT)
    elif face == Y_PLUS:
        y = CAVE_WIDTH / 2
    elif face == Y_MINUS:
        y = -CAVE_WIDTH / 2
    elif face == X_PLUS:
        x = float(CAVE_LENGTH)
    elif face == X_MINUS:
        x = -float(CAVE_LENGTH)
    x = min(max(x, -CAVE_LENGTH), CAVE_LENGTH)
    y = min(max(y, -CAVE_WIDTH / 2), CAVE_WIDTH / 2)
    z = min(max(z, 0.0), CAVE_HEIGHT)
    return x, y, z


def simulate_molecule(x, y, rng, trace_set, bin_edges):
    """Follow one molecule released from the hole bottom until it leaves through the hole.

    Returns count (adsorption sites incl. the initial one), total flight distance [m]
    (incl. the final flight up to the ceiling plane), trace [(adsorption_count, x)],
    and the x-histogram of all adsorption sites of this molecule.
    """
    z = 0.0
    face = FLOOR
    n = 0                       # adsorption_count of the current site (0 = initial site)
    total_distance = 0.0
    xs = [x]                    # all adsorption x (for the steady-state histogram)
    trace = []
    if trace_set is None or 0 in trace_set:
        trace.append((0, round(x, 2)))
    while True:
        phi = rng.uniform(0.0, 2.0 * np.pi)
        psi = np.arcsin(np.sqrt(rng.uniform(0.0, 1.0)))
        vx, vy, vz = emission_direction(face, phi, psi)
        t, face = next_wall(x, y, z, vx, vy, vz)
        x, y, z = snap_to_wall(x + vx * t, y + vy * t, z + vz * t, face)
        total_distance += t
        if face == CEILING and x * x + y * y < HOLE_RADIUS ** 2:
            break               # escaped: no adsorption recorded
        n += 1
        xs.append(x)
        if trace_set is None or n in trace_set:
            trace.append((n, round(x, 2)))
    hist = np.histogram(xs, bins=bin_edges)[0]
    return n + 1, total_distance, trace, hist


def run_simulation_process(cond):
    particle_id, x, y, seed, trace_set, bin_edges = cond
    rng = np.random.default_rng(seed)
    count, dist, trace, hist = simulate_molecule(x, y, rng, trace_set, bin_edges)
    return particle_id, count, dist, trace, hist


# ---------------- Main ----------------
if __name__ == "__main__":
    num = int(np.log10(NUM_MOLECULES) + 2)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, f"{CAVE_LENGTH}m")
    os.makedirs(output_dir, exist_ok=True)
    stem = f"3D_{CAVE_LENGTH}m_1stinc_10^{num}_Knu_fixed"
    summary_path = os.path.join(output_dir, f"{stem}.csv")
    trace_path = os.path.join(output_dir, f"{stem}_hist.csv")
    steady_path = os.path.join(output_dir, f"3D_L_{CAVE_LENGTH}m_h_{CAVE_HEIGHT}m.csv")

    trace_set = None if TRACE_COUNTS is None else frozenset(TRACE_COUNTS)
    bin_edges = np.linspace(-CAVE_LENGTH, CAVE_LENGTH, N_BINS + 1)
    steady = np.zeros(N_BINS, dtype=np.int64)

    master = np.random.SeedSequence()          # pass entropy=... to reproduce a run
    print(f"Seed entropy: {master.entropy}")

    # New files are always written from scratch (no appending to old, buggy outputs)
    with open(summary_path, "w", newline="") as fs, open(trace_path, "w", newline="") as ft:
        ws, wt = csv.writer(fs), csv.writer(ft)
        ws.writerow(["particle_id", "Counts", "total_distances"])
        wt.writerow(["particle_id", "adsorption_count", "adsorption_x"])

        for loop in range(TOTAL_SIMULATIONS):
            rng0 = np.random.default_rng(master.spawn(1)[0])
            u = rng0.uniform(0, 1, NUM_MOLECULES)
            r = HOLE_RADIUS * (np.sqrt(u) if UNIFORM_PER_AREA else u)
            angle = rng0.uniform(0, 2 * np.pi, NUM_MOLECULES)
            x0 = r * np.cos(angle)
            y0 = r * np.sin(angle)
            seeds = master.spawn(NUM_MOLECULES)
            offset = loop * NUM_MOLECULES
            conds = [(offset + i, x0[i], y0[i], seeds[i], trace_set, bin_edges)
                     for i in range(NUM_MOLECULES)]

            with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = [ex.submit(run_simulation_process, c) for c in conds]
                for i, fut in enumerate(as_completed(futures)):
                    pid, count, dist, trace, hist = fut.result()
                    ws.writerow([pid, count, round(dist, 2)])
                    wt.writerows([pid, n, xv] for n, xv in trace)
                    steady += hist
                    if (i + 1) % 100 == 0:
                        print(f"  > {i + 1}/{NUM_MOLECULES}", end="\r")
            fs.flush()
            ft.flush()
            with open(steady_path, "w", newline="") as fh:
                wh = csv.writer(fh)
                wh.writerow(["bin_left", "bin_right", "n_adsorptions"])
                wh.writerows(zip(bin_edges[:-1], bin_edges[1:], steady))
            print(f"\nLoop {loop + 1}/{TOTAL_SIMULATIONS} completed: "
                  f"total particles = {(loop + 1) * NUM_MOLECULES}")

    print("Simulation and data saving completed.")
