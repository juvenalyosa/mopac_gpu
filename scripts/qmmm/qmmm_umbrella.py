#!/usr/bin/env python3
"""Umbrella sampling of a QM/MM reaction on the two coordinates of a qmmm_scan.py grid, with OpenMM + MOPAC/MOZYME.

    # 1. the map, with the positions of the whole system at every window
    python qmmm_scan.py 2PTC.pdb --libmopac build/libmopac.so ... --scan2 ... --release --save-states
    # 2. the windows: the grid points within --band of the lowest path into the product's basin
    python qmmm_umbrella.py plan . --product 1.7,0
    # 3. QM/MM dynamics in each window; several workers share one GPU, and a stopped run goes on where it was
    python qmmm_umbrella.py run . --libmopac build/libmopac.so --worker 0 --workers 4 &
    python qmmm_umbrella.py run . --libmopac build/libmopac.so --worker 1 --workers 4 &  ...
    # 4. the free energy
    python umbrella_fes.py .

plan reads scan.csv and scan_states.npz in the scan's directory.  The product's basin is where the minimizations
without the scan restraints (--release) ended with the first coordinate beyond the first number of --product and the
second beyond the second, both counted in the direction of the scan (for trypsin-BPTI: OG...C below 1.7 A, the proton
on His57).  The path is the one through neighbouring grid points whose highest energy is lowest, from the first point
to any point whose release reached that basin, and on from there to the grid point of the lowest of those releases
(the product), so that the windows also cover the floor of the basin (with no such basin, to the lowest point of the
last row beyond the second number).  The windows are the points within --band grid steps of that path in both
coordinates, also outside the scan's grid (centres continued with its steps, starting structure from the nearest point
of the grid), and --free trajectories without restraints from the lowest structure in the product's basin.  Writes
umbrella_windows.json.

run builds the scan's system again (the same options; a digest of the built positions checks that it is the same
system), now with the bonds to hydrogen constrained outside the QM region and rigid water as in run_qmmm_md.py, adds
the QM/MM force and harmonic restraints on the two coordinates (--k1, --k2, kJ/mol/A^2), and runs Langevin dynamics
(--dt, --temperature, friction 1/ps) in its share of the windows not finished yet (every --workers-th of them): from
the scan's structure, --equil-ps and then --prod-ps, every atom moving.  Every --every steps it records the two
coordinates, the distances the scan watched, those of --watch and, for a second coordinate D-H-A, D-H and H-A (by
them umbrella_fes.py tells whether H is still bonded to D or A), and every ps it writes them, with the positions and
velocities, to umbrella/<window>.npz; a window already there goes on from its last ps (with a new random seed and the
distances it recorded before), a finished one is skipped.  An SCF that does not converge is started afresh at the
current structure and the steps are run again from there.
"""

import argparse
import csv
import heapq
import json
import os
import sys
import time
import zlib

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openmm_mopac import add_qmmm  # noqa: E402
from qmmm_scan import build, coordinate, digest, platform, qm_atoms, restraint  # noqa: E402
from run_qmmm_md import find_atom  # noqa: E402


def read_scan(d):
    """the rows of <d>/scan.csv, numbers as floats"""
    with open(os.path.join(d, "scan.csv")) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in r:
            if k != "window":
                r[k] = float(r[k])
    return rows


def scan_meta(d):
    """the options of the scan (qmmm_scan.py --save-states) and what it built"""
    with np.load(os.path.join(d, "scan_states.npz")) as z:
        return json.loads(str(z["_meta"]))


def lowest_path(g, start, goal):
    """the path through neighbouring grid points (diagonals too) whose highest energy is lowest"""
    best, prev, pq = {start: g[start]["e"]}, {}, [(g[start]["e"], start)]
    while pq:
        h, p = heapq.heappop(pq)
        if h > best[p]:
            continue
        for q in ((p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b):
            if q in g and max(h, g[q]["e"]) < best.get(q, np.inf):
                best[q], prev[q] = max(h, g[q]["e"]), p
                heapq.heappush(pq, (best[q], q))
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return path[::-1]


def plan(a):
    rows, sa = read_scan(a.dir), scan_meta(a.dir)["args"]
    if not sa.get("scan2"):
        raise SystemExit("plan needs a grid scan (--scan2)")
    g = {tuple(int(v) for v in r["window"][1:].split("_")): r for r in rows if r["window"].startswith("g")}
    last, m = max(i for i, _ in g), max(j for _, j in g)
    d0, e0 = g[0, 0]["target"], g[0, 0]["target2"]
    s1 = float(np.sign(sa["to"] - d0)) * sa["step"]
    s2 = float(np.sign(sa["to2"] - e0)) * sa["step2"]
    p1, p2 = (float(v) for v in a.product.split(","))

    def beyond(r):
        return (r["d"] - p1) * s1 > 0 and (r["d2"] - p2) * s2 > 0

    basin = {r["window"][2:]: r for r in rows if r["window"].startswith("r_") and r["conv"] and beyond(r)}
    if basin:
        goals = [k for k, r in g.items() if r["window"] in basin]
        product = "r_" + min(basin.items(), key=lambda kv: kv[1]["e"])[0]
    else:
        goals = [min((k for k in g if k[0] == last and (g[k]["d2"] - p2) * s2 > 0), key=lambda k: g[k]["e"])]
        product = None
    path = min((lowest_path(g, (0, 0), k) for k in goals), key=lambda pa: max(g[q]["e"] for q in pa))
    if product:
        # on to the grid point of the product itself: the path reaches the basin at its edge, and windows that stop
        # there leave the basin's floor to the tails of the last ones (the first run of trypsin-BPTI)
        pk = tuple(int(v) for v in product[3:].split("_"))
        if pk not in path:
            path = path + lowest_path(g, path[-1], pk)[1:]
    e_top = max(g[p]["e"] for p in path)
    if a.local:
        # only the end of the path, from its first point within --local kcal/mol of its highest
        path = path[next(n for n, p in enumerate(path) if g[p]["e"] >= e_top - 4.184 * a.local):]
    cells = sorted({(i + di, j + dj) for i, j in path for di in range(-a.band, a.band + 1)
                    for dj in range(-a.band, a.band + 1)})
    windows = [dict(name=f"u{i}_{j}", i=i, j=j, c1=d0 + s1 * i, c2=e0 + s2 * j, k1=a.k1, k2=a.k2,
                    start=g[min(max(i, 0), last), min(max(j, 0), m)]["window"]) for i, j in cells]
    # the trajectories without restraints first: the cheapest look at whether the product stays
    windows = [dict(name=f"free{n + 1}", i=None, j=None, c1=None, c2=None, k1=0.0, k2=0.0, start=product)
               for n in range(a.free if product else 0)] + windows
    # where the scan's product lies (the release in its basin, or the end of the path): umbrella_fes.py goes down
    # the free energy from there
    pr = next(r for r in rows if r["window"] == product) if product else g[path[-1]]
    out = dict(product=a.product, step1=s1, step2=s2, origin=[d0, e0], path=[g[p]["window"] for p in path],
               product_window=product, product_xi=[pr["d"], pr["d2"]], band=a.band, local=a.local,
               scan2=sa["scan2"], windows=windows)
    with open(os.path.join(a.dir, "umbrella_windows.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    outside = sum(1 for i, j in cells if not (0 <= i <= last and 0 <= j <= m))
    print(f"path: {' '.join(out['path'])} (highest {(e_top - g[0, 0]['e']) / 4.184:.1f} kcal/mol above its first "
          f"point); product: {product or 'no basin, the path ends at ' + out['path'][-1]}")
    print(f"{len(cells)} windows within {a.band} grid step(s) of "
          + (f"the last {len(path)} points of the path (within {a.local} kcal/mol of its highest)" if a.local
             else "the path") + f" ({outside} outside the scan's grid), {len(windows) - len(cells)} without restraints")


def mic(d, box):
    """minimum-image vector of d (nm) in OpenMM's reduced triclinic box (rows a, b, c)"""
    d = d - box[2] * np.round(d[2] / box[2][2])
    d = d - box[1] * np.round(d[1] / box[1][1])
    return d - box[0] * np.round(d[0] / box[0][0])


def run(a):
    with open(os.path.join(a.dir, "umbrella_windows.json")) as fh:
        windows = json.load(fh)["windows"]
    z = np.load(os.path.join(a.dir, "scan_states.npz"))
    meta = json.loads(str(z["_meta"]))
    sa = meta["args"]
    plat, props = platform(a.platform or sa["platform"], sa["precision"])
    ff, top, pos = build(os.path.join(a.dir, sa["pdb"]), sa["variants"], sa["padding"])
    if top.getNumAtoms() != meta["atoms"] or digest(pos) != meta["built"]:
        raise SystemExit(f"the system built here ({top.getNumAtoms()} atoms, {digest(pos)}) is not the scan's "
                         f"({meta['atoms']}, {meta['built']})")
    system = ff.createSystem(top, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * u.nanometer, constraints=app.HBonds)
    qm = qm_atoms(top, sa["qm_residues"])
    qcharge = sa["qm_charge"]
    if qcharge is None:
        nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        qcharge = int(round(sum(nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge) for i in qm)))
    qmmm = add_qmmm(system, top, z["_x0"], qm, qcharge, a.libmopac, ron=sa["ron"], roff=sa["roff"],
                    tolerance=sa["tolerance"])
    coords = [coordinate(top, sa["scan"]), coordinate(top, sa["scan2"])]
    for n, c in enumerate(coords):
        system.addForce(restraint(c, n))
    pairs = [p for p in (sa["watch"] + "," + a.watch).split(",") if p.strip()]
    # a second coordinate D-H-A also records D-H and H-A: umbrella_fes.py tells by them whether H is bonded to either
    tri = sa["scan2"].split("-")
    if len(tri) == 3:
        pairs += [p for p in (f"{tri[0]}-{tri[1]}", f"{tri[1]}-{tri[2]}")
                  if p not in pairs and "-".join(p.split("-")[::-1]) not in pairs]
    print(f"worker {a.worker} of {a.workers}: QM region {len(qm)} atoms + {len(qmmm.region.links)} link atoms, charge "
          f"{qcharge}; {system.getNumConstraints()} constraints", flush=True)
    out = os.path.join(a.dir, "umbrella")
    os.makedirs(out, exist_ok=True)
    dt = a.dt / 1000.0                                  # ps
    n_all = round((a.equil_ps + a.prod_ps) / dt)
    per_ps = round(1.0 / dt)

    def steps_done(w):
        f = os.path.join(out, w["name"] + ".npz")
        if not os.path.exists(f):
            return 0
        with np.load(f) as d:
            return int(d["steps"])

    # the windows not finished, shared out when the workers start: windows added to a plan later (or a stopped run)
    # are spread over all of them, not left to the ones their place in the list falls on
    todo = [k for k, w in enumerate(windows) if steps_done(w) < n_all]
    mine = set(todo[a.worker::a.workers])

    def value(x, box, c):
        d = np.linalg.norm(mic(x[c[1]] - x[c[0]], box))
        return d if len(c) == 2 else d - np.linalg.norm(mic(x[c[2]] - x[c[1]], box))

    def sample(ctx, watch):
        st = ctx.getState(getPositions=True, enforcePeriodicBox=False)
        x = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        return [10.0 * value(x, box, c) for c in coords] + [10.0 * value(x, box, (i, j)) for i, j in watch]

    for k, w in enumerate(windows):
        if k not in mine:
            continue
        f = os.path.join(out, w["name"] + ".npz")
        done, rec, x, v, names = 0, [], None, None, ["t", "xi1", "xi2"] + pairs
        if os.path.exists(f):
            with np.load(f) as d:
                done, rec, x, v = int(d["steps"]), [list(r) for r in d["samples"]], d["x"], d["v"]
                names = [str(s) for s in d["names"]]
        watch = [(find_atom(top, p.split("-")[0]), find_atom(top, p.split("-")[1])) for p in names[3:]]
        integ = mm.LangevinMiddleIntegrator(a.temperature * u.kelvin, 1 / u.picosecond, a.dt * u.femtoseconds)
        # from the window's name, not its place in the plan: a plan with more windows keeps every window's seeds
        seed = (a.seed * 100003 + zlib.crc32(w["name"].encode()) + done // per_ps) % 2 ** 31 or 1
        integ.setRandomNumberSeed(seed)
        ctx = mm.Context(system, integ, plat, props)
        for n, (kk, c) in enumerate(((w["k1"], w["c1"]), (w["k2"], w["c2"]))):
            ctx.setParameter(f"k_c{n}", kk * 100.0)                      # kJ/mol/A^2 -> kJ/mol/nm^2
            ctx.setParameter(f"r0_c{n}", (c or 0.0) / 10.0)
        if x is None:
            ctx.setPositions(z[w["start"]].astype(np.float64))
            ctx.applyConstraints(1e-6)
            ctx.setVelocitiesToTemperature(a.temperature * u.kelvin, seed)
        else:
            ctx.setPositions(x)
            ctx.setVelocities(v)
        # fresh LMOs: the last ones belong to another window's structure
        qmmm.restart(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer))
        fails, t0, calls, its = 0, time.perf_counter(), qmmm.calls, qmmm.scf_iterations
        base, saved = ctx.getStepCount() - done, done // per_ps
        while done < n_all:
            goal = base + min(done + a.every, n_all)
            while ctx.getStepCount() < goal:
                try:
                    integ.step(goal - ctx.getStepCount())
                except mm.OpenMMException as err:
                    if "did not converge" not in str(err) or fails >= a.max_fails:
                        raise
                    fails += 1
                    print(f"{w['name']}: SCF not converged at step {ctx.getStepCount() - base}, started afresh",
                          flush=True)
                    qmmm.restart(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
                        u.nanometer))
            done = ctx.getStepCount() - base
            rec.append([done * dt] + sample(ctx, watch))
            if done // per_ps > saved or done >= n_all:
                saved = done // per_ps
                st = ctx.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
                tmp = f + ".tmp.npz"
                np.savez(tmp, steps=done, samples=np.array(rec), names=np.array(names), x=st.getPositions(
                    asNumpy=True).value_in_unit(u.nanometer), v=st.getVelocities(asNumpy=True).value_in_unit(
                    u.nanometer / u.picosecond), equil_ps=a.equil_ps, window=json.dumps(w), temperature=a.temperature)
                os.replace(tmp, f)
        s = np.array(rec)
        prod = s[s[:, 0] > a.equil_ps]
        took = time.perf_counter() - t0
        print(f"{w['name']}: centre {w['c1'] if w['c1'] is not None else float('nan'):.3f} "
              f"{w['c2'] if w['c2'] is not None else float('nan'):+.3f}; production xi1 {prod[:, 1].mean():.3f} "
              f"+- {prod[:, 1].std():.3f}, xi2 {prod[:, 2].mean():+.3f} +- {prod[:, 2].std():.3f} A; "
              f"{took / max(1, qmmm.calls - calls):.3f} s per step, "
              f"{(qmmm.scf_iterations - its) / max(1, qmmm.calls - calls):.1f} SCF iterations per step, "
              f"{fails} SCFs started afresh", flush=True)
        del ctx, integ
    qmmm.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="choose the windows (umbrella_windows.json)")
    p.add_argument("dir", help="the directory of the scan (scan.csv, scan_states.npz)")
    p.add_argument("--product", required=True, help="the product's basin: first and second coordinate beyond these "
                   "values (A), in the direction of the scan, e.g. 1.7,0")
    p.add_argument("--band", type=int, default=1, help="grid steps around the path")
    p.add_argument("--k1", type=float, default=1000.0, help="restraint on the first coordinate (kJ/mol/A^2); "
                   "1000 gives a spread of 0.05 A at 300 K, half the scan's step of 0.1 A")
    p.add_argument("--k2", type=float, default=250.0, help="restraint on the second coordinate (kJ/mol/A^2); "
                   "250 gives 0.1 A, half the step of 0.2 A")
    p.add_argument("--free", type=int, default=4, help="trajectories without restraints from the product's basin")
    p.add_argument("--local", type=float, default=0.0, help="only the end of the path, from its first point within this "
                   "many kcal/mol of its highest (0: the whole path); a later plan without it keeps the windows done")
    r = sub.add_parser("run", help="QM/MM dynamics in this worker's windows")
    r.add_argument("dir")
    r.add_argument("--libmopac", required=True)
    r.add_argument("--worker", type=int, default=0)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--equil-ps", type=float, default=2.0)
    r.add_argument("--prod-ps", type=float, default=10.0)
    r.add_argument("--dt", type=float, default=0.5, help="fs (0.5: docs/QMMM_OPENMM.md, the time step)")
    r.add_argument("--every", type=int, default=10, help="steps between samples")
    r.add_argument("--temperature", type=float, default=300.0)
    r.add_argument("--platform", default="", help="default: the scan's")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--max-fails", type=int, default=20, help="SCFs started afresh before a window gives up")
    r.add_argument("--watch", default="", help="more distances to record besides the scan's, e.g. "
                   "E:195:HG-I:16:N (windows already started keep the ones they had)")
    a = ap.parse_args()
    plan(a) if a.cmd == "plan" else run(a)


if __name__ == "__main__":
    main()
