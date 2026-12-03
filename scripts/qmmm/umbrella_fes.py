#!/usr/bin/env python3
"""Free energy of a reaction on two coordinates from the windows of qmmm_umbrella.py (MBAR).

    python umbrella_fes.py <dir> [--reactant 2.0,0] [--bin1 0.05 --bin2 0.1] [--bootstrap 100]

Reads umbrella_windows.json and umbrella/*.npz in <dir>.  For each restrained window it keeps the production (after
the window's equilibration and --skip-ps more), takes every g-th sample, g the larger statistical inefficiency of the
two coordinates (pymbar.timeseries), and solves MBAR on the restraint energies of all those samples in all windows.
The free energy F(xi1, xi2) at the temperature of the runs is then -kT ln of the unbiased weight in each bin
(--bin1 x --bin2 A; bins with fewer than --min-samples samples are left out).

For a second coordinate d(D-H) - d(H-A) (scan2 in umbrella_windows.json, or --transfer D-H-A), the samples in which H
is bonded to neither D nor A (both distances above --bonded) are left out first, and with them windows with less than
--min-ps left.  xi2 then no longer says where H is between D and A, and a map with those samples mixes two states: in
trypsin-BPTI the proton went on from His57 to the N of Ala16 in three windows and did not come back, those samples
lay next to the adduct's floor (xi1 1.40-1.47, xi2 about +0.72 A), and with them the adduct came out 0.1-0.2 kcal/mol
deeper.  The summary names those windows, and the map is then the free energy of the state with H bonded to D or A.

On that map: the reactant is the lowest bin of the reactant's region (--reactant: both coordinates before these
values, in the direction of the scan), or, without that region in the windows, the lowest bin before the first point
of the path the windows were planned on.  The product is found by going down from the bin of the scan's product
(product_xi in umbrella_windows.json) to the lowest neighbouring bin, as long as there is a lower one: when that ends
inside the product's region (umbrella_windows.json) and inside the map (all eight neighbours of the bin sampled), the
product has a basin there; when it ends at the edge of the map, the floor may lie beyond the windows and there is no
closed basin on this map (in the first run of trypsin-BPTI the windows stopped short of the scan's product and the way
down ended at their edge, in bins only the tails of the last windows reached); when it leaves the region, there is
none.  (The lowest bin of the region is not the answer: the region also holds the slope below the saddle, and on a
test surface with a basin 0.6 kcal/mol deep that bin lay on the slope.)  The saddle is the highest bin on the path from
the reactant to the product's bin whose highest bin is lowest (neighbours with diagonals); the depth F(saddle) -
F(product) is above zero only when a barrier separates them.  Noise in F can make a small local minimum too, so the
depth is printed next to the spread of F along that path and across resamplings.  Uncertainties by a block bootstrap
(--bootstrap resamplings of --block-ps blocks of the decorrelated samples of each window, MBAR solved again each time);
the same numbers from the first and the second half of each production, and on bins twice as large; the overlap of
each window with its closest neighbour (MBAR overlap matrix).  The trajectories without restraints (free<n>): when, if
at all, each one left the product's region or H left both D and A, and every distance recorded in its last ps.  When
the reactant's bin is at the edge of the map it is called R: F above it is not a reaction free energy.

Writes umbrella_fes.csv (bins: centres, F and its bootstrap standard deviation in kcal/mol, samples), umbrella_fes.png
and umbrella_summary.txt.
"""

import argparse
import heapq
import json
import os
import warnings

import numpy as np

KB = 0.0083144626      # kJ/mol/K
KCAL = 4.184


def bonded(names, s, transfer, cut):
    """for a second coordinate D-H-A: per sample, whether H is within cut of D or of A; None when D-H and H-A were not
    recorded"""
    d, h, acc = transfer.split("-")
    cols = [next((k for k, n in enumerate(names) if n in (f"{p}-{q}", f"{q}-{p}")), None)
            for p, q in ((d, h), (h, acc))]
    if None in cols:
        return None
    return np.minimum(s[:, cols[0]], s[:, cols[1]]) < cut


def returns(on, dt, least=0.1):
    """how many times H, after it first left D and A, was bonded to one of them again for at least `least` ps (a
    crossing back and forth on the way out, a few samples long, is not a return)"""
    n, runs = 0, 0
    for v in on[np.argmax(~on):]:
        n = n + 1 if v else 0
        runs += n == max(1, round(least / dt))
    return int(runs)


def partner(names, s, transfer):
    """the recorded distance of H to an atom other than D and A that is shortest on average over the samples s"""
    d, h, acc = transfer.split("-")
    cand = [(s[:, k].mean(), n) for k, n in enumerate(names)
            if k >= 3 and h in n.split("-") and not {d, acc} & set(n.split("-"))]
    return f"{min(cand)[1]} {min(cand)[0]:.2f} A" if cand and len(s) else ""


def load(d, skip, transfer, cut, min_ps):
    """the restrained windows (production only; for a second coordinate D-H-A only the samples with H bonded to D or
    A, and a window with less than min_ps of those left out), the windows left out, the free trajectories and D-H-A
    (transfer, or by default scan2 of the plan; empty when not three atoms)"""
    with open(os.path.join(d, "umbrella_windows.json")) as fh:
        plan = json.load(fh)
    transfer = plan.get("scan2", "") if transfer is None else transfer
    transfer = transfer if len(transfer.split("-")) == 3 else ""
    wins, out, free = [], [], []
    for w in plan["windows"]:
        f = os.path.join(d, "umbrella", w["name"] + ".npz")
        if not os.path.exists(f):
            continue
        with np.load(f) as z:
            s, eq, temp = z["samples"], float(z["equil_ps"]), float(z["temperature"])
            names = [str(v) for v in z["names"]]
        if w["k1"] == 0 and w["k2"] == 0:
            free.append((dict(w, names=names), s))
            continue
        p = s[s[:, 0] > eq + skip]
        w = dict(w, names=names, temperature=temp, n_prod=len(p))
        on = bonded(names, p, transfer, cut) if transfer else None
        w["checked"] = on is not None
        if on is not None and not on.all():
            # H on another atom: xi2 then no longer says where it is between D and A, and the map would mix that
            # state with the transfer between them (in trypsin-BPTI the proton went on from His57 to the N of residue
            # 16 in three windows and did not come back)
            on_all = bonded(names, s, transfer, cut)
            w["off"] = dict(frac=1.0 - on.mean(), t=s[np.argmax(~on_all), 0], back=returns(on_all, s[1, 0] - s[0, 0]),
                            where=partner(names, p[~on], transfer))
            p = p[on]
        w["s"] = p
        dt = s[1, 0] - s[0, 0] if len(s) > 1 else 0.0
        (wins if len(p) * dt >= min_ps else out).append(w)
    return plan, wins, out, free, transfer


def decorrelate(wins):
    from pymbar import timeseries
    for w in wins:
        x = w["s"][:, 1:3]
        g = max(timeseries.statistical_inefficiency(x[:, 0]), timeseries.statistical_inefficiency(x[:, 1]))
        w["g"] = g
        w["idx"] = np.array(timeseries.subsample_correlated_data(x[:, 0], g=g), dtype=int)


def solve(wins, picks, beta, f0=None):
    """MBAR over the windows on the samples picks[k] of window k; returns the samples (n, 2), the log of their
    unbiased weights (normalized) and the windows' free energies"""
    from pymbar import MBAR
    x = np.concatenate([w["s"][p, 1:3] for w, p in zip(wins, picks)])
    n_k = np.array([len(p) for p in picks])
    c = np.array([[w["c1"], w["c2"]] for w in wins])
    kk = np.array([[w["k1"], w["k2"]] for w in wins])
    u = beta * 0.5 * np.einsum("kc,knc->kn", kk, (x[None, :, :] - c[:, None, :]) ** 2)
    mbar = MBAR(u, n_k, initial_f_k=f0) if f0 is not None else MBAR(u, n_k)
    f = mbar.f_k
    a = f[:, None] + np.log(n_k)[:, None] - u
    m = a.max(axis=0)
    lw = -(m + np.log(np.exp(a - m).sum(axis=0)))
    lw -= lw.max()
    return x, lw, f, mbar


def fes(x, lw, edges, kt, min_samples):
    """F (kcal/mol, nan where too few samples) and counts on the bins"""
    i = np.digitize(x[:, 0], edges[0]) - 1
    j = np.digitize(x[:, 1], edges[1]) - 1
    shape = (len(edges[0]) - 1, len(edges[1]) - 1)
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    flat = np.ravel_multi_index((i[ok], j[ok]), shape)
    n = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape)
    w = np.bincount(flat, weights=np.exp(lw[ok]), minlength=shape[0] * shape[1]).reshape(shape)
    with np.errstate(divide="ignore"):
        f = -kt * np.log(w) / KCAL
    f[n < min_samples] = np.nan
    return f, n


def minimax(f, start, goal):
    """the path through neighbouring bins (diagonals too) whose highest F is lowest"""
    best, prev, pq = {start: f[start]}, {}, [(f[start], start)]
    while pq:
        h, p = heapq.heappop(pq)
        if p == goal:
            break
        if h > best[p]:
            continue
        for q in ((p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b):
            if 0 <= q[0] < f.shape[0] and 0 <= q[1] < f.shape[1] and np.isfinite(f[q]):
                v = max(h, f[q])
                if v < best.get(q, np.inf):
                    best[q], prev[q] = v, p
                    heapq.heappush(pq, (v, q))
    if goal not in best:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return path[::-1]


class Regions:
    def __init__(self, plan, reactant, edges):
        self.s1, self.s2 = np.sign(plan["step1"]), np.sign(plan["step2"])
        self.p = [float(v) for v in plan["product"].split(",")]
        self.r = [float(v) for v in reactant.split(",")] if reactant else None
        o = plan["origin"]
        first = plan["path"][0]
        i0 = int(first[1:].split("_")[0])
        self.c1_first = o[0] + plan["step1"] * i0
        c = [0.5 * (e[1:] + e[:-1]) for e in edges]
        self.x1, self.x2 = np.meshgrid(c[0], c[1], indexing="ij")

    def product(self):
        return ((self.x1 - self.p[0]) * self.s1 > 0) & ((self.x2 - self.p[1]) * self.s2 > 0)

    def reactant(self):
        """the reactant's region given, then (when the windows do not reach it) the bins before the path's first
        point"""
        first = ((self.x1 - self.c1_first) * self.s1 <= 0) & ~self.product()
        if self.r is None:
            return [first]
        return [((self.x1 - self.r[0]) * self.s1 < 0) & ((self.x2 - self.r[1]) * self.s2 < 0), first]


def neighbours(f, q):
    return [(q[0] + a, q[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and 0 <= q[0] + a < f.shape[0]
            and 0 <= q[1] + b < f.shape[1] and np.isfinite(f[q[0] + a, q[1] + b])]


def edge(f, q):
    """a neighbour of bin q is off the map or not sampled"""
    return any(not (0 <= q[0] + a < f.shape[0] and 0 <= q[1] + b < f.shape[1]) or not np.isfinite(f[q[0] + a, q[1] + b])
               for a in (-1, 0, 1) for b in (-1, 0, 1))


def analyse(f, reg, p0):
    """the reactant (lowest bin of its region), the product (the local minimum reached by going down from the bin
    nearest p0, the product of the scan, to the lowest neighbour each time), the highest bin of the path between them
    whose highest bin is lowest, and that path; a basin only when the way down ends inside the product's region and
    inside the map (all eight neighbours sampled: at the edge of the map the floor may lie beyond the windows, as in
    the first run of trypsin-BPTI); None when the map has no reactant or does not connect"""
    def lowest(mask):
        g = np.where(mask & np.isfinite(f), f, np.inf)
        return tuple(int(v) for v in np.unravel_index(np.argmin(g), f.shape)) if np.isfinite(g.min()) else None
    r = next((q for q in map(lowest, reg.reactant()) if q is not None), None)
    ok = np.isfinite(f)
    if r is None or not ok.any():
        return None
    d = (reg.x1 - p0[0]) ** 2 + ((reg.x2 - p0[1]) / 2.0) ** 2         # the second coordinate's steps are twice as long
    q = tuple(int(v) for v in np.unravel_index(np.argmin(np.where(ok, d, np.inf)), f.shape))
    start = q
    while True:
        low = min(neighbours(f, q), key=lambda b: f[b], default=q)
        if f[low] >= f[q]:
            break
        q = low
    inside = reg.product()[q]
    path = minimax(f, r, q)
    if path is None:
        return None
    s = max(path, key=lambda b: f[b])
    res = dict(r=r, start=start, m=q, s=s, path=path, inside=bool(inside and q != r), at_edge=edge(f, q),
               r_edge=edge(f, r))
    res["basin"] = res["inside"] and not res["at_edge"]
    res.update(dF=f[q] - f[r], barrier=f[s] - f[r], depth=(f[s] - f[q]) if res["basin"] else 0.0,
               drop=f[s] - f[q])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--reactant", default="", help="the reactant's region: both coordinates before these values, e.g. "
                    "2.0,0 (default: before the first point of the path)")
    ap.add_argument("--bin1", type=float, default=0.05)
    ap.add_argument("--bin2", type=float, default=0.1)
    ap.add_argument("--min-samples", type=int, default=5, help="decorrelated samples a bin needs")
    ap.add_argument("--skip-ps", type=float, default=0.0, help="more of each production to leave out")
    ap.add_argument("--bootstrap", type=int, default=100)
    ap.add_argument("--block-ps", type=float, default=1.0, help="the bootstrap resamples blocks this long of each "
                    "window's decorrelated samples")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--transfer", default=None, help="the second coordinate's atoms D-H-A, e.g. "
                    "E:195:OG-E:195:HG-E:57:NE2 (default: scan2 in umbrella_windows.json when it has three atoms)")
    ap.add_argument("--bonded", type=float, default=1.5, help="H counts as bonded to D or A within this distance (A); "
                    "1.5 is half of a D-A distance of 3 A, so a proton between them on its way counts too")
    ap.add_argument("--min-ps", type=float, default=1.0, help="a window with less production than this left (H "
                    "bonded to D or A) is left out")
    a = ap.parse_args()
    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(s)

    plan, wins, dropped, free, tr = load(a.dir, a.skip_ps, a.transfer, a.bonded, a.min_ps)
    if len(wins) < 2:
        raise SystemExit(f"{len(wins)} restrained windows with samples in {a.dir}/umbrella")
    temp = wins[0]["temperature"]
    kt = KB * temp
    beta = 1.0 / kt
    decorrelate(wins)
    say(f"{len(wins)} restrained windows of {sum(1 for w in plan['windows'] if w['k1'] or w['k2'])} planned; "
        f"production {min(w['s'][-1, 0] - w['s'][0, 0] for w in wins):.1f}-{max(w['s'][-1, 0] - w['s'][0, 0] for w in wins):.1f} ps "
        f"per window, statistical inefficiency {min(w['g'] for w in wins):.0f}-{max(w['g'] for w in wins):.0f} samples, "
        f"{sum(len(w['idx']) for w in wins)} decorrelated samples; {temp:.0f} K")
    offw = [w for w in wins + dropped if "off" in w]
    if tr:
        d_, h_, a_ = tr.split("-")
        both = f"{h_} bonded to {d_} or {a_}"
        unchecked = [w["name"] for w in wins + dropped if not w["checked"]]
        if unchecked:
            say(f"not checked whether {both} ({d_}-{h_} and {h_}-{a_} not recorded): {', '.join(unchecked)}")
        if offw:
            say(f"{h_} bonded to neither {d_} nor {a_} (both above {a.bonded:g} A) in {len(offw)} of "
                f"{len(wins) + len(dropped)} windows: " + "; ".join(
                    f"{w['name']} {100 * w['off']['frac']:.0f} % of its production, from {w['off']['t']:.2f} ps, "
                    + (f"back {w['off']['back']} times" if w["off"]["back"] else "not back")
                    + (f", nearest recorded {w['off']['where']}" if w["off"]["where"] else "") for w in offw))
            say(f"the map below is the free energy with {both}: those samples are left out"
                + (f", and the windows with less than {a.min_ps:g} ps left: {', '.join(w['name'] for w in dropped)}"
                   if dropped else ""))
        else:
            say(f"{both} in every sample of every window")
    picks = [w["idx"] for w in wins]
    x, lw, f_k, mbar = solve(wins, picks, beta)
    ov = mbar.compute_overlap()["matrix"]
    np.fill_diagonal(ov, 0.0)
    k_min = int(np.argmin(ov.max(axis=1)))
    say(f"overlap with the closest window: smallest {ov.max(axis=1)[k_min]:.3f} ({wins[k_min]['name']}), median "
        f"{np.median(ov.max(axis=1)):.3f}")
    lo = np.min(x, axis=0)
    hi = np.max(x, axis=0)
    bins = (a.bin1, a.bin2)

    def edges_for(b):
        return [np.arange(np.floor(lo[c] / b[c]) * b[c], hi[c] + b[c], b[c]) for c in range(2)]

    edges = edges_for(bins)
    reg = Regions(plan, a.reactant, edges)
    p0 = plan["product_xi"]
    f, n = fes(x, lw, edges, kt, a.min_samples)
    res = analyse(f, reg, p0)
    rng = np.random.default_rng(a.seed)
    boot, fb = [], []
    # whole blocks of each window: in the first trypsin-BPTI run the statistical inefficiency (2-4 samples) missed a
    # slower drift that block averages showed in some windows
    blk = []
    for w, p in zip(wins, picks):
        b = np.floor((w["s"][p, 0] - w["s"][0, 0]) / a.block_ps + 1e-9).astype(int)
        blk.append([p[b == v] for v in np.unique(b)])
    for _ in range(a.bootstrap):
        pk = [np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))]) for bl in blk]
        xb, lwb, _, _ = solve(wins, pk, beta, f_k)
        fbb, _ = fes(xb, lwb, edges, kt, a.min_samples)
        rb = analyse(fbb, reg, p0)
        if rb:
            boot.append([rb["basin"], rb["dF"], rb["barrier"], rb["depth"], rb["inside"]])
        if res:
            fb.append(fbb - fbb[res["r"]])
    boot = np.array(boot, dtype=float).reshape(-1, 5)
    with warnings.catch_warnings():         # bins that no resampling filled
        warnings.simplefilter("ignore", RuntimeWarning)
        f_sd = np.nanstd(np.array(fb), axis=0) if fb else np.full_like(f, np.nan)
    c1 = 0.5 * (edges[0][1:] + edges[0][:-1])
    c2 = 0.5 * (edges[1][1:] + edges[1][:-1])

    def where(q):
        return f"xi1 {c1[q[0]]:.3f}, xi2 {c2[q[1]]:+.2f} A"

    def line(r):
        if r is None:
            return "no connected map"
        if not r["inside"]:
            return "no basin (the way down from the scan's product leaves its region)"
        if r["at_edge"]:
            return (f"the way down ends at the edge of the map, {r['drop']:.2f} kcal/mol below the highest point: no "
                    f"closed basin on this map")
        return (f"product - {rname} {r['dF']:+.2f}, highest point {r['barrier']:+.2f}, depth {r['depth']:.2f} "
                f"kcal/mol")

    # a reactant's bin at the edge of the map is not the reactant's minimum, and F above it is no reaction free energy
    rname = "R" if res and res["r_edge"] else "reactant"
    if res is None:
        say("the map has no reactant bin, or does not connect it with the product of the scan")
    else:
        say(f"reactant (the lowest bin of its region on this map): {where(res['r'])}"
            + ("; at the edge of the map: the reactant's basin goes on beyond the windows. F is measured from this "
               "bin, R, which is not the reactant's minimum: product - R is not the reaction free energy"
               if res["r_edge"] else ""))
        say(f"from the scan's product ({p0[0]:.2f}, {p0[1]:+.2f} A) the way down ends at {where(res['m'])}, "
            + ("a local minimum inside the map, in the product's region" if res["basin"] else
               "in the product's region but at the edge of the sampled map: the floor may lie beyond the windows, NO "
               "closed basin on this map" if res["inside"] else
               "outside the product's region: NO product basin on this map"))
        if res["inside"]:
            say(f"product - {rname} {res['dF']:+.2f} kcal/mol; highest point of the path between them "
                f"{where(res['s'])}, {res['barrier']:+.2f}; "
                + (f"depth of the product below it {res['depth']:.2f} kcal/mol" if res["basin"] else
                   f"the product's bin {res['drop']:.2f} below it (not a depth: the bin is at the edge)"))
        if len(boot):
            say(f"  bootstrap ({a.block_ps:g}-ps blocks): a product basin in {int(boot[:, 0].sum())} of "
                f"{a.bootstrap} resamplings"
                + (f"; the way down ended at the edge of the map in the product's region in "
                   f"{int((boot[:, 4] * (1 - boot[:, 0])).sum())}" if (boot[:, 4] * (1 - boot[:, 0])).any() else "")
                + (f" ({a.bootstrap - len(boot)} without a connected map)" if len(boot) < a.bootstrap else ""))
            for k, name in ((1, f"product - {rname}"), (2, f"highest point - {rname}"),
                            (3, "depth (0 without a basin)")):
                v = boot[boot[:, 0] > 0, k] if k < 3 else boot[:, k]
                if len(v) > 1:
                    say(f"  bootstrap: {name} {v.mean():+.2f} +- {v.std(ddof=1):.2f} (2.5-97.5 %: "
                        f"{np.percentile(v, 2.5):+.2f} to {np.percentile(v, 97.5):+.2f})")
        sd_path = [f_sd[q] for q in res["path"]]
        say(f"standard deviation of F along that path (bootstrap): median {np.nanmedian(sd_path):.2f}, largest "
            f"{np.nanmax(sd_path):.2f} kcal/mol")
        if res["s"] == res["r"]:
            say("NOTE: the highest point is the reactant's bin itself: the windows do not reach a barrier on that side")
        if edge(f, res["s"]):
            say("NOTE: the highest point touches the edge of the sampled map")
        # the same on the two halves of each production (bins need half the samples) and on bins twice as large
        # a resampling whose map does not connect (bins below --min-samples) says nothing either way, but when more
        # than a fifth of them do not connect the check fails
        checks = [("the whole production", res["basin"]),
                  ("at least 95 % of the resamplings that connect", len(boot) >= 0.8 * a.bootstrap
                   and boot[:, 0].mean() >= 0.95)]
        for label, sub in (("first half", 0), ("second half", 1)):
            pk = []
            for w, p in zip(wins, picks):
                t = w["s"][p, 0]
                mid = 0.5 * (w["s"][0, 0] + w["s"][-1, 0])
                pk.append(p[t <= mid] if sub == 0 else p[t > mid])
            rh = None
            if min(len(p) for p in pk) < 2:
                say(f"{label}: too few decorrelated samples")
            else:
                xh, lwh, _, _ = solve(wins, pk, beta, f_k)
                rh = analyse(fes(xh, lwh, edges, kt, max(2, a.min_samples // 2))[0], reg, p0)
                say(f"{label} of each production: " + line(rh))
            checks.append((f"the {label}", bool(rh and rh["basin"])))
        e2 = edges_for((2 * a.bin1, 2 * a.bin2))
        r2 = analyse(fes(x, lw, e2, kt, a.min_samples)[0], Regions(plan, a.reactant, e2), p0)
        say(f"bins of {2 * a.bin1:.2f} x {2 * a.bin2:.2f} A: " + line(r2))
        checks.append(("bins twice as large", bool(r2 and r2["basin"])))
        passed = [c for c, ok in checks if ok]
        say(f"product basin in {len(passed)} of the {len(checks)} checks ("
            + "; ".join(f"{c}: {'yes' if ok else 'no'}" for c, ok in checks) + "): "
            + ("a free-energy minimum on this map" if len(passed) == len(checks) else
               "not shown to be a free-energy minimum by these samples")
            + (f" (the map of {both}; {h_} left both in {len(offw)} windows, a state this map does not hold)"
               if offw else ""))
    for w, s in free:
        on = bonded(w["names"], s, tr, a.bonded) if tr else None
        on = np.ones(len(s), bool) if on is None else on
        prod = ((s[:, 1] - reg.p[0]) * reg.s1 > 0) & ((s[:, 2] - reg.p[1]) * reg.s2 > 0) & on
        left = np.flatnonzero(~prod)
        off = np.flatnonzero(~on)
        if not left.size:
            how = (f"stayed in the product's region for all {s[-1, 0]:.1f} ps (xi1 {s[:, 1].min():.2f}-"
                   f"{s[:, 1].max():.2f}, xi2 {s[:, 2].min():+.2f} to {s[:, 2].max():+.2f} A)")
        elif off.size and s[off[0], 0] - s[left[0], 0] <= 0.2:
            # on the way to another atom xi2 can cross the region's edge a little before H is 1.5 A from both
            back, near = returns(on, s[1, 0] - s[0, 0]), partner(w["names"], s[~on], tr)
            how = (f"{h_} left {d_} and {a_} at {s[off[0], 0]:.2f} ps, bonded to neither in {100 * (~on).mean():.0f} % "
                   f"of {s[-1, 0]:.1f} ps, " + (f"back {back} times" if back else "not back")
                   + (f", nearest recorded {near}" if near else ", no other distance of it recorded"))
        else:
            how = (f"left the product's region at {s[left[0], 0]:.2f} ps (xi1 {s[left[0], 1]:.2f}, xi2 "
                   f"{s[left[0], 2]:+.2f} A)")
        say(f"{w['name']} (no restraints, from {w['start']}): {how}; in the product's region"
            + (f" with {both}" if tr else "") + f" {100 * prod.mean():.0f} % of {s[-1, 0]:.1f} ps")
        # where it ended, in every distance recorded: xi2 alone does not tell where the proton went
        end = s[s[:, 0] > s[-1, 0] - 1.0]
        say("  its last ps: " + ", ".join(f"{n} {end[:, c].mean():.2f}" for c, n in enumerate(w["names"]) if c)
            + " A")

    with open(os.path.join(a.dir, "umbrella_fes.csv"), "w") as fh:
        fh.write("xi1,xi2,F_kcal,sd_kcal,samples\n")
        ref = f[res["r"]] if res else np.nanmin(f)
        for i in range(f.shape[0]):
            for j in range(f.shape[1]):
                if np.isfinite(f[i, j]):
                    fh.write(f"{c1[i]:.4f},{c2[j]:.4f},{f[i, j] - ref:.4f},{f_sd[i, j]:.4f},{n[i, j]}\n")
    with open(os.path.join(a.dir, "umbrella_summary.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    ref = f[res["r"]] if res else np.nanmin(f)
    z = np.ma.masked_invalid(f - ref)
    m = axs[0].pcolormesh(edges[0], edges[1], z.T, cmap="viridis", shading="flat")
    fig.colorbar(m, ax=axs[0], label="F (kcal/mol)")
    axs[0].plot([w["c1"] for w in wins], [w["c2"] for w in wins], "+", color="w", ms=5)
    if res:
        axs[0].plot([c1[q[0]] for q in res["path"]], [c2[q[1]] for q in res["path"]], "-", color="orange")
        axs[0].plot(p0[0], p0[1], "x", color="r", ms=8)
        for q, lab in ((res["r"], "R"), (res["s"], "S"), (res["m"], "P")):
            axs[0].annotate(lab, (c1[q[0]], c2[q[1]]), color="r", fontweight="bold")
        e = np.array([f[q] - ref for q in res["path"]])
        sd = np.array([f_sd[q] for q in res["path"]])
        axs[1].errorbar([c1[q[0]] for q in res["path"]], e, yerr=sd, fmt="o-", ms=3)
    axs[0].invert_xaxis()
    axs[0].set_xlabel("xi1 (A)")
    axs[0].set_ylabel("xi2 (A)")
    axs[0].set_title("free energy")
    axs[1].invert_xaxis()
    axs[1].set_xlabel("xi1 along the path (A)")
    axs[1].set_ylabel("F (kcal/mol)")
    axs[1].set_title("along the lowest path, bootstrap SD")
    for w, s in free:
        axs[2].plot(s[:, 0], s[:, 1], lw=0.8, label=w["name"])
    axs[2].axhline(reg.p[0], color="k", lw=0.8, ls="--")
    axs[2].set_xlabel("t (ps)")
    axs[2].set_ylabel("xi1 (A)")
    axs[2].set_title("without restraints, from the product")
    if free:
        axs[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.dir, "umbrella_fes.png"), dpi=130)


if __name__ == "__main__":
    main()
