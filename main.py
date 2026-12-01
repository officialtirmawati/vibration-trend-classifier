"""Vibration trend classification and onset estimation (readable source).

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file in
MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log space, values are positive amplitudes):
  1. Split off low "floor" readings (inactive periods) with a 1-D two-means
     split of the log-values, tried from several seeds and accepted only when
     the clusters are far apart and the lower cluster is a genuine sensor
     floor (small absolute amplitude). The boundary is the largest gap
     between the cluster means.
  2. Rules A/B on the active readings (glitches count): <15 readings, or a
     span <14 days -> insufficient_data.
  3. Remove isolated glitches with a median filter.
  4. Bin the cleaned active series into daily-ish medians and compare three
     shapes by least squares on the binned series: a single step, a bump
     (spike) whose middle segment is higher than both ends, and a constant.
     A persistent end change that is abrupt is a step; one that is gradual
     is a sustained rise; a bump that returns to baseline is a spike;
     nothing significant is no_change.
  5. A detected change must be confirmed (>=6 readings spanning >=9 days
     before onset, >=7 readings spanning >=12 days at/after onset, with
     slack for onset error); otherwise insufficient_data. If no change is
     found, rule C is checked: a clear upward departure only at the very
     end, with just 2-6 elevated active readings, is insufficient_data.
  6. Onset is the midpoint between the last pre-change and first post-change
     active reading (the reference onsets in the dev examples are exactly
     such midpoints). Step onset is the best two-means split of the raw
     series near the transition; rise and spike onsets anchor on a clear
     elevation and walk back to the last baseline reading.
"""
import json
import math
import os


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _seg_sse(pref, pref2, a, b):
    """SSE of the segment y[a:b] from prefix sums."""
    n = b - a
    if n <= 0:
        return 0.0
    s = pref[b] - pref[a]
    s2 = pref2[b] - pref2[a]
    e = s2 - s * s / n
    return e if e > 0.0 else 0.0


def _seg_mean(pref, a, b):
    n = b - a
    return (pref[b] - pref[a]) / n if n > 0 else 0.0


def _two_means(ys, c0, c1):
    """Run 1-D two-means from the given centres; return (c0, c1, lo, hi)
    after convergence, or None if a cluster empties."""
    for _ in range(25):
        mid = 0.5 * (c0 + c1)
        lo = [x for x in ys if x <= mid]
        hi = [x for x in ys if x > mid]
        if not lo or not hi:
            return None
        n0 = sum(lo) / len(lo)
        n1 = sum(hi) / len(hi)
        if abs(n0 - c0) < 1e-12 and abs(n1 - c1) < 1e-12:
            return n0, n1, lo, hi
        c0, c1 = n0, n1
    mid = 0.5 * (c0 + c1)
    lo = [x for x in ys if x <= mid]
    hi = [x for x in ys if x > mid]
    if not lo or not hi:
        return None
    return c0, c1, lo, hi


def _floor_split(y):
    """Boundary (log space) between floor readings and active readings, or
    None. See the module docstring for the acceptance rules."""
    ys = sorted(y)
    n = len(ys)
    inits = [(ys[0], ys[-1]), (ys[n // 10], ys[(9 * n) // 10]),
             (ys[0], ys[n // 2]), (ys[n // 4], ys[(3 * n) // 4])]
    best = None
    for c0, c1 in inits:
        if c1 - c0 < 0.8:
            continue
        r = _two_means(ys, c0, c1)
        if r is None:
            continue
        m0, m1, lo, hi = r
        if m1 - m0 < 0.8 or len(lo) < 2:
            continue
        if math.exp(_median(lo)) > 0.15:
            continue
        if math.exp(_median(hi)) < 0.18:
            continue  # the "upper" cluster is still in the floor band
        best_gap = 0.0
        best_thr = None
        for i in range(n - 1):
            if ys[i] < m0 or ys[i + 1] > m1:
                continue
            g = ys[i + 1] - ys[i]
            if g > best_gap:
                best_gap = g
                best_thr = 0.5 * (ys[i] + ys[i + 1])
        if best_thr is None:
            best_thr = 0.5 * (m0 + m1)
        if best is None or (m1 - m0) > best[0]:
            best = (m1 - m0, best_thr)
    return best[1] if best else None


def _smooth(xs, w):
    """Centred rolling median, window w."""
    n = len(xs)
    h = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        out.append(_median(xs[lo:hi]))
    return out


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    y = [math.log(x) if x > 0 else math.log(1e-12) for x in v]

    # ---- 1. active / floor split -------------------------------------
    thr = _floor_split(y)
    active = [i for i in range(n) if y[i] > thr] if thr is not None else list(range(n))
    if thr is None:
        # No floor split found: either there is no floor (all readings are
        # active) or the whole series sits in the floor band (no active
        # readings at all). Tell them apart by counting readings clearly
        # above the floor band.
        if sum(1 for x in v if x > 0.15) < 15:
            return "insufficient_data", None
    ta = [t[i] for i in active]
    ya = [y[i] for i in active]
    m = len(ta)

    # ---- 2. rules A and B (glitches count) ---------------------------
    if m < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # ---- 3. glitch removal -------------------------------------------
    tc, yc = [], []
    for i in range(m):
        nb = [ya[j] for j in range(max(0, i - 2), min(m, i + 3)) if j != i]
        nb.sort()
        med = nb[len(nb) // 2]
        spread = nb[-1] - nb[0]
        if abs(ya[i] - med) > 1.4 and spread < 0.7:
            continue  # isolated glitch
        tc.append(ta[i])
        yc.append(ya[i])
    if len(tc) < 15:
        tc, yc = ta, ya
    span = tc[-1] - tc[0]
    if len(tc) < 15 or span < 14.0:
        return "insufficient_data", None

    # ---- 4. bin into daily-ish medians --------------------------------
    nbins = max(10, min(120, int(span / 1.0) if span >= 10 else 10))
    bw = span / nbins
    bins = {}
    for ti, yi in zip(tc, yc):
        k = int((ti - tc[0]) / bw)
        if k >= nbins:
            k = nbins - 1
        bins.setdefault(k, []).append(yi)
    keys = sorted(bins)
    tb = [tc[0] + (k + 0.5) * bw for k in keys]
    yb = [_median(bins[k]) for k in keys]
    B = len(yb)
    if B < 6:
        return "no_change", None

    pref, pref2 = [0.0], [0.0]
    for x in yb:
        pref.append(pref[-1] + x)
        pref2.append(pref2[-1] + x * x)

    # noise scale from successive differences (robust)
    diffs = sorted(abs(yb[i + 1] - yb[i]) for i in range(B - 1))
    s = (diffs[len(diffs) // 2] / 0.954) if diffs else 0.05
    if s <= 0:
        s = 0.05

    # end levels and overall change
    e0 = max(3, B // 5)
    pre_level = _median(yb[:e0])
    post_level = _median(yb[-e0:])
    D = post_level - pre_level
    se_d = s * math.sqrt(1.0 / e0 + 1.0 / e0)

    # ---- best step (2 segments) ---------------------------------------
    best_step = (float("inf"), None)
    for k in range(3, B - 2):
        e = _seg_sse(pref, pref2, 0, k) + _seg_sse(pref, pref2, k, B)
        if e < best_step[0]:
            best_step = (e, k)
    step_sse, ks = best_step

    # ---- best bump (3 segments), middle higher than both ends ---------
    best_bump = (float("inf"), None, None)
    for k1 in range(2, B - 3):
        for k2 in range(k1 + 2, B - 1):
            mid = _seg_mean(pref, k1, k2)
            if mid <= _seg_mean(pref, 0, k1) or mid <= _seg_mean(pref, k2, B):
                continue
            e = (_seg_sse(pref, pref2, 0, k1) + _seg_sse(pref, pref2, k1, k2)
                 + _seg_sse(pref, pref2, k2, B))
            if e < best_bump[0]:
                best_bump = (e, k1, k2)
    bump_sse, k1, k2 = best_bump

    # ---- spike? --------------------------------------------------------
    label = None
    onset = None
    if k1 is not None:
        mid_level = _seg_mean(pref, k1, k2)
        base = max(_seg_mean(pref, 0, k1), _seg_mean(pref, k2, B))
        height = mid_level - base
        width = k2 - k1
        if height > max(0.3, 3.0 * s) and width >= 2 and bump_sse < step_sse * 0.9:
            label = "spike_recovery"
            onset = _onset_spike(tc, yc, base, height, tb[k1])

    if label is None:
        if D <= max(0.12, 3.0 * se_d):
            label = "no_change"
            onset = None
        else:
            # step vs rise: transition width in days, from the smoothed
            # binned level. Measure the 30%-to-70% crossing (less sensitive
            # to noise at the extremes than 20%/80%): a step jumps in a few
            # days; a rise takes a large fraction of the span.
            sm = _smooth(yb, 3)
            t70 = None
            for i in range(B):
                if sm[i] >= pre_level + 0.7 * D:
                    t70 = i
                    break
            if t70 is None:
                width = span
            else:
                t30 = 0
                for i in range(t70 - 1, -1, -1):
                    if sm[i] < pre_level + 0.3 * D and (i == 0 or sm[i - 1] < pre_level + 0.3 * D):
                        t30 = i
                        break
                width = tb[t70] - tb[t30]
            if width <= max(6.0, 0.12 * span):
                label = "step_stable"
                onset = _onset_step(tc, yc, tb, yb, ks, B)
            else:
                label = "sustained_rise"
                onset = _onset_rise(tc, yc, pre_level, D, s)

    if label == "no_change":
        # ---- 5. rule C: a departure only at the very end, 2-5 readings -
        # A restart transient (which decays) does not trigger C, so the
        # suffix must stay elevated, not fall back.
        k = 0
        for i in range(len(yc) - 1, -1, -1):
            if yc[i] > pre_level + 0.7:
                k += 1
            else:
                break
        if 2 <= k <= 6:
            if len(yc) - k - 1 >= 0 and yc[len(yc) - k - 1] <= pre_level + 0.3:
                if yc[-1] >= yc[len(yc) - k] - 0.2:
                    return "insufficient_data", None
        return "no_change", None

    if onset is None:
        return label, None

    # ---- 6. confirmation (rules for a confirmed change) ---------------
    onset = min(max(onset, ta[0]), ta[-1])
    pre_n = sum(1 for x in ta if x < onset)
    pre_span = (onset - ta[0]) if pre_n else 0.0
    post_n = sum(1 for x in ta if x >= onset)
    post_span = (ta[-1] - onset) if post_n else 0.0
    if not (pre_n >= 6 and pre_span >= 9.0 and post_n >= 7 and post_span >= 12.0):
        return "insufficient_data", None
    return label, onset


def _onset_step(tc, yc, tb, yb, ks, B):
    """Find where the smoothed raw level crosses the midpoint between the
    pre-step and post-step levels (from the binned step fit) near the step
    bin; onset is the midpoint of the crossing pair."""
    if ks is None:
        return tb[B // 2]
    pref, pref2 = [0.0], [0.0]
    for x in yb:
        pref.append(pref[-1] + x)
        pref2.append(pref2[-1] + x * x)
    pre = _seg_mean(pref, 0, ks)
    post = _seg_mean(pref, ks, B)
    mid = 0.5 * (pre + post)
    rough = tb[ks]
    sm = _smooth(yc, 3)
    up = post > pre
    for i in range(len(tc)):
        if tc[i] < rough - 15.0:
            continue
        if tc[i] > rough + 15.0:
            break
        hit = sm[i] >= mid if up else sm[i] <= mid
        if hit:
            nxt = sm[i:i + 3]
            if len(nxt) >= 2 and sum(1 for x in nxt if (x >= mid if up else x <= mid)) >= 2:
                if i == 0:
                    return tc[0]
                return 0.5 * (tc[i - 1] + tc[i])
    return rough


def _onset_spike(tc, yc, base, height, rough):
    """Anchor on a clear elevation (base + 50% of the spike height) near the
    bump, then walk back to the last reading still at baseline level
    (base + 30%). Onset is the midpoint between that reading and the next."""
    sm = _smooth(yc, 3)
    hi = base + 0.5 * height
    lo = base + 0.3 * height
    lo_i = 0
    hi_i = len(tc) - 1
    for i in range(len(tc)):
        if tc[i] >= rough - 12.0:
            lo_i = i
            break
    for i in range(len(tc) - 1, -1, -1):
        if tc[i] <= rough + 12.0:
            hi_i = i
            break
    j = None
    for i in range(lo_i, hi_i + 1):
        if sm[i] >= hi:
            nxt = sm[i:i + 3]
            if len(nxt) >= 2 and sum(1 for x in nxt if x >= hi) >= 2:
                j = i
                break
    if j is None:
        return rough
    for i in range(j - 1, lo_i - 1, -1):
        if sm[i] <= lo:
            return 0.5 * (tc[i] + tc[i + 1])
    return tc[j]


def _onset_rise(tc, yc, base, D, s):
    """Anchor on a clear elevation, then walk back to the last reading still
    at baseline level (base + 10%). The reference onsets are the midpoint
    between that last baseline reading and the first clearly elevated one.
    Walking back (instead of taking the first low crossing) avoids firing on
    a correlated-noise run that sits above the baseline for days before the
    true rise. The anchor is kept above the noise floor so a noise excursion
    cannot trigger it when the rise is small."""
    sm = _smooth(yc, 3)
    hi = base + max(0.3 * D, 2.5 * s)
    lo = base + 0.1 * D
    j = None
    for i in range(len(tc)):
        if sm[i] >= hi:
            nxt = sm[i:i + 3]
            if len(nxt) >= 2 and sum(1 for x in nxt if x >= hi) >= 2:
                j = i
                break
    if j is None:
        for i in range(len(tc)):
            if sm[i] >= lo:
                nxt = sm[i:i + 3]
                if len(nxt) >= 2 and sum(1 for x in nxt if x >= lo) >= 2:
                    return 0.5 * (tc[i - 1] + tc[i]) if i > 0 else tc[0]
        return tc[-1]
    for i in range(j - 1, -1, -1):
        # require two consecutive baseline readings so a single noise dip
        # during the rise does not stop the walk-back early
        if sm[i] <= lo and (i == 0 or sm[i - 1] <= lo):
            return 0.5 * (tc[i] + tc[i + 1])
    return tc[j]


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [f for f in os.listdir(inp) if f.endswith(".in")]
    except OSError:
        names = []
    os.makedirs(outp, exist_ok=True)
    for name in names:
        try:
            with open(os.path.join(inp, name), "r", encoding="utf-8") as fh:
                d = json.load(fh)
            label, onset = classify(d["timestamps"], d["values"])
        except Exception:
            label, onset = "no_change", None
        stem = name[:-3]
        with open(os.path.join(outp, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
