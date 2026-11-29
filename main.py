#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input) and
writes {"label": ..., "onset_time": ...} per case to MAKEFUN_OUTPUT_DIR.
Python 3.13 standard library only. Deterministic, O(N log N).

Method (all work in log10 amplitude space, where level shifts are additive):
 1. inactive floor blocks: long runs far below the early active level are
    removed from the active set (recurring operating levels alternate in
    many short runs instead, so they are kept).
 2. isolated glitches are dropped for level estimation only; their
    timestamps stay active for the insufficient-data rules.
 3. rules A (<15 active readings) and B (active span < 14 days).
 4. spike: an interval where the rolling high quantile rises well above
    its low quartile and later returns toward the baseline (a partially
    recovering spike is truncated at the drop below 65% of the peak).
 5. step: best single split of the time-weighted rolling level series
    (average of the low/high rolling quantiles, immune to a mix change),
    refined to the sharpest local jump in either mode; rise: best
    flat+linear and flat+quadratic hinge breakpoints (prefix sums, scaled
    hinge). The two are compared by BIC and gated by size, abruptness,
    quantile shift (both distribution extremes must move comparably, so
    a mere operating-level mix change is not a step) and by the
    confirmation rules. A rise onset is refined with rolling slopes,
    unless the level is already clearly climbing at the hinge breakpoint.
 6. rule C: a clear departure whose post-onset tail spans < 7 days (or is
    otherwise unconfirmable) is insufficient_data, never a change.
"""
import json, math, os
from bisect import bisect_left, bisect_right
from statistics import median


def quant(vals, p):
    s = sorted(vals)
    n = len(s)
    if n == 1:
        return s[0]
    h = p * (n - 1)
    lo = int(h)
    hi = lo + 1 if lo + 1 < n else lo
    f = h - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def solve3(a, b):
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            return None
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, 3):
            f = m[r][c] / m[c][c]
            for k in range(c, 4):
                m[r][k] -= f * m[c][k]
    x = [0.0] * 3
    for r in (2, 1, 0):
        x[r] = (m[r][3] - sum(m[r][k] * x[k] for k in range(r + 1, 3))) / m[r][r]
    return x


def classify(t, v):
    n = len(t)
    y = [math.log10(x) for x in v]
    # ---- early active level (75th pct of first 10 days: robust when the
    # first days hold floor readings or two operating levels)
    t0 = t[0]
    early = [y[i] for i in range(n) if t[i] <= t0 + 10.0]
    if len(early) < 4:
        early = y[:min(6, n)]
    bref = quant(early, 0.75)
    # ---- inactive floor blocks: runs far below the early level. Many
    # separate low runs mean recurring operating levels, not floor.
    cand = [yy < bref - 0.5 for yy in y]
    runs = []
    i = 0
    while i < n:
        if cand[i]:
            j = i
            while j + 1 < n and cand[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    floor = [False] * n
    if len(runs) < 6:
        for a, b in runs:
            if b - a + 1 >= 3:
                seg = y[a:b + 1]
                if max(seg) - min(seg) <= 0.6:
                    for k in range(a, b + 1):
                        floor[k] = True
    act = [i for i in range(n) if not floor[i]]
    # ---- rule A: fewer than 15 active readings
    if len(act) < 15:
        return 'insufficient_data', None
    ta = [t[i] for i in act]
    # ---- rule B: active span under 14 days
    if ta[-1] - ta[0] < 14.0:
        return 'insufficient_data', None
    ya = [y[i] for i in act]
    m = len(ya)
    # ---- isolated glitches: deviate from both neighbours, neighbours agree
    gl = [False] * m
    for i in range(1, m - 1):
        if (abs(ya[i] - ya[i - 1]) > 0.35 and abs(ya[i] - ya[i + 1]) > 0.35
                and abs(ya[i - 1] - ya[i + 1]) < 0.25):
            gl[i] = True
    if m >= 3:
        if abs(ya[0] - ya[1]) > 0.35 and abs(ya[1] - ya[2]) < 0.25:
            gl[0] = True
        if abs(ya[-1] - ya[-2]) > 0.35 and abs(ya[-2] - ya[-3]) < 0.25:
            gl[-1] = True
    ct = [ta[i] for i in range(m) if not gl[i]]
    cy = [ya[i] for i in range(m) if not gl[i]]
    if len(ct) < 10:
        ct, cy = ta, ya
    N = len(ct)
    # ---- noise level from rolling-median residuals
    res = []
    for i in range(N):
        lo = i - 3 if i >= 3 else 0
        hi = i + 4 if i + 4 <= N else N
        res.append(abs(cy[i] - median(cy[lo:hi])))
    sig = 1.4826 * median(res)
    sig = 0.01 if sig < 0.01 else (0.5 if sig > 0.5 else sig)
    th_q = max(0.05, 2 * sig)
    # ---- prefix sums over the cleaned series
    def pref(f):
        s = [0.0]
        a = 0.0
        for x in f:
            a += x
            s.append(a)
        return s
    Sy = pref(cy)
    Syy = pref([v * v for v in cy])
    St = pref(ct)
    Stt = pref([x * x for x in ct])
    Sttt = pref([x * x * x for x in ct])
    Stttt = pref([x * x * x * x for x in ct])
    Sty = pref([ct[i] * cy[i] for i in range(N)])
    Stty = pref([ct[i] * ct[i] * cy[i] for i in range(N)])
    tot_y = Sy[N]
    tot_yy = Syy[N]
    sse0 = tot_yy - N * (tot_y / N) ** 2
    # candidate split indices: >=6 pre readings spanning >=10 days
    lo_k = 6
    while lo_k < N - 1 and ct[lo_k - 1] - ct[0] < 10.0:
        lo_k += 1
    hi_k = N - 2
    if lo_k > hi_k:
        return 'insufficient_data', None

    def search(fit):
        span = hi_k - lo_k
        step = max(1, span // 1200)
        best = None
        k = lo_k
        while k <= hi_k:
            r = fit(k)
            if r is not None and (best is None or r[0] < best[0]):
                best = r
            k += step
        if best is None:
            return None
        bk = best[1]
        for k in range(max(lo_k, bk - 2 * step), min(hi_k, bk + 2 * step) + 1):
            r = fit(k)
            if r is not None and r[0] < best[0]:
                best = r
        return best

    def fit_step(k):
        n1 = k
        n2 = N - k
        s1 = Sy[k]
        s2 = tot_y - s1
        m1 = s1 / n1
        m2 = s2 / n2
        sse = (Syy[k] - n1 * m1 * m1) + ((tot_yy - Syy[k]) - n2 * m2 * m2)
        return (sse, k, m1, m2)

    def fit_rise(k, quad):
        tau = ct[k]
        n2 = N - k
        T = ct[-1] - tau
        if T <= 0:
            return None
        st = St[N] - St[k]
        stt = Stt[N] - Stt[k]
        sy2 = tot_y - Sy[k]
        sty2 = Sty[N] - Sty[k]
        W1 = (st - n2 * tau) / T
        W2 = (stt - 2 * tau * st + n2 * tau * tau) / (T * T)
        YW = (sty2 - tau * sy2) / T
        if not quad:
            det = N * W2 - W1 * W1
            if det <= 1e-9:
                return None
            b0 = (tot_y * W2 - W1 * YW) / det
            A = (N * YW - W1 * tot_y) / det
            if A <= 0:
                return None
            sse = (tot_yy - 2 * b0 * tot_y - 2 * A * YW + b0 * b0 * N
                   + 2 * b0 * A * W1 + A * A * W2)
            return (sse, k, b0, A, 0.0)
        sttt = Sttt[N] - Sttt[k]
        stttt = Stttt[N] - Stttt[k]
        stty = Stty[N] - Stty[k]
        W3 = (sttt - 3 * tau * stt + 3 * tau * tau * st
              - n2 * tau ** 3) / (T ** 3)
        W4 = (stttt - 4 * tau * sttt + 6 * tau * tau * stt
              - 4 * tau ** 3 * st + n2 * tau ** 4) / (T ** 4)
        YW2 = (stty - 2 * tau * sty2 + tau * tau * sy2) / (T * T)
        sol = solve3([[N, W1, W2], [W1, W2, W3], [W2, W3, W4]],
                     [tot_y, YW, YW2])
        if sol is None:
            return None
        b0, A, C = sol
        if A < -0.05 or A + C <= 0 or A + 2 * C <= 0:
            return None
        sse = (tot_yy - 2 * (b0 * tot_y + A * YW + C * YW2)
               + b0 * b0 * N + A * A * W2 + C * C * W4
               + 2 * b0 * A * W1 + 2 * b0 * C * W2 + 2 * A * C * W3)
        return (sse, k, b0, A, C)

    # ---- rolling quantiles (level tracking; the average of the low and
    # high quantiles tracks the overall level and is immune to a change
    # in the operating-level mix, which can hide a step from either one
    # alone). Count window of 9 readings, time-capped so a long sampling
    # gap does not mix readings from both sides of the gap.
    L25 = []
    L75 = []
    for i in range(N):
        lo = i - 4 if i >= 4 else 0
        hi = i + 4 if i + 4 < N else N - 1
        seg = [cy[k] for k in range(lo, hi + 1)
               if abs(ct[k] - ct[i]) <= 10.0]
        if len(seg) < 3:
            lo = i - 2 if i >= 2 else 0
            hi = i + 2 if i + 2 < N else N - 1
            seg = cy[lo:hi + 1]
        s = sorted(seg)
        e = len(s) - 1
        L25.append(s[int(0.25 * e)])
        L75.append(s[int(0.75 * e)])
    LV = [(L25[i] + L75[i]) / 2.0 for i in range(N)]
    # prefix sums over the level series, TIME-weighted so a dense burst
    # of readings does not outweigh the rest of the series: each reading
    # counts for the time span it represents
    wts = []
    for i in range(N):
        a = ct[i - 1] if i > 0 else ct[i]
        b = ct[i + 1] if i + 1 < N else ct[i]
        wts.append((b - a) / 2.0 if b > a else 1.0)
    SW = pref(wts)
    SWy = pref([wts[i] * LV[i] for i in range(N)])
    SWyy = pref([wts[i] * LV[i] * LV[i] for i in range(N)])
    tot_w = SW[N]
    tot_wy = SWy[N]
    tot_wyy = SWyy[N]

    def fit_step_L(k):
        w1 = SW[k]
        w2 = tot_w - w1
        if w1 <= 0 or w2 <= 0:
            return None
        m1 = SWy[k] / w1
        m2 = (tot_wy - SWy[k]) / w2
        sse = (SWyy[k] - w1 * m1 * m1) + ((tot_wyy - SWyy[k]) - w2 * m2 * m2)
        return (sse, k, m1, m2)

    eidx = [i for i in range(N) if ct[i] <= ct[0] + 10.0]
    if len(eidx) < 4:
        eidx = list(range(min(6, N)))
    # high-mode baseline: low quantile of the rolling high quantile over the
    # whole series (the high operating level, present most of the time)
    b75 = quant(L75, 0.25)
    early_med = median([cy[i] for i in eidx])

    def confirmed(onset):
        pre = [x for x in ta if x < onset]
        post = [x for x in ta if x >= onset]
        if len(pre) < 6 or len(post) < 7:
            return False
        return (pre[-1] - pre[0] >= 10.0) and (post[-1] - post[0] >= 14.0)

    def tail_span(onset):
        pre = [x for x in ta if x < onset]
        post = [x for x in ta if x >= onset]
        if not pre or not post:
            return 999.0
        return ta[-1] - (pre[-1] + post[0]) / 2.0

    def qshift(tau):
        pre = [cy[i] for i in range(N) if ct[i] < tau]
        post = [cy[i] for i in range(N)
                if ct[i] > tau + 0.6 * (ct[-1] - tau)]
        if len(pre) < 5 or len(post) < 5:
            return None
        return (quant(post, 0.25) - quant(pre, 0.25),
                quant(post, 0.75) - quant(pre, 0.75))

    def qok(qs):
        # both distribution extremes must move up by a comparable amount:
        # a mere operating-level mix change moves one extreme a lot and
        # the other barely (or not at all). Uncomputable means the split
        # is too early/late to validate, so reject it.
        if qs is None:
            return False
        a, b = qs
        if a < th_q or b < th_q:
            return False
        lo = a if a < b else b
        hi = b if a < b else a
        return lo >= 0.4 * hi or hi - lo <= 0.15

    # ---- spike: the high quantile rises above the high mode, most raw
    # readings in the interval are above it too, then it returns
    th_sp = max(0.2, 4 * sig)
    spike = None
    i = 0
    while i < N:
        if L75[i] - b75 > th_sp:
            j = i
            while j + 1 < N and L75[j + 1] - b75 > th_sp:
                j += 1
            if ct[j] - ct[i] > 30.0:
                # a partially-recovering spike keeps the level above the
                # threshold afterwards: truncate at the drop below half
                # the peak, so the spike itself is what gets judged
                pk = max(L75[i:j + 1]) - b75
                p = i
                for q in range(i, j + 1):
                    if L75[q] - b75 > L75[p] - b75:
                        p = q
                d = None
                for q in range(p + 1, j + 1):
                    if (q + 2 <= j
                            and all(L75[r] - b75 < 0.65 * pk
                                    for r in range(q, q + 3))):
                        d = q
                        break
                if d is not None:
                    j = d - 1
            if (j - i + 1 >= 4 and ct[j] - ct[i] >= 1.5
                    and ct[j] - ct[i] <= 30.0 and j + 1 < N):
                peak = max(L75[i:j + 1]) - b75
                rec = list(range(j + 1, min(N, j + 13)))
                if len(rec) >= 6:
                    p75 = median([L75[k] - b75 for k in rec])
                    lim = max(0.15, 0.75 * peak)
                    pre_ok = True
                    if i >= 6:
                        q75 = median([L75[k] - b75 for k in range(i - 6, i)])
                        pre_ok = abs(q75) <= 0.15
                    thr_raw = b75 + th_sp / 2
                    frac = (sum(1 for k in range(i, j + 1)
                                if cy[k] > thr_raw) / (j - i + 1))
                    if p75 <= lim and pre_ok and frac >= 0.35:
                        on = None
                        for j0 in range(max(0, i - 3), min(j + 1, N - 1)):
                            if (cy[j0] > thr_raw
                                    and cy[j0 + 1] > thr_raw):
                                on = ((ct[j0 - 1] + ct[j0]) / 2.0
                                      if j0 > 0 else ct[j0])
                                break
                        if on is None:
                            on = ((ct[i - 1] + ct[i]) / 2.0
                                  if i > 0 else ct[i])
                        if spike is None or peak > spike[1]:
                            spike = (on, peak)
            i = j + 1
        else:
            i += 1
    if spike is not None and confirmed(spike[0]):
        return 'spike_recovery', spike[0]

    # ---- step and rise fits
    st = search(fit_step)
    rl = search(lambda k: fit_rise(k, False))
    rq = search(lambda k: fit_rise(k, True))
    lnN = math.log(N)

    def bic(r, p):
        return N * math.log(max(r[0], 1e-12) / N) + p * lnN

    step_ok = None
    stL = search(fit_step_L)
    if stL is not None:
        # the level fit is smeared by the rolling window, so refine the
        # split on the level series: the split with the largest local jump
        # in either operating mode (mean of 4 readings each side) near
        # the fitted split -- the two modes can transition days apart,
        # so the sharper one pins the onset
        k0 = stL[1]
        k = k0
        best_lj = -1.0
        for kk in range(max(4, k0 - 10), min(N - 4, k0 + 10) + 1):
            if abs(ct[kk] - ct[k0]) > 10.0:
                continue
            lj = max(sum(L25[kk:kk + 4]) / 4.0
                     - sum(L25[kk - 4:kk]) / 4.0,
                     sum(L75[kk:kk + 4]) / 4.0
                     - sum(L75[kk - 4:kk]) / 4.0)
            if lj > best_lj:
                best_lj = lj
                k = kk
        sse, kk, m1, m2 = fit_step(k)
        delta = m2 - m1
        if delta > 0:
            n1 = k
            n2 = N - k
            se = sig * math.sqrt(1.0 / n1 + 1.0 / n2)
            qs = qshift(ct[k])
            # onset: across a sampling gap the transition most likely
            # sits at the gap's end (restart), not its midpoint
            if ct[k] - ct[k - 1] > 3.0:
                tau_s = ct[k] - 1.0
            else:
                tau_s = (ct[k - 1] + ct[k]) / 2.0
            if (delta >= max(0.05, 2.5 * sig, 4 * se)
                    and best_lj >= 0.25 * delta
                    and m2 - early_med >= max(0.05, 2 * sig)
                    and qok(qs)):
                step_ok = (bic((sse, k, m1, m2), 3), tau_s,
                           (sse, k, m1, m2))

    rise_ok = None
    best_rise = None
    best_is_quad = False
    for r, p, isq in ((rl, 3, False), (rq, 4, True)):
        if r is not None and (best_rise is None or bic(r, p) < best_rise[0]):
            best_rise = (bic(r, p), r)
            best_is_quad = isq
    if best_rise is not None:
        r = best_rise[1]
        sse, k, b0, A, C = r
        end_elev = A + C
        tau = ct[k]
        qs = qshift(tau)
        if (end_elev >= max(0.12, 4 * sig)
                and b0 + end_elev - early_med >= max(0.05, 2 * sig)
                and qok(qs)):
            rise_ok = (best_rise[0], tau, r)

    if step_ok is not None and rise_ok is not None:
        # closer model wins; a still-rising tail favours the rise
        if rise_ok[0] < step_ok[0]:
            label, onset = 'sustained_rise', rise_ok[1]
        else:
            label, onset = 'step_stable', step_ok[1]
    elif step_ok is not None:
        label, onset = 'step_stable', step_ok[1]
    elif rise_ok is not None:
        label, onset = 'sustained_rise', rise_ok[1]
    else:
        # no confirmed shape: a late clear departure is rule C, else flat
        if st is not None:
            sse, k, m1, m2 = st
            if m2 - m1 >= max(0.15, 3 * sig):
                on = (ct[k - 1] + ct[k]) / 2.0
                if tail_span(on) < 7.0:
                    return 'insufficient_data', None
        return 'no_change', None

    if label == 'sustained_rise':
        # refine the onset with rolling slopes: a level switch or drift
        # before the onset biases the hinge fit early, but only a sustained
        # slope is a rise, so find where the slope first stays above half
        # the late rise slope. A +-10 day window averages out cycles and
        # turns a level switch into a small slope bump.
        W = 10.0
        sl = []
        for i in range(N):
            lo = bisect_left(ct, ct[i] - W)
            hi = bisect_right(ct, ct[i] + W) - 1
            if hi - lo + 1 < 7:
                lo = i - 3 if i >= 3 else 0
                hi = i + 3 if i + 3 < N else N - 1
            nw = hi - lo + 1
            stw = St[hi + 1] - St[lo]
            sttw = Stt[hi + 1] - Stt[lo]
            syw = Sy[hi + 1] - Sy[lo]
            styw = Sty[hi + 1] - Sty[lo]
            den = nw * sttw - stw * stw
            sl.append((nw * styw - stw * syw) / den if den > 1e-12 else 0.0)
        late = sl[int(N * 0.75):]
        s_rise = quant(late, 0.75) if late else 0.0

        def cross(fac):
            # first index where the slope stays above fac*s_rise for the
            # next 10 days (a cycle's upswing is shorter than that once
            # the +-10 day window has averaged a full period)
            thr = fac * s_rise
            for i in range(N):
                if sl[i] > thr:
                    j1 = bisect_right(ct, ct[i] + 10.0)
                    seg = sl[i:j1]
                    if (len(seg) >= 3
                            and sum(1 for x in seg if x > thr)
                            >= 0.7 * len(seg)):
                        return ct[i]
            return None

        slope_on = None
        if s_rise > 0:
            # if the rise is already under way at the hinge tau (the
            # smoothed level keeps climbing from just after tau to
            # 10-15 days later), the hinge tau is the onset: level
            # switches can push the slope crossing late, and a two-stage
            # rise's first stage is slower than half the late slope, so
            # the crossing lands in the second stage. A hinge tau that
            # is merely a level switch or drift plateaus instead.
            early = [LV[i] for i in range(N)
                     if onset <= ct[i] <= onset + 5.0]
            late = [LV[i] for i in range(N)
                    if onset + 10.0 <= ct[i] <= onset + 15.0]
            lv_rise = (median(late) - median(early)
                       if len(early) >= 2 and len(late) >= 2 else 0.0)
            # trust the hinge tau when the level clearly keeps climbing
            # after it, or when the winning model is a quadratic hinge
            # whose linear term is substantial (the rise starts with a
            # real slope there, as in a two-stage rise) -- a purely
            # quadratic rise starts flat, so its hinge tau is unreliable
            trust = lv_rise >= 0.08
            if not trust and best_is_quad and lv_rise >= 0.06:
                r = best_rise[1]
                A, C = r[3], r[4]
                if A + C > 0 and A >= 0.2 * (A + C):
                    trust = True
            if not trust:
                slope_on = cross(0.5)
        if (slope_on is not None and onset - 5.0 <= slope_on
                and slope_on - onset <= 25.0):
            onset = slope_on

    # ---- confirmation / rule C on the chosen change
    if not confirmed(onset):
        return 'insufficient_data', None
    if tail_span(onset) < 7.0:
        return 'insufficient_data', None
    return label, onset


def main():
    inp = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outp = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(outp, exist_ok=True)
    for fn in sorted(os.listdir(inp)):
        if not fn.endswith('.in'):
            continue
        with open(os.path.join(inp, fn), encoding='utf-8') as f:
            d = json.load(f)
        label, onset = classify(d['timestamps'], d['values'])
        if onset is not None:
            lo = d['timestamps'][0]
            hi = d['timestamps'][-1]
            onset = round(min(max(onset, lo), hi), 4)
        with open(os.path.join(outp, fn[:-3] + '.out'), 'w',
                  encoding='utf-8') as f:
            f.write(json.dumps({'label': label, 'onset_time': onset}) + '\n')


if __name__ == '__main__':
    main()
