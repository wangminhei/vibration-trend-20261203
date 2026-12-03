import json
import math
import os
import statistics


def median(xs):
    n = len(xs)
    if n == 0:
        return 0.0
    s = sorted(xs)
    m = n // 2
    return s[m] if n & 1 else 0.5 * (s[m - 1] + s[m])


def mad(xs, med=None):
    if not xs:
        return 0.0
    if med is None:
        med = median(xs)
    return 1.4826 * median([abs(x - med) for x in xs])


def split_active(ts, vs):
    """Exclude low inactive floor readings using 1D log-space bimodal (Otsu) split."""
    n = len(vs)
    if n < 4:
        return list(ts), list(vs), [False] * n
    sv = sorted(vs)
    p75 = sv[int(0.75 * (n - 1))]
    logs = [math.log(max(v, 1e-12)) for v in sv]
    # Prefix sums for O(1) Otsu between-class variance
    ps = [0.0] * (n + 1)
    ps2 = [0.0] * (n + 1)
    for i, x in enumerate(logs):
        ps[i + 1] = ps[i] + x
        ps2[i + 1] = ps2[i] + x * x

    def var_sum(l, r):
        cnt = r - l
        if cnt <= 0:
            return 0.0
        s1 = ps[r] - ps[l]
        s2 = ps2[r] - ps2[l]
        return max(0.0, s2 - (s1 * s1) / cnt)

    tot_var = var_sum(0, n)
    best_score = -1.0
    thresh = -1.0
    lim = int(0.88 * (n - 1))
    for i in range(lim):
        if sv[i] > 0.42 * p75:
            break
        if sv[i] <= 0:
            continue
        ratio = sv[i + 1] / sv[i]
        if ratio < 1.38:
            continue
        m_lo = ps[i + 1] / (i + 1)
        m_hi = (ps[n] - ps[i + 1]) / (n - i - 1)
        # Inactive floor must be far below the active readings (at least ~2.5x lower in median/mean)
        if m_hi - m_lo < 0.90:
            continue
        # Check local separation: inactive cluster should be tight
        within = var_sum(0, i + 1) + var_sum(i + 1, n)
        r2 = 1.0 - within / tot_var if tot_var > 1e-12 else 0.0
        if r2 < 0.45 and ratio < 2.15:
            continue
        # Favor clean multiplicative gap + strong variance reduction
        sc = math.log(ratio) + 1.5 * r2
        if sc > best_score:
            best_score = sc
            thresh = math.sqrt(sv[i] * sv[i + 1])
    if thresh < 0:
        return list(ts), list(vs), [False] * n
    at, av = [], []
    was_inactive_before = []
    prev_inactive = False
    for t, v in zip(ts, vs):
        if v <= thresh:
            prev_inactive = True
        else:
            at.append(t)
            av.append(v)
            was_inactive_before.append(prev_inactive)
            prev_inactive = False
    return at, av, was_inactive_before


def filter_glitches(ts, vs, after_inactive):
    """Remove isolated 1-point sensor glitches; return indices of clean active points."""
    n = len(vs)
    if n < 5:
        return list(range(n))
    ys = [math.log(max(v, 1e-12)) for v in vs]
    clean = []
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        nbrs = [ys[j] for j in range(lo, hi) if j != i]
        nb_med = median(nbrs)
        nb_mad = max(mad(nbrs, nb_med), 0.04)
        # Isolated high spike relative to both immediate neighbors
        if 0 < i < n - 1:
            if ys[i] - max(ys[i - 1], ys[i + 1]) > max(0.55, 4.5 * nb_mad):
                continue
        elif i == n - 1:
            if ys[i] - ys[i - 1] > max(0.70, 5.5 * nb_mad):
                continue
        elif i == 0:
            if ys[0] - ys[1] > max(0.70, 5.5 * nb_mad):
                continue
        # Restart transient: single elevated point right after inactive period that immediately drops back
        if after_inactive[i] and i + 1 < n and ys[i] - ys[i + 1] > max(0.40, 3.5 * nb_mad):
            continue
        clean.append(i)
    return clean if len(clean) >= 6 else list(range(n))


def rolling_med3(ys):
    n = len(ys)
    if n < 3:
        return list(ys)
    out = [ys[0]]
    for i in range(1, n - 1):
        a, b, c = ys[i - 1], ys[i], ys[i + 1]
        if a > b:
            a, b = b, a
        if b > c:
            b, c = c, b
        if a > b:
            a, b = b, a
        out.append(b)
    out.append(ys[-1])
    return out


def ols_slope(ts, ys):
    n = len(ts)
    if n < 2:
        return 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    num = sum((t - mt) * (y - my) for t, y in zip(ts, ys))
    den = sum((t - mt) ** 2 for t in ts)
    return num / den if den > 1e-12 else 0.0


def classify(ts, vs):
    at, av, after_inact = split_active(ts, vs)
    n_act = len(at)
    # Rules A & B
    if n_act < 15 or (at[-1] - at[0]) < 14.0:
        return "insufficient_data", None

    clean_idx = filter_glitches(at, av, after_inact)
    ct = [at[i] for i in clean_idx]
    cv = [av[i] for i in clean_idx]
    cy = [math.log(max(v, 1e-12)) for v in cv]
    m = len(ct)

    # Downsample for O(M) changepoint search if very large
    if m > 300:
        step = m / 300.0
        idxs = [min(m - 1, int(k * step)) for k in range(300)]
        if idxs[-1] != m - 1:
            idxs[-1] = m - 1
    else:
        idxs = list(range(m))

    st = [ct[i] for i in idxs]
    sy = [cy[i] for i in idxs]
    sm = len(st)
    smed = rolling_med3(sy)

    # Prefix sums for O(1) segment mean / SSE
    py = [0.0] * (sm + 1)
    py2 = [0.0] * (sm + 1)
    for i in range(sm):
        py[i + 1] = py[i] + sy[i]
        py2[i + 1] = py2[i] + sy[i] * sy[i]

    def seg_sse(l, r):
        cnt = r - l
        if cnt <= 0:
            return 0.0
        s1 = py[r] - py[l]
        s2 = py2[r] - py2[l]
        return max(0.0, s2 - (s1 * s1) / cnt)

    total_sse = seg_sse(0, sm)

    # Valid onset indices in downsampled array (mapping back to full active counts/spans)
    valid_onsets = []
    for k in range(1, sm - 1):
        orig_i = clean_idx[idxs[k]]
        # Confirmed change requires >=6 active readings strictly before spanning >=10d,
        # and >=7 active readings at/after spanning >=14d
        if orig_i >= 6 and (at[orig_i - 1] - at[0]) >= 10.0 and (n_act - orig_i) >= 7 and (at[-1] - at[orig_i]) >= 14.0:
            valid_onsets.append(k)

    best_step_gain = -1.0
    best_step_k = -1
    for k in valid_onsets:
        m_pre = (py[k] - py[0]) / k
        m_post = (py[sm] - py[k]) / (sm - k)
        if m_post <= m_pre:
            continue
        gain = total_sse - (seg_sse(0, k) + seg_sse(k, sm))
        if gain > best_step_gain:
            best_step_gain = gain
            best_step_k = k

    # Also search spike-and-recovery (3-segment: pre, elevated window [k..j], post)
    best_spike_gain = -1.0
    best_spike_kj = (-1, -1)
    for k in valid_onsets:
        m_pre = py[k] / k
        # Check candidate peak window endings j
        for j in range(k + 2, sm - 2):
            if st[j] - st[k] < 1.5:
                continue
            m_mid = (py[j + 1] - py[k]) / (j + 1 - k)
            m_tail = (py[sm] - py[j + 1]) / (sm - (j + 1))
            if m_mid <= m_pre + 0.15:
                continue
            # Must recover significantly toward pre baseline
            if m_tail - m_pre > 0.50 * (m_mid - m_pre):
                continue
            sse3 = seg_sse(0, k) + seg_sse(k, j + 1) + seg_sse(j + 1, sm)
            gain = total_sse - sse3
            if gain > best_spike_gain:
                best_spike_gain = gain
                best_spike_kj = (k, j)

    # Also fit piecewise-linear hinge model: y = c0 (t < tk), y = c0 + b*(t - tk) (t >= tk), b > 0
    best_hinge_gain = -1.0
    best_hinge_k = -1
    for k in valid_onsets:
        tk = st[k]
        # Solve 2x2 least squares for y ~ c0 + b * h_i where h_i = max(0, t_i - tk)
        sh = 0.0
        sh2 = 0.0
        shy = 0.0
        for i in range(k, sm):
            h = st[i] - tk
            sh += h
            sh2 += h * h
            shy += h * sy[i]
        sy_all = py[sm]
        det = sm * sh2 - sh * sh
        if det <= 1e-12:
            continue
        b = (sm * shy - sh * sy_all) / det
        if b <= 0.0:
            continue
        c0 = (sy_all - b * sh) / sm
        # Compute SSE = sum((y_i - c0 - b*h_i)^2) in O(1) using prefix sums!
        sse_h = py2[sm] - 2.0 * c0 * sy_all - 2.0 * b * shy + sm * c0 * c0 + 2.0 * c0 * b * sh + b * b * sh2
        gain = total_sse - max(0.0, sse_h)
        if gain > best_hinge_gain:
            best_hinge_gain = gain
            best_hinge_k = k

    # Evaluate whether we have a confirmed change
    confirmed = None
    # Check spike_recovery first if its 3-segment fit beats 2-segment significantly
    if best_spike_kj[0] >= 0 and best_spike_gain > max(best_step_gain, best_hinge_gain) * 1.05:
        k, j = best_spike_kj
        pre_ys = sy[:k]
        mid_ys = sy[k:j + 1]
        tail_ys = sy[j + 1:]
        pre_med = median(pre_ys)
        pre_mad = max(mad(pre_ys, pre_med), 0.03)
        mid_med = median(mid_ys)
        tail_med = median(tail_ys)
        peak_val = max(rolling_med3(mid_ys))
        elev = max(mid_med - pre_med, peak_val - pre_med)
        if elev >= max(0.18, 3.5 * pre_mad) and (tail_med - pre_med) <= 0.55 * elev:
            confirmed = ("spike_recovery", k, pre_med, pre_mad, elev)

    if confirmed is None and best_step_k >= 0:
        k = best_step_k
        pre_ys = sy[:k]
        post_ys = sy[k:]
        post_ts = st[k:]
        pre_med = median(pre_ys)
        pre_mad = max(mad(pre_ys, pre_med), 0.03)
        post_med = median(post_ys)
        delta = post_med - pre_med
        p_sm = rolling_med3(post_ys)
        peak_val = max(p_sm)
        n_post = len(post_ys)
        q2_med = median(post_ys[n_post // 4:max(n_post // 4 + 1, n_post // 2)])
        q4_med = median(post_ys[max(0, (3 * n_post) // 4):])
        elev = max(delta, q4_med - pre_med, peak_val - pre_med)

        if elev >= max(0.16, 3.5 * pre_mad):
            if peak_val - pre_med >= max(0.22, 4.0 * pre_mad) and (q4_med - pre_med) <= 0.45 * (peak_val - pre_med):
                confirmed = ("spike_recovery", k, pre_med, pre_mad, peak_val - pre_med)
            else:
                h2_start = n_post // 3
                slope_late = ols_slope(post_ts[h2_start:], post_ys[h2_start:])
                span_late = max(1.0, post_ts[-1] - post_ts[h2_start])
                late_gain = slope_late * span_late
                overall_slope = ols_slope(post_ts, post_ys)
                overall_gain = overall_slope * max(1.0, post_ts[-1] - post_ts[0])
                is_rise = (
                    (q4_med - q2_med >= max(0.18 * (q4_med - pre_med), 0.14) and late_gain >= 0.12)
                    or (overall_gain >= 0.45 and late_gain >= 0.10)
                    or (best_hinge_k >= 0 and best_hinge_gain > best_step_gain * 1.12 and late_gain >= 0.08)
                )
                if is_rise:
                    k_use = best_hinge_k if best_hinge_k >= 0 else k
                    pre_med_h = median(sy[:k_use])
                    pre_mad_h = max(mad(sy[:k_use], pre_med_h), 0.03)
                    confirmed = ("sustained_rise", k_use, pre_med_h, pre_mad_h, q4_med - pre_med_h)
                else:
                    confirmed = ("step_stable", k, pre_med, pre_mad, delta)

    if confirmed is not None:
        label, k_ds, pre_med, pre_mad, elev = confirmed
        orig_c = idxs[k_ds]
        if label == "sustained_rise":
            # Walk forward from hinge k_ds until the smoothed signal clearly leaves pre-onset noise band
            c_sm = rolling_med3(cy)
            dep_thr = pre_med + max(0.11 * elev, 2.0 * pre_mad, 0.12)
            start_c = orig_c
            while start_c < m - 7 and (cy[start_c] < dep_thr or c_sm[start_c] < dep_thr):
                start_c += 1
            # Step back one point if the immediate preceding point already began the climb
            if start_c > orig_c and cy[start_c - 1] > pre_med + max(0.08 * elev, 1.5 * pre_mad):
                start_c -= 1
            a_idx = clean_idx[start_c]
            onset_t = 0.5 * (at[a_idx - 1] + at[a_idx]) if a_idx > 0 else at[a_idx]
        else:
            c_sm = rolling_med3(cy)
            dep_thr = pre_med + max(0.28 * elev, 2.5 * pre_mad, 0.12)
            start_c = orig_c
            while start_c > 6 and cy[start_c - 1] >= dep_thr and c_sm[start_c - 1] >= pre_med + 0.15 * elev:
                start_c -= 1
            while start_c < m - 7 and cy[start_c] < dep_thr and cy[start_c + 1] >= dep_thr:
                start_c += 1
            a_idx = clean_idx[start_c]
            onset_t = 0.5 * (at[a_idx - 1] + at[a_idx]) if a_idx > 0 else at[a_idx]
        onset_t = max(ts[0], min(ts[-1], onset_t))
        return label, round(onset_t, 6)

    # Rule C: unconfirmed tail upward departure (2..5 elevated clean active readings at very end, < 7 days)
    base_med = median(cy[:-5])
    base_mad = max(mad(cy[:-5], base_med), 0.03)
    tail_thr = base_med + max(0.20, 4.0 * base_mad)
    for k_tail in range(5, 1, -1):
        if m - k_tail < 6:
            continue
        tail_vals = cy[m - k_tail:]
        if all(y >= tail_thr for y in tail_vals):
            # Ensure preceding point is not elevated
            if cy[m - k_tail - 1] < tail_thr:
                first_tail_a = clean_idx[m - k_tail]
                last_pre_a = clean_idx[m - k_tail - 1]
                mid_t = 0.5 * (at[last_pre_a] + at[first_tail_a])
                if (at[-1] - mid_t) < 7.0:
                    return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for fn in sorted(os.listdir(in_dir)):
        if not fn.endswith(".in"):
            continue
        stem = fn[:-3]
        with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = classify(data["timestamps"], data["values"])
        out_obj = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, f"{stem}.out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out_obj) + "\n")


if __name__ == "__main__":
    main()
