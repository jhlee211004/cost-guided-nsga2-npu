"""Sequential frequency optimization with discretized time; transition overhead excluded."""
import argparse
import time

import numpy as np

import energy as EN
import problem as PR
import shapes as SH

INF = np.inf


def build_front(prob, cands, bin_us=0.5, t_hi_us=None):
    """Lower-envelope front over the candidate sets.  Returns [(us, mJ)]."""
    cells = []
    for i, cl_ in enumerate(cands):
        row = []
        for g in cl_:
            c = prob.cell(i, g)
            if c is not None:
                row.append(c)
        if not row:
            raise RuntimeError(f"레이어 {i}: 가능한 후보가 없음")
        cells.append(row)

    tmin = sum(min(t for t, _ in row) for row in cells)
    if t_hi_us is None:
        t_hi_us = tmin * 1e6 * 2.2
    nb = int(np.ceil(t_hi_us / bin_us)) + 2

    dp = np.full(nb, INF)
    dp[0] = 0.0
    for row in cells:
        nxt = np.full(nb, INF)
        for t, e in row:
            sh = int(round(t / (bin_us * 1e-6)))
            if sh >= nb:
                continue
            np.minimum(nxt[sh:], dp[:nb - sh] + e, out=nxt[sh:])
        dp = nxt

    env = np.minimum.accumulate(dp)
    pts, last = [], INF
    for b in range(nb):
        if env[b] < last - 1e-15:
            pts.append((b * bin_us, env[b] * 1e3))
            last = env[b]
    return pts


