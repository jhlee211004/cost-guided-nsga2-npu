"""Per-layer mapping space, on the SCALE-Sim-derived cycle model.

What changed from the earlier version
-------------------------------------
Compute cycles no longer depend on the tile.  The old model charged
`num_tiles * texe(rl, cl, streamed)`, which let a tile choice move the
compute cost and -- with the guessed OS/IS forms -- let NSGA-II mine the
model's own error.  cycles.py derives the true form from SCALE-Sim: the
array folds two of (M, N, K) onto (rows, cols) and streams the third, so
compute cycles are a function of (dataflow, M, N, K, rl, cl) alone, exact
on 80/80 grid points.

The tile is therefore what it physically is: an SRAM blocking choice that
sets DRAM traffic and buffer occupancy, not compute time.  The six ReDas
axes survive, with clearer roles:

  1. logical shape      (rl, cl)        Eq.(1), 129 for a 128x128 array
  2. dataflow           WS | OS | IS    all three, each validated
  3. tile size          (Mt, Nt, Kt)    DRAM traffic + buffer
  4. buffer allocation  D_sta : D_non   Eq.(2)
  5. loop dimension     implied by the dataflow's streamed axis
  6. loop order         which tile loop is innermost
plus the frequency this work adds.
"""
import math
import random

import cycles as CY
import model as MD

D_PHY_BYTES = 4 * 1024 * 1024      # ReDas: 4 MB on-chip SRAM
BYTES = MD.BYTES                   # INT8

DATAFLOWS = CY.DATAFLOWS           # ("WS", "OS", "IS")
LOOP_ORDERS = ("k", "n", "m")
BUF_LEVELS = CY.ALLOCS      # buffer ALLOCATION, 21 ways over 3 operands
BYPASS = True                      # ReDas roundabout array, not a stock one


# ------------------------------------------------------- tile bounds
def tile_bounds(df, rl, cl, M, N, K):
    """The tile is SRAM blocking, so each axis runs to its matrix dim."""
    return M, N, K


def streamed_dim(df):
    return {"WS": "M", "OS": "K", "IS": "N"}[df]


# ------------------------------------------------------- space size
def space_size(M, N, K, shapes=None, n_freq=5):
    if shapes is None:
        shapes = MD.logical_shapes()
    per_shape = len(DATAFLOWS) * M * N * K
    return (len(shapes) * per_shape
            * len(LOOP_ORDERS) * len(BUF_LEVELS) * n_freq)


# ------------------------------------------------------- traffic
def traffic(M, N, K, df, rl, cl, reuse=0.0, alloc=None):
    """DRAM bytes, interpolated between two VALIDATED endpoints.

    reuse = 0.0  stock SCALE-Sim: no reuse across folds, the derived form
                 cycles.dram_bytes(), exact on 80/80 points
    reuse = 1.0  perfect reuse: every byte crosses DRAM once, A + B + C

    Neither endpoint is assumed; both are measured.  A real buffer-aware
    mapper lies between them, and where it lands is what ReDas's multi-mode
    buffer allocation (Eq.(2)) and its unpublished Eq.(5) tables decide.
    Exposing `reuse` keeps that a swept parameter rather than a guess: at
    reuse=0 the model is the simulator's own behaviour, at reuse=1 it is the
    information-theoretic floor, and the conclusion has to survive both.
    """
    if alloc is not None:
        return CY.dram_bytes_alloc(df, M, N, K, rl, cl, alloc, BYTES)
    hi = CY.dram_bytes(df, M, N, K, rl, cl, BYTES)
    lo = CY.dram_floor(M, N, K, BYTES)
    r = min(max(reuse, 0.0), 1.0)
    return hi + (lo - hi) * r


# ------------------------------------------------------- buffer feasibility
def buffer_ok(df, Mt, Nt, Kt, buf_frac, d_phy=D_PHY_BYTES):
    """ReDas Eq.(2): D_sta + D_non <= D_phy, the split a decision variable."""
    a = Mt * Kt * BYTES          # inputs
    b = Kt * Nt * BYTES          # weights
    c = Mt * Nt * BYTES          # outputs
    if df == "WS":
        sta, non = b, max(a, c)
    elif df == "OS":
        sta, non = c, max(a, b)
    else:                        # IS
        sta, non = a, max(b, c)
    if isinstance(buf_frac, tuple):
        f_if, f_fl, f_of = buf_frac
        share = {"WS": f_fl, "OS": f_of, "IS": f_if}[df]
        d_sta = share * d_phy
    else:
        d_sta = buf_frac * d_phy
    return sta <= d_sta and 2 * non <= d_phy - d_sta


# ------------------------------------------------------- evaluate
def evaluate(M, N, K, rl, cl, df, Mt, Nt, Kt, order, buf_frac,
             f_hz, bw_bytes_s, beta, reuse=0.0):
    """Cost of one layer under one full configuration, or None if infeasible."""
    Mt, Nt, Kt = min(max(1, Mt), M), min(max(1, Nt), N), min(max(1, Kt), K)
    if not buffer_ok(df, Mt, Nt, Kt, buf_frac):
        return None

    cyc = CY.compute_cycles(df, M, N, K, rl, cl, bypass=BYPASS)
    t_compute = cyc / f_hz

    eff_bw = bw_bytes_s * beta
    dram = traffic(M, N, K, df, rl, cl, reuse,
                   buf_frac if isinstance(buf_frac, tuple) else None)
    t_mem = dram / eff_bw

    # double buffering overlaps the streams; the first load and last store
    # cannot be hidden
    b_sta, b_out = CY.first_fold_bytes(df, M, N, K, rl, cl, BYTES)
    t_start = max(b_sta / eff_bw, MD.CFG_CYCLES / f_hz)
    t_end = b_out / eff_bw
    total = t_start + max(t_compute, t_mem) + t_end

    act = CY.active_pe(df, M, N, K, rl, cl)
    nt = math.ceil(M / Mt) * math.ceil(N / Nt) * math.ceil(K / Kt)
    buf = CY.buffer_bytes(df, M, N, K, rl, cl, BYTES)
    return {
        "t_sec": total,
        "compute_cycles": cyc,
        "active_pe": act,
        "mapped_pe": rl * cl,
        "map_eff": CY.mapping_efficiency(df, M, N, K, rl, cl),
        "dram_bytes": dram,
        "buf_bytes": buf,
        "num_tiles": nt,
        "tile": (Mt, Nt, Kt),
        "mem_bound": t_mem > t_compute,
    }


# ------------------------------------------------------- sampling
def _log_choice(rng, hi):
    if hi <= 1:
        return 1
    return max(1, min(hi, int(round(math.exp(rng.uniform(0.0, math.log(hi)))))))


def random_config(M, N, K, shapes, rng, n_freq=5, tries=60):
    for _ in range(tries):
        rl, cl = rng.choice(shapes)
        df = rng.choice(DATAFLOWS)
        cfg = (rl, cl, df,
               _log_choice(rng, M), _log_choice(rng, N), _log_choice(rng, K),
               rng.choice(LOOP_ORDERS), rng.choice(BUF_LEVELS),
               rng.randrange(n_freq))
        if buffer_ok(df, cfg[3], cfg[4], cfg[5], cfg[7]):
            return cfg
    rl, cl = shapes[-1]
    return (rl, cl, "WS", 1, 1, 1, "k", 0.5, n_freq - 1)


# ------------------------------------------------------- interval sampling
def _interval(hi, k):
    """k points spread geometrically over 1..hi, ReDas-style: sample the axis
    at intervals rather than exhaustively, and avoid very small tiles."""
    if hi <= 1:
        return [1]
    lo = max(1, hi // 32)
    if lo >= hi:
        return [hi]
    pts = {hi}
    for i in range(k):
        x = lo * (hi / lo) ** (i / max(1, k - 1))
        pts.add(max(1, min(hi, int(round(x)))))
    return sorted(pts)


def interval_sample(M, N, K, shapes=None, n_freq=5,
                    k_tile=4, shape_stride=13):
    """ReDas 4.3 interval sampling, as the baseline candidate generator.

    k_tile and shape_stride are calibrated so the candidate count matches the
    1,923 per GEMM ReDas reports for (784, 256, 128): the baseline has to run
    on the budget the paper reports, or beating it means nothing.
    """
    if shapes is None:
        shapes = MD.logical_shapes()
    sel = list(shapes[::shape_stride])
    if shapes[-1] not in sel:
        sel.append(shapes[-1])

    out = []
    for (rl, cl) in sel:
        for df in DATAFLOWS:
            for Mt in _interval(M, k_tile):
                for Nt in _interval(N, k_tile):
                    for Kt in _interval(K, k_tile):
                        a, b, c = Mt * Kt, Kt * Nt, Mt * Nt
                        order = ("k" if c >= max(a, b) else
                                 "n" if a >= b else "m")
                        for buf in (BUF_LEVELS[len(BUF_LEVELS)//2],):
                            if not buffer_ok(df, Mt, Nt, Kt, buf):
                                continue
                            for fi in range(n_freq):
                                out.append((rl, cl, df, Mt, Nt, Kt,
                                            order, buf, fi))
    return out


if __name__ == "__main__":
    import shapes as SH

    sh = MD.logical_shapes()
    M, N, K = 784, 256, 128
    print("ReDas 논문 예시 GEMM (784, 256, 128)")
    print("  전체 공간 (주파수 축 제외): {:,}".format(
        space_size(M, N, K, sh, n_freq=1)))
    print("  논문 보고값 57,000,000,000 대비 {:.2f} 배".format(
        space_size(M, N, K, sh, n_freq=1) / 5.7e10))
    iv = len(interval_sample(M, N, K, sh, n_freq=1))
    print("  interval sampling: {:,}  (논문 1,923 대비 {:.3f} 배)".format(
        iv, iv / 1923))
    layers = SH.workload("mix")
    sizes = [space_size(a, b, c, sh) for (_, a, b, c) in layers]
    ivs = [len(interval_sample(a, b, c, sh)) for (_, a, b, c) in layers]
    print("\n워크로드 레이어 {}개".format(len(layers)))
    print("  레이어당 전체 공간 중앙값 {:,}".format(
        sorted(sizes)[len(sizes) // 2]))
    print("  레이어당 interval 중앙값 {:,}".format(sorted(ivs)[len(ivs) // 2]))
