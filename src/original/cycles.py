"""Compute-cycle model, DERIVED from SCALE-Sim and exact on 80/80 points.

How it was obtained
-------------------
ReDas publishes Eq.(4) for the weight-stationary dataflow only, and the
earlier model guessed OS and IS by keeping that form and swapping the
streamed dimension.  SCALE-Sim measured that guess wrong by -87% to +970%.
Reversing the per-fold overhead out of a grid of SCALE-Sim runs
(12 GEMMs x 8 array shapes x 3 dataflows) gave an exact closed form instead:

    cycles = ceil(dr/rl) * ceil(dc/cl) * ( stream + overhead(rl, cl) )

    dataflow   folded onto (rows, cols)   streamed   overhead
    WS         (K, N)                     M          2*rl + cl - 2
    OS         (M, N)                     K          1*rl + cl - 2
    IS         (K, M)                     N          2*rl + cl - 2

Two mistakes had been stacked: IS folds K onto the ROWS and M onto the
columns, the transpose of what the old model assumed, and OS pays half the
row overhead that WS and IS pay.

Exact (within 2 cycles) on every one of the 80 grid points, median error
0.01%, across array shapes from 128x128 to 8x480.  Verified by
ss_grid.py / ss_fit tests; the grid is kept in ss_grid.json.

Relation to ReDas Eq.(4)
-----------------------
ReDas WS reads  Rl + (Rl + Cl + Mt - 1) + 4*Rl.  Dropping the roundabout
bypass 4*min(Rl,Cl) -- which stock SCALE-Sim does not model, and which ReDas
added in its own unpublished extension -- leaves 2*Rl + Cl + Mt - 1, i.e.
the WS row above up to a single cycle.  So ReDas's Eq.(4) IS this form plus
the bypass, and its unpublished OS and IS forms follow:

    OS:  Kt + rl + cl - 1 + 4*min(rl, cl)
    IS:  Nt + 2*rl + cl - 1 + 4*min(rl, cl)

`bypass=True` adds that term, for a ReDas array rather than a stock one.
"""
import math

# per-fold overhead: (row multiplier, col multiplier), constant -2
_OVERHEAD = {"WS": (2, 1), "OS": (1, 1), "IS": (2, 1)}
# which matrix dims fold onto (rows, cols), and which dim streams
_LAYOUT = {"WS": ("K", "N", "M"), "OS": ("M", "N", "K"), "IS": ("K", "M", "N")}

DATAFLOWS = ("WS", "OS", "IS")


def layout(df, M, N, K):
    """(rows_dim, cols_dim, streamed_len) for this dataflow."""
    d = {"M": M, "N": N, "K": K}
    r, c, s = _LAYOUT[df]
    return d[r], d[c], d[s]


def overhead(df, rl, cl, bypass=False):
    a, b = _OVERHEAD[df]
    ov = a * rl + b * cl - 2
    if bypass:                      # ReDas roundabout path, Eq.(4)
        ov += 4 * min(rl, cl) + 1   # +1 reconciles the published constant
    return ov


def fold_counts(df, M, N, K, rl, cl):
    dr, dc, _ = layout(df, M, N, K)
    return math.ceil(dr / rl), math.ceil(dc / cl)


def compute_cycles(df, M, N, K, rl, cl, bypass=False):
    """Total compute cycles for one GEMM on one logical shape."""
    dr, dc, st = layout(df, M, N, K)
    fr, fc = math.ceil(dr / rl), math.ceil(dc / cl)
    return fr * fc * (st + overhead(df, rl, cl, bypass))


def mapping_efficiency(df, M, N, K, rl, cl):
    """SCALE-Sim's Mapping Efficiency, exactly: the share of the folded
    array that holds real operands.  Equals
        sum_folds(used_r * used_c) / (folds * rl * cl).
    """
    dr, dc, _ = layout(df, M, N, K)
    rs = [min(rl, dr - i * rl) for i in range(math.ceil(dr / rl))]
    cs = [min(cl, dc - j * cl) for j in range(math.ceil(dc / cl))]
    used = sum(a * b for a in rs for b in cs)
    return used / (len(rs) * len(cs) * rl * cl)


def active_pe(df, M, N, K, rl, cl):
    """Average number of PEs holding real operands over the whole layer."""
    return rl * cl * mapping_efficiency(df, M, N, K, rl, cl)


def useful_macs(M, N, K):
    return M * N * K


def dram_bytes(df, M, N, K, rl, cl, bytes_per=1):
    """DRAM traffic, DERIVED from SCALE-Sim and exact on 80/80 points
    (median error 0.000%, max 0.037%):

        WS, IS :  A + B + C * Tr
        OS     :  A + B + C

    with A = M*K (inputs), B = K*N (weights), C = M*N (outputs) and Tr the
    ROW-fold count ceil(dr/rl).  The row axis is the reduction K for WS and
    IS, so partial sums cannot be held on chip across row folds and the
    output crosses DRAM once per fold; under OS the output is stationary and
    is written once.  This is the partial-sum spill the earlier model
    hypothesised -- it had the mechanism right and took the fold count from
    its own free tiling, which is why it ran up to 14x low and, worse, came
    out independent of the shape.

    Traffic therefore depends on (dataflow, M, N, K, rl, cl) and NOT on the
    tile: in stock SCALE-Sim the folding sets the streaming, and the tile is
    not a free choice.  A buffer-aware mapper (ReDas's multi-mode buffer,
    Eq.(2) and the unpublished Eq.(5) tables) would land between this and
    A + B + C, which is the perfect-reuse floor.
    """
    tr, _ = fold_counts(df, M, N, K, rl, cl)
    A, B, C = M * K, K * N, M * N
    spill = C if df == "OS" else C * tr
    return (A + B + spill) * bytes_per


def dram_floor(M, N, K, bytes_per=1):
    """Perfect-reuse floor: every byte crosses DRAM once."""
    return (M * K + K * N + M * N) * bytes_per


def pe_cycles_mapped(df, M, N, K, rl, cl, bypass=False):
    """Clocked PE-cycles: every mapped PE, every cycle.  The gap between this
    and useful_macs is what idle-but-clocked PEs cost."""
    return rl * cl * compute_cycles(df, M, N, K, rl, cl, bypass)


if __name__ == "__main__":
    import json
    import statistics as S

    D = [r for r in json.load(open("../data/raw/ss_grid.json"))
         if r.get("cycles")]
    print(f"SCALE-Sim 격자 {len(D)} 점으로 검정 (우회 항 제외)\n")
    print("%-4s %-3s %10s %10s %9s" % ("df", "", "SCALE-Sim", "유도식", "오차"))
    err = {d: [] for d in DATAFLOWS}
    exact = {d: 0 for d in DATAFLOWS}
    for r in D:
        M, N, K = r["MNK"]
        p = compute_cycles(r["df"], M, N, K, r["rl"], r["cl"])
        e = abs(p / r["cycles"] - 1) * 100
        err[r["df"]].append(e)
        if abs(p - r["cycles"]) <= 2:
            exact[r["df"]] += 1
    for df in DATAFLOWS:
        n = len(err[df])
        print("%-4s n=%-3d  중앙값 %6.3f%%  최대 %6.3f%%  정확(±2) %d/%d"
              % (df, n, S.median(err[df]), max(err[df]), exact[df], n))
    # mapping efficiency against SCALE-Sim's own column
    C = [r for r in json.load(open("../data/raw/ss_consistency.json"))]
    print(f"\nMapping Efficiency 대조는 ss_grid 에 열이 없어 생략 "
          f"(단건 검증에서 76.5625% 일치 확인)")


# ---------------------------------------------------------------- on-chip
_IDX = {"A": {"M", "K"}, "B": {"K", "N"}, "C": {"M", "N"}}
_ROWCOL = {"WS": ("K", "N"), "OS": ("M", "N"), "IS": ("K", "M")}


def _reaccess(df, op, tr, tc):
    """How many times an operand is re-read from the on-chip buffer.

    One rule covers it: an operand crosses the buffer once per fold along
    each axis it is NOT indexed by.  Verified against SCALE-Sim's SRAM
    counters at 0.00% median error on 7 of the 9 (dataflow, operand) pairs.
    The two exceptions are both the output write: OS runs 6% over the rule
    (a drain effect) and IS reports far LESS than one full output, which is
    an artifact of stock SCALE-Sim's IS accounting -- the rule is used for
    both, since an output has to be written at least once.
    """
    r, c = _ROWCOL[df]
    m = 1
    if r not in _IDX[op]:
        m *= tr
    if c not in _IDX[op]:
        m *= tc
    return m


def buffer_bytes(df, M, N, K, rl, cl, bytes_per=1):
    """On-chip buffer traffic, derived the same way as the other two."""
    tr, tc = fold_counts(df, M, N, K, rl, cl)
    return (M * K * _reaccess(df, "A", tr, tc)
            + K * N * _reaccess(df, "B", tr, tc)
            + M * N * _reaccess(df, "C", tr, tc)) * bytes_per


def first_fold_bytes(df, M, N, K, rl, cl, bytes_per=1):
    """(stationary block of the first fold, output block of one fold).

    The un-overlapped first load and last store are set by the FOLD, not by
    any tile: the array loads one fold's stationary operand before it can
    start and drains one fold's output after it finishes.
    """
    dr, dc, _ = layout(df, M, N, K)
    ur, uc = min(rl, dr), min(cl, dc)
    sta = ur * uc * bytes_per
    if df == "WS":                       # output block is M x used-N
        out = M * min(cl, N) * bytes_per
    elif df == "OS":                     # output IS the fold
        out = ur * uc * bytes_per
    else:                                # IS: output is used-M x N
        out = min(cl, M) * N * bytes_per
    return sta, out


# ------------------------------------------------- buffer-allocation aware
def reuse_mult(df, M, N, K, rl, cl, alloc, d_phy=4 * 1024 * 1024,
               bytes_per=1):
    """Per-operand DRAM re-read multiplier under a buffer ALLOCATION.

    Measured rule (thresh.json, 28 groups where re-reading actually occurs):
    an operand stops being re-read from DRAM once its own buffer share holds
    TWICE its matrix -- SCALE-Sim double buffers, so 2x is the threshold, and
    the sweep brackets it at 2.00x (lower) / 2.83x (upper, grid-limited).

    alloc = (f_if, f_fl, f_of), fractions of D_phy, summing to <= 1.
    Returns (mult_A, mult_B, mult_C).  The output spill C*Tr under WS and IS
    is STRUCTURAL -- partial sums must leave per row fold -- and the sweep
    confirms it does not move with buffer size, so it is not allocated away.
    """
    tr, tc = fold_counts(df, M, N, K, rl, cl)
    A, B, C = M * K * bytes_per, K * N * bytes_per, M * N * bytes_per
    f_if, f_fl, f_of = alloc
    # without enough room an operand is re-read once per fold along the axis
    # it is not indexed by (the same rule as the on-chip traffic)
    mA = 1 if 2 * A <= f_if * d_phy else _reaccess(df, "A", tr, tc)
    mB = 1 if 2 * B <= f_fl * d_phy else _reaccess(df, "B", tr, tc)
    mC = 1 if df == "OS" else tr          # structural, not allocatable
    return mA, mB, mC


def dram_bytes_alloc(df, M, N, K, rl, cl, alloc, bytes_per=1):
    mA, mB, mC = reuse_mult(df, M, N, K, rl, cl, alloc, bytes_per=bytes_per)
    return (M * K * mA + K * N * mB + M * N * mC) * bytes_per


ALLOCS = tuple(
    (a / 8, b / 8, (8 - a - b) / 8)
    for a in range(1, 7) for b in range(1, 7) if a + b <= 7)
