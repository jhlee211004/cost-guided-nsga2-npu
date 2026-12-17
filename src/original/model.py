"""ReDas-style analytical cost model + DVFS energy model.

Eq.(1)  logical shapes
Eq.(3)  Ttotal = Tstart + NUMt * max{Texe, Trd&wt} + Tend      (double buffering)
Eq.(4)  Texe   (per dataflow)
Eq.(5)  DRAM access cycles

Time is computed in SECONDS so that frequency scaling is handled correctly:
compute scales with 1/f, DRAM transfer does not.
"""
import math

RP = CP = 128          # physical array
BYTES = 1              # INT8
CFG_CYCLES = 128       # Eq.(5): Tstart >= Rp ; also the reconfiguration cost


# ---------------------------------------------------------------- Eq.(1)
def logical_shapes(rp=RP, cp=CP):
    out = []
    for rl in range(1, rp // 2 + 1):
        cl = 4 * (cp - rl)
        if rl * cl <= rp * cp:
            out.append((rl, cl))
    for cl in range(1, rp // 2 + 1):
        rl = 4 * (rp - cl)
        if rl * cl <= rp * cp:
            out.append((rl, cl))
    out.append((rp, cp))
    # dedupe, keep order
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


# ---------------------------------------------------------------- Eq.(4)
def texe(rl, cl, free):
    """Cycles to compute one tile. `free` = the streamed dimension (Mt/Kt/Nt)."""
    base = rl + cl + free - 1
    if rl < cl:
        return rl + base + 4 * rl
    if rl > cl:
        return cl + base + 4 * cl
    return rl + base


# ------------------------------------------------- tiling per dataflow
def tiling(df, rl, cl, M, N, K, free):
    """Return (num_tiles, bytes_in, bytes_w, bytes_out) for ONE tile set.

    ReDas pins two of (Mt,Nt,Kt) to the logical array dims; the third is free.
      WS : weights stationary  -> Kt=rl, Nt=cl, free = Mt
      OS : outputs stationary  -> Mt=rl, Nt=cl, free = Kt
      IS : inputs stationary   -> Mt=rl, Kt=cl, free = Nt
    """
    if df == "WS":
        Kt, Nt, Mt = rl, cl, free
    elif df == "OS":
        Mt, Nt, Kt = rl, cl, free
    elif df == "IS":
        Mt, Kt, Nt = rl, cl, free
    else:
        raise ValueError(df)
    Mt, Nt, Kt = min(Mt, M), min(Nt, N), min(Kt, K)
    if Mt < 1 or Nt < 1 or Kt < 1:
        return None
    nt = math.ceil(M / Mt) * math.ceil(N / Nt) * math.ceil(K / Kt)
    b_in = Mt * Kt * BYTES
    b_w = Kt * Nt * BYTES
    b_out = Mt * Nt * BYTES
    return nt, b_in, b_w, b_out, (Mt, Nt, Kt)


FREE_CANDIDATES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]


def dram_volume(df, M, N, K, mult=1.0):
    """Single-pass DRAM traffic: the two NON-stationary operands move once.
    An optimistic reuse lower bound."""
    if df == "WS":                       # weights K x N stay resident
        return mult * BYTES * (M * K + M * N)
    if df == "OS":                       # outputs M x N stay resident
        return mult * BYTES * (M * K + K * N)
    return mult * BYTES * (K * N + M * N)   # IS: inputs M x K stay resident


def tiled_traffic(M, N, K, Mt, Nt, Kt):
    """DRAM bytes for blocked GEMM, best loop order.

    Exactly one loop can be innermost; the operand that does not index it
    is reloaded once per iteration of that loop, the other two once.
      innermost k : A x Tn + B x Tm + C       (C accumulates on chip)
      innermost n : A      + B x Tm + 2C x Tk
      innermost m : A x Tn + B      + 2C x Tk
    """
    Tm, Tn, Tk = (math.ceil(M / Mt), math.ceil(N / Nt), math.ceil(K / Kt))
    A, B, C = M * K * BYTES, K * N * BYTES, M * N * BYTES
    return min(A * Tn + B * Tm + C,
               A + B * Tm + 2 * C * Tk,
               A * Tn + B + 2 * C * Tk)


def layer_cost(M, N, K, rl, cl, df, f_hz, bw_bytes_s, beta,
               buf_words=None, reuse=True, tmult=1.0):
    """Best (over tile size) cost of one layer under one (shape, dataflow, f).

    reuse : "tiled" = blocked-GEMM traffic (shape dependent)
            True    = single-pass volume spread over the tile sets
            False   = charge every tile's operands, no on-chip reuse
    Returns dict with t_sec, compute_cycles, active_pe, mem_bound flag.
    """
    best = None
    for free in FREE_CANDIDATES:
        t = tiling(df, rl, cl, M, N, K, free)
        if t is None:
            continue
        nt, b_in, b_w, b_out, dims = t
        Mt, Nt, Kt = dims
        # buffer constraint Eq.(2): stationary + one non-stationary tile
        if buf_words is not None:
            sta = rl * cl
            non = max(b_in, b_w, b_out)
            if sta + non > buf_words:
                continue
        # streamed length actually used
        streamed = {"WS": Mt, "OS": Kt, "IS": Nt}[df]
        te_cyc = texe(rl, cl, streamed)
        te_sec = te_cyc / f_hz
        # Eq.(5) + Eq.(3), with or without on-chip reuse
        eff_bw = bw_bytes_s * beta
        if reuse == "tiled":
            trdwt_sec = tiled_traffic(M, N, K, Mt, Nt, Kt) / eff_bw / nt
        elif reuse:
            trdwt_sec = dram_volume(df, M, N, K, tmult) / eff_bw / nt
        else:
            trdwt_sec = (b_in + b_w + b_out) / eff_bw
        tstart_sec = max((b_in + b_w) / eff_bw, CFG_CYCLES / f_hz)
        tend_sec = b_out / eff_bw
        step = max(te_sec, trdwt_sec)
        total = tstart_sec + nt * step + tend_sec
        if best is None or total < best["t_sec"]:
            best = {
                "t_sec": total,
                "compute_cycles": nt * te_cyc,
                "active_pe": rl * cl,
                "mem_bound": trdwt_sec > te_sec,
                "num_tiles": nt,
                "tile": dims,
                "free": free,
            }
    return best


# ---------------------------------------------------------------- energy
def volt(f_norm, v_min=0.65, f_min=0.4):
    """Linear (V, f) operating-point table, normalised so V(1.0) = 1.0."""
    a = (1.0 - v_min) / (1.0 - f_min)
    return v_min + a * (f_norm - f_min)


def energy(active_pe, compute_cycles, t_sec, v, kappa, leak):
    """E = kappa * A * cycles * V^2   +   leak * V * t"""
    dyn = kappa * active_pe * compute_cycles * v * v
    sta = leak * v * t_sec
    return dyn + sta, dyn, sta
