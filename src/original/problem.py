"""The workload-level problem over the FULL per-layer space.

A chromosome is one gene per layer; a gene is the 9-tuple

    (rl, cl, df, Mt, Nt, Kt, loop_order, buf_frac, freq_idx)

i.e. all six ReDas axes plus the frequency this work adds.  Objectives:

    f1 = T(x) = sum_i ( T_i + T_i^sw )
    f2 = E(x) = sum_i ( E_i + E_i^sw )

T_i^sw = delta^{s,d}_i * 128 / f_i  +  delta^f_i * t_f
    a shape or dataflow change costs ReDas's 128 reconfiguration cycles;
    a frequency change costs the regulator settling time t_f.

Unlike the cost-table formulation this cannot be pre-tabulated: the space is
~1e11 per layer, so a gene is evaluated on demand and memoised.
"""
import math
import random

import model as MD
import energy as EN
import space as SP


class FullProblem:
    def __init__(self, layers, bw_gbs=64.0, beta=0.42,
                 e_dram=EN.E_DRAM_PER_BYTE,
                 leak_fraction=EN.LEAK_FRACTION_DEFAULT,
                 n_freq=5, t_f_us=1.0, alpha=1.0,
                 reuse=0.0, candidates=None):
        self.layers = layers
        self.bw = bw_gbs * 1e9
        self.beta = beta
        self.e_dram = e_dram
        self.alpha = alpha
        self.reuse = reuse
        self.shapes = MD.logical_shapes()
        self.flev = [1.0, 0.85, 0.7, 0.55, 0.4][:n_freq]
        self.n_freq = len(self.flev)
        self.t_f = t_f_us * 1e-6
        self.leak_nom = EN.leak_coeff(128 * 128, leak_fraction)
        self._cache = {}
        self.n_eval = 0
        # candidates[i] = allowed gene list for layer i (None = full space).
        # When set, the search is CONFINED to it: random_gene, repair and
        # mutate all stay inside.  The index map gives the restricted search
        # a local move, so it is not handicapped to blind resampling -- the
        # list is built in nested (shape, df, Mt, Nt, Kt, order, buf, f)
        # order, so neighbouring indices are similar configurations.
        self.candidates = candidates
        self.cand_index = None
        self.cand_by_cfg = None
        if candidates is not None:
            self.cand_index = [{g: k for k, g in enumerate(cl_)}
                               for cl_ in candidates]
            # (shape, dataflow, freq) -> candidates of this layer that match.
            # Lets the neighbour-copy operator build runs of equal
            # configurations inside the restricted space too, so arm B is
            # not handicapped on the very axis (switching cost) under test.
            self.cand_by_cfg = []
            for cl_ in candidates:
                d = {}
                for g in cl_:
                    d.setdefault((g[0], g[1], g[2], g[8]), []).append(g)
                self.cand_by_cfg.append(d)

    # ------------------------------------------------------ one gene
    def cell(self, i, g):
        """(t_sec, E_joule) of layer i under gene g.  Memoised."""
        k = (i, g)
        hit = self._cache.get(k)
        if hit is not None:
            return hit
        _, M, N, K = self.layers[i]
        rl, cl, df, Mt, Nt, Kt, order, buf, fi = g
        f_hz = self.flev[fi] * EN.F_MAX_HZ
        c = SP.evaluate(M, N, K, rl, cl, df, Mt, Nt, Kt, order, buf,
                        f_hz, self.bw, self.beta, self.reuse)
        if c is None:
            out = None
        else:
            v = EN.volt(self.flev[fi])
            # dynamic energy is charged on the PEs doing useful MACs; the
            # shape keeps mapped_pe clocked, which shows up as leakage
            E, *_ = EN.layer_energy(
                c["active_pe"], c["compute_cycles"], c["t_sec"], v,
                c["dram_bytes"], c["buf_bytes"], self.leak_nom,
                useful_macs=M * N * K, alpha=self.alpha,
                e_dram_per_byte=self.e_dram)
            out = (c["t_sec"], E)
        self._cache[k] = out
        self.n_eval += 1
        return out

    # ------------------------------------------------------ chromosome
    def evaluate(self, chrom):
        """(T, E) of a whole chromosome, switching costs included."""
        T = E = 0.0
        prev = None
        for i, g in enumerate(chrom):
            c = self.cell(i, g)
            if c is None:
                return (float("inf"), float("inf"))
            t, e = c
            T += t
            E += e
            if prev is not None:
                sw = 0.0
                # shape or dataflow change -> 128 reconfiguration cycles
                if prev[:3] != g[:3]:
                    sw += MD.CFG_CYCLES / (self.flev[g[8]] * EN.F_MAX_HZ)
                # frequency change -> regulator settling
                if prev[8] != g[8]:
                    sw += self.t_f
                if sw:
                    T += sw
                    E += self.leak_nom * EN.volt(self.flev[g[8]]) * sw
            prev = g
        return (T, E)

    # ------------------------------------------------------ genes
    def random_gene(self, i, rng):
        if self.candidates is not None:
            return rng.choice(self.candidates[i])
        _, M, N, K = self.layers[i]
        return SP.random_config(M, N, K, self.shapes, rng, self.n_freq)

    def random_chrom(self, rng):
        return [self.random_gene(i, rng) for i in range(len(self.layers))]

    def restricted(self):
        return self.candidates is not None

    def move_in_list(self, i, g, rng):
        """One local move inside the candidate list."""
        cl_ = self.candidates[i]
        k = self.cand_index[i].get(g)
        if k is None or rng.random() < 0.25:
            return rng.choice(cl_)
        step = rng.choice((1, 2, 5, 25, 125))
        k = (k + step * rng.choice((-1, 1))) % len(cl_)
        return cl_[k]

    def repair(self, i, g, rng):
        """Clamp tile axes into the dataflow's bounds and fix the buffer."""
        if self.restricted():
            # stay inside the candidate list; keep (shape, dataflow, freq)
            # when this layer offers it, so a copied gene still suppresses
            # the switching cost it was copied for
            if g in self.cand_index[i]:
                return g
            same = self.cand_by_cfg[i].get((g[0], g[1], g[2], g[8]))
            if same:
                return rng.choice(same)
            return rng.choice(self.candidates[i])
        _, M, N, K = self.layers[i]
        rl, cl, df, Mt, Nt, Kt, order, buf, fi = g
        hM, hN, hK = SP.tile_bounds(df, rl, cl, M, N, K)
        if hM < 1 or hN < 1 or hK < 1:
            return self.random_gene(i, rng)
        Mt = max(1, min(Mt, hM))
        Nt = max(1, min(Nt, hN))
        Kt = max(1, min(Kt, hK))
        # shrink the largest axis until the buffer constraint holds
        for _ in range(40):
            if SP.buffer_ok(df, Mt, Nt, Kt, buf):
                return (rl, cl, df, Mt, Nt, Kt, order, buf, fi)
            if Mt >= Nt and Mt >= Kt and Mt > 1:
                Mt = max(1, Mt // 2)
            elif Nt >= Kt and Nt > 1:
                Nt = max(1, Nt // 2)
            elif Kt > 1:
                Kt = max(1, Kt // 2)
            else:
                break
        if SP.buffer_ok(df, Mt, Nt, Kt, buf):
            return (rl, cl, df, Mt, Nt, Kt, order, buf, fi)
        return self.random_gene(i, rng)


# ---------------------------------------------------------------- operators
def interval_candidates(layers, n_freq=5, **kw):
    """Per-layer candidate lists from ReDas 4.3 interval sampling."""
    sh = MD.logical_shapes()
    return [SP.interval_sample(M, N, K, sh, n_freq=n_freq, **kw)
            for (_, M, N, K) in layers]


def per_layer_best(prob, cands, freq_idx=0, key=0):
    """Greedy per-layer pick from a candidate set, frequency fixed.

    key=0 minimises time (this is ReDas's own mapper objective),
    key=1 minimises energy.
    """
    chrom = []
    for i, cl_ in enumerate(cands):
        best, bg = None, None
        for g in cl_:
            if g[8] != freq_idx:
                continue
            c = prob.cell(i, g)
            if c is None:
                continue
            if best is None or c[key] < best:
                best, bg = c[key], g
        if bg is None:
            bg = prob.random_gene(i, random.Random(i))
        chrom.append(bg)
    return chrom


def redas_mapper(prob, cands, freq_idx=0):
    """ReDas's own mapper: minimum runtime per layer, frequency fixed."""
    return per_layer_best(prob, cands, freq_idx, key=0)

