"""Shared setup. IDENTICAL to final.py's: same workload, same kw, same
candidate construction, same cost model object. Nothing is re-tuned here."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, 'original'))
import cycles as CY, energy as EN, model as MD
import problem as PR, shapes as SH, space as SP

LAYERS = SH.workload("mix")
NF = 5
KW = dict(bw_gbs=64.0, t_f_us=1.0, e_dram=EN.E_DRAM_CANDIDATES["redas_hbm2"])
SHAPES = MD.logical_shapes()
POP, GENS, SEEDS = 200, 300, 10


class FixedProblem(PR.FullProblem):
    """Corrected cost model.

    space.evaluate already charges ReDas's 128 configuration cycles inside
    t_start = max(first-load, 128/f) -- ReDas Eq.(5), overlapping configuration
    with the initial tile load, applied at every GEMM.  The original
    problem.evaluate then added a SECOND 128/f whenever the shape or dataflow
    changed, so a changing operation paid the reconfiguration twice in time and,
    through leakage over that time, in energy.  This class removes the duplicate
    and keeps the DVFS settling time -- our own addition, absent from ReDas and
    overlapped with nothing -- as a separate additive term.
    """

    def evaluate(self, chrom):
        T = E = 0.0
        prev = None
        for i, g in enumerate(chrom):
            c = self.cell(i, g)
            if c is None:
                return (float("inf"), float("inf"))
            t, e = c
            T += t
            E += e
            if prev is not None and prev[8] != g[8]:      # DVFS settling only
                sw = self.t_f
                T += sw
                E += self.leak_nom * EN.volt(self.flev[g[8]]) * sw
            prev = g
        return (T, E)


def tile_for(prob, df, M, N, K, alloc):
    Mt, Nt, Kt = M, N, K
    for _ in range(140):
        if SP.buffer_ok(df, Mt, Nt, Kt, alloc): return Mt, Nt, Kt
        if Mt >= Nt and Mt >= Kt and Mt > 1: Mt = max(1, Mt // 2)
        elif Nt >= Kt and Nt > 1: Nt = max(1, Nt // 2)
        elif Kt > 1: Kt = max(1, Kt // 2)
        else: break
    return 1, 1, 1

