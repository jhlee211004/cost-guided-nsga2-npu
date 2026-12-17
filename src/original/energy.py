"""Energy model, reconciled against two independent sources.

(1) ReDas (IEEE TC 2024) Table 5 — 28nm synthesis, 0.81V @ 125C corner,
    one ResNet-50 inference:
        PE array 5.21 mJ | buffers 1.05 mJ | off-chip 1.01 mJ | total 7.69 mJ
        on-chip buffer 4.19 pJ/byte, off-chip (HBM2) 13.31 pJ/byte
        critical path 0.87 ns -> f_max 1.15 GHz, 128-cycle reconfiguration
    Dividing 5.21 mJ by this model's PE-cycle count for ResNet-50 gives
        0.19 pJ per active-PE per cycle.

(2) The project simulator's own constants:
        MAC active   0.2  pJ   (Horowitz, 45nm)
        leakage      0.02 pJ   = 10% of active
        DRAM        31    pJ/byte  (O'Connor et al., HBM2 3.9 pJ/bit x 8)

The two PE figures agree (0.19 vs 0.20 pJ), so KAPPA_PE is settled.
The DRAM figures do NOT (13.31 vs 31 pJ/byte, a 2.3x gap), and neither is
right for an LPDDR5-class on-device target anyway -- so DRAM energy is a
SWEPT parameter, not a constant, and every result states which value it used.
"""

# ---- settled
KAPPA_PE = 0.20e-12        # J per active-PE per clocked cycle at V_nom
LEAK_FRACTION_DEFAULT = 0.10   # leakage / dynamic at f_max, from (2)
E_BUF_PER_BYTE = 4.19e-12  # ReDas on-chip buffer
F_MAX_HZ = 1.15e9          # ReDas critical path 0.87 ns
V_NOM = 0.81

# ---- unsettled: sweep these
E_DRAM_CANDIDATES = {
    "redas_hbm2": 13.31e-12,   # ReDas §5.4
    "oconnor_hbm2": 31.0e-12,  # project simulator / O'Connor et al.
}
E_DRAM_PER_BYTE = E_DRAM_CANDIDATES["redas_hbm2"]   # default


def leak_coeff(active_pe_nom, leak_fraction=LEAK_FRACTION_DEFAULT):
    """Leakage power (W) at V_nom for a fully active array."""
    return leak_fraction * KAPPA_PE * active_pe_nom * F_MAX_HZ


def layer_energy(active_pe, compute_cycles, t_sec, v_norm,
                 dram_bytes, buf_bytes, leak_power_nom,
                 useful_macs=None, alpha=1.0,
                 e_dram_per_byte=None):
    """Energy of one layer, in joules.

    v_norm : supply voltage normalised so V_nom -> 1.0
    alpha  : 1.0 = every mapped PE toggles every clocked cycle
             0.0 = idle-but-mapped PEs perfectly clock gated
    Returns (total, pe_dynamic, leakage, dram, buffer)
    """
    if e_dram_per_byte is None:
        e_dram_per_byte = E_DRAM_PER_BYTE
    pe_cycles = active_pe * compute_cycles
    if useful_macs is None or alpha >= 1.0:
        switched = pe_cycles
    else:
        waste = max(0.0, pe_cycles - useful_macs)
        switched = useful_macs + alpha * waste

    e_dyn = KAPPA_PE * switched * v_norm * v_norm
    e_leak = leak_power_nom * v_norm * t_sec
    e_dram = e_dram_per_byte * dram_bytes
    e_buf = E_BUF_PER_BYTE * buf_bytes
    return e_dyn + e_leak + e_dram + e_buf, e_dyn, e_leak, e_dram, e_buf


def volt(f_norm, v_min=0.65, f_min=0.4):
    """Linear (V, f) operating points, normalised so V(1.0) = 1.0."""
    a = (1.0 - v_min) / (1.0 - f_min)
    return v_min + a * (f_norm - f_min)
