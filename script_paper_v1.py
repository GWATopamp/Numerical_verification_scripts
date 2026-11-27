"""
Numerical verification script for:
"Low-Cost IoT-Enabled Energy Monitoring and Automated Load Management
for Small Industries: An Architectural Framework"

by: George Washington Archbold Taylor, Ph.D.
Old Providence and Santa Catalina Fishing and Farming Cooperative Enterprise
Universidad Tecnológica de Bolívar, Department of Mechanical and Mechatronics Engineering

Generates:
- Console summary for Table 3 (JCGM 101:2008 Monte Carlo uncertainty bounds).
- Figure 5 (fig5_fsm_verification.png / .pdf): local FSM and APFC verification.
"""

import numpy as np
import matplotlib.pyplot as plt

# Reproducibility and acquisition settings (Section 2, Section 5.1)
SEED = 42
rng = np.random.default_rng(SEED)

F_NOM = 60.0              # Nominal grid frequency [Hz]
F_S = 6000.0              # Fixed hardware timer sampling rate [Hz]
T_S = 1.0 / F_S           # Sampling period [s]
N_CYCLES = 10             # Rolling integration window [cycles]
H_MAX = 15                # Highest harmonic order within SCT-013 1 kHz band
M_TRIALS = 10000          # Monte Carlo trials per load archetype

# ESP32 ADC1 parameters at 11 dB attenuation (Atten = 3, Tables 10 and 11)
V_ADC_MIN = 0.15          # Effective linear lower bound [V]
V_ADC_MAX = 2.45          # Effective linear upper bound [V]
V_OFFSET = 1.30           # DC mid-rail bias of [0.15, 2.45] V window [V]
V_HALF_SPAN = 0.5 * (V_ADC_MAX - V_ADC_MIN)  # Half-span for INL scaling [V]
LSB_ESP32 = 3.3 / 4096.0  # Nominal 12-bit quantization step [V/LSB]

# Sensing front-end parameters (Section 2, Eqs. 3-5)
V_NOM = 220.0             # Nominal RMS line voltage [V]
CT_RATIO = 2000.0         # SCT-013-000 turns ratio (100 A : 50 mA)
R_BURDEN = 10.0           # Precision 0.1% burden resistor [Ohm]
V_VT_GAIN = 0.8 / (V_NOM * np.sqrt(2.0))     # ZMPT101B stage gain (~0.8 Vpk at 220 Vrms)

# Background grid voltage harmonics: order -> (V_h / V_1, phase [rad]), THDv = 1.75%
V_HARMONICS = {3: (0.010, 0.2), 5: (0.012, -0.5), 7: (0.008, 0.4)}

# Industrial load archetypes: I1 [A rms], phi1_deg [deg], harmonics {h: (I_h / I_1, phase [rad])}
LOAD_ARCHETYPES = {
    "Resistive Heating & Ovens": {
        "I1": 40.0, "phi1_deg": 2.0,
        "harmonics": {3: (0.012, 0.1), 5: (0.014, -0.3), 7: (0.007, 0.2)},
    },
    "DOL Induction Motor (Loaded)": {
        "I1": 40.0, "phi1_deg": 40.0,
        "harmonics": {5: (0.045, 0.4), 7: (0.030, -0.2), 11: (0.012, 0.1)},
    },
    "6-Pulse VFD (Diode Front-End)": {
        "I1": 40.0, "phi1_deg": 18.2,
        "harmonics": {
            5: (0.50, 0.3), 7: (0.30, -0.4), 11: (0.12, 0.5),
            13: (0.08, -0.2), 17: (0.035, 0.2), 19: (0.025, -0.3),
        },
    },
    "Switched-Mode Rectifier / Welder": {
        "I1": 35.0, "phi1_deg": 38.0,
        "harmonics": {
            3: (0.30, 0.2), 5: (0.22, -0.3), 7: (0.14, 0.4),
            9: (0.08, -0.1), 11: (0.05, 0.3), 13: (0.03, -0.2), 17: (0.015, 0.1),
        },
    },
}


# --- Block 1: Analytical reference quantities (IEEE Std 1459-2010) ---

def compute_true_metrics(cfg):
    """Return exact IEEE 1459 reference values across all injected harmonics."""
    v1, i1 = V_NOM, cfg["I1"]
    phi1 = np.deg2rad(cfg["phi1_deg"])

    v_h2 = sum((v1 * r) ** 2 for r, _ in V_HARMONICS.values())
    i_h2 = sum((i1 * r) ** 2 for r, _ in cfg["harmonics"].values())
    v_rms = np.sqrt(v1 ** 2 + v_h2)
    i_rms = np.sqrt(i1 ** 2 + i_h2)

    p1 = v1 * i1 * np.cos(phi1)
    q1 = v1 * i1 * np.sin(phi1)
    p_harm = sum(
        (v1 * rv) * (i1 * cfg["harmonics"][h][0]) * np.cos(phv - cfg["harmonics"][h][1])
        for h, (rv, phv) in V_HARMONICS.items() if h in cfg["harmonics"]
    )
    p_tot = p1 + p_harm
    s_tot = v_rms * i_rms

    return {
        "Vrms": v_rms, "Irms": i_rms, "P": p_tot, "S": s_tot,
        "Q1": q1, "DPF": np.cos(phi1), "PF": p_tot / s_tot,
        "THDi": np.sqrt(i_h2) / i1 * 100.0,
    }


# --- Block 2: Front-end acquisition and embedded signal-processing chain ---

def apply_esp32_adc(sig, n_samples):
    """Model ESP32 ADC1 cubic INL (+/-12 LSB), 2 mV RMS noise, clipping, and DC removal."""
    x_norm = np.clip((sig - V_OFFSET) / V_HALF_SPAN, -1.0, 1.0)
    inl_amp = rng.uniform(-12.0, 12.0) * LSB_ESP32
    sig_dist = sig + inl_amp * (x_norm ** 3) + rng.normal(0.0, 2.0e-3, size=len(sig))
    sig_q = np.round(np.clip(sig_dist, V_ADC_MIN, V_ADC_MAX) / LSB_ESP32) * LSB_ESP32
    return sig_q - np.mean(sig_q[:n_samples])

def simulate_trial(cfg, use_external_adc=False):
    """Execute one Monte Carlo draw through sensing, ADC, skew alignment, and IEEE 1459 DSP."""
    # Grid frequency drift and quasi-coherent 10-cycle window length
    fg = rng.uniform(59.5, 60.5)
    fg_est = fg + rng.normal(0.0, 0.03)
    N = int(round(N_CYCLES * F_S / fg_est))
    k = np.arange(N + 2)
    t_v = k * T_S

    # Post-calibration residual tolerances (uniform distributions)
    g_ct = 1.0 + rng.uniform(-0.015, 0.015) + rng.uniform(-0.001, 0.001)  # CT + 0.1% burden
    dphi_ct = np.deg2rad(rng.uniform(-0.35, 0.35))                        # CT phase residual [rad]
    fc_ct = rng.uniform(2000.0, 4000.0)                                   # CT -3 dB cutoff [Hz]
    g_vt = 1.0 + rng.uniform(-0.005, 0.005)                               # ZMPT101B gain residual
    dphi_vt = np.deg2rad(rng.uniform(-0.25, 0.25))                        # ZMPT101B phase residual [rad]

    # Inter-channel multiplexing skew (zero when using simultaneous-sampling ADS131M02)
    dt_mux, dt_mux_nom = (0.0, 0.0) if use_external_adc else (rng.uniform(20e-6, 40e-6), 30e-6)
    t_i = t_v + dt_mux

    # Voltage waveform synthesis at ADC input
    v_prim = np.sqrt(2.0) * V_NOM * np.cos(2.0 * np.pi * fg * t_v + dphi_vt)
    for h, (rv, phv) in V_HARMONICS.items():
        v_prim += np.sqrt(2.0) * (V_NOM * rv) * np.cos(2.0 * np.pi * h * fg * t_v + phv + dphi_vt)
    v_adc_in = V_OFFSET + g_vt * V_VT_GAIN * v_prim

    # Current waveform synthesis with first-order CT frequency response normalized at fg
    phi1 = np.deg2rad(cfg["phi1_deg"])
    mag1 = 1.0 / np.sqrt(1.0 + (fg / fc_ct) ** 2)
    ang1 = -np.arctan(fg / fc_ct)
    i_seen = np.sqrt(2.0) * cfg["I1"] * np.cos(2.0 * np.pi * fg * t_i - phi1 + dphi_ct)
    for h, (ri, ph_h) in cfg["harmonics"].items():
        fh = h * fg
        mag_h = (1.0 / np.sqrt(1.0 + (fh / fc_ct) ** 2)) / mag1
        ang_h = -np.arctan(fh / fc_ct) - ang1
        i_seen += np.sqrt(2.0) * (cfg["I1"] * ri) * mag_h * np.cos(
            2.0 * np.pi * fh * t_i + ph_h + dphi_ct + ang_h
        )
    i_adc_in = V_OFFSET + g_ct * (i_seen / CT_RATIO) * R_BURDEN

    # Digitization stage
    if use_external_adc:
        v_meas = v_adc_in - V_OFFSET + rng.normal(0.0, 5e-5, size=len(k))
        i_meas = i_adc_in - V_OFFSET + rng.normal(0.0, 5e-5, size=len(k))
    else:
        v_meas = apply_esp32_adc(v_adc_in, N)
        i_meas = apply_esp32_adc(i_adc_in, N)

    v_raw = v_meas / V_VT_GAIN
    i_raw = (i_meas / R_BURDEN) * CT_RATIO

    # Convex linear phase-skew interpolation (Eq. 13a)
    m = int(np.floor(dt_mux_nom / T_S))
    alpha = (dt_mux_nom / T_S) - m
    v_al = (1.0 - alpha) * v_raw[m:m + N] + alpha * v_raw[m + 1:m + 1 + N]
    i_win = i_raw[:N]

    # Time-domain integration branch (Eqs. 6-8, 10a)
    v_rms = np.sqrt(np.mean(v_al ** 2))
    i_rms = np.sqrt(np.mean(i_win ** 2))
    p_tot = np.mean(v_al * i_win)
    s_tot = v_rms * i_rms
    pf_true = np.clip(p_tot / s_tot, -1.0, 1.0)

    # Hanning-windowed spectral branch (Eqs. 9 and 13)
    n_idx = np.arange(N)
    w = 0.5 * (1.0 - np.cos(2.0 * np.pi * n_idx / N))
    w_sum = np.sum(w)
    t_win = n_idx * T_S

    e1 = np.exp(-1j * 2.0 * np.pi * fg_est * t_win)
    V1_c = (2.0 / w_sum) * np.sum(w * v_al * e1)
    I1_c = (2.0 / w_sum) * np.sum(w * i_win * e1)
    V1_rms, I1_rms = np.abs(V1_c) / np.sqrt(2.0), np.abs(I1_c) / np.sqrt(2.0)
    phi1_est = np.angle(V1_c) - np.angle(I1_c)

    i_h2_est = 0.0
    for h in range(2, H_MAX + 1):
        Ih_c = (2.0 / w_sum) * np.sum(w * i_win * np.exp(-1j * 2.0 * np.pi * h * fg_est * t_win))
        i_h2_est += (np.abs(Ih_c) / np.sqrt(2.0)) ** 2

    return {
        "Vrms": v_rms, "Irms": i_rms, "P": p_tot, "S": s_tot,
        "Q1": V1_rms * I1_rms * np.sin(phi1_est),
        "DPF": np.cos(phi1_est), "PF": pf_true,
        "THDi": np.sqrt(i_h2_est) / I1_rms * 100.0,
    }

# Monte Carlo core
def run_monte_carlo(cfg, use_external_adc=False):
    """Run M_TRIALS draws and return (mean bias, 95th-percentile |error|) per quantity."""
    truth = compute_true_metrics(cfg)
    keys = ["Vrms", "Irms", "P", "S", "Q1", "DPF", "PF", "THDi"]
    errs = {k: np.empty(M_TRIALS) for k in keys}

    for t in range(M_TRIALS):
        est = simulate_trial(cfg, use_external_adc=use_external_adc)
        for k in ("Vrms", "Irms", "P", "S"):
            errs[k][t] = (est[k] - truth[k]) / truth[k] * 100.0
        # Normalize Q1 error to S when reactive power is negligible (resistive load)
        q_den = truth["Q1"] if abs(truth["Q1"]) > 0.05 * truth["S"] else truth["S"]
        errs["Q1"][t] = (est["Q1"] - truth["Q1"]) / q_den * 100.0
        errs["DPF"][t] = est["DPF"] - truth["DPF"]
        errs["PF"][t] = est["PF"] - truth["PF"]
        errs["THDi"][t] = est["THDi"] - truth["THDi"]

    summary = {k: (np.mean(errs[k]), np.percentile(np.abs(errs[k]), 95.0)) for k in keys}
    return truth, summary


# --- Block 3: Local FSM and harmonic-locked APFC verification (Section 5.2, Figure 5) ---

def run_fsm_verification():
    """Simulate a 20-min duty cycle across four industrial regimes and save Figure 5."""
    dt_step = 10.0                                         # Evaluation step [s]
    t_min = np.linspace(0.0, 20.0, int(20.0 * 60.0 / dt_step) + 1)
    n = len(t_min)

    # FSM setpoints (Eqs. 12, 14, and 17)
    dpf_target = 0.95      # Target fundamental displacement power factor
    thdi_max = 15.0        # Harmonic lock-out threshold [%]
    p_idle_thr = 1.2       # Idle load-shedding threshold [kW]
    t_idle_min = 2.0       # Condensed idle dwell for plot [min] (10 min in field)
    q_step = 1.5           # Discrete capacitor bank step [kvar]
    t_apfc_min = 0.5       # APFC stabilization dwell [min] (30 s)

    P_m, Q1_m, THDi_m = np.zeros(n), np.zeros(n), np.zeros(n)
    DPF_m, PF_m = np.full(n, np.nan), np.full(n, np.nan)
    cap_steps, naive_steps = np.zeros(n), np.zeros(n)
    lockout, shed = np.zeros(n), np.zeros(n)

    idle_t, apfc_t, active_steps = 0.0, 0.0, 0
    in_idle, in_apfc = False, False

    for i, tm in enumerate(t_min):
        if tm < 5.0:
            p1, q1_raw, thdi = 6.75, 5.65, 5.4     # Loaded DOL induction motor
        elif tm < 10.0:
            p1, q1_raw, thdi = 0.85, 2.55, 6.2     # Unloaded / idling DOL motor
        elif tm < 15.0:
            p1, q1_raw, thdi = 8.35, 2.74, 60.0    # 6-pulse VFD (DPF = 0.95)
        else:
            p1, q1_raw, thdi = 8.00, 3.64, 60.0    # 6-pulse VFD (DPF = 0.91)

        p1_obs = p1 + rng.normal(0.0, 0.05)
        thdi_obs = thdi + rng.normal(0.0, 0.4)

        # Idle disconnection timer (Eq. 14)
        if p1_obs < p_idle_thr:
            idle_t = 0.0 if not in_idle else idle_t + dt_step / 60.0
            in_idle = True
        else:
            in_idle, idle_t = False, 0.0

        if idle_t >= t_idle_min - 1e-9:
            shed[i], active_steps = 1, 0
        else:
            # Harmonic lock-out and displacement-PF capacitor staging (Eqs. 12 and 17)
            if thdi_obs >= thdi_max:
                lockout[i], active_steps, apfc_t, in_apfc = 1, 0, 0.0, False
            else:
                q1_net = q1_raw - active_steps * q_step
                while q1_net < 0.0 and active_steps > 0:
                    active_steps -= 1
                    q1_net = q1_raw - active_steps * q_step
                    apfc_t, in_apfc = 0.0, False

                dpf_net = p1_obs / np.hypot(p1_obs, q1_net)
                if dpf_net < dpf_target and q1_net > 0.0:
                    apfc_t = 0.0 if not in_apfc else apfc_t + dt_step / 60.0
                    in_apfc = True
                    if apfc_t >= t_apfc_min - 1e-9:
                        q_comp = p1_obs * (np.tan(np.arccos(dpf_net)) - np.tan(np.arccos(dpf_target)))
                        add = int(np.floor(q_comp / q_step))
                        if add >= 1:
                            active_steps += min(add, 4 - active_steps)
                            apfc_t, in_apfc = 0.0, False
                else:
                    apfc_t, in_apfc = 0.0, False

            q1_eff = q1_raw - active_steps * q_step
            dpf_eff = p1_obs / np.hypot(p1_obs, q1_eff)
            P_m[i], Q1_m[i], THDi_m[i] = p1_obs, q1_eff, thdi_obs
            DPF_m[i] = dpf_eff
            PF_m[i] = dpf_eff / np.sqrt(1.0 + (thdi_obs / 100.0) ** 2)

        # Unprotected baseline switching on true PF < 0.95 without harmonic lock-out
        pf_raw = (p1_obs / np.hypot(p1_obs, q1_raw)) / np.sqrt(1.0 + (thdi_obs / 100.0) ** 2)
        naive_steps[i] = 2 if (pf_raw < dpf_target and shed[i] == 0) else 0
        cap_steps[i] = active_steps

    # Plot Figure 5
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.28})
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 7.0), sharex=True)

    ax1 = axes[0]
    l1, = ax1.plot(t_min, P_m, label=r"$P_1$ (kW)", color="#1f77b4", lw=1.6)
    l2, = ax1.plot(t_min, Q1_m, label=r"$Q_{1,\mathrm{net}}$ (kvar)", color="#ff7f0e", lw=1.6, ls="--")
    l3 = ax1.axhline(p_idle_thr, color="#1f77b4", ls=":", lw=1.1, label=r"$P_{\mathrm{thr}}$")
    ax1.set_ylabel("Power (kW / kvar)")
    ax1.set_ylim(-0.5, 11.4)

    ax1_r = ax1.twinx()
    l4, = ax1_r.plot(t_min, THDi_m, label=r"$\mathrm{THD}_I$ (%)", color="#d62728", lw=1.4)
    l5 = ax1_r.axhline(thdi_max, color="#d62728", ls="-.", lw=1.1, label=r"$\mathrm{THD}_{I,\max}$ (15%)")
    ax1_r.set_ylabel(r"$\mathrm{THD}_I$ (%)", color="#d62728")
    ax1_r.set_ylim(-5, 98)
    ax1_r.grid(False)

    for xpos, txt in [
        (2.5, "DOL Motor\n(Loaded)"),
        (7.5, "DOL Motor\n(Idling \u2192 Shed)"),
        (12.5, "6-Pulse VFD\n(DPF = 0.95)"),
        (17.5, "6-Pulse VFD\n(DPF = 0.91)"),
    ]:
        ax1.text(xpos, 10.9, txt, ha="center", va="top", fontsize=7.8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))

    handles_a = [l1, l2, l3, l4, l5]
    ax1.legend(handles_a, [h.get_label() for h in handles_a],
               loc="lower center", bbox_to_anchor=(0.5, 1.01),
               ncol=5, frameon=True, fontsize=7.4, columnspacing=1.0, handlelength=1.8)
    ax1.set_title("(a) Active/Reactive Power and Current Harmonic Distortion Across Industrial Regimes",
                  pad=24, fontsize=9.2)

    ax2 = axes[1]
    ax2.plot(t_min, DPF_m, label=r"Displacement PF ($\cos\varphi_1$)", color="#2ca02c", lw=1.6)
    ax2.plot(t_min, PF_m, label=r"True PF ($P/S$)", color="#9467bd", lw=1.6, ls="--")
    ax2.axhline(dpf_target, color="black", ls=":", lw=1.1, label=r"$DPF_{\mathrm{target}} = 0.95$")
    ax2.text(8.5, 0.78, "Load OFF\n(NC Opened)", ha="center", va="center",
             fontsize=7.6, color="#666666", style="italic")
    ax2.set_ylabel("Power Factor")
    ax2.set_ylim(0.48, 1.05)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=7.6)
    ax2.set_title("(b) IEEE 1459 Separation of Displacement Power Factor and True Power Factor",
                  pad=24, fontsize=9.2)

    ax3 = axes[2]
    ax3.step(t_min, cap_steps, where="post", label="Proposed FSM Cap. Steps (NO)", color="#1f77b4", lw=1.8)
    ax3.step(t_min, naive_steps, where="post", label="Unprotected True-PF APFC (Unsafe on VFD)",
             color="#6e6e6e", lw=1.3, ls=":")
    ax3.fill_between(t_min, 0, lockout * 2.35, step="post", color="#d62728", alpha=0.14,
                     label="Harmonic Lock-Out Active")
    ax3.fill_between(t_min, 0, shed * 2.35, step="post", color="#ff7f0e", alpha=0.18,
                     label="Idle Load Shed (NC Opened)")
    ax3.set_ylabel("Capacitor Steps")
    ax3.set_xlabel("Time (min)")
    ax3.set_ylim(-0.15, 2.55)
    ax3.set_yticks([0, 1, 2])
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, fontsize=7.5)
    ax3.set_title("(c) Local FSM Actuation States and Harmonic Lock-Out Protection",
                  pad=32, fontsize=9.2)

    for ax in axes:
        for x in (5.0, 10.0, 15.0):
            ax.axvline(x, color="gray", ls="--", lw=0.8, alpha=0.6)

    plt.tight_layout(h_pad=1.6)
    plt.savefig("fig5_fsm_verification.png", dpi=300, bbox_inches="tight")
    plt.savefig("fig5_fsm_verification.pdf", bbox_inches="tight")


# --- Block 4: Main execution ---

if __name__ == "__main__":
    print(f"Monte Carlo Verification (M={M_TRIALS}, fs={F_S:.0f} Hz, H_max={H_MAX})")
    for name, cfg in LOAD_ARCHETYPES.items():
        truth, s = run_monte_carlo(cfg, use_external_adc=False)
        print(f"\n[{name}]")
        print(f"  Truth: V={truth['Vrms']:.1f} V, I={truth['Irms']:.1f} A, P={truth['P']:.0f} W, "
              f"Q1={truth['Q1']:.0f} var, DPF={truth['DPF']:.3f}, PF={truth['PF']:.3f}, THDi={truth['THDi']:.1f}%")
        print(f"  U95  : V=±{s['Vrms'][1]:.2f}%, I=±{s['Irms'][1]:.2f}%, P=±{s['P'][1]:.2f}%, "
              f"S=±{s['S'][1]:.2f}%, Q1=±{s['Q1'][1]:.2f}%, DPF=±{s['DPF'][1]:.3f}, "
              f"PF=±{s['PF'][1]:.3f}, THDi=±{s['THDi'][1]:.2f} pp (bias={s['THDi'][0]:+.2f} pp)")

    _, s_ads = run_monte_carlo(LOAD_ARCHETYPES["6-Pulse VFD (Diode Front-End)"], use_external_adc=True)
    print("\n[6-Pulse VFD — Optional ADS131M02]")
    print(f"  U95  : V=±{s_ads['Vrms'][1]:.2f}%, I=±{s_ads['Irms'][1]:.2f}%, P=±{s_ads['P'][1]:.2f}%, "
          f"S=±{s_ads['S'][1]:.2f}%, Q1=±{s_ads['Q1'][1]:.2f}%, DPF=±{s_ads['DPF'][1]:.3f}, "
          f"PF=±{s_ads['PF'][1]:.3f}, THDi=±{s_ads['THDi'][1]:.2f} pp (bias={s_ads['THDi'][0]:+.2f} pp)")

    run_fsm_verification()
    print("\nSaved fig5_fsm_verification.png and fig5_fsm_verification.pdf")
