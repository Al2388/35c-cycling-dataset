# -*- coding: utf-8 -*-
"""
35 degC C-scan rest analysis. Clean re-run from cycler + temperature + summary NPZ.
Two iron rules:
  (1) "change with rest" = robust linear fit over the whole series (slope x duration),
      NEVER last-minus-first.
  (2) significance judged against TWO noise floors:
      (A) startpoint sigma_ROI (repeatability), (B) detrended residual SD within the segment.
Units for reporting: amplitude -> mV, tof -> ns, energy -> a.u.
"""
import os, glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = r"D:/35c_dataset_summary"
OUT  = os.path.join(ROOT, "OUT")
os.makedirs(OUT, exist_ok=True)

CYCLER   = os.path.join(ROOT, "cycler", "LFP860_35degrees.002.txt")
TEMP     = os.path.join(ROOT, "temperature", "per_line_temperature.csv")
ROI_META = os.path.join(ROOT, "analysis_inputs", "roi_summary.json")
META     = os.path.join(ROOT, "analysis_inputs", "meta.csv")
NPZ_GLOB = os.path.join(ROOT, "ultrasound", "*", "scan_*.npz")
NF_GLOB  = os.path.join(ROOT, "noise_floor", "source_scans", "*", "scan_*.npz")

# unit conversion + display names
MODS = ["amplitude", "tof", "energy"]
SCALE = {"amplitude": 1e3, "tof": 1e3, "energy": 1.0}   # V->mV, us->ns, a.u.
UNIT  = {"amplitude": "mV", "tof": "ns", "energy": "a.u."}
ALPHA_T_TOF_NS_PER_C = -53.0   # ToF thermal sensitivity

SOC_BY_STEP = {5: 20, 7: 40, 9: 60, 11: 80}
REST_STEPS  = [5, 7, 9, 11]

REPORT = []   # collect assertion / sanity notes
def note(msg):
    REPORT.append(msg); print(msg)

# ----------------------------------------------------------------------------
# STEP 0 : ROI mask + subregions
# ----------------------------------------------------------------------------
def step0():
    note("\n===== STEP 0 : ROI mask =====")
    roi = json.load(open(ROI_META))["roi"]
    x0, x1, y0, y1 = roi["x0_mm"], roi["x1_mm"], roi["y0_mm"], roi["y1_mm"]
    n_exp = roi["n_pixels"]

    f0 = sorted(glob.glob(NPZ_GLOB))[0]
    d = np.load(f0)
    x = d["x_mm"]; y = d["y_mm"]          # (500,), (144,)
    mask = (y[:, None] >= y0) & (y[:, None] <= y1) & (x[None, :] >= x0) & (x[None, :] <= x1)
    note(f"  x_mm {x.shape}, y_mm {y.shape}; mask {mask.shape} sum={int(mask.sum())} (expect {n_exp})")
    if int(mask.sum()) != n_exp:
        note(f"  !! ASSERTION FAIL: ROI pixel count {int(mask.sum())} != {n_exp}")
    else:
        note("  OK ROI pixel count matches.")
    np.save(os.path.join(OUT, "roi_mask.npy"), mask)

    # subregions in X (tab on the right / large X). Rely on the ROI mask's own
    # X-cap for the upper proximal bound so the three regions partition it exactly.
    sub = {
        "tab_distal":   mask & (x[None, :] < 30.0),
        "interior":     mask & (x[None, :] >= 30.0) & (x[None, :] < 50.0),
        "tab_proximal": mask & (x[None, :] >= 50.0),
    }
    for k, mk in sub.items():
        np.save(os.path.join(OUT, f"mask_{k}.npy"), mk)
        note(f"  sub {k:13s}: {int(mk.sum())} px")
    tot = sum(int(v.sum()) for v in sub.values())
    note(f"  sub total = {tot} (expect {int(mask.sum())}) -> {'OK' if tot==int(mask.sum()) else 'MISMATCH'}")

    # figure: mask drawn on an amplitude map
    amp = d["amplitude"] * SCALE["amplitude"]
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.pcolormesh(x, y, amp, shading="auto", cmap="viridis")
    fig.colorbar(im, ax=ax, label="amplitude (mV)")
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=2))
    for a in (30.0, 50.0):
        ax.plot([a, a], [y0, y1], "r--", lw=1)
    ax.annotate("tab side (large X)", xy=(x1, (y0 + y1) / 2), xytext=(x1 + 1, (y0 + y1) / 2),
                va="center", color="red", rotation=90)
    ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)")
    ax.set_title("ROI mask on amplitude map (35C) | distal | interior | proximal(tab)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_roi_mask.png"), dpi=150); plt.close(fig)
    return mask, sub

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def roi_mean(npz_path, mask, mod):
    d = np.load(npz_path)
    a = d[mod].astype(np.float64)
    return float(np.nanmean(a[mask])) * SCALE[mod]

def frame_time_center(npz_path):
    d = np.load(npz_path)
    return float(np.nanmedian(d["line_unix_center_s"]))

def robust_fit(t, y):
    """Theil-Sen primary; OLS for p-value. Returns dict."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    span = t.max() - t.min()
    ts = stats.theilslopes(y, t)            # slope, intercept, lo, hi
    slope, icpt = ts[0], ts[1]
    resid = y - (icpt + slope * t)
    resid_sd = float(np.std(resid, ddof=2)) if len(t) > 2 else float("nan")
    dfit = slope * span
    lr = stats.linregress(t, y)
    return dict(slope=slope, intercept=icpt, span=span, dfit=dfit,
                resid_sd=resid_sd, p_value=lr.pvalue, ols_slope=lr.slope,
                snr_B=(abs(dfit) / resid_sd if resid_sd > 0 else float("nan")))

# ----------------------------------------------------------------------------
# STEP 1 : noise floor A
# ----------------------------------------------------------------------------
def step1(mask):
    note("\n===== STEP 1 : noise floor A (repeatability) =====")
    nf = sorted(glob.glob(NF_GLOB))
    note(f"  {len(nf)} repeat scans")
    rows = []; series = {}
    for mod in MODS:
        vals = np.array([roi_mean(f, mask, mod) for f in nf])
        series[mod] = vals
        rows.append(dict(modality=mod, sigma_ROI=float(np.std(vals, ddof=1)),
                         N=len(vals), mean=float(vals.mean()), unit=UNIT[mod]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "noise_floor_A.csv"), index=False)
    exp = {"amplitude": 2.22, "tof": 4.70, "energy": 0.081}
    for r in rows:
        note(f"  {r['modality']:9s} sigma_ROI={r['sigma_ROI']:.4g} {r['unit']} "
             f"(expect ~{exp[r['modality']]}) mean={r['mean']:.4g}")
    # figure: 6 repeat ROI-means flat
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, mod in zip(axs, MODS):
        v = series[mod]
        ax.plot(np.arange(1, len(v) + 1), v, "o-")
        ax.axhline(v.mean(), color="gray", ls="--", lw=1)
        ax.set_title(f"{mod}: sigma={np.std(v,ddof=1):.3g} {UNIT[mod]}")
        ax.set_xlabel("repeat scan #"); ax.set_ylabel(f"ROI-mean ({UNIT[mod]})")
    fig.suptitle("Noise floor A: 6 startpoint repeat scans (flat = pure repeatability)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_noise_floorA.png"), dpi=150); plt.close(fig)

    # per-pixel sigma maps across the 6 repeats (style matching figB reference)
    fig_noise_sigma_maps(nf, mask)
    return {r["modality"]: r["sigma_ROI"] for r in rows}

def fig_noise_sigma_maps(nf, mask):
    """Per-pixel SD over the 6 repeat scans, full field, green ROI box, med/p95 box."""
    d0 = np.load(nf[0]); x = d0["x_mm"]; y = d0["y_mm"]
    x0, x1, y0, y1 = x[mask.any(0)].min(), x[mask.any(0)].max(), \
                     y[mask.any(1)].min(), y[mask.any(1)].max()
    titles = {"amplitude": "(a) σ amplitude (V)", "tof": "(b) σ ToF (µs)",
              "energy": "(c) σ energy"}
    # display units inside the annotation box (V/us shown on axes; med/p95 in mV/ns/raw)
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    for ax, mod in zip(axs, MODS):
        stack = np.stack([np.load(f)[mod].astype(np.float64) for f in nf])  # (6,144,500)
        sig = np.nanstd(stack, axis=0, ddof=1)                              # native units (V/us/raw)
        roi_vals = sig[mask]
        med, p95 = np.nanmedian(roi_vals), np.nanpercentile(roi_vals, 95)
        vmax = float(np.nanpercentile(sig, 99))
        im = ax.pcolormesh(x, y, sig, shading="auto", cmap="magma", vmin=0, vmax=vmax)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(f"σ {mod} ({UNIT[mod] if mod=='energy' else ('V' if mod=='amplitude' else 'µs')})")
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="lime", lw=2.2))
        ax.text(x0 + 1.5, y0 + 3, "ROI", color="black",
                bbox=dict(fc="lime", ec="none", alpha=0.85, pad=2), fontsize=11, va="top")
        if mod == "energy":
            txt = f"ROI per-pixel σ\nmed = {med:.2f}\np95 = {p95:.2f}"
        else:
            sc = 1e3  # V->mV, us->ns
            u = "mV" if mod == "amplitude" else "ns"
            txt = f"ROI per-pixel σ\nmed = {med*sc:.2f} {u}\np95 = {p95*sc:.2f} {u}"
        ax.text(0.97, 0.97, txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=10, bbox=dict(fc="white", ec="black", alpha=0.9))
        ax.set_title(titles[mod]); ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)")
        ax.invert_yaxis()
    fig.suptitle(f"Per-pixel σ maps from 6 repeat scans  —  ROI = 50.0 × 39.8 mm "
                 f"({int(mask.sum()):,} px)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(OUT, "fig_noise_floorA_sigma_maps.png"), dpi=150)
    plt.close(fig)

# ----------------------------------------------------------------------------
# STEP 2 : SOC labels + Coulomb count + OCV
# ----------------------------------------------------------------------------
def load_cycler():
    df = pd.read_csv(CYCLER, sep="\t", skiprows=6)
    df.columns = [c.strip() for c in df.columns]
    df = df[[c for c in df.columns if not c.startswith("Unnamed")]]
    for c in ["Capacity", "Energy", "Current", "Voltage"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Step"] = pd.to_numeric(df["Step"], errors="coerce").astype(int)
    df["dpt"] = pd.to_datetime(df["DPT Time"].str.strip(), format="%d/%m/%Y %H:%M:%S")
    return df

def step2():
    note("\n===== STEP 2 : SOC labels + Coulomb count + OCV =====")
    df = load_cycler()
    C_REF = 0.86  # Ah nominal (LFP860)
    # cumulative charge added by charge steps (Capacity resets per step -> take max per charge step)
    cum = 0.0; soc_rows = []
    for stp in range(1, 12 + 1):
        sd = df[df["Step"] == stp]
        if len(sd) == 0: continue
        md = sd["MD"].iloc[0]
        dcap = sd["Capacity"].max()
        if md == "C":
            cum += dcap
        if stp in SOC_BY_STEP:
            soc_cc = 100.0 * cum / C_REF
            soc_rows.append(dict(step=stp, label_soc=SOC_BY_STEP[stp],
                                 cumulative_charge_Ah=round(cum, 4),
                                 C_ref_Ah=C_REF, coulomb_SOC_pct=round(soc_cc, 2),
                                 V_start=sd["Voltage"].iloc[0], V_end=sd["Voltage"].iloc[-1]))
    soc = pd.DataFrame(soc_rows)
    soc.to_csv(os.path.join(OUT, "soc_labels.csv"), index=False)
    for r in soc_rows:
        ok = abs(r["coulomb_SOC_pct"] - r["label_soc"]) < 3
        note(f"  step{r['step']:>2}: label={r['label_soc']}% coulomb={r['coulomb_SOC_pct']}% "
             f"{'OK' if ok else 'MISMATCH'}")

    # OCV per rest plateau + drift fit on back half
    ocv_rows = []; ocv_series = {}
    for stp in REST_STEPS:
        sd = df[df["Step"] == stp].copy()
        t = (sd["dpt"] - sd["dpt"].iloc[0]).dt.total_seconds() / 60.0
        v = sd["Voltage"].values
        soc_lbl = SOC_BY_STEP[stp]
        pd.DataFrame({"rest_min": t.values, "voltage_V": v}).to_csv(
            os.path.join(OUT, f"ocv_{soc_lbl}.csv"), index=False)
        ocv_series[soc_lbl] = (t.values, v)
        # back half fit
        half = t.values >= (t.values.max() / 2)
        lr = stats.linregress(t.values[half], v[half])
        end_slope = lr.slope * 1000.0  # mV/min
        dv_total = (v[-1] - v[0]) * 1000.0  # mV (display only)
        ocv_rows.append(dict(SOC=soc_lbl, dV_total_mV=round(dv_total, 3),
                             end_slope_mV_per_min=round(end_slope, 4),
                             still_drifting=bool(abs(end_slope) > 0.01)))
        note(f"  OCV {soc_lbl}%: dV_total={dv_total:+.2f} mV, end_slope={end_slope:+.4f} mV/min")
    pd.DataFrame(ocv_rows).to_csv(os.path.join(OUT, "ocv_summary.csv"), index=False)
    return df, ocv_series

# ----------------------------------------------------------------------------
# STEP 3 : temperature stats
# ----------------------------------------------------------------------------
def step3():
    note("\n===== STEP 3 : temperature =====")
    t = pd.read_csv(TEMP)
    rows = []; series = {}
    for stp in REST_STEPS:
        sd = t[t["step"] == stp]
        sig = sd["cell_c"].std(ddof=1)
        span = sd["cell_c"].max() - sd["cell_c"].min()
        env = 3 * sig * abs(ALPHA_T_TOF_NS_PER_C)
        soc_lbl = SOC_BY_STEP[stp]
        rows.append(dict(SOC=soc_lbl, sigma_T_mC=round(sig * 1000, 2),
                         span_mC=round(span * 1000, 2), mean_C=round(sd["cell_c"].mean(), 4),
                         n=len(sd), env3sig_ToF_ns=round(env, 3)))
        tt = (sd["unix_s"].values - sd["unix_s"].values.min()) / 60.0
        series[soc_lbl] = (tt, sd["cell_c"].values, sig)
        note(f"  {soc_lbl}%: sigma_T={sig*1000:.2f} mC span={span*1000:.1f} mC "
             f"mean={sd['cell_c'].mean():.3f} C env3sig_ToF={env:.2f} ns n={len(sd)}")
    # full-segment sigma sanity (all rest steps together)
    allrest = t[t["step"].isin(REST_STEPS)]
    note(f"  ALL-rest sigma_T = {allrest['cell_c'].std(ddof=1)*1000:.2f} mC (expect ~65.7)")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "temp_summary.csv"), index=False)

    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=False)
    for ax, soc_lbl in zip(axs.ravel(), [20, 40, 60, 80]):
        tt, cc, sig = series[soc_lbl]
        m = cc.mean()
        ax.plot(tt, cc, ".", ms=2, alpha=0.5)
        ax.axhline(m, color="k", lw=1)
        ax.axhspan(m - 3 * sig, m + 3 * sig, color="orange", alpha=0.25, label="+/-3 sigma_T")
        ax.set_title(f"{soc_lbl}% SOC  sigma_T={sig*1000:.1f} mC")
        ax.set_xlabel("rest time (min)"); ax.set_ylabel("cell T (C)"); ax.legend(fontsize=7)
    fig.suptitle("Cell temperature during rest plateaus (35C)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_temp.png"), dpi=150); plt.close(fig)
    return series

# OCV+temp combined figure (needs temp series)
def fig_ocv(ocv_series, temp_series):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax2 = ax.twinx()
    colors = {20: "C0", 40: "C1", 60: "C2", 80: "C3"}
    for soc_lbl in [20, 40, 60, 80]:
        t, v = ocv_series[soc_lbl]
        ax.plot(t, v * 1000, color=colors[soc_lbl], lw=1.5, label=f"OCV {soc_lbl}%")
        tt, cc, _ = temp_series[soc_lbl]
        ax2.plot(tt, cc, color=colors[soc_lbl], lw=0.8, ls=":", alpha=0.6)
    ax.set_xlabel("rest time (min)")
    ax.set_ylabel("OCV (mV)")
    ax2.set_ylabel("cell T (C)  [dotted]")
    ax.set_title("OCV still drifting while temperature flat (35C)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_ocv.png"), dpi=150); plt.close(fig)

# ----------------------------------------------------------------------------
# build per-plateau frame index from meta + NPZ
# ----------------------------------------------------------------------------
def plateau_frames():
    m = pd.read_csv(META)
    # map scan_id -> npz path
    paths = {}
    for f in glob.glob(NPZ_GLOB):
        sid = os.path.basename(os.path.dirname(f))
        # session dir contains scan timestamp; match via meta session_dir basename
        paths[os.path.basename(f).replace("scan_", "").replace(".npz", "")] = f
    # simpler: match by timestamp embedded in filename
    npz = {}
    for f in glob.glob(NPZ_GLOB):
        ts = os.path.basename(f)[len("scan_"):-len(".npz")]
        npz["scan_" + ts] = f
    out = {}
    for stp in REST_STEPS:
        sd = m[m["step"] == stp].sort_values("step_time_relative_min")
        files = [npz[s] for s in sd["scan_id"]]
        out[SOC_BY_STEP[stp]] = (files, sd)
    return out

# ----------------------------------------------------------------------------
# STEP 4 : full-mask evolution
# ----------------------------------------------------------------------------
def step4(mask, sigmaA, frames):
    note("\n===== STEP 4 : full-mask evolution =====")
    rows = []
    panel = {}   # (soc,mod) -> (t,y,fit)
    for soc_lbl, (files, sd) in frames.items():
        tc = np.array([frame_time_center(f) for f in files])
        t = (tc - tc.min()) / 60.0
        for mod in MODS:
            y = np.array([roi_mean(f, mask, mod) for f in files])
            fit = robust_fit(t, y)
            env = 3 * sigmaA["tof"]  # placeholder not used; thermal env handled separately
            panel[(soc_lbl, mod)] = (t, y, fit)
            row = dict(SOC=soc_lbl, modality=mod,
                       slope_per_min=fit["slope"], dfit=fit["dfit"], unit=UNIT[mod],
                       resid_SD=fit["resid_sd"], dfit_over_sigmaA=abs(fit["dfit"]) / sigmaA[mod],
                       snr_vs_residB=fit["snr_B"], slope_p_value=fit["p_value"],
                       window_min=fit["span"])
            rows.append(row)
    # thermal envelope for ToF from temp_summary
    ts = pd.read_csv(os.path.join(OUT, "temp_summary.csv")).set_index("SOC")
    for r in rows:
        if r["modality"] == "tof":
            env = ts.loc[r["SOC"], "env3sig_ToF_ns"]
            r["env3sig_ToF_ns"] = env
            r["dfit_over_env"] = abs(r["dfit"]) / env if env > 0 else float("nan")
        else:
            r["env3sig_ToF_ns"] = ""; r["dfit_over_env"] = ""
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "evolution_summary.csv"), index=False)
    for r in rows:
        extra = ""
        if r["modality"] == "tof":
            extra = f" dfit/env={r['dfit_over_env']:.2f}"
        note(f"  {r['SOC']}% {r['modality']:9s} slope={r['slope_per_min']:+.4g}/min "
             f"dfit={r['dfit']:+.4g}{r['unit']} dfit/sigA={r['dfit_over_sigmaA']:.2f} "
             f"p={r['slope_p_value']:.3g}{extra}")

    # 4x3 figure
    fig, axs = plt.subplots(4, 3, figsize=(13, 14))
    for i, soc_lbl in enumerate([20, 40, 60, 80]):
        for j, mod in enumerate(MODS):
            ax = axs[i, j]
            t, y, fit = panel[(soc_lbl, mod)]
            ax.plot(t, y, "o", ms=5)
            tl = np.linspace(t.min(), t.max(), 50)
            yl = fit["intercept"] + fit["slope"] * tl
            ax.plot(tl, yl, "r-", lw=1.5)
            ax.fill_between(tl, yl - fit["resid_sd"], yl + fit["resid_sd"],
                            color="red", alpha=0.15)
            ax.set_title(f"{soc_lbl}% {mod}\nslope={fit['slope']:+.3g}/min p={fit['p_value']:.2g}",
                         fontsize=9)
            if j == 0: ax.set_ylabel(f"ROI-mean ({UNIT[mod]})")
            if i == 3: ax.set_xlabel("rest time (min)")
    fig.suptitle("STEP 4: full-ROI evolution (13 pts + robust fit + residual band) | rows=SOC cols=modality",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(os.path.join(OUT, "fig_evolution_4x3.png"), dpi=150); plt.close(fig)

# ----------------------------------------------------------------------------
# STEP 5 : spatial tab vs distal
# ----------------------------------------------------------------------------
def step5(sub, sigmaA, frames):
    note("\n===== STEP 5 : spatial (tab vs distal) =====")
    rows = []; series = {}   # (soc,mod) -> dict of region series + t
    md = sub["tab_distal"]; mi = sub["interior"]; mp = sub["tab_proximal"]
    for soc_lbl, (files, sd) in frames.items():
        tc = np.array([frame_time_center(f) for f in files])
        t = (tc - tc.min()) / 60.0
        for mod in MODS:
            yd = np.array([roi_mean(f, md, mod) for f in files])
            yi = np.array([roi_mean(f, mi, mod) for f in files])
            yp = np.array([roi_mean(f, mp, mod) for f in files])
            D = yp - yd
            fitD = robust_fit(t, D)
            fitp = robust_fit(t, yp)
            fitd = robust_fit(t, yd)
            series[(soc_lbl, mod)] = dict(t=t, d=yd, i=yi, p=yp)
            rows.append(dict(SOC=soc_lbl, modality=mod, unit=UNIT[mod],
                             D_slope_per_min=fitD["slope"], D_dfit=fitD["dfit"],
                             prox_dfit=fitp["dfit"], distal_dfit=fitd["dfit"],
                             prox_minus_distal_dfit=fitp["dfit"] - fitd["dfit"],
                             D_dfit_over_sigmaA=abs(fitD["dfit"]) / sigmaA[mod],
                             D_p_value=fitD["p_value"]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "spatial_summary.csv"), index=False)
    for r in rows:
        note(f"  {r['SOC']}% {r['modality']:9s} D_dfit={r['D_dfit']:+.4g}{r['unit']} "
             f"prox_dfit={r['prox_dfit']:+.4g} distal_dfit={r['distal_dfit']:+.4g} "
             f"D_dfit/sigA={r['D_dfit_over_sigmaA']:.2f} p={r['D_p_value']:.3g}")

    for mod, fname in [("amplitude", "fig_spatial_amp.png"),
                       ("tof", "fig_spatial_tof.png"),
                       ("energy", "fig_spatial_energy.png")]:
        fig, axs = plt.subplots(2, 2, figsize=(11, 8))
        for ax, soc_lbl in zip(axs.ravel(), [20, 40, 60, 80]):
            s = series[(soc_lbl, mod)]
            ax.plot(s["t"], s["d"], "o-", label="distal (far from tab)")
            ax.plot(s["t"], s["i"], "s-", label="interior")
            ax.plot(s["t"], s["p"], "^-", label="proximal (tab)")
            ax.set_title(f"{soc_lbl}% SOC")
            ax.set_xlabel("rest time (min)"); ax.set_ylabel(f"ROI-mean ({UNIT[mod]})")
            ax.legend(fontsize=7)
        fig.suptitle(f"STEP 5 spatial {mod}: tab(proximal) vs interior vs distal (35C)")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=150); plt.close(fig)

# ----------------------------------------------------------------------------
def main():
    mask, sub = step0()
    sigmaA = step1(mask)
    cyc, ocv_series = step2()
    temp_series = step3()
    fig_ocv(ocv_series, temp_series)
    frames = plateau_frames()
    step4(mask, sigmaA, frames)
    step5(sub, sigmaA, frames)
    with open(os.path.join(OUT, "RUN_REPORT.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(REPORT))
    note("\nDONE. Outputs in " + OUT)

if __name__ == "__main__":
    main()
