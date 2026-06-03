# -*- coding: utf-8 -*-
"""
Per-SOC resting-period difference C-scans.
For each rest plateau (20/40/60/80%) and each modality (amplitude/tof/energy):
  - consecutive difference maps:  map_i - map_{i-1}   (i = 1..N-1)
  - cumulative  difference maps:  map_i - map_0        (i = 1..N-1)
Maps cropped to ROI, diverging colormap centred at 0, one panel per scan.
Output: OUT/diff_maps/
"""
import os, glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:/35c_dataset_summary"
OUT  = os.path.join(ROOT, "OUT", "diff_maps")
os.makedirs(OUT, exist_ok=True)
META     = os.path.join(ROOT, "analysis_inputs", "meta.csv")
NPZ_GLOB = os.path.join(ROOT, "ultrasound", "*", "scan_*.npz")
ROI_META = os.path.join(ROOT, "analysis_inputs", "roi_summary.json")

MODS  = ["amplitude", "tof", "energy"]
SCALE = {"amplitude": 1e3, "tof": 1e3, "energy": 1.0}     # V->mV, us->ns
UNIT  = {"amplitude": "mV", "tof": "ns", "energy": "a.u."}
SOC_BY_STEP = {5: 20, 7: 40, 9: 60, 11: 80}
REST_STEPS  = [5, 7, 9, 11]

# ROI mask + bounds
roi = json.load(open(ROI_META))["roi"]
x0, x1, y0, y1 = roi["x0_mm"], roi["x1_mm"], roi["y0_mm"], roi["y1_mm"]
mask = np.load(os.path.join(ROOT, "OUT", "roi_mask.npy"))

# plateau -> ordered npz files + rest-time(min)
def plateau_frames():
    m = pd.read_csv(META)
    npz = {}
    for f in glob.glob(NPZ_GLOB):
        ts = os.path.basename(f)[len("scan_"):-len(".npz")]
        npz["scan_" + ts] = f
    out = {}
    for stp in REST_STEPS:
        sd = m[m["step"] == stp].sort_values("step_time_relative_min")
        files = [npz[s] for s in sd["scan_id"]]
        out[SOC_BY_STEP[stp]] = files
    return out

def load_map(path, mod):
    a = np.load(path)[mod].astype(np.float64) * SCALE[mod]
    a = np.where(mask, a, np.nan)        # keep ROI only
    return a

def rest_time_min(files):
    t = np.array([np.nanmedian(np.load(f)["line_unix_center_s"]) for f in files])
    return (t - t.min()) / 60.0

def grid_dims(n):
    import math
    ncol = 4 if n > 6 else 3
    nrow = math.ceil(n / ncol)
    return nrow, ncol

def plot_diff(maps, times, soc, mod, kind):
    """kind = 'consecutive' or 'cumulative'."""
    if kind == "consecutive":
        diffs = [maps[i] - maps[i - 1] for i in range(1, len(maps))]
        labels = [f"#{i}-#{i-1}\nt={times[i]:.0f}min" for i in range(1, len(maps))]
    else:  # cumulative vs first frame
        diffs = [maps[i] - maps[0] for i in range(1, len(maps))]
        labels = [f"#{i}-#0\nΔt={times[i]:.0f}min" for i in range(1, len(maps))]
    allv = np.concatenate([d[np.isfinite(d)] for d in diffs])
    vmax = float(np.nanpercentile(np.abs(allv), 98))
    if vmax <= 0: vmax = float(np.nanmax(np.abs(allv)) or 1.0)

    n = len(diffs); nrow, ncol = grid_dims(n)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.7 * nrow))
    axs = np.atleast_1d(axs).ravel()
    im = None
    for k, (d, lab) in enumerate(zip(diffs, labels)):
        ax = axs[k]
        im = ax.pcolormesh(d, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
        ax.set_title(lab, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal")
    for k in range(n, len(axs)):
        axs[k].axis("off")
    cb = fig.colorbar(im, ax=axs.tolist(), fraction=0.025, pad=0.02)
    cb.set_label(f"Δ {mod} ({UNIT[mod]})  [±98th pct = {vmax:.3g}]")
    fig.suptitle(f"{soc}% SOC rest — {kind} difference C-scans — {mod} "
                 f"(ROI only; red=increase, blue=decrease)", fontsize=12)
    fname = f"diff_{kind}_{mod}_soc{soc}.png"
    fig.savefig(os.path.join(OUT, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fname

def main():
    frames = plateau_frames()
    made = []
    for soc, files in frames.items():
        times = rest_time_min(files)
        for mod in MODS:
            maps = [load_map(f, mod) for f in files]
            for kind in ("consecutive", "cumulative"):
                made.append(plot_diff(maps, times, soc, mod, kind))
                print("  wrote", made[-1])
    print(f"\nDONE: {len(made)} figures in {OUT}")

if __name__ == "__main__":
    main()
