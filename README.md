## ⚠ Summary-only subset

This package excludes the raw A-scan waveforms (`ultrasound/*/lines_raw/`,
~45 GB) from the full dataset. Each `scan_*.npz` here contains the
**extracted** amplitude / ToF / energy 2D maps plus all per-line metadata
(temperature, timestamps, pulse counts) - sufficient for all C-scan-level
analysis (cell-ROI statistics, spatial sub-region comparisons, equilibrium
vs SOC, hysteresis, PCA on the 2D maps, etc).

To re-derive features from the raw 500-sample A-scans (e.g. new ToF
algorithm, waveform-domain PCA), get the full dataset (`D:/35c_dataset/`
on the source machine).

---

# 35 degC LFP cycling C-scan dataset (charge-focus subset)

Self-contained snapshot of the 35 degC long-run LFP860 cycling experiment,
restricted to the SOC 20% -> 80% charge-focus window (Steps 5-11: 4 rest
plateaus + 3 constant-current charge segments).

- **Cell**: LFP860 pouch, nominal 860 mAh
- **Temperature setpoint**: cell ~ 35.6 degC (water bath, Marlin S35 chiller)
- **Time window**: 2026-05-31 07:07:49 -> 21:07:51 (local), 14.0 h
- **Scans**: 93 C-scans, ~9 min apart, 80 x 72 mm FOV at 0.5 mm pitch
- **Cycler protocol**: Maccor schedule on LFP860 channel,
   2 h rest at each SOC plateau between CC charge segments
- **Source batch**: `longrun_cycling_35c_2026-05-30_19-47-06`
  (charge-focus subset of the full 170-scan run)

## Folder layout

```
ultrasound/         93 scan sessions
  cscan_..._rNNN_<ts>/
    scan_<ts>.npz           - C-scan amplitude/tof/energy + per-line metadata
    scan_<ts>_meta.json
    lines_raw/              - 144 per-line raw A-scan NPZ (raw waveforms)
    session_manifest.json
    scan_amp.png            - quick-look C-scan PNGs
    scan_tof.png
    scan_eng.png
cycler/
  LFP860_35degrees.002.txt  - Maccor text export (tab-sep, skiprows=6)
temperature/
  safety_temperature.csv    - watchdog cell TC at 10 s resolution (cell_c column)
  safety_events.log         - watchdog alarms (none triggered in this window)
  per_line_temperature.csv  - consolidated cell TC at ~3.5 s resolution,
                              extracted from each NPZ's line_temperature_mean_c
                              (recommended source for cell-T statistics)
analysis_inputs/
  meta.csv                  - per-scan metadata (step, SOC, V, I, T)
  roi_mask.npy              - canonical 50x40 mm cell ROI (24648 px)
  roi_summary.json          - ROI geometry + sigma_ROI noise floor (N=6 repeats)
  batch_checkpoint.json     - original batch run checkpoint
MANIFEST.csv                - all file paths + sizes + sha256 (smaller files)
README.md                   - this file
```

## Key reproducibility numbers

- **sigma_ROI** (from N=6 startpoint repeats, source `roi_summary.json`):
  - amplitude: 2.22 mV
  - ToF:       4.70 ns
  - energy:    0.0814 a.u.
- **Canonical ROI**: 50.02 x 39.78 mm, center (39.59, 36.00) mm,
  bounds X in [14.59, 64.45], Y in [16.11, 55.38] mm, 24648 pixels.
- **Cell temperature stability over the 14 h window**
  (from `per_line_temperature.csv`, ~3.5 s resolution):
  span = 354 mC, sigma_T = 66 mC, mean = 35.876 degC.
- **Tab orientation**: both tabs on the X-large edge of the ROI.

## Per-plateau time windows (local time)

| Step | Tag    | SOC | Start             | End               |
|---:|---|---:|---|---|
|  5 | rest   | 20% | 2026-05-31 07:07:49 | 2026-05-31 09:07:49 |
|  6 | charge |  -  | 2026-05-31 09:07:49 | 2026-05-31 11:07:49 |
|  7 | rest   | 40% | 2026-05-31 11:07:49 | 2026-05-31 13:07:49 |
|  8 | charge |  -  | 2026-05-31 13:07:49 | 2026-05-31 15:07:50 |
|  9 | rest   | 60% | 2026-05-31 15:07:50 | 2026-05-31 17:07:50 |
| 10 | charge |  -  | 2026-05-31 17:07:50 | 2026-05-31 19:07:51 |
| 11 | rest   | 80% | 2026-05-31 19:07:51 | 2026-05-31 21:07:51 |

## How to load one scan

```python
import numpy as np
from pathlib import Path
sess = Path('ultrasound') / next(Path('ultrasound').iterdir()).name
d = np.load(next(sess.glob('scan_*.npz')))
# C-scan maps (shape 144 x ~160):
amp = d['amplitude']          # mV
tof = d['tof']                # us
eng = d['energy']             # a.u.
# Per-line metadata (length 144):
t   = d['line_temperature_mean_c']     # cell temperature per line, degC
ux  = d['line_unix_center_s']          # line center time, unix s
# Raw waveforms (one NPZ per line, 144 lines):
raw = np.load(next(sess.glob('lines_raw/line_0000.npz')))
# raw includes the digitised A-scans for every (x, y) point on that line
```

## Provenance

Source machine: see project root `d:/SIOT/Ultrasound-Imaging-for-Li-ion-Battery-main`.
Dataset packaged by `scripts/charge_focus/package_35c_dataset.py` on
2026-06-01 14:26:54.
