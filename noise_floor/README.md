# Noise-floor measurement (canonical sigma_ROI source)

This subfolder holds the data that produced `analysis_inputs/roi_summary.json`'s
`roi_aggregated_sigma` numbers. The numbers `(amp 2.219 mV, ToF 4.700 ns,
energy 0.0814 a.u.)` are referenced throughout the analysis as the **noise
floor** sigma_ROI.

## What was measured

6 back-to-back C-scans of the *same physical state* (LFP cell at startpoint
3.238 V, ~25 degC), batch tag `noisefloor_v3.238_2026-05-29_15-02-49`:

| run | timestamp | session |
|---:|---|---|
| r01 | 2026-05-29_15-02-49 | `cscan_noisefloor_v3.238_2026-05-29_15-02-49_r01_2026-05-29_15-02-49` |
| r02 | 2026-05-29_15-11-46 | `cscan_noisefloor_v3.238_2026-05-29_15-02-49_r02_2026-05-29_15-11-46` |
| r03 | 2026-05-29_15-20-44 | `cscan_noisefloor_v3.238_2026-05-29_15-02-49_r03_2026-05-29_15-20-44` |
| r04 | 2026-05-29_15-29-41 | `cscan_noisefloor_v3.238_2026-05-29_15-02-49_r04_2026-05-29_15-29-41` |
| r05 | 2026-05-29_15-38-38 | `cscan_noisefloor_v3.238_2026-05-29_15-02-49_r05_2026-05-29_15-38-38` |
| r06 | 2026-05-29_15-47-36 | `cscan_noisefloor_v3.238_2026-05-29_15-02-49_r06_2026-05-29_15-47-36` |

~9 min between scans. Approx 25 minutes of TC08 cell-T drift across the full
6-scan window (well within the rig's normal envelope).

## Files

```
source_scans/                     6 source scan_*.npz + meta.json + manifest
                                  (lines_raw/ excluded -- raw waveforms not needed
                                  to reproduce sigma_ROI)
noise_floor_sigma_maps.npz        all derived artefacts in one NPZ:
                                    <mod>_stack            (6, 144, 500)  raw stack
                                    <mod>_mean_map         (144, 500)     mean across 6
                                    <mod>_sigma_pixel_map  (144, 500)     SD per pixel (ddof=1)
                                    <mod>_roi_means        (6,)           per-scan ROI mean
                                    <mod>_sigma_roi_aggregated  scalar    SD of ROI means (ddof=1)
                                  x_mm, y_mm, roi_mask included
sigma_summary.csv                 sigma_pixel median/p95/max + sigma_ROI per modality
figures/figA_mean_maps.pdf/png    6-scan-mean amplitude / ToF / energy (canonical)
figures/figB_sigma_maps.pdf/png   per-pixel sigma maps (canonical, masked to ROI)
```

## Definition of sigma_ROI (verbatim from source code)

```python
roi_means_per_scan = [np.nanmean(scan_i[roi_mask]) for i in range(6)]
sigma_ROI = np.std(roi_means_per_scan, ddof=1)
```

This is the **standard deviation of the 6 ROI-mean values** (NOT the spatial
SD inside one scan, NOT the median pixel-sigma). Conceptually: if you
re-measure the same cell back-to-back six times, how much does the
ROI-averaged reading wander? That wander is the noise floor against which we
declare a Delta to be "above noise".

## Verification

The derived `sigma_roi_aggregated` values in this folder match
`analysis_inputs/roi_summary.json` to 6 significant figures.

| modality | sigma_ROI here | sigma_ROI in roi_summary.json |
|:---|---:|---:|
| amplitude | 0.00221923 | 0.00221922 |
| tof | 0.00470032 | 0.00470029 |
| energy | 0.0813974 | 0.0813971 |

## Re-derivation example

```python
import numpy as np
from pathlib import Path
roi = np.load('../analysis_inputs/roi_mask.npy')
for k in ['amplitude', 'tof', 'energy']:
    stack = np.stack([
        np.load(next(s.glob('scan_*.npz')))[k]
        for s in sorted(Path('source_scans').iterdir())
    ])
    means = np.array([np.nanmean(s[roi]) for s in stack])
    print(f'{k:10s} sigma_ROI = {np.std(means, ddof=1):.6g}')
```
