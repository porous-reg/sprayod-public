# Web runs of 2026-12-04 (fixed before the runs)

Why: an external review led to a comparison with the Monte Carlo ratios of Kim et al. (Exp. Fluids 68, 4, 2027, Fig. 10).
For collimated light and large droplets the shipped model gave larger ratios than that figure. The training CSV
has a known bad run at HA 0 / N 5.0 / d 15.81 um / Range1 (Multi-Scattering ID 470, tau_meas about half of its
N-neighbours; docs/v4_nunes_report.md section 4.4).

Runs (conditions.csv; template 710 for Range1, 1824 for Range2; 10^10 photons; tag #DJSHS #Samyang #VAL):

- F470: repeat of the bad run. If its tau_meas agrees with the N-neighbours (N 4.5 and 5.5), it replaces ID 470 in
  training (source "fix470"). If it reproduces ID 470, ID 470 stays and this is reported.
- K01-K04: check runs at the geometry of Kim et al. (f/4.8 at 1230 mm, lens 135/4.8 = 28.125 mm). Not used for
  training or model choice. Reported: tau_true/tau_meas of these runs, of Kim Fig. 10 (read by eye) and of the
  shipped model and any refit, at the same tau_meas.

Extraction: both ROIs as V2c/AL (60 %: block fraction 0.2-0.8; 1 mm: 0.4-0.6); the 1 mm ROI is the primary value.
Web runs outside the Danish night window: allowed by the user for this batch only (2026-12-04, about 14:10 KST).
