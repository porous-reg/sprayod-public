# ECN Spray G rate of injection (ROI)

- File: `Delphi_ECN_AV67-28_20MPa_680us_ROI.csv` (1.4 KB, unchanged copy)
- Source: https://ecn.sandia.gov/G/data/roi/Delphi_ECN_AV67-28_20MPa_680us_ROI.csv (Engine Combustion Network, Spray G)
- Method: GM tube (rate tube). Injector AV67-028, 20 MPa, 680 us command.
- Columns: `time [ms]`, `ROI [mg/ms]`; -0.073 to 1.127 ms, step 0.010 ms. Trapezoid integral 10.16 mg.
- SHA-256 of the downloaded bytes (LF line ends): `40724a3c40d1736d6746fbbb51cd62fb850232bb4c4ceb27bd6d8410d7e07b35` (a CRLF checkout gives a different hash)
- Use: `training/g3_mass/run.py` (m_inj option "ecn_roi"). Read with pandas only.
- Caution: this is the ECN reference injector and rate-tube condition, not a measurement of the injector
  and the G3 condition of the PLV data (Hwang et al. 2020).
