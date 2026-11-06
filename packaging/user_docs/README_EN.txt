sprayod - multiple-scattering correction of spray optical depth
=================================================================

WHAT IT DOES
In a spray extinction measurement, scattered light that still reaches the
camera makes the measured optical depth (OD, tau = -ln(I/I0)) too low.
sprayod maps the measured OD to the true OD, pixel by pixel. The map depends
on the diffuser half-angle, the collection angle θc of the camera and the
droplet diameter. It comes from Monte Carlo simulations (Multi-Scattering,
Jonsson & Berrocal, Opt. Express 28, 37612 (2020)).

START
1. Unzip the zip file from the lab. Keep all files in the folder together.
2. Double-click sprayod-gui.exe. No installation and no Python are necessary.
3. Windows SmartScreen can show "Windows protected your PC" (the exe has no
   code signature). Click "More info", then "Run anyway". Do this only for
   the zip file that you got from the lab.

FOUR STEPS (left side of the window, top to bottom), then Run and Export
1. Input:  input type raw / odmap / plvf, file, dataset key.
           Also Phantom .cine and image folders (.png/.tif/.bmp/.jpg); I0 frames = I0 from the same video.
           odmap: select the OD base (e or 10; wrong base = 2.3x error).
           plvf:  select the PLVF unit (mm or um; wrong unit = 1000x error).
2. Spray:  diffuser HALF-angle (20 deg diffuser -> 10), droplet diameter (um).
           Keep wavelength 525 nm and refractive index 1.395.
3. Collection angle: the collection half-angle θc of the camera.
           Tick "Enter the collection angle directly" and type θc in degrees,
           or give focal length f, F-number N, working distance z (or magnification).
           θc = atan(D / (2z)), D = f / N (on-axis approximation).
           Check the θc line. It is red outside 0.394–3.141°.
4. Output: folder, format (npz / tif / mat), optional frame PNGs and GIF.
Click Run, look at the results, then click Export.

CHECK THE INSTALLATION WITH examples\g2_plvf
Settings: input type plvf, file examples\g2_plvf\iso_octane_G2_PLVF_4frames.npz,
key plvf, PLVF unit mm, Q_ext auto, half-angle 10, diameter 7,
focal length 135, F-number 2.8, working distance 1230 (θc = 1.123°).
Expected mean tau in the spray (measured tau > 0.05), measured -> corrected:
  frame 1 (cell 36):  1.710 -> 3.593   (18.8 % of spray pixels flagged)
  frame 2 (cell 53):  1.316 -> 2.779   (10.7 % flagged)
  frame 3 (cell 86):  0.550 -> 1.139   (0 %)
  frame 4 (cell 120): 0.238 -> 0.528   (0 %)
The GUI shows "Flagged: 0.87%" (fraction of ALL pixels).
Self-test without a window (result in C:\temp\sprayod-selftest\selftest.json,
"ok": true = equal to the reference):
  sprayod-gui.exe --self-test C:\temp\sprayod-selftest

PNG AND GIF IMAGES
In the Output group, tick "Frame PNGs" and/or "GIF animation". The images go
to the folder "images" in the output folder. They are for display only.
Frame rate: 67200 Hz for the ECN Spray G2 camera, only for consecutive frames.
Leave it empty for examples\g2_plvf (its 4 frames are not consecutive).
For 400 frames, set "GIF: every Nth frame" to 4 or more.

MOST IMPORTANT LIMITS
- Simulation-based. No claim of absolute accuracy against experiments.
- Trained on uniform slabs; the pixel-by-pixel use is an approximation.
- Validated: half-angle 0-30 deg, collection angle θc 0.394–3.141°
  (the simulations used F 1-8 of a 135 mm lens at 1230 mm), diameter 2.5-21.5 um,
  525 nm, n = 1.395, monodisperse spheres, true OD 0-8.
- Flag bit 1 = outside the supported range: the value is the model limit
  (up to 8), not physical. Do not use flagged pixels for quantitative work.
- PLVF input is a relative demonstration, not a validation.
- Keep metadata.json with every result.

MORE INFORMATION
User guide (PDF, this folder): sprayod_User_Guide.pdf (English),
                               sprayod_사용자_설명서.pdf (Korean).
Licences: folder LICENSES (sprayod MIT; Qt/PySide6 LGPL v3).
Versions: BUILD_VERSIONS.txt.

CONTACT
Contact the KAIST CNP^2 lab (sprayod maintainer).
