# PO1 experimental consistency test: pre-registration

The design of an experimental test that is not part of the current paper was committed to the private development
repository of KAIST CNP² before the run. This folder holds redacted copies of that design file.

| Commit | Content |
|---|---|
| b8db9e4 | design, frozen before the run |
| 6f1a136 | rule change (trigger frames, lit mask, drift scale), before any corrected mass |
| 46e00e2 | code of the one full run |

Redactions: injector part number, local data paths, internal server names. Nothing else was changed.
The design file is written mostly in Korean.

SHA-256 of the original, unredacted files (`git show <commit>:<path> | sha256sum`).
The original files are available to reviewers on request.

```
67fc27d491e8b7fea243ae9e763446c31e3ca8f2a47045796dab1b64fbd6804e  b8db9e4:docs/superpowers/specs/2026-11-24-po1-consistency-validation-design.md
20e80c5b5a01e0720394708f42089dd4ed0365a7883d8f4634099e2427b1c0ad  6f1a136:docs/superpowers/specs/2026-11-24-po1-consistency-validation-design.md
```

Commit dates are set by the authors' computer. They are not an independent registration.

## Erratum (2026-12-04)

The design and the run used an illumination half-angle of 2.3°, from a diffuser angle of 4.6° read as the
full angle. The diffuser half-angle is 4.6° (full angle 9.2°). The run was not repeated (one-run rule).
The closest computed case is the sensitivity case 2.3° + 2.5° = 4.8°, with the same verdict (fail).
`training/po1_mass/__init__.py` keeps `HA_DEG = 2.3` so that the code matches the run.
