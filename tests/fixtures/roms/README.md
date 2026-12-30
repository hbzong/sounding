# ROMS test fixtures

## `upstream/`

Input scripts from the ROMS repository, <https://github.com/myroms/roms>, at commit
`45c8a58c9d70a45ecf7b87938b599dabbedf0e3b` (`ROMS/External/`). They are unmodified,
except `varinfo.yaml`, which is cut to its first 120 lines (the adapter only references
it). ROMS is distributed under an MIT/X style license, reproduced in
[`upstream/License_ROMS.md`](upstream/License_ROMS.md).

| File | Used for |
|---|---|
| `roms_upwelling.in` | single grid, all keywords present (template) |
| `roms_wc13.in`, `s4dvar.in` | 4D-Var: `APARNAM` tree, `inout` observation files, multi-file forcing |
| `roms_estuary_test.in`, `sediment_estuary_test.in` | sediment sub-script |
| `roms_dogbone_composite.in` | `Ngrids = 2`: per-grid values and file lists |
| `floats_upwelling.in`, `behavior_oyster.in` | nested sub-script (`FBIONAM` inside the floats file) |
| `bio_Fennel.in` | biology sub-script |
| `coupling_inlet_test.in`, `roms_inlet_test.in` | coupled (ROMS + SWAN) top-level script |

## `logs/`

Real, unedited stdout (and non-empty stderr) of ROMS 4.3, built from the commit above
with gfortran 15 and netCDF-Fortran 4.6 (conda-forge), running the UPWELLING case
(`roms_upwelling.in` with `NTIMES == 288`) on a Linux cluster under Slurm:

| File | Run |
|---|---|
| `upwelling_serial.stdout` | serial (`romsS < ocean.in`), 1 model day |
| `upwelling_mpi.stdout` | MPI, 4 ranks, `NtileI == 2`, `NtileJ == 2` |
| `upwelling_blowup.stdout`, `.stderr` | `DT == 6000.0d0`: NaN at step 1, `Blowing-up` |
| `upwelling_missing_varinfo.stdout`, `.stderr` | `VARNAME` pointing to a missing file |

## Still wanted

Logs from other ROMS versions (svn era, older git), nested/multi-grid runs and 4D-Var
drivers. Trim real logs; never write them by hand.
