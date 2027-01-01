# SCHISM test fixtures

## `upstream/`

Sample inputs from the SCHISM repository, <https://github.com/schism-dev/schism>, at
commit `a47e799a69561a553e0c156787d1c71287f64f0f` (`sample_inputs/`), unmodified
(`wwminput.nml` is `wwminput.nml.WW3`). SCHISM is distributed under the Apache License
2.0, reproduced in [`upstream/LICENSE_SCHISM`](upstream/LICENSE_SCHISM).

| File | Used for |
|---|---|
| `param.nml` | the main namelist of this SCHISM version: groups, `name(i) =` arrays, `d` exponents |
| `sediment.nml`, `icm.nml`, `wwminput.nml` | module namelists: strings, logicals, many groups |
| `station.in`, `vgrid.in.SZ`, `bctides.in.0` | reference copies of other run-directory files |

## `quarter_annulus/`

The run directory of the Test_QuarterAnnulus case from the SCHISM verification tests
(<https://columbia.vims.edu/schism/schism_verification_tests>, revision 5373): `hgrid.gr3`,
`vgrid.in`, `drag.gr3` unmodified; `bctides.in` with its first line (a date in the old
format) replaced by `0 !nf_flag`, as the current format requires; `param.nml` is the
upstream sample above with the case's settings (barotropic, `dt = 300.`, `rnday = 5`,
start 2000-02-01, hotstarts every 576 steps, station output) and `station.in` two mesh
nodes. Exactly the files the runs below used.

## `logs/`

Real output of SCHISM built from the commit above with CMake (default switches plus
`BUILD_TOOLS`: executable `pschism_BLD_STANDALONE_SH_MEM_COMM_BUILD_TOOLS_TVD-VL`),
gfortran 15 and Open MPI (conda-forge), running QuarterAnnulus under Slurm with
`mpirun -np 8 pschism_… 4` (4 compute ranks, 4 scribes) unless noted. Paths and host
names are replaced by `/tmp/user/…` and `node01`.

| File | Run |
|---|---|
| `finished.mirror.out` | normal 1440-step run; **trimmed** to lines 1–87 (start-up, steps 1–3), 7571–7597 (step 576 and its hotstart) and the last 30 lines |
| `restart.mirror.out` | `ihot = 2` restart from the combined step-576 hotstart; **trimmed** to lines 1–75 and the last 30 lines |
| `too_few_scribes.stdout`, `.stderr`, `.fatal.error`, `.mirror.out` | `mpirun -np 6 … 2`: `INIT: Too few scribes` abort |
| `dynamic_nf.stdout`, `.fatal.error` | old-format `bctides.in` read as `nf_flag = 1`: `Dynamic NF need start_hour=0` |
| `bctides_format.stderr` | old-format `bctides.in` with `nf_flag` satisfied: Fortran runtime error reading it |
| `restart_no_flux_out.stderr` | `ihot = 2` in a fresh directory: `outputs/flux.out` must exist |
| `no_outputs_dir.stderr` | no `outputs/` directory |
| `hang_missing_hotstart.mirror.out` | `ihot = 2` without `hotstart.nc`: hangs after reading `param.nml` (killed by the time limit) |

`pschism_version_slice.bin` is 256 bytes cut from the executable around the version
constants that CMake compiles in (`schism develop`, `git hash a47e799a`).

## Still wanted

Logs from released versions (5.x tags), OLDIO builds (`schout_*.nc`), module builds
(WWM, SED, ICM) and a real lon/lat grid. Trim real logs; never write them by hand.
