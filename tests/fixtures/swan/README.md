# SWAN test fixtures

Real output of SWAN 41.51 (`VERSION NUMBER 41.51AB`, <https://gitlab.tudelft.nl/citg/wavemodels/swan>
at commit `43e9bbb`), built with CMake, gfortran 15 and Open MPI 5 (conda-forge), run
under Slurm on one node. Serial runs used `swan.exe`, MPI runs a separate MPI build.
Paths and host names are replaced by `/tmp/user/…` and `node01`.

SWAN is GPL-3.0. **No SWAN file is included here**: all inputs and command files
were written for these tests, and the logs are SWAN's output on them.

## `inputs/`

Synthetic data for a sloping 20 km x 10 km bay, written by `make_inputs.py` (running
it reproduces the files byte for byte):

| File | Content |
|---|---|
| `bay.bot` | bottom, 41 x 21 points 500 m apart, 20 m (west) to 1 m (east) |
| `bay.loc` | 5 output points (SWAN's point reader accepts no comment lines) |
| `baymesh.node`, `baymesh.ele` | Triangle-format mesh over the bay: 231 nodes, 400 elements; boundary marker 2 on the west side |

## `runs/`

One directory per run, with what the run left behind: the command file (`<name>.swn`
for `swanrun -input <name>`, `INPUT` for `swan.exe`), the PRINT file (renamed by
swanrun to `<name>.prt`, per rank `PRINT-001` …), `Errfile` / `<name>.erf`,
`norm_end`, `swaninit`, and the console output (`stdout`, `stderr` if not empty). Data
files (`.tab`, `.mat`, hotfiles, `nest.bnd`) are omitted. The logs are untrimmed.

| Run | Command | What it shows |
|---|---|---|
| `stat` | `swanrun -input bay` | stationary, regular 80 x 40 grid; `accuracy OK` per iteration |
| `mesh` | `swan.exe` | stationary on the triangle mesh (`READGRID UNSTRUC TRIANGLE`) |
| `coarse` | `swanrun -input coarse` | nonstationary, 24 h in 10-min steps; `NESTOUT nest.bnd`, `HOTFILE coarse.hot` |
| `nest` | `swanrun -input fine` | nested grid, `BOUNDNEST1 NEST '../coarse/nest.bnd'` |
| `nest-shifted` | `swanrun -input fine` | nest grid moved 1 km: only warnings, runs to the end |
| `restart` | `swanrun -input coarse` | 6 h more from `INITIAL HOTSTART '../coarse/coarse.hot'` |
| `mpi` | `mpirun -np 4 swan.exe` | the coarse run on 4 ranks (6 h): `PRINT-00N`, `coarse.hot-00N` |
| `mpi-restart` | `mpirun -np 4 swan.exe` | `INITIAL HOTSTART MULTIPLE '../mpi/coarse.hot'` |
| `mpi-swanrun` | `swanrun -input coarse -mpi 4` | swanrun's MPI mode: `coarse.prt-00N`, its `machinefile` |
| `maxerr` | `swanrun -input coarse` | the CFL error below with `SET maxerr=2`: reported, run continues |
| `fail-cfl` | `swanrun -input coarse` | no `PROP BSBT`: CFL > 10 error, "No continuation of computation", exit 0, no `norm_end` |
| `fail-locations` | `swanrun -input bay` | `bay.loc` with a `$` comment line: "No start of computation", yet STOP, `norm_end`, exit 0 |
| `fail-bottom-short` | `swanrun -input bay` | `INPGRID BOTTOM` larger than `bay.bot`: end of file |
| `fail-missing-bottom` | `swanrun -input bay` | `READINP` of a missing file: Terminating error |
| `fail-unknown-command` | `swanrun -input bay` | an unknown command (`XYZZY`): illegal keyword, level 3 |
| `fail-hotstart-grid` | `swanrun -input coarse` | restart with another grid than the hotfile's |
| `fail-no-swn` | `swanrun -input nothere` | swanrun itself fails: exit 1 |
| `fail-mpi` | `mpirun -np 2 swan.exe` | missing bottom under MPI: `MPI_ABORT` kills the ranks before they flush; empty PRINT and Errfile files, exit 4 |

`fail-locations` comes from an earlier run of the `stat` case (grid 60 x 30) and keeps
the `bay.loc` it used.
