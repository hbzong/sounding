# sounding
Lightweight experiment tracking for ocean models

sounding records each model run (configuration, build, inputs and outputs by
fingerprint, environment, log metrics, final status) without changing the model.
Runs are stored as plain files in a directory; no server is needed.

## Usage

```bash
sounding run -p myproject -- romsS < ocean.in          # serial ROMS
sounding run -p myproject -- mpirun -np 64 romsM ocean.in
sounding run -p myproject -- mpirun -np 64 pschism_TVD-VL 4   # SCHISM, from its run directory
sounding run -p myproject -- swanrun -input bay -mpi 16        # SWAN, bay.swn
sounding ls
sounding show <run-id>
sounding diff <run-a> <run-b>                         # compare configuration files
sounding logs <run-id> [-n 50] [--stderr]             # the model's saved output
```

The store is `./.sounding` by default; set `SOUNDING_STORE` to use another directory.

While a run is going, its metrics (ROMS: the energy table; SCHISM: the elevation sums
in `outputs/mirror.out`; SWAN: the time step or the accuracy per iteration in its PRINT
file) are written to
`metrics.jsonl` as the model prints them, and `sounding show <run-id>` reports the last
step. A run whose sounding process died (node crash, `kill -9`) is marked `RUNNING?` in
`sounding ls`.

SWAN often exits with status 0 after an error (for example "No start of computation"
or "No continuation of computation"). sounding still records such a run as `FAILED`,
with SWAN's message; it does not change the exit status.

### Runs made without sounding

`sounding ingest` records a run after the fact, from its directory and saved output:

```bash
sounding ingest runs/r01 --stdout runs/r01/roms.log --stdin runs/r01/ocean.in -- romsS
```

The command after `--` (and `--stdin` for serial ROMS) tells the adapter where to find
the configuration. A SCHISM run directory needs no command: `sounding ingest runs/r01`
reads `param.nml` and `outputs/mirror.out`, and a SWAN directory its `.swn` file (or
`INPUT`) and the PRINT file left behind. Without `--exit-code`, the status comes
from the log alone.

### Restarts

A run that starts from a file an earlier recorded run wrote (for ROMS: `ININAME` with
`NRREC != 0`) is linked to that run by content fingerprint, even if the file was copied
or renamed. `sounding show` lists the link under `lineage`.

A SCHISM restart reads `hotstart.nc`, which `combine_hotstart7` builds from the per-rank
hotstart files of an earlier run. Record that step too, so the restart can be traced:

```bash
cd runs/r01/outputs && sounding run -p myproject -- combine_hotstart7 -i 576
cp hotstart_it=576.nc ../../r02/hotstart.nc     # or a symlink
```

The restart links to the combine run, and the combine run to `r01`.

SWAN: `INITIAL HOTSTART` links to the run that wrote the hotfile (per-rank
`name-001` … files too, with `MULTIPLE`), and a nested run's `BOUNDNEST1 NEST` file to
the run whose `NESTOUT` wrote it (`nested_in`).

### In a Slurm batch script

Start sounding with `exec`:

```bash
#!/bin/bash
#SBATCH -t 12:00:00
exec sounding run -p myproject -- mpirun romsM ocean.in
```

At the time limit Slurm sends SIGTERM to the batch shell and kills everything else as
soon as the shell exits. With `exec`, sounding *is* the batch shell: it passes the
signal on to the model and records the run as `TIMEOUT` before Slurm's kill. Without
`exec`, the record of a run that hits the time limit stays `RUNNING`.
