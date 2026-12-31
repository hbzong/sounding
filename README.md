# sounding
Lightweight experiment tracking for ocean models

sounding records each model run (configuration, build, inputs and outputs by
fingerprint, environment, log metrics, final status) without changing the model.
Runs are stored as plain files in a directory; no server is needed.

## Usage

```bash
sounding run -p myproject -- romsS < ocean.in          # serial ROMS
sounding run -p myproject -- mpirun -np 64 romsM ocean.in
sounding ls
sounding show <run-id>
sounding diff <run-a> <run-b>                         # compare configuration files
sounding logs <run-id> [-n 50] [--stderr]             # the model's saved output
```

The store is `./.sounding` by default; set `SOUNDING_STORE` to use another directory.

While a run is going, its metrics (for ROMS: the energy table) are written to
`metrics.jsonl` as the model prints them, and `sounding show <run-id>` reports the last
step. A run whose sounding process died (node crash, `kill -9`) is marked `RUNNING?` in
`sounding ls`.

### Runs made without sounding

`sounding ingest` records a run after the fact, from its directory and saved output:

```bash
sounding ingest runs/r01 --stdout runs/r01/roms.log --stdin runs/r01/ocean.in -- romsS
```

The command after `--` (and `--stdin` for serial ROMS) tells the adapter where to find
the configuration. Without `--exit-code`, the status comes from the log alone.

### Restarts

A run that starts from a file an earlier recorded run wrote (for ROMS: `ININAME` with
`NRREC != 0`) is linked to that run by content fingerprint, even if the file was copied
or renamed. `sounding show` lists the link under `lineage`.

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
