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
