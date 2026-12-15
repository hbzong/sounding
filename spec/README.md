# sounding run-record specification

`run-record.schema.json` ([JSON Schema 2020-12](https://json-schema.org/draft/2020-12))
defines `run.json`, the record of one model run. It is the public contract of sounding:
any tool can write a valid record without importing the `sounding` package, and any tool
can read one.

Current version: **0.1** (unstable; minor versions may break compatibility until 1.0).

## Conventions

- **Unknown means absent.** Fields that are not known are omitted. `null` is not used,
  except for non-finite metric values.
- **Timestamps** are UTC, ISO 8601, with a `Z` suffix (`2026-11-26T14:10:02.511Z`).
  Model calendar times (`facets.sim_start`, `facets.sim_end`) are the exception: they
  are in the model's own time reference and may omit the offset.
- **Paths** to configs and data files are absolute POSIX paths as seen on the host that
  ran the model. `ref` keeps the reference as written in the config, before resolution.
- **Run-directory references** (`metrics_ref`, `events_ref`, each `logs[].ref`) are
  relative to the run directory and may not leave it.
- **Data is referenced, not copied.** Inputs and outputs carry a fingerprint; only small
  text configs are stored, as content-addressed blobs (`sha256:<hex>`, stored at
  `blobs/sha256/<hex[0:2]>/<hex[2:4]>/<hex>`).
- **Model-specific content** lives in `config.parsed` and `build.extra`, whose shape is
  defined by the adapter. Cross-model queries use only `facets`.
- **Strict objects.** Unknown fields are rejected. New fields require a new schema version.

## Sections

| Field | Content |
|---|---|
| `schema_version`, `run_id` (ULID), `name`, `project`, `tags` | identity |
| `producer` | the tool that wrote the record and how (`run`, `ingest`, `sdk`) |
| `model` | adapter name and version |
| `status`, `status_detail` | `CREATED → RUNNING → FINISHED \| FAILED \| BLOWUP \| TIMEOUT \| KILLED` |
| `times` | `created`, `started`, `ended`, `wall_s` |
| `facets` | cross-model summary; `grids[i]` (grid number i+1) has a type (`structured` \| `unstructured`), model-named `dims`, comparable `n_horizontal` / `n_vertical`, and `dt_s` (omitted for stationary runs) |
| `config` | config file tree (`role`, `path`, `parent`, `active`, `blob` or, for large files, `fingerprint`) + adapter-defined `parsed` |
| `build` | executable fingerprint, source revision, `build_options` (ROMS CPP options, SCHISM CMake switches, …), compiler, MPI |
| `inputs`, `outputs` | role-tagged file references or file sets; `inout` files appear in both (fingerprinted before and after the run) |
| `execution` | host, command, cwd, exit code, scheduler, whitelisted env, container |
| `lineage` | links to other runs; unresolved links carry only `path` |
| `metrics_ref`, `events_ref`, `logs` | files in the run directory; `logs` holds stdout/stderr and model-written logs (e.g. SCHISM `mirror.out`, SWAN `PRINT`) |

## Fingerprints

A fingerprint records its `tier` and `algorithm`, plus `sampling` for tier 1. Two
fingerprints are comparable only when these match.

- **Tier 0:** `size`, `mtime`, `inode`.
- **Tier 1:** hash of the first `head_bytes`, the last `tail_bytes`, and `n_samples`
  evenly spaced chunks of `sample_bytes`, in file order. NetCDF files may add a hash of
  the header (dimensions, variables, attributes) and selected global attributes.
- **Tier 2:** hash of the full file (the same value as `b2sum -l 256` for
  `blake2b_256`, or `xxh128sum` for `xxh3_128`).

Scheme `sampled-v1` (the reference implementation uses `blake2b_256`, `head_bytes` =
`tail_bytes` = 4 MiB, `n_samples` = 16, `sample_bytes` = 64 KiB): hash the file size as
8 bytes little-endian, then

- if `size <= head_bytes + tail_bytes + n_samples * sample_bytes`, the whole file;
- otherwise the first `head_bytes`; then `n_samples` chunks of `sample_bytes` starting at
  `head_bytes + i * (size - head_bytes - tail_bytes - sample_bytes) // (n_samples - 1)`
  for `i = 0 … n_samples - 1`; then the last `tail_bytes`.

## File sets

A `file_ref` with `"kind": "fileset"` stands for all files matching `pattern` under the
directory `path`, with their `count`. It avoids listing thousands of per-rank or numbered
files (e.g. SCHISM `hotstart_<rank>_<step>.nc`). Its fingerprint has the total size, the
latest mtime, and (tiers 1 and 2) a digest made with the members' hash function over, for
each member in name order: its path relative to `path` in UTF-8, a zero byte, its size
as 8 bytes little-endian, and its own digest as raw bytes.

## Metrics and events

`metrics.jsonl` and `events.jsonl` hold one JSON object per line, validated by
`#/$defs/metric` and `#/$defs/event` in the same schema. `time` is the wall-clock time a
line was read live; it is omitted for logs replayed after the run (`sounding ingest`). A
metric with a non-finite value (e.g. NaN at a blow-up) has `"value": null` and
`"nonfinite": "nan"`. Metrics may carry an `iteration` within a step (stationary SWAN runs
have iterations but no time steps). A `fatal` event marks an unrecoverable model error even
when the exit code is 0.

## Changing the schema

Bump `schema_version` (and the version in `$id`), then update this file, the fixtures in
`tests/fixtures/run-records/`, and `CHANGELOG.md` in the same change.

## Examples

See `tests/fixtures/run-records/`: a minimal record, a ROMS 4D-Var record, a SCHISM
record (unstructured grid, file sets, `mirror.out` log), and a failed stationary SWAN record.

## License

The specification and schema are licensed under the Apache License 2.0, like the
rest of sounding. You may implement them in any tool, open or closed.
