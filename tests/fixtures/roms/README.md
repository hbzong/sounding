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

## Still needed

Real ROMS **stdout logs** (several ROMS versions, svn-era and git-era, including a
blow-up) for the log parser. Trim them, never write them by hand.
