# Changelog

## 2.2.1

Fixes from the review of the upstream pull requests; no change of the numbers of a run that
2.2.0 completed.

**Measured.** The engine of 2.2 was measured at the scale of a production campaign (DRM
boxes of 8 179 receivers and 32 768 subfaults at 25 Hz, full faults of 131 072 subfaults
against SW4): node-hours per box, scaling across nodes, Stage 1 and Stage 2 with the 2.2
accuracy rule, full faults against SW4 and the speed on generated ruptures are in the
[performance guide, section 12](guides/performance.md#12-measured-at-production-scale-221);
the in-band accuracy of the rule and what `eps_v` 1e-3 buys at `dh_min` 16 m are in the
[`run_inter` guide](guides/run_inter.md#accuracy-rule).

- **Frequency Stage 2 checkpoints.** Every checkpoint carries a fingerprint of the run
  (sources with mechanisms, rupture times and STF samples, receivers, crust, database,
  Stage 2 options, the ordered list of ruptures). With `resume=True` all ranks agree on one
  generation: a checkpoint of another run, or files of different generations (a run stopped
  while they were written), raise the same `ValueError` on every rank instead of mixing
  spectra or hanging a collective.
- **One rank failing.** An error of one rank in the frequency Stage 2 (a read, the per-source
  work, a checkpoint write, a write of rank 0, the final inverse FFT) is gathered every source
  level: all ranks release the shared memory and raise the same `RuntimeError` naming the
  failing rank, instead of the others waiting in a collective or a receive.
- **GPU backend.** The device setup is agreed by every rank (one rank without a usable device
  stops all of them with the same `RuntimeError`); one device buffer of the largest source
  level is allocated once (two levels were on the device at a level change); ranks without
  receivers launch nothing.
- **Several ruptures.** Every rupture is checked against the model's point sources (count and
  ordered positions); several ruptures need their own writers and output files
  (`writer=None` would have left only the last rupture's responses).
- **Stage 1 memory.** Core calls are budgeted with the five-factor Bessel table and the chunk
  matrices of every OpenMP thread (`gf_database.core_memory`, also used by the planner); the
  chunk of the wavenumber sum is sized in bytes, results included.
- **hdf5plugin.** A compressed database (`store='zstd'` / `'zfp<bits>'`) without the
  optional `hdf5plugin` raises a clear `ImportError` on every rank before Stage 1 and before
  the time Stage 2 (from José Abell's upstream fix 08a4af3).
- **Validation.** A configured threshold whose metric is missing fails instead of passing;
  the reference engines are not scored against comparison thresholds; the V5 R4 case uses
  the layered crust; cases, thresholds and the media are documented without project names.
- **Tests.** The frequency references ask for the CPU backend (with a usable GPU the plan
  picked the device for them); the 7-distance core calls are compared with stored values.
- **Cluster environment.** The former site-named script is now `tools/dev/cluster_env.sh`,
  site-neutral: the library stack of the nodes goes in the optional `LIB_STACK` variable (no
  default path).
- **Docs.** What `SM_DEVICE` governs against an explicit `backend`, the device memory of
  ranks sharing a GPU, and the test models named by their properties.

## 2.2.0

**Two engines remain.**

- `ShakerMaker.run()`: every (source, receiver) pair computed on its own by
  the FK core; the exact reference. Use it for a few stations, debugging and
  validation.
- `ShakerMaker.run_inter(scheme='tensor')`: a Green's function database on a
  tensor grid (source-depth levels × distances per receiver depth),
  interpolated in distance; Stage 2 in time (`stage2='time'`) or in frequency
  (`stage2='freq'`, CPU or GPU). Use it for DRM boxes, dense receiver sets and
  finite faults with many subfaults. See the [run_inter guide](guides/run_inter.md).

**Removed in 2.2.**

- `run_nearest` and its stages `gen_pairs`, `compute_gf` and `run_fast`,
  together with the pair-to-slot database (`<root>_map.h5` with
  `/pair_to_slot`, `/pairs_to_compute`, and `/tdata` in `<root>_gf.h5`).
  Reusing one Green's function per slot leaves a staircase across a DRM box;
  `run_inter` replaces it. To port a script: `delta_h` → `dh_min`, the band
  of use → `f_err` with `freq_cut = 2.5 * f_err`; receiver depths stay exact
  by default (`delta_v_rec` 1e-5 km).
- The `grid` scheme of `run_inter`: `scheme` accepts only `'tensor'`
  (`ValueError` otherwise).
- The environment variables `SM_S2_*`, `SM_GF_*`, `SM_S0_LEGACY` and
  `SHAKERMAKER_PERF_STATS_DEBUG`; each one and its replacement are listed in
  [Removed in 2.2](guides/performance.md#11-removed-in-22).
- `examples/06_nearest_method/` (examples 05 and 16 show the two engines).

**Package layout.** `shakermaker/shakermaker.py` (3 689 lines in 2.1, 993
now) keeps the `ShakerMaker` facade and the MPI state of the package; the
engine is split into modules. `from shakermaker import ShakerMaker` and
`from shakermaker.shakermaker import ShakerMaker` are unchanged.

| Module | Content |
|---|---|
| `shakermaker/shakermaker.py` | `ShakerMaker` (`run`, `run_inter`, `check_parameters`, exporters, MPI helpers) and `comm`, `rank`, `nprocs`, `use_mpi`, `MPI` |
| `shakermaker/core_calls.py` | calls into the FK core used by `run()` (`call_core`), first-arrival times, the 64 MB stack thread on Windows |
| `shakermaker/gf_database.py` | Stages 0 and 1 of `run_inter` (the database) |
| `shakermaker/stage2_time.py` | Stage 2 of `run_inter` in time |
| `shakermaker/stage2_freq.py` | Stage 2 of `run_inter` in frequency (CPU and GPU) |
| `shakermaker/planner.py` | resource plan of `run_inter` |
| `shakermaker/perf.py` | performance counters (`SM_PERF_JSON`, `SM_NODE_MONITOR`) |

The module `shakermaker/run_inter_tensor.py` of 2.1 is now
`gf_database.py` and `stage2_time.py`.

**Results change** (rebuild the databases of a campaign; do not mix them with older ones).

- The FK core sums over wavenumber as a matrix product per chunk of frequencies (2.9-3.1x faster
  `subfk`); within about 1e-5 of the peak of the previous core, not bit-identical. Stage 1 stamps
  the GF file with `attrs["gf_db_version"] = 2`; a file without it is version 1, and Stage 2
  reads both.
- `run_inter`: `freq_cut` defaults to `2.5 * f_err` (was no cut; the old recommendation,
  1.25 times the band, leaks about 1e-2 of the peak into the band on the V7 box, 2.5 times
  4e-3); a value below `2 * f_err` prints a warning, `freq_cut=0` keeps the uncut run.
  `eps_v` defaults to `1e-3` (was `1e-2`).
- `Discrete` includes the end point of its function: an STF whose last sample is not zero no
  longer loses it (`run()` outputs change for such STFs).
- Stage 2 in time samples the STF and the time grid with `dt`, as the frequency path does, and
  `run()`, `stage2='time'` and `stage2='freq'` resample the STF with one function,
  `resample_stf`. V7 against `run()` with the same cut is below 1e-3 on both Stage 2 paths
  (the frequency path was 3.4e-3).

**Added.**

- `run_inter(on_unresolved='raise')` (or `'warn'`): distance cells that miss `eps_v` at
  `dh_min` with a largest value error above 10 % raise `ValueError` after Stage 1;
  `unresolved_cells` and `unresolved_max_error` go to the Stage 1 perf JSON.
- The database stores `nfft` and `tb`; Stage 2 raises `ValueError` when `dt`, `nfft` or `tb`
  differ from the database or `tmax` is longer than the database's.
- Stage 2 in frequency (`stage2='freq'`, CPU or GPU, every process owning a share of the
  receivers, checkpoints and `resume`), several ruptures in one pass (`ruptures=`), and the
  resource plan (`resources=`, `shakermaker.toml`, `dry_run=True`).
- The validation suite `validation/` (V1-V7 against stored SW4 solutions and `run()`), and
  `tools/dev/accept.sh`, one-command acceptance.

**Build.** One pinned stack on Linux, Windows and the cluster, `requirements-dev.txt`
(numpy 2.2.6, scipy 1.15.3, meson, ninja; Python 3.10 to 3.12). Both Fortran extensions are
built with f2py's meson backend (`numpy.distutils` is no longer used), and importing
ShakerMaker raises a clear `ImportError` when an extension was built against another numpy.
See [Installation](guides/installation.md). numpy 2 keeps float32 arithmetic in float32
(NEP 50), so a script deriving source depths from float32 data gets values ~1e-7 km from
those of numpy 1.x; Stage 2 matches source depths to the stored levels within 1e-6 km, and
databases written under numpy 1.x stay readable.

**Pull requests in 2.2.0.**

| PR | Change |
|---|---|
| 80 | Stage 2 writes the stations in batches |
| 81 | Linux development environment (`tools/dev/`) |
| 82 | Bessel table in the FK core |
| 83 | unused code paths removed |
| 84a-84d | Stage 2 in frequency: the path, receiver ownership, GPU backend, several ruptures |
| 85 | resource planner |
| 86 | two engines (`run`, `run_inter`), `shakermaker.py` split into modules |
| 87 | wavenumber sum as a matrix product, `gf_db_version` |
| 88 | SW4 validation suite |
| 89 | guard test and documentation of the frequency-cut leak |
| 91, 93 | accuracy defaults (`freq_cut`, `eps_v`, `on_unresolved`), `Discrete` end point, Stage 2 database checks, the time path on `dt` |
| 92 | numpy and build toolchain |
| 94 | one STF resampling for the three paths, V7 against the same-cut `run()` |
