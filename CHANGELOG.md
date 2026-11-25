# Changelog (samuelstaylor/westpy fork)

## 2026-11-25: BFGS stops when the line search keeps cycling (`max_reset_same_pos`)

Files: `westpy/relaxation.py`, `westpy/relaxation_tracked.py`,
`test-suite/test_bfgs_reset_cycle.py`

### Problem

`bfgs_iter` could loop forever, spending node-hours on the same geometries
until the walltime or `maxiter`. Seen in the NV⁻/MgO state-3 excited-state
relaxation (216 atoms, spin-flip TDDFT, `forces_state: 3`). After SCF cycle 8
the run repeated the same 4 SCF cycles for 3 days, over 3 resubmissions:

```
scf  9: E = -15124.7215353629  rejected, trust radius -> 0.01258
scf 10: E = -15124.7215412660  rejected, trust radius -> 0.00444
scf 11: E = -15124.7215248093  rejected, trust radius -> 0.00097
scf 12: E = -15124.7215067622  rejected, trust radius -> 0.0000658 < min -> reset history
scf 13 = scf 9, scf 14 = scf 10, ...   (identical to 10 digits)
```

The reference point (scf 5, E = -15124.7217228533) had an excitation energy
about 2×10⁻⁴ Ry lower than every geometry near it, down to 0.001 Bohr away, and
its forces did not match that energy. So every step looked uphill. After the
reset, BFGS restarts steepest descent from the same point with the same
gradient and the same `trust_radius_ini`. The run is deterministic, so this
repeats the identical line search.

The existing stop condition never fired. On a history reset, `tr_min_hit` goes
0 → 1, and a second reset should set it to 2 and stop. But every intermediate
line-search step whose new trust radius is above `trust_radius_min` sets
`tr_min_hit = 0` again. So it only worked when the line search had just one
step between resets. (This logic comes from QE's `bfgs_module`, which has the
same blind spot.)

### Change

* New `bfgs_iter` argument **`max_reset_same_pos`** (default `2`, `0` disables).
  Right before a reset after a failed line search, `_check_reset_cycle()`
  compares the reset geometry (`pos_p`, the best point so far) with the
  geometry of the previous reset (`|Δpos|` < 1e-8 Bohr in the cell metric):
  * same geometry → `n_reset_same_pos += 1`; different → counter = 1;
  * any accepted step (energy goes down) clears the counter;
  * when `n_reset_same_pos >= max_reset_same_pos`, the run stops.
* `reset_pos` and `n_reset_same_pos` are saved in `bfgs_tmp.json`, so the count
  survives restarts / resubmissions (needed because each job runs only a few
  SCF cycles).
* Restarting from a `bfgs_tmp.json` written by older westpy (no new keys):
  if `tr_min_hit == 1`, the history was just reset at the saved position, so
  the counter starts at 1 with `reset_pos = pos`. A run stuck like the one above
  then stops at its next reset, instead of needing two more.
* When it stops (new `_save_stalled_geo()`):
  * `final_geo/` gets `pw.in` (and `nscf.in`) at the **lowest-energy geometry**
    (`pos_p`). Those are inputs only: that step's directory was already deleted.
  * `bfgs_tmp.json` is renamed to `bfgs_tmp.stalled.json`, so a resubmitted
    job script that uses `l_restart=os.path.exists('bfgs_tmp.json')` does not
    resume the cycle (it would start over from `pw.in`; edit `pw.in` first).
  * the last computed `step-N/` directory is kept for inspection;
  * the log ends with `bfgs NOT converged: ... line search was cycling`.
* `_write_new_pw_input()` was split: writing positions into `pw.in`/`nscf.in`
  is now `_write_positions(dest_dir)`, which `_save_stalled_geo()` also uses.
  Behavior of `_write_new_pw_input()` is unchanged.
* `bfgs_iter_tracked._save_stalled_geo()` saves the tracking state
  (`total_force` of the last record, `history.json`, test-mode copy) before
  calling the base method, as `_save_final_geo()` does.

New log lines:

```
     history resets from this geometry =   2 (max 2)
     line search keeps failing from the same geometry: stopping
     energy and forces are probably inconsistent at this geometry
```

Runs that never hit a reset from the same point behave exactly as before.

### What to do when it triggers

A stop here means energy and forces disagree near the best geometry, not that
the structure is converged. Check that geometry first, e.g. rerun `wbse.x`
there and see whether the excitation energy reproduces. Tighter TDDFT/forces
tolerances or treating near-degenerate states (e.g. the NV⁻ e pair) differently
may be needed. Then restart from `final_geo/pw.in` or from a nearby geometry.

### Tests

`test-suite/test_bfgs_reset_cycle.py` (analytic model, no executables): an
energy-only spurious well at the start reproduces the 4-step cycle.

* guard on: stops at SCF cycle 11 (unpatched code: runs to `maxiter`);
  `final_geo/pw.in` holds the reset geometry; `bfgs_tmp.stalled.json` written;
* `max_reset_same_pos=0`: runs to `maxiter` (old behavior);
* job killed between the two resets then restarted: still stops at cycle 11;
* legacy `bfgs_tmp.json` without the new keys: still stops at cycle 11;
* no spurious well: converges normally, same as unpatched code.

```
PYTHONPATH=$PWD python3 -m pytest -q test-suite/test_bfgs_reset_cycle.py
```

The existing `test-suite/tracking` tests still pass (62 passed, 6 skipped).
