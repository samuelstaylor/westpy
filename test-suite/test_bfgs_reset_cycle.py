"""BFGS must stop (not cycle forever) when the line search keeps failing from the
same geometry.

A spurious energy-only well at the starting geometry (no matching force, as
happens when an excited-state energy is inconsistent with its forces) makes
every step away from it look uphill. The line search shrinks the step over
several iterations, resets the history, and repeats the identical sequence.
tr_min_hit never reaches 2 because the intermediate line-search steps clear it,
so before the max_reset_same_pos guard this ran until maxiter.

pw.x / wbse.x are replaced by an analytic model; no executables are needed.
"""
import json
import os
import shutil

import numpy as np
import pytest

from westpy.relaxation import bfgs_iter

ALAT = 10.0
R0 = np.array([0.10, 0.10, 0.10, 0.52, 0.50, 0.50])  # start (crystal)
RMIN = np.array([0.104, 0.10, 0.10, 0.52, 0.50, 0.503])  # true minimum (crystal)

PW_IN = """&control
/
ATOMIC_POSITIONS crystal
Mg 0.10 0.10 0.10
O 0.52 0.50 0.50
K_POINTS gamma
"""
WBSE_IN = """input_west:
  qe_prefix: pwscf
wbse_control:
  wbse_calculation: D
"""


def model(r, dip, quartic=0.0):
    d = (r - RMIN) * ALAT  # Bohr
    e = 0.5 * d @ d + quartic * np.sum(d**4)
    g = (d + 4.0 * quartic * d**3) * ALAT  # dE/d(crystal)
    e -= dip * np.exp(-np.sum(((r - R0) * ALAT) ** 2) / 0.02**2)  # energy only
    return e, g


class FakeBfgs(bfgs_iter):
    dip = 5.0e-3
    quartic = 0.0

    def _run_calc(self):
        d = f"step-{self.scf_iter}/"
        if self.scf_iter == 1:
            os.makedirs(d, exist_ok=True)
            shutil.copy(self.pw_input, d)
        lines = open(d + self.pw_input).read().splitlines()
        i = next(k for k, l in enumerate(lines) if l.strip().startswith("ATOMIC_POSITIONS"))
        pos = np.array([float(x) for l in lines[i + 1 : i + 3] for x in l.split()[1:4]])
        self.nat = 2
        self.atoms = ["Mg", "O"]
        self.alat = ALAT
        self.at = np.eye(3)
        self.pos_in = pos
        self.energy, self.grad_in = model(pos, self.dip, self.quartic)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pw.in").write_text(PW_IN)
    (tmp_path / "wbse.in").write_text(WBSE_IN)
    return tmp_path


def make(**kw):
    return FakeBfgs(run_pw="true", run_wbse="true", l_copy_save_dir=False, **kw)


def test_cycle_detected(workdir):
    b = make(maxiter=40)
    b.solve()
    assert b.l_stalled
    assert b.scf_iter == 11  # without the guard: runs to maxiter
    assert not (workdir / "bfgs_tmp.json").exists()
    assert (workdir / "bfgs_tmp.stalled.json").exists()
    # final_geo holds the lowest-energy geometry, i.e. the one reset from
    lines = (workdir / "final_geo" / "pw.in").read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("ATOMIC_POSITIONS"))
    pos = np.array([float(x) for l in lines[i + 1 : i + 3] for x in l.split()[1:4]])
    assert np.allclose(pos, b.reset_pos, atol=1e-10)


def test_guard_disabled_runs_to_maxiter(workdir):
    b = make(maxiter=20, max_reset_same_pos=0)
    b.solve()
    assert not b.l_stalled
    assert b.scf_iter == 20


def test_count_survives_restart(workdir):
    b = make(maxiter=9)  # first reset at scf cycle 7, killed at 9
    b.solve()
    assert not b.l_stalled
    assert json.load(open("bfgs_tmp.json"))["n_reset_same_pos"] == 1

    b = make(maxiter=40, l_restart=True)
    b.solve()
    assert b.l_stalled
    assert b.scf_iter == 11


def test_legacy_tmp_file_seeds_counter(workdir):
    b = make(maxiter=7)  # stops right after the first reset
    b.solve()
    data = json.load(open("bfgs_tmp.json"))
    assert data["tr_min_hit"] == 1
    del data["reset_pos"], data["n_reset_same_pos"]  # as written by older westpy
    json.dump(data, open("bfgs_tmp.json", "w"))

    b = make(maxiter=40, l_restart=True)
    b.solve()
    assert b.l_stalled
    assert b.scf_iter == 11


def test_no_spurious_well_is_unaffected(workdir):
    # quartic term: an exact quadratic is solved in one Newton step and trips
    # the (pre-existing) "NR step-length unreasonably short" exit
    FakeBfgs.dip, FakeBfgs.quartic = 0.0, 50.0
    try:
        b = make(maxiter=40)
        b.solve()
    finally:
        FakeBfgs.dip, FakeBfgs.quartic = 5.0e-3, 0.0
    assert not b.l_stalled
    assert b.conv_bfgs
