"""Optional force symmetrization in bfgs_iter (l_symmetrize_forces).

A small C4v cluster in a cubic cell (N on the C4 axis, a square of O around it,
Mg below) relaxes on an analytic energy with a symmetric part plus a small term
that breaks C4v (it pulls N sideways):

* default (flag off): the old behaviour, N moves off the axis;
* l_symmetrize_forces=True with a C4v reference: the sideways force is
  projected out and N stays on the axis exactly;
* a reference distorted along b2 (point group C2v) keeps a1 + b2 forces.

No executables are needed; spglib and ase are required (skipped otherwise).
"""
import os
import shutil

import numpy as np
import pytest

pytest.importorskip("spglib")
pytest.importorskip("ase")

from westpy.force_symmetry import SymmetryOperations  # noqa: E402
from westpy.relaxation import bfgs_iter  # noqa: E402

A_ANG = 10.0
ALAT = A_ANG / 0.529177210903  # Bohr
SPECIES = ["N", "O", "O", "O", "O", "Mg"]
R0 = np.array(  # symmetric (C4v) minimum, fractional
    [
        [0.50, 0.50, 0.56],
        [0.65, 0.50, 0.50],
        [0.35, 0.50, 0.50],
        [0.50, 0.65, 0.50],
        [0.50, 0.35, 0.50],
        [0.50, 0.50, 0.35],
    ]
)
START = R0 + np.array([[0, 0, -0.01]] + [[0, 0, 0.004]] * 4 + [[0, 0, 0.0]])  # a1 displacement
K = 0.5  # Ry/Bohr^2
EPS = 2.0e-3  # Ry/Bohr, symmetry-breaking pull on N along x


def pw_input(frac):
    rows = "\n".join(f"{s} {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}" for s, p in zip(SPECIES, frac))
    return f"""&control
  calculation = 'scf'
/
&system
  ibrav = 0
  nat = {len(SPECIES)}
  ntyp = 3
  ecutwfc = 30
/
&electrons
/
ATOMIC_SPECIES
N 14.007 N.upf
O 15.999 O.upf
Mg 24.305 Mg.upf
CELL_PARAMETERS angstrom
{A_ANG} 0.0 0.0
0.0 {A_ANG} 0.0
0.0 0.0 {A_ANG}
ATOMIC_POSITIONS crystal
{rows}
K_POINTS gamma
"""


WBSE_IN = """input_west:
  qe_prefix: pwscf
wbse_control:
  wbse_calculation: D
"""


C4 = 5.0  # quartic term: an exact quadratic is solved in one Newton step and trips
#          the (pre-existing) "NR step-length unreasonably short" exit


def model(frac, eps):
    d = (frac - R0) * ALAT  # Bohr
    e = 0.5 * K * np.sum(d**2) + C4 * np.sum(d**4) + eps * frac[0, 0] * ALAT
    g_cart = K * d + 4.0 * C4 * d**3
    g_cart[0, 0] += eps
    return e, (g_cart * ALAT).ravel()  # crystal-coordinate gradient (cubic cell)


class FakeBfgs(bfgs_iter):
    eps = EPS

    def _run_calc(self):
        d = f"step-{self.scf_iter}/"
        if self.scf_iter == 1:
            os.makedirs(d, exist_ok=True)
            shutil.copy(self.pw_input, d)
        lines = open(d + self.pw_input).read().splitlines()
        i = next(k for k, l in enumerate(lines) if l.strip().startswith("ATOMIC_POSITIONS"))
        frac = np.array([[float(x) for x in l.split()[1:4]] for l in lines[i + 1 : i + 1 + len(SPECIES)]])
        self.nat = len(SPECIES)
        self.atoms = list(SPECIES)
        self.alat = ALAT
        self.at = np.eye(3)
        self.pos_in = frac.ravel()
        self.energy, self.grad_in = model(frac, self.eps)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pw.in").write_text(pw_input(START))
    (tmp_path / "wbse.in").write_text(WBSE_IN)
    return tmp_path


def final_positions(b):
    return b.pos.reshape(-1, 3)


# ------------------------------------------------------------- unit tests


def test_operations_of_c4v_cluster(workdir):
    ops = SymmetryOperations.from_file("pw.in", symprec=1e-3)
    assert ops.nops == 8
    assert ops.point_group == "4mm"


def test_symmetrized_gradient_is_invariant_and_idempotent(workdir):
    ops = SymmetryOperations.from_file("pw.in", symprec=1e-3)
    rng = np.random.default_rng(0)
    g = rng.normal(size=(len(SPECIES), 3))
    gs = ops.symmetrize_gradient(g)
    assert np.allclose(ops.symmetrize_gradient(gs), gs)
    # invariant under every operation
    for m, perm in zip(ops.cov_rotations, ops.perms):
        h = np.zeros_like(gs)
        h[perm] = gs @ m.T
        assert np.allclose(h, gs)
    # N on the C4 axis: no sideways component survives
    assert np.allclose(gs[0, :2], 0.0)


def test_symmetrize_positions(workdir):
    ops = SymmetryOperations.from_file("pw.in", symprec=1e-3)
    noisy = START + np.array([[1e-5, -2e-5, 0]] + [[0, 0, 0]] * 5)
    sym = ops.symmetrize_positions(noisy)
    assert ops.deviation(sym) < 1e-12
    assert np.allclose(sym[0, :2], 0.5)


# ------------------------------------------------------------- BFGS runs


def make(**kw):
    return FakeBfgs(run_pw="true", run_wbse="true", l_copy_save_dir=False, maxiter=60, **kw)


def test_default_is_unchanged_and_breaks_symmetry(workdir):
    b = make()
    assert b.l_symmetrize_forces is False and b.symm_ops is None
    b.solve()
    assert b.conv_bfgs
    shift = (final_positions(b)[0, 0] - 0.5) * ALAT
    assert shift == pytest.approx(-EPS / K, rel=0.05)  # N pulled off the axis


def test_default_identical_to_explicit_false(workdir):
    a = make()
    a.solve()
    pa, ea = final_positions(a).copy(), a.energy
    for d in os.listdir("."):
        if d.startswith("step-") or d == "final_geo":
            shutil.rmtree(d)
    for f in ("bfgs_tmp.json", "bfgs_traj.xyz"):
        if os.path.exists(f):
            os.remove(f)
    (workdir / "pw.in").write_text(pw_input(START))
    b = make(l_symmetrize_forces=False, symmetrize_reference="does-not-exist.in")
    b.solve()
    assert np.array_equal(pa, final_positions(b)) and ea == b.energy


def test_symmetrized_run_stays_c4v(workdir):
    b = make(l_symmetrize_forces=True)
    assert b.symm_ops.nops == 8
    b.solve()
    assert b.conv_bfgs
    p = final_positions(b)
    assert abs(p[0, 0] - 0.5) < 1e-10 and abs(p[0, 1] - 0.5) < 1e-10
    assert b.symm_ops.deviation(p) < 1e-9
    # the symmetric (axial) relaxation itself still happens
    assert abs(p[0, 2] - R0[0, 2]) < 1e-3


def test_b2_reference_keeps_b2_but_not_e(workdir):
    # reference distorted along b2 (diagonal squeeze of the O square): point group C2v
    q = 0.01
    ref = R0.copy()
    ref[1:5, :2] += q * np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])  # O (x,0)->(.,+q) ... b2 pattern
    (workdir / "ref_b2.in").write_text(pw_input(ref))
    ops = SymmetryOperations.from_file("ref_b2.in", symprec=1e-4)
    assert ops.nops == 4 and ops.point_group == "mm2"

    rng = np.random.default_rng(1)
    g = rng.normal(size=(len(SPECIES), 3))
    gs = ops.symmetrize_gradient(g)
    assert np.allclose(gs[0, :2], 0.0)  # e (sideways N) removed
    b2 = np.zeros_like(g)
    b2[1:5, :2] = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])
    assert np.allclose(ops.symmetrize_gradient(b2), b2)  # b2 kept
