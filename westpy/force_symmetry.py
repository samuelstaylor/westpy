"""Point-group symmetrization of forces and positions.

Optional helpers, used by ``bfgs_iter`` only when ``l_symmetrize_forces=True``.
Nothing here is imported by default and nothing changes for runs that do not
enable the option.

The symmetry is taken from a *reference structure* (a pw.x input). spglib finds
its space-group operations (rotation R and translation t in crystal coordinates)
and, for each operation, which atom is mapped onto which. A vector field on the
atoms (forces, gradients, displacements) is then symmetrized by averaging over
the operations:

    v_sym[k] = 1/|G| * sum_g  M_g v[j]      with atom j mapped onto atom k by g

where M_g = R for vectors in crystal coordinates (displacements) and
M_g = (R^-1)^T for gradients in crystal coordinates (covectors). This is the
projection onto the totally symmetric part with respect to the reference group.

Choosing the reference controls what survives:

* reference with the full point group (e.g. exact C4v)
      -> only totally symmetric (a1) forces are kept;
* reference that is itself slightly distorted (e.g. along a b2 pattern, point
  group C2v)
      -> forces invariant under that subgroup are kept, i.e. a1 + b2 of C4v.

spglib is imported lazily, so it is only needed when the option is used.
"""
import numpy as np


def _spglib():
    try:
        import spglib
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Force symmetrization requires spglib (pip install spglib)."
        ) from err
    return spglib


def read_reference_structure(path):
    """Read a pw.x input file.

    Returns (lattice, frac, symbols): lattice in Angstrom with rows = lattice
    vectors, fractional coordinates (nat, 3), and the atomic labels as written
    in ATOMIC_POSITIONS (so that differently labelled species, e.g. Fe1/Fe2,
    stay distinct).
    """
    from ase.io import read

    atoms = read(path, format="espresso-in")
    lattice = np.array(atoms.cell[:], dtype=np.float64)
    frac = np.array(atoms.get_scaled_positions(wrap=False), dtype=np.float64)
    symbols = _position_labels(path, len(atoms)) or list(atoms.get_chemical_symbols())
    return lattice, frac, symbols


def _position_labels(path, nat):
    """Species labels exactly as written in ATOMIC_POSITIONS (None if not parsable)."""
    with open(path, "r") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("ATOMIC_POSITIONS"):
            labels = []
            for row in lines[i + 1 :]:
                tok = row.split()
                if not tok or tok[0].startswith("!"):
                    continue
                if len(labels) == nat:
                    break
                labels.append(tok[0])
            return labels if len(labels) == nat else None
    return None


class SymmetryOperations:
    """Symmetry operations of a reference structure, with atom permutations.

    Args:
        lattice (array (3,3)): lattice vectors as rows (any length unit; Angstrom
            when built with ``from_file``).
        frac (array (nat,3)): fractional coordinates.
        symbols (list): atomic labels; atoms with different labels are never
            mapped onto each other.
        symprec (float): spglib tolerance, in the length unit of ``lattice``.
    """

    def __init__(self, lattice, frac, symbols, symprec=1.0e-3):
        spglib = _spglib()
        self.lattice = np.array(lattice, dtype=np.float64)
        self.frac = np.array(frac, dtype=np.float64)
        self.symbols = list(symbols)
        self.symprec = float(symprec)
        self.nat = len(self.symbols)

        kinds = {s: i + 1 for i, s in enumerate(dict.fromkeys(self.symbols))}
        numbers = [kinds[s] for s in self.symbols]
        cell = (self.lattice, self.frac, numbers)

        sym = spglib.get_symmetry(cell, symprec=self.symprec)
        if sym is None:
            raise RuntimeError("spglib could not determine the symmetry of the reference")
        dataset = spglib.get_symmetry_dataset(cell, symprec=self.symprec)
        self.point_group = getattr(dataset, "pointgroup", None) if dataset is not None else None
        self.spacegroup = spglib.get_spacegroup(cell, symprec=self.symprec)

        self.rotations = []
        self.translations = []
        self.perms = []
        for rot, trans in zip(sym["rotations"], sym["translations"]):
            perm = self._permutation(rot, trans, numbers)
            self.rotations.append(np.array(rot, dtype=np.float64))
            self.translations.append(np.array(trans, dtype=np.float64))
            self.perms.append(perm)
        self.cov_rotations = [np.linalg.inv(r).T for r in self.rotations]
        self.nops = len(self.rotations)

    @classmethod
    def from_file(cls, path, symprec=1.0e-3):
        """Build from a pw.x input file (symprec in Angstrom)."""
        lattice, frac, symbols = read_reference_structure(path)
        return cls(lattice, frac, symbols, symprec=symprec)

    def _permutation(self, rot, trans, numbers):
        """perm[j] = index of the atom onto which atom j is mapped."""
        img = self.frac @ np.asarray(rot, dtype=np.float64).T + trans
        perm = np.empty(self.nat, dtype=int)
        taken = np.zeros(self.nat, dtype=bool)
        for j in range(self.nat):
            d = self.frac - img[j]
            d -= np.round(d)
            dist = np.linalg.norm(d @ self.lattice, axis=1)
            dist[np.asarray(numbers) != numbers[j]] = np.inf
            k = int(np.argmin(dist))
            if dist[k] > 10.0 * self.symprec or taken[k]:
                raise RuntimeError(
                    "could not map atoms under a symmetry operation of the reference "
                    f"(atom {j + 1}, mismatch {dist[k]:.2e})"
                )
            perm[j] = k
            taken[k] = True
        return perm

    def _average(self, v, mats):
        v = np.asarray(v, dtype=np.float64)
        shape = v.shape
        v = v.reshape(self.nat, 3)
        out = np.zeros_like(v)
        for m, perm in zip(mats, self.perms):
            out[perm] += v @ m.T
        return (out / self.nops).reshape(shape)

    def symmetrize_gradient(self, grad_crystal):
        """Symmetrize a gradient given in crystal coordinates (covector).

        ``grad_crystal`` has shape (nat, 3) or (3*nat,) with
        g_i = dE / d(fractional coordinate i), the representation used by
        ``bfgs_iter``.
        """
        return self._average(grad_crystal, self.cov_rotations)

    def symmetrize_cartesian(self, vec_cart):
        """Symmetrize a Cartesian vector field (forces, displacements), shape (nat, 3)."""
        lat = self.lattice
        # Cartesian rotation for each crystal rotation R: C = L^T R L^-T
        mats = [lat.T @ r @ np.linalg.inv(lat.T) for r in self.rotations]
        return self._average(vec_cart, mats)

    def symmetrize_positions(self, frac):
        """Fractional positions made exactly symmetric under the reference group.

        Each atom becomes the average of the images that the operations map
        onto it (taken as the nearest periodic image of its current position).
        """
        frac = np.asarray(frac, dtype=np.float64).reshape(self.nat, 3)
        acc = np.zeros_like(frac)
        for rot, trans, perm in zip(self.rotations, self.translations, self.perms):
            img = frac @ rot.T + trans
            d = img - frac[perm]
            d -= np.round(d)
            acc[perm] += d
        return frac + acc / self.nops

    def deviation(self, frac):
        """Largest atomic distance (lattice units) between ``frac`` and its symmetrized version."""
        frac = np.asarray(frac, dtype=np.float64).reshape(self.nat, 3)
        d = self.symmetrize_positions(frac) - frac
        d -= np.round(d)
        return float(np.max(np.linalg.norm(d @ self.lattice, axis=1)))
