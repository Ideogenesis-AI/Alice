# Copyright (C) 2025-2026 Changkai Zhang.
#
# This file is part of Alice project.
#
# Alice is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published
# by the Free Software Foundation, either version 3 of the License,
# or (at your option) any later version.
#
# Alice is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Alice. If not, see <https://www.gnu.org/licenses/>.


"""iMPS, iMPO, and base tensor network class for infinite 1D chains.

An infinite network stores one translation-invariant unit cell of `N` site
tensors, which tiles the chain. Site `N` is site `0` of the next copy, so
the right bond of site `N-1` is the *same* index as the left bond of site
`0`: the cell has `N` bonds, and both of its ends carry a full virtual
index, not a trivial dimension-1 boundary.

This is a tiling, not a closed loop. The chain is genuinely infinite, and
the index identification above says that translating by `N` sites changes
nothing. It does not bond two distant sites to each other, as periodic
boundary conditions do; the finite closed chain is `Network` with
`bc='PBC'`, and it is a different physical system solved by a different
algorithm.

That tiling sets this family apart from `Network`. An infinite chain has
no boundary vector to contract against and no open end to start a sweep
from, so counting bonds, fixing a gauge, taking a norm and compacting an
operator all need their own definitions here. Keeping the two families
unrelated also makes `isinstance(x, MPS)` `False` for an infinite state,
so the finite entry points reject one instead of silently producing
nonsense.

Axis layout (shared with the finite family):

- Axis 0: left bond
- Axis 1: right bond
- Axis 2: physical index (ket / phys_in)
- Axis 3 (iMPO only): conjugate physical index (bra / phys_out)

Bond itag convention: the left bond of site *i* carries itag
`{prefix}{i % N:0M}` and the right bond carries `{prefix}{(i+1) % N:0M}`,
where `prefix` is `itag_prefix` (`'A'` for `iMPS`, `'W'` for `iMPO`) and *M*
is `max(2, len(str(N)))`. The modulo makes the cell tile: at `i = N-1`
the right bond is tagged `{prefix}00`, matching the left bond of site `0`
in the next copy.

Physical itag convention: site *i* physical axis carries itag `s{i:02d}`,
exactly as in the finite family.

Canonical form
--------------

An infinite state has no ends to sweep from, so its canonical form is not
reached in one pass but is a fixed point of the gauge iteration: sweep the
cell with QR, carry the triangular factor on into the next copy, repeat
until it stops moving. `iMPS.canonical` does this from both sides and leaves the
unit cell uniformly right-orthonormal with one bond matrix per bond.
Writing `AR` for the stored tensors and `AL` for the left-orthonormal ones,
the three satisfy

    AL[i] C[i+1] = C[i] AR[i]

Each `C` is diagonal: the gauge iteration leaves it a general matrix, and a
final rotation of both canonical forms into the Schmidt basis turns it into
the Schmidt values themselves. That is worth the extra decomposition,
because it makes the stored form unique. A general `C` is only one of many
gauges describing the same state, so two states could not be compared bond
by bond and the entanglement spectrum could not be read off without a
further decomposition. Diagonalizing also gives `set_canonical` a normal form to put
its input into, so a state that has been through an update looks exactly
like one fresh from `canonical`.

All three are kept. `AL` cannot be recovered from `AR` and `C` by a fresh
QR sweep, because QR fixes its own basis on each bond and the result, while
left-orthonormal, no longer pairs with the stored `C`. Reconstructing it
through `C` instead would be least accurate exactly where the Schmidt
values are small, so keeping one extra tensor per site is cheaper.
"""

from __future__ import annotations

import logging
import math
from functools import reduce
from typing import List, Optional, Tuple, Union

import torch
from nicole import Direction, Index, Sector, Tensor, decomp, einsum, identity, oplus
from nicole import serialize as _serialize_tensor, deserialize as _deserialize_tensor

logger = logging.getLogger(__name__)

# Default itag prefix for the bare `iNetwork` class. Subclasses override it.
_DEFAULT_ITAG_PREFIX = '_init_'

# itag worn by a bond between the QR step that creates it and the retag that
# gives it its unit-cell name.
_GAUGE_ITAG = '_gauge_'

# itags worn by the two halves of a bond while it is being rotated into the
# Schmidt basis. They differ so that the rotations cannot be contracted
# against each other by accident.
_SCHMIDT_ITAGS = ('_schmidt_L_', '_schmidt_R_')

# Placeholder itags used internally while compressing upper-triangular iMPO blocks.
_IMPO_TMP_ITAGS = ('_wl_', '_wr_', '_ws_', '_ws_')

# Maximum fixed-point sweep budget for iMPO interior canonicalization and Gram solve.
_IMPO_MAX_SWEEPS = 200

# Convergence tolerance for iMPO interior canonicalization and Gram fixed-point sweeps,
# in double precision.
_IMPO_SWEEP_TOL = 1e-13

# Default relative threshold of the Hankel SVD in iMPO.compact, in double precision.
_IMPO_TRUNC_THRESH = 1e-14

# Relative tolerance for validating upper-triangular automaton structure in iMPO.compact.
_IMPO_STRUCT_TOL = 1e-10


def _scale_axis(blk: torch.Tensor, scale: torch.Tensor, axis: int) -> None:
    """Multiply `blk` along `axis` by the per-index factors in `scale`."""
    shape = [1] * blk.dim()
    shape[axis] = -1
    blk.mul_(scale.reshape(shape))


def _qr_positive(
    t: Tensor, axes: List[int], itag: str, flow: str = '>>',
) -> Tuple[Tensor, Tensor]:
    """QR decomposition whose triangular factor has a non-negative diagonal.

    `decomp(..., mode='QR')` inherits LAPACK's sign freedom: for any diagonal
    sign matrix `D`, `(Q D, D R)` factorizes the same tensor just as well.
    That is harmless once, but fatal inside a fixed-point iteration, where it
    lets the gauge alternate between `+R` and `-R` and never meet its
    tolerance. Pinning the phase of the diagonal makes the factorization
    unique, without which the Majumdar-Ghosh dimer state does not converge
    at all.

    Parameters
    ----------
    t:
        Tensor to decompose.
    axes:
        Axes forming the isometric factor. The new bond is appended to them.
    itag:
        itag for the new bond.
    flow:
        Direction convention for the new bond, forwarded to `decomp`.
        `'>>'` makes it incoming on `Q`, `'<<'` outgoing.

    Returns
    -------
    tuple
        `(Q, R)` with `Q` isometric over `axes` and the diagonal of `R` real
        and non-negative.
    """
    q, r = decomp(t, axes=axes, mode='QR', itag=itag, flow=flow)

    # The bond sits on axis 0 of R and on the last axis of Q, and a block key
    # carries one charge per axis, so the two factors match up by charge.
    phases = {}
    for key, blk in r.data.items():
        # R has two indices and therefore a single intertwiner, so its
        # leading slice holds the whole matrix for a generic group too.
        diag = torch.diagonal(blk.reshape(blk.shape[0], blk.shape[1], -1)[:, :, 0])
        mag = diag.abs()
        # A subnormal entry is as good as zero and keeps phase 1: complex
        # division by a subnormal overflows, which would spread NaN over Q.
        tiny = torch.finfo(blk.dtype).tiny
        phase = torch.where(
            mag >= tiny, diag / mag.clamp_min(tiny), torch.ones_like(diag)
        )
        # A rectangular R has rows past the diagonal; those keep phase 1.
        full = torch.ones(blk.shape[0], dtype=blk.dtype, device=blk.device)
        full[:phase.numel()] = phase
        phases[key[0]] = full
        _scale_axis(blk, full.conj(), 0)

    bond_axis = len(q.indices) - 1
    for key, blk in q.data.items():
        phase = phases.get(key[-1])
        if phase is not None:
            _scale_axis(blk, phase, bond_axis)
    return q, r


class iNetwork:  # noqa: N801 — iMPS/iMPO naming follows the physics convention
    """Base class for 1D tensor network unit cells with infinite boundaries.

    Stores the `N` site tensors of one translation-invariant unit cell and
    provides uniform iteration, bond bookkeeping, and axis conventions.
    Subclasses add the per-type validation (`iMPS`, `iMPO`) and, for states,
    the gauge-fixing machinery.
    """

    def __init__(
        self,
        tensors: List[Tensor],
        center: Optional[int] = None,
        itag_prefix: Optional[str] = None,
    ) -> None:
        """
        Parameters
        ----------
        tensors:
            Non-empty list of the unit cell's site tensors.
        center:
            Orthogonality center site index, or `None` if the canonical form
            is unspecified.
        itag_prefix:
            Bond itag prefix string. Defaults to `'_init_'` when `None`.
            Subclasses override this default (`'A'` for `iMPS`, `'W'` for
            `iMPO`), so supply this argument only when a non-default prefix
            is explicitly required.

        Raises
        ------
        ValueError
            If `tensors` is empty, or if the unit cell does not tile
            consistently.
        """
        if not tensors:
            raise ValueError("tensors must be a non-empty list")
        self._tensors: List[Tensor] = list(tensors)
        # Fixed for the whole family; kept as an attribute so that code which
        # inspects `bc` can treat finite and infinite networks uniformly.
        self.bc: str = 'IBC'
        self._center: Optional[int] = center
        self._itag_prefix: str = itag_prefix if itag_prefix is not None else _DEFAULT_ITAG_PREFIX
        self._validate()

    def _validate(self) -> None:
        """Check that the unit cell tiles consistently.

        For each of the `N` bonds — including the one joining site `N-1` to
        site `0` of the next copy — verifies that the right index of the
        left site and the left index of the right site:

        - share the same itag,
        - have opposite directions (so they can be contracted), and
        - agree on the dimension of every charge sector present in both.

        For `N == 1` the single bond is the tensor's own left/right pair,
        which is exactly the translation-invariance requirement.

        Subclasses should override this method to add further checks (axis
        count, physical itags) and call `super()._validate()`.

        Raises
        ------
        ValueError
            If any bond consistency check fails.
        """
        N = self.N
        for i in range(N):
            j = (i + 1) % N
            r = self._tensors[i].indices[1]
            l = self._tensors[j].indices[0]
            r_itag = self._tensors[i].itags[1]
            l_itag = self._tensors[j].itags[0]
            # Name the bond onto the next cell explicitly; a mismatch there
            # is the most likely failure and the least obvious to diagnose.
            where = f"between sites {i} and {j}" + (" (cell boundary)" if j < i else "")

            if r_itag != l_itag:
                raise ValueError(
                    f"Bond {where}: itag mismatch "
                    f"('{r_itag}' on site {i}'s right bond vs "
                    f"'{l_itag}' on site {j}'s left bond)"
                )
            if r.direction == l.direction:
                raise ValueError(
                    f"Bond {where}: right index of site {i} and left index "
                    f"of site {j} must have opposite directions"
                )
            r_dims = {s.charge: s.dim for s in r.sectors}
            l_dims = {s.charge: s.dim for s in l.sectors}
            for charge, dim in r_dims.items():
                if charge in l_dims and l_dims[charge] != dim:
                    raise ValueError(
                        f"Bond {where}: sector charge {charge} has dimension "
                        f"{dim} on site {i}'s right bond but {l_dims[charge]} "
                        f"on site {j}'s left bond"
                    )

    # ------------------------------------------------------------------
    # itag_prefix
    # ------------------------------------------------------------------

    @property
    def itag_prefix(self) -> str:
        """Prefix string for bond itags produced by the gauge-fixing sweeps.

        The left bond of site *i* is tagged `{prefix}{i % N:0M}` and the
        right bond is tagged `{prefix}{(i+1) % N:0M}`, where *M* is
        `max(2, len(str(N)))`. Changing the prefix only affects future
        canonicalization calls; existing itags are not retroactively renamed.
        """
        return self._itag_prefix

    @itag_prefix.setter
    def itag_prefix(self, value: str) -> None:
        if not isinstance(value, str) or not value:
            raise ValueError("itag_prefix must be a non-empty string")
        self._itag_prefix = value

    def _bond_itag(self, k: int) -> str:
        """Return the itag for bond index *k*, wrapped into `[0, N)`.

        The left bond of site *i* has index *i* and the right bond has index
        *i+1*; the modulo identifies bond `N` with bond `0`, which makes the
        cell tile.
        """
        N = self.N
        ndigits = max(2, len(str(N)))
        return f'{self._itag_prefix}{k % N:0{ndigits}d}'

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._tensors)

    def __getitem__(self, i: int) -> Tensor:
        return self._tensors[i]

    def __setitem__(self, i: int, t: Tensor) -> None:
        self._tensors[i] = t

    def __repr__(self) -> str:
        dims = '-'.join(str(d) for d in self.bond_dims)
        return (
            f"{type(self).__name__}(N={self.N}, "
            f"center={self.center}, bonds=[{dims}])"
        )

    @property
    def center(self) -> Optional[int]:
        """Orthogonality center site index, or `None` if unspecified.

        Read-only. Set internally by the gauge-fixing routines.
        """
        return self._center

    @property
    def N(self) -> int:
        """Number of sites in the unit cell."""
        return len(self._tensors)

    @property
    def L(self) -> int:
        """Alias for `N`, for symmetry with the finite `Network` family."""
        return self.N

    @property
    def bond_dims(self) -> List[int]:
        """Bond dimension at each bond of the unit cell (length `N`).

        Entry *i* is the dimension of the right bond of site *i*. Entry
        `N-1` is the bond onto the next copy of the cell, which is the same
        bond as the left bond of site `0` — note the length is `N`, not
        `N-1` as in the finite case.
        """
        return [t.indices[1].dim for t in self._tensors]

    @property
    def bond_states(self) -> List[int]:
        """Number of physical states at each bond of the unit cell (length `N`).

        Entry *i* is the state count of the right bond of site *i*. For
        Abelian symmetry groups this is identical to `bond_dims`; for generic
        groups (e.g. SU(2)) it is larger due to multiplet degeneracy: each
        multiplet of spin *j* contributes *2j+1* states.
        """
        return [t.indices[1].num_states for t in self._tensors]

    @property
    def phys_dims(self) -> List[int]:
        """Physical dimension at each site of the unit cell (axis 2, the ket index)."""
        return [t.indices[2].dim for t in self._tensors]

    # ------------------------------------------------------------------
    # Device and dtype
    # ------------------------------------------------------------------

    def to(
        self,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Move every site tensor to `device` and cast it to `dtype`, in place.

        Both arguments are optional and an omitted one leaves that aspect of
        the tensors alone. Casting the blocks also casts the Bridge
        intertwiner weights, which a generic symmetry group needs: the two
        must agree for the tensor to contract.

        Parameters
        ----------
        device:
            Target device. If `None`, the current device is kept.
        dtype:
            Target block dtype. If `None`, the current dtype is kept.
        """
        for i, t in enumerate(self._tensors):
            self._tensors[i] = t.to(device=device, dtype=dtype)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def serialize(self) -> dict:
        """Convert the unit cell to a plain dict compatible with `torch.save`.

        The returned dict contains only Python primitives and `torch.Tensor`
        values, making it directly usable with
        `torch.save` / `torch.load(..., weights_only=True)`.

        Returns
        -------
        dict
            Serialized representation with keys `"version"`, `"class"`,
            `"bc"`, `"center"`, `"itag_prefix"`, and `"tensors"`.
        """
        return {
            "version": 1,
            "class": type(self).__name__,
            # Always 'IBC'; recorded so a payload is self-describing when
            # inspected alongside a finite one.
            "bc": self.bc,
            "center": self._center,
            "itag_prefix": self._itag_prefix,
            "tensors": [_serialize_tensor(t) for t in self._tensors],
        }

    @staticmethod
    def deserialize(data: dict, device: str = "cpu") -> iNetwork:
        """Reconstruct an `iNetwork` (or subclass) from a dict from `serialize`.

        Dispatches to the correct subclass (`iNetwork`, `iMPS`, or `iMPO`)
        based on the `"class"` key in `data`. The registry is separate from
        the finite one, so a finite payload cannot be loaded as an infinite
        network or the other way around.

        Parameters
        ----------
        data:
            Dict previously produced by `serialize`.
        device:
            Device to place all tensor blocks on. Defaults to `"cpu"`.

        Returns
        -------
        iNetwork
            Reconstructed network on *device*. The concrete type matches what
            was serialized.

        Raises
        ------
        ValueError
            If `data["version"]` is not `1`, or if `data["class"]` names an
            unknown class.
        """
        version = data.get("version", 1)
        if version != 1:
            raise ValueError(f"Unsupported serialization version: {version!r}")

        cls_name = data["class"]
        # Registry is built inline to avoid a forward-reference problem — iMPS
        # and iMPO are defined after iNetwork in this module.
        _registry = {"iNetwork": iNetwork, "iMPS": iMPS, "iMPO": iMPO}
        if cls_name not in _registry:
            raise ValueError(
                f"Unknown infinite network class in serialized data: {cls_name!r}"
            )
        cls = _registry[cls_name]

        tensors = [_deserialize_tensor(d, device=device) for d in data["tensors"]]
        net = cls(tensors, center=data["center"], itag_prefix=data["itag_prefix"])
        # Only an iMPS writes these keys, and only once it has been gauge
        # fixed; restoring them saves a checkpointed run from re-converging.
        matrices = data.get("bond_matrices")
        if matrices is not None:
            net._bond_matrices = [
                _deserialize_tensor(d, device=device) for d in matrices
            ]
            net._left_isos = [
                _deserialize_tensor(d, device=device)
                for d in data["left_isometries"]
            ]
        return net


class iMPS(iNetwork):  # noqa: N801 — physics convention
    """Infinite matrix product state.

    Each site tensor has axes `(left_bond, right_bond, physical)` where the
    physical axis at site *i* carries itag `s{i:02d}`. The right bond of the
    last site is the left bond of the first, so the state describes an
    infinite chain built by repeating the unit cell.
    """

    def __init__(
        self,
        tensors: List[Tensor],
        center: Optional[int] = None,
        itag_prefix: Optional[str] = None,
    ) -> None:
        """
        Parameters
        ----------
        tensors:
            Unit cell site tensors, each with exactly 3 axes
            `(left_bond, right_bond, physical)`. The physical axis at site
            *i* must carry itag `s{i:02d}`.
        center:
            Orthogonality center site index, or `None` if unspecified.
        itag_prefix:
            Bond itag prefix string. Defaults to `'A'` when `None`.

        Raises
        ------
        ValueError
            If any tensor has the wrong number of axes, an incorrect physical
            itag, or the unit cell does not tile consistently.
        """
        self._bond_matrices: Optional[List[Tensor]] = None
        self._left_isos: Optional[List[Tensor]] = None
        super().__init__(tensors, center, itag_prefix if itag_prefix is not None else 'A')

    def __setitem__(self, i: int, t: Tensor) -> None:
        """Replace a site tensor, dropping the gauge it invalidates.

        The gauge goes with it, `center` included. A gauge is not
        bookkeeping: it carries the Schmidt spectrum, and keeping a stale
        one would let every later measurement quietly describe a state that
        no longer exists.
        """
        self._tensors[i] = t
        self._bond_matrices = None
        self._left_isos = None
        self._center = None

    def _validate(self) -> None:
        """Extend the cell validation with iMPS-specific axis and itag checks."""
        for i, t in enumerate(self._tensors):
            if len(t.indices) != 3:
                raise ValueError(
                    f"iMPS tensor at site {i} must have 3 axes, "
                    f"got {len(t.indices)}"
                )
            expected = f's{i:02d}'
            if t.itags[2] != expected:
                raise ValueError(
                    f"iMPS tensor at site {i}: physical axis (2) must have "
                    f"itag '{expected}', got '{t.itags[2]}'"
                )
        super()._validate()

    def __repr__(self) -> str:
        from alice.network.display import infinite_summary
        return infinite_summary(self)

    # ------------------------------------------------------------------
    # Gauge fixing
    # ------------------------------------------------------------------

    def _left_sweep(
        self, tensors: List[Tensor], gauge: Tensor,
    ) -> Tuple[List[Tensor], Tensor]:
        """Carry `gauge` left to right through the cell with QR at each site.

        Returns the left-orthonormal tensors and the triangular factor that
        falls off the right end, which the tiling puts back on bond 0.

        The `'<<'` flow sends the new bond out of `AL`, not into it, so `AL`
        carries the same index directions as `AR` and the carried gauge is
        an ordinary `(IN, OUT)` matrix. Without it the two canonical forms
        end up in dual bases, and `AC` can no longer be dropped into the
        chain in place of `AR`.
        """
        isometries: List[Tensor] = []
        for i, t in enumerate(tensors):
            m = einsum('al,lrs->ars', gauge, t)
            q, gauge = _qr_positive(m, [0, 2], _GAUGE_ITAG, flow='<<')
            # QR appends the new bond, giving (left, phys, bond); the MPS
            # layout wants it on axis 1.
            q.permute([0, 2, 1], in_place=True)
            q.retag([0, 1], [self._bond_itag(i), self._bond_itag(i + 1)])
            isometries.append(q)
            tag = self._bond_itag(i + 1)
            gauge.retag([0, 1], [tag, tag])
        return isometries, gauge

    def _right_sweep(
        self, tensors: List[Tensor], gauge: Tensor,
    ) -> Tuple[List[Tensor], Tensor]:
        """Carry `gauge` right to left through the cell with QR at each site."""
        isometries: List[Optional[Tensor]] = [None] * len(tensors)
        for i in range(len(tensors) - 1, -1, -1):
            m = einsum('lrs,br->lbs', tensors[i], gauge)
            q, gauge = _qr_positive(m, [1, 2], _GAUGE_ITAG)
            # Here the appended bond is the site's *left* bond, so it moves
            # to the front, not to the middle.
            q.permute([2, 0, 1], in_place=True)
            q.retag([0, 1], [self._bond_itag(i), self._bond_itag(i + 1)])
            isometries[i] = q
            tag = self._bond_itag(i)
            gauge.retag([0, 1], [tag, tag])
        return isometries, gauge

    def _diagonalize_gauge(
        self,
        left_isos: List[Tensor],
        right_isos: List[Tensor],
        matrices: List[Tensor],
    ) -> Tuple[
        List[Tensor], List[Tensor], List[Tensor], List[Tensor], List[Tensor],
    ]:
        """Rotate both canonical forms so that every bond matrix is diagonal.

        `C` cannot be built diagonal in the first place. It is the change
        of basis between the two canonical forms, `C[0] = L R^dag` from the
        two gauge fixed points, and those are found by independent
        iterations that know nothing of each other: `L` comes back upper
        triangular and `R^dag` lower, so the product is a general matrix
        whose off-diagonal entries are of order its diagonal ones. `C` is
        diagonal exactly when `AL` and `AR` are already Schmidt-aligned;
        this rotation establishes that alignment instead of assuming it.
        Writing `C[k] = U[k] S[k] Vh[k]` and setting

            AL'[i] = U[i]^dag AL[i] U[i+1]
            AR'[i] = Vh[i] AR[i] Vh[i+1]^dag
            C'[k]  = S[k]

        leaves `AL' C' = C' AR'` intact, since the rotations cancel in
        pairs, and keeps both forms orthonormal, since `U` and `Vh` are
        unitary. The bond matrices are then the Schmidt values themselves.

        The rotations are returned alongside the forms, since they are the
        only record of how the bond bases moved. Anything a caller holds
        that is written in the old basis of a bond — a VUMPS environment
        block, above all — is meaningless against the stored tensors until
        it has been carried across by the same rotation.

        Parameters
        ----------
        left_isos:
            Left-orthonormal tensors from the gauge iteration.
        right_isos:
            Right-orthonormal tensors from the gauge iteration.
        matrices:
            One bond matrix per bond, length `N`.

        Returns
        -------
        tuple
            `(left_isos, right_isos, matrices, rot_l, rot_r)`, the first
            three in the Schmidt basis and the last two the per-bond `U`
            and `Vh` that put them there.
        """
        N = self.N
        rot_l: List[Tensor] = []
        rot_r: List[Tensor] = []
        diagonals: List[Tensor] = []
        for k, c in enumerate(matrices):
            u, s, vh = decomp(c, axes=0, mode='SVD', flow='<<', itag=_SCHMIDT_ITAGS)
            tag = self._bond_itag(k)
            s.retag([0, 1], [tag, tag])
            rot_l.append(u)
            rot_r.append(vh)
            diagonals.append(s)

        rotated_l: List[Tensor] = []
        rotated_r: List[Tensor] = []
        for i in range(N):
            j = (i + 1) % N
            al = einsum('am,ars,rn->mns', rot_l[i].conj(), left_isos[i], rot_l[j])
            ar = einsum('nb,bcs,mc->nms', rot_r[i], right_isos[i], rot_r[j].conj())
            tags = [self._bond_itag(i), self._bond_itag(i + 1)]
            al.retag([0, 1], tags)
            ar.retag([0, 1], tags)
            rotated_l.append(al)
            rotated_r.append(ar)
        return rotated_l, rotated_r, diagonals, rot_l, rot_r

    def _gauge_fixed_point(
        self, to_left: bool, tol: float, maxiter: int,
    ) -> Tuple[List[Tensor], Tensor]:
        """Iterate one-directional sweeps until the gauge stops moving.

        Each sweep multiplies the gauge by the unit-cell transfer operator
        and re-orthogonalizes, so this is power iteration and converges as
        `|lambda_2 / lambda_1|` per sweep.

        Parameters
        ----------
        to_left:
            Sweep right to left (producing `AR`) in place of left to right.
        tol:
            Convergence threshold on the change in the gauge matrix.
        maxiter:
            Sweep budget before giving up.

        Returns
        -------
        tuple
            `(isometries, gauge)` at the fixed point.

        Raises
        ------
        ValueError
            If the iteration two-cycles or exhausts `maxiter`.
        """
        sweep = self._right_sweep if to_left else self._left_sweep
        seed = (
            self._tensors[-1].indices[1] if to_left
            else self._tensors[0].indices[0]
        )
        gauge = identity(seed)
        tag = self._bond_itag(0)
        gauge.retag([0, 1], [tag, tag])

        side = 'right' if to_left else 'left'
        isometries: List[Tensor] = []
        previous = older = None
        for step in range(1, maxiter + 1):
            isometries, gauge = sweep(self._tensors, gauge)
            norm = float(gauge.norm())
            # Sweeping can land the gauge in charge sectors the bond indices
            # do not carry, leaving nothing behind. The cell then describes
            # the zero state and there is no gauge to find.
            if norm == 0.0:
                raise ValueError(
                    f"{side} gauge fixing collapsed to zero on sweep {step}: "
                    f"the unit cell has no amplitude. Its bond charges "
                    f"cannot be reached from each other by the physical "
                    f"charges over N={self.N} sites."
                )
            gauge = gauge * (1.0 / norm)

            if previous is not None and float((gauge - previous).norm()) < tol:
                logger.debug("%s gauge converged after %d sweeps", side, step)
                return isometries, gauge
            # A two-cycle is not slow convergence, it is a mismatch between
            # the cell and the state, so say so and do not spin to maxiter.
            if older is not None and float((gauge - older).norm()) < tol:
                raise ValueError(
                    f"{side} gauge fixing fell into a two-cycle after {step} "
                    f"sweeps: the unit-cell transfer operator has two "
                    f"dominant eigenvalues of opposite sign. That happens "
                    f"when the physical charges split the bond charges into "
                    f"two classes that N={self.N} sites map into each other, "
                    f"not onto themselves, so the cell cannot host a "
                    f"translation-invariant state. Double the unit cell, or "
                    f"give each bond only the charges reachable at that "
                    f"position."
                )
            older, previous = previous, gauge

        residual = float((previous - older).norm())
        raise ValueError(
            f"{side} gauge fixing did not converge in {maxiter} sweeps "
            f"(residual {residual:.3e}, tolerance {tol:.3e}). Power "
            f"iteration converges as the ratio of the two largest transfer "
            f"operator eigenvalues, so raise maxiter, loosen tol, or start "
            f"from a state closer to canonical."
        )

    def canonical(
        self, target: int = 0, tol: float = 1e-12, maxiter: int = 200,
    ) -> None:
        """Fix the gauge of the unit cell, in place.

        Leaves every stored tensor right-orthonormal (`AR`) and attaches one
        diagonal bond matrix `C` to each of the `N` bonds, with
        `AL[i] C[i+1] = C[i] AR[i]`. The state is normalized on the way: the
        transfer operator of the stored tensors has dominant eigenvalue `1`
        and each bond matrix has unit norm, so the Schmidt weights on every
        bond sum to one.

        The cell has no open end to start from, so one sweep is not enough:
        the gauge is found by iterating sweeps until the triangular factor
        carried into the next copy reproduces itself, after which both forms
        are rotated into the Schmidt basis. No truncation happens here, as
        the sweeps use QR, which keeps every bond exactly as wide as it was.

        Parameters
        ----------
        target:
            Site to record as the orthogonality center. Bond matrices are
            computed on every bond regardless, so this only chooses which
            site `center_tensor` defaults to describing. Negative values
            count from the end.
        tol:
            Convergence threshold on the change in the gauge matrix between
            successive sweeps.
        maxiter:
            Sweep budget for each of the two directions.

        Raises
        ------
        IndexError
            If `target` is out of range `[0, N)`.
        ValueError
            If either gauge iteration fails to converge, or if the two
            converged gauges disagree across the cell.
        """
        if target < 0:
            target += self.N
        if not (0 <= target < self.N):
            raise IndexError(f"target {target} out of range for N={self.N}")

        left_isos, left_gauge = self._gauge_fixed_point(False, tol, maxiter)
        right_isos, right_gauge = self._gauge_fixed_point(True, tol, maxiter)

        # The two gauges overlap on bond 0 to give C there; the defining
        # relation AL C = C AR then propagates it to the remaining bonds.
        bond = einsum('ao,bo->ab', left_gauge, right_gauge)
        matrices = [bond * (1.0 / float(bond.norm()))]
        for i in range(self.N):
            centered = einsum('ab,brs->ars', matrices[i], right_isos[i])
            matrices.append(einsum('lms,lbs->mb', left_isos[i].conj(), centered))

        # Propagating through a whole cell must return the bond matrix it
        # started from, since translation invariance means exactly that. If
        # it does not, the two iterations converged to gauges that describe
        # different states and nothing below is valid.
        drift = float((matrices[self.N] - matrices[0]).norm())
        if drift > max(1e-8, 1e3 * tol):
            raise ValueError(
                f"gauge fixing is not translation invariant: propagating the "
                f"bond matrix through all {self.N} sites moved it by "
                f"{drift:.3e}. Tighten tol or raise maxiter."
            )

        left_isos, right_isos, matrices, _, _ = self._diagonalize_gauge(
            left_isos, right_isos, matrices[:self.N],
        )

        self._tensors = right_isos
        self._left_isos = left_isos
        self._bond_matrices = matrices
        self._center = target
        self._validate()

    def set_canonical(
        self,
        left_isos: List[Tensor],
        right_isos: List[Tensor],
        bond_matrices: List[Tensor],
        target: int = 0,
    ) -> Tuple[List[Tensor], List[Tensor]]:
        """Install a canonical form computed elsewhere, in place.

        The counterpart of `canonical` for callers that already know the
        answer. A variational update on the uniform manifold produces `AL`,
        `AR` and `C` directly, and re-deriving them with the gauge iteration
        would be both wasteful and fragile: the iteration assumes a single
        dominant transfer-operator eigenvalue, which a state in mid-update
        need not have.

        The three sets are not required to satisfy `AL[i] C[i+1] = C[i]
        AR[i]`. Away from a variational fixed point they do not, and the
        size of the mismatch is exactly the convergence measure such an
        update reports. They are rotated into the Schmidt basis on the way
        in, so the stored bond matrices are diagonal as they are after
        `canonical`, and the rotations that did it are returned. A caller
        holding anything written in the bases it passed in — the two
        boundary blocks a VUMPS pass ends with, say — needs them to say
        the same thing about the tensors now stored here.

        Parameters
        ----------
        left_isos:
            Left-orthonormal tensors, one per site.
        right_isos:
            Right-orthonormal tensors, one per site. These become the
            stored site tensors.
        bond_matrices:
            Bond matrices, one per bond, in the `(AL, AR)` basis pair.
        target:
            Site to record as the orthogonality center. Negative values
            count from the end.

        Returns
        -------
        tuple
            `(rot_l, rot_r)`, one `U` and one `Vh` per bond, rotating the
            basis each bond was given in into the one now stored. Bond `k`
            is entry `k`.

        Raises
        ------
        IndexError
            If `target` is out of range `[0, N)`.
        ValueError
            If any of the three lists has the wrong length, or if the
            resulting unit cell does not tile consistently.
        """
        N = self.N
        if target < 0:
            target += N
        if not (0 <= target < N):
            raise IndexError(f"target {target} out of range for N={N}")
        for name, seq in (
            ('left_isos', left_isos),
            ('right_isos', right_isos),
            ('bond_matrices', bond_matrices),
        ):
            if len(seq) != N:
                raise ValueError(f"{name} must have {N} entries, got {len(seq)}")

        left_isos, right_isos, matrices, rot_l, rot_r = self._diagonalize_gauge(
            list(left_isos), list(right_isos), list(bond_matrices),
        )
        self._tensors = right_isos
        self._left_isos = left_isos
        self._bond_matrices = matrices
        self._center = target
        self._validate()
        return rot_l, rot_r

    # ------------------------------------------------------------------
    # Canonical-form accessors
    # ------------------------------------------------------------------

    def _require_canonical(self) -> None:
        """Raise unless `canonical` has run and nothing has invalidated it."""
        if self._bond_matrices is None:
            raise ValueError(
                "the unit cell is not gauge fixed; call canonical() first "
                "(replacing a site tensor discards the gauge)"
            )

    def bond_matrix(self, bond: int) -> Tensor:
        """Return the bond matrix `C` on `bond`, taken modulo `N`.

        Parameters
        ----------
        bond:
            Bond position. Bond `k` is the left bond of site `k`.

        Returns
        -------
        Tensor
            Diagonal 2-index tensor holding the Schmidt values, with its
            left axis in the `AL` basis and its right axis in the `AR`
            basis.
        """
        self._require_canonical()
        return self._bond_matrices[bond % self.N]

    def right_isometries(self) -> List[Tensor]:
        """Return the right-orthonormal tensors `AR`, one per site.

        These are the stored tensors, so this is a convenience alias that
        says which canonical form they are in.
        """
        self._require_canonical()
        return list(self._tensors)

    def left_isometries(self) -> List[Tensor]:
        """Return the left-orthonormal tensors `AL`, one per site.

        These come from the left gauge iteration and pair with the stored
        bond matrices as `AL[i] C[i+1] = C[i] AR[i]`. Their bonds carry the
        same itags as `AR`, but the two sets of bases are different.
        """
        self._require_canonical()
        return list(self._left_isos)

    def center_tensor(self, site: Optional[int] = None) -> Tensor:
        """Return the center tensor `AC[site] = C[site] AR[site]`.

        Parameters
        ----------
        site:
            Site index, taken modulo `N`. Defaults to `center`.

        Returns
        -------
        Tensor
            3-index tensor with the usual `(left, right, physical)` layout.
        """
        self._require_canonical()
        if site is None:
            site = self._center or 0
        site %= self.N
        return einsum(
            'ab,brs->ars', self._bond_matrices[site], self._tensors[site],
        )

    def schmidt_values(self, bond: int) -> List[float]:
        """Return the Schmidt values on `bond`, largest first.

        These are the diagonal of the bond matrix, so they are normalized
        to `sum(s**2) == 1`. For a generic symmetry group they
        are multiplet-resolved: a value in a spin-*j* sector stands for
        *2j+1* degenerate Schmidt states.

        Parameters
        ----------
        bond:
            Bond position, taken modulo `N`.

        Returns
        -------
        List[float]
            Singular values in descending order.
        """
        values = [
            float(v)
            for blk in self.bond_matrix(bond).data.values()
            for v in torch.diagonal(
                blk.reshape(blk.shape[0], blk.shape[1], -1)[:, :, 0]
            )
        ]
        return sorted(values, reverse=True)

    # ------------------------------------------------------------------
    # Device, dtype and serialization
    # ------------------------------------------------------------------

    def to(
        self,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Move the unit cell and its gauge, in place.

        Extends `iNetwork.to` so that a gauge-fixed state keeps `AL` and the
        bond matrices on the same device as the tensors they multiply.
        """
        super().to(device=device, dtype=dtype)
        if self._bond_matrices is not None:
            self._bond_matrices = [
                c.to(device=device, dtype=dtype) for c in self._bond_matrices
            ]
            self._left_isos = [
                a.to(device=device, dtype=dtype) for a in self._left_isos
            ]

    def serialize(self) -> dict:
        """Extend the base payload with the gauge, when the state has one."""
        data = super().serialize()
        if self._bond_matrices is None:
            data["bond_matrices"] = None
            data["left_isometries"] = None
        else:
            data["bond_matrices"] = [
                _serialize_tensor(c) for c in self._bond_matrices
            ]
            data["left_isometries"] = [
                _serialize_tensor(a) for a in self._left_isos
            ]
        return data


# ---------------------------------------------------------------------------
# Interior-preserving iMPO compression
# ---------------------------------------------------------------------------

def _scale_tol(tol: float, dtype: torch.dtype) -> float:
    """Rescale a double-precision tolerance to the machine epsilon of `dtype`."""
    return tol * torch.finfo(dtype).eps / torch.finfo(torch.float64).eps


def _is_no_trunc(trunc: Optional[dict]) -> bool:
    """Return `True` when `trunc` explicitly requests zero truncation."""
    # Exact zero threshold disables truncation only when no bond cap (`nkeep`)
    # was requested alongside it.
    return trunc is not None and trunc.get('thresh') == 0 and 'nkeep' not in trunc


def _empty_zero(
    indices: List[Index],
    itags: Tuple[str, ...],
    dtype: torch.dtype,
    is_abelian: bool,
) -> Tensor:
    """Create a zero tensor with empty data while preserving all bond sectors.

    `Tensor.zeros` drops any sector that participates in no charge-conserving
    block, which would silently narrow a bond index before `oplus`. Passing
    `data={}` keeps every requested sector intact for both Abelian and generic
    symmetry groups.
    """
    # `Tensor.zeros` drops sectors that take part in no charge-conserving block,
    # which would silently narrow a bond index before `oplus`. Passing `data={}`
    # preserves every requested sector while allocating no block storage. For a
    # generic symmetry group, Nicole expects an empty `intw` dict (not `None`).
    return Tensor(
        indices=tuple(indices),
        itags=tuple(itags),
        data={},
        intw={} if not is_abelian else None,
        dtype=dtype,
    )


def _bond_projectors(
    bond_in: Index,
    triv_in: Index,
    dtype: torch.dtype,
    device: torch.device,
    is_abelian: bool,
) -> Tuple[Optional[Index], Tensor, Optional[Tensor], Tensor]:
    """Build start, interior, and finish embeddings for one automaton bond.

    Within the vacuum sector of `bond_in`, offset `0` is the start channel,
    offset `-1` is the finish channel, and offsets `1 .. vac_dim - 2` together
    with all non-vacuum sectors form the interior bond index:

        E_start = [I; 0; 0],   E_int = [0; I; 0],   E_finish = [0; 0; I].
    """
    # Walk the sectors of `bond_in` to separate the two vacuum boundary slots
    # (start at offset 0, finish at offset -1) from the interior channels.
    # Any leftover vacuum states (dim > 2) and all non-vacuum sectors belong
    # to the interior bond.
    vac_charge = triv_in.sectors[0].charge
    vac_dim = 0
    int_sectors: List[Sector] = []

    for sec in bond_in.sectors:
        if sec.charge == vac_charge:
            vac_dim = sec.dim
            if sec.dim > 2:
                int_sectors.append(Sector(charge=sec.charge, dim=sec.dim - 2))
        else:
            int_sectors.append(Sector(charge=sec.charge, dim=sec.dim))

    # A Hamiltonian automaton bond must hold at least the two boundary channels
    # in its vacuum sector; fewer than two means this is not an automaton iMPO.
    if vac_dim < 2:
        raise ValueError(
            "iMPO.compact requires an upper-triangular Hamiltonian iMPO with "
            "start and finish channels in the vacuum sector (expected vacuum "
            f"sector dim >= 2, got {vac_dim})"
        )

    # Prepare the building blocks for 2-index isometric embeddings with axes
    # `(full_bond_IN, sub_channel_OUT)`. Using `identity` + `_empty_zero` +
    # `oplus` works uniformly for Abelian and generic symmetry groups without
    # manually constructing Clebsch-Gordan intertwiners. `identity` allocates on
    # the default device, so it has to follow the iMPO explicitly; the empty
    # tensors hold no blocks and need no such care.
    triv_out = triv_in.flip()
    itags = ('_full_', '_sub_')

    id_triv = identity(triv_in).to(device=device, dtype=dtype)
    id_triv.retag([0, 1], list(itags))

    z_tt = _empty_zero([triv_in, triv_out], itags, dtype, is_abelian)

    # Degenerate bond (total dim 2, e.g. purely on-site models or a dimerized
    # gap): there are no interior channels, so the full bond is simply
    # `start (+) finish`.
    if not int_sectors:
        e_start = oplus(id_triv, z_tt, axes=0)
        e_finish = oplus(z_tt, id_triv, axes=0)
        return None, e_start, None, e_finish

    # General bond: `full = start (+) interior (+) finish`. Inside the vacuum
    # sector, `oplus` places `start` at offset 0, `interior` in the middle, and
    # `finish` at offset -1; every non-vacuum sector lives purely in `interior`.
    int_in = Index(direction=Direction.IN, group=bond_in.group, sectors=tuple(int_sectors))
    int_out = int_in.flip()

    id_int = identity(int_in).to(device=device, dtype=dtype)
    id_int.retag([0, 1], list(itags))

    z_it = _empty_zero([int_in, triv_out], itags, dtype, is_abelian)
    z_ti = _empty_zero([triv_in, int_out], itags, dtype, is_abelian)

    # Stack `[I; 0; 0]`, `[0; I; 0]`, and `[0; 0; I]` along axis 0 to obtain
    # the three orthogonal channel embeddings.
    e_start = oplus(oplus(id_triv, z_it, axes=0), z_tt, axes=0)
    e_int = oplus(oplus(z_ti, id_int, axes=0), z_ti, axes=0)
    e_finish = oplus(oplus(z_tt, z_it, axes=0), id_triv, axes=0)

    return int_in, e_start, e_int, e_finish


def _project_automaton_block(W_i: Tensor, left_e: Tensor, right_e: Tensor) -> Tensor:
    """Extract a sub-block `left_e^dag W_i right_e` of site tensor `W_i`.

    Axis layout:
    - `le` (`left_e.conj()`): `(bond_l_out, sub_l_in)`
    - `W_i`:                  `(bond_l_in, bond_r_out, bra, ket)`
    - `re` (`right_e`):       `(bond_r_in, sub_r_out)`
    - output:                 `(sub_l_in, sub_r_out, bra, ket)`
    """
    # `left_e` has axes `(bond_l_IN, sub_l_OUT)`, so conjugating gives
    # `le(o, p)` with axes `(bond_l_OUT, sub_l_IN)` matching axis 0 of `W_i`.
    le = left_e.conj()
    le.retag([0, 1], ['_wl_', '_sub_l_'])

    # `right_e` already has axes `(bond_r_IN, sub_r_OUT)`, matching axis 1 of
    # `W_i` (`bond_r_OUT`). Clone so we do not mutate the shared projector.
    re = right_e.clone()
    re.retag([0, 1], ['_wr_', '_sub_r_'])

    # Contract the left embedding first:
    #   le(o, p) * W_i(o, q, r, s) -> tmp(p, q, r, s) = (sub_l_IN, bond_r_OUT, bra, ket).
    tmp = einsum('op,oqrs->pqrs', le, W_i)

    # Contract the right embedding second:
    #   tmp(o, p, r, s) * re(p, q) -> blk(o, q, r, s) = (sub_l_IN, sub_r_OUT, bra, ket).
    blk = einsum('oprs,pq->oqrs', tmp, re)
    blk.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))

    return blk


def _split_start_interior(
    Q: Tensor,
    triv_in: Index,
    int_in: Index,
    dtype: torch.dtype,
    is_abelian: bool,
) -> Tuple[Tensor, Tensor]:
    """Split a stacked `[C; A]` tensor along axis 0 back into `(C, A)`.

    `Q` has axes `(start (+) int_in, new_int_out, bra, ket)`. Uses the two
    isometric embeddings `P_start = [I; 0]` and `P_int = [0; I]` so the split
    stays symmetry-agnostic for Abelian and generic symmetry groups alike.
    """
    # `Q` comes from QR on `oplus(C, A, axes=0)`, so its axis 0 is the direct
    # sum `triv_in (+) int_in` with itag `'_wl_'`. We project out the top
    # (`start`) and bottom (`interior`) slices with two isometric embeddings.
    triv_out = triv_in.flip()
    int_out = int_in.flip()
    itags = ('_wl_', '_sub_')

    # Top-slice embedding `p_start = [I_triv; 0]` with axes `(stacked_IN, triv_OUT)`.
    id_triv = identity(triv_in).to(device=Q.device, dtype=dtype)
    id_triv.retag([0, 1], list(itags))
    z_it = _empty_zero([int_in, triv_out], itags, dtype, is_abelian)
    p_start = oplus(id_triv, z_it, axes=0)

    # Bottom-slice embedding `p_int = [0; I_int]` with axes `(stacked_IN, int_OUT)`.
    z_ti = _empty_zero([triv_in, int_out], itags, dtype, is_abelian)
    id_int = identity(int_in).to(device=Q.device, dtype=dtype)
    id_int.retag([0, 1], list(itags))
    p_int = oplus(z_ti, id_int, axes=0)

    # Contract each conjugated embedding `(o: stacked_OUT, p: sub_IN)` against
    # `Q(o: stacked_IN, q: new_R_OUT, r: bra, s: ket)`.
    c_blk = einsum('op,oqrs->pqrs', p_start.conj(), Q)
    a_blk = einsum('op,oqrs->pqrs', p_int.conj(), Q)

    c_blk.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))
    a_blk.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))

    return c_blk, a_blk


def _extract_automaton_blocks(
    tensors: List[Tensor],
    i4_list: List[Tensor],
    triv_in: Index,
    dtype: torch.dtype,
    is_abelian: bool,
) -> Tuple[
    List[Optional[Index]],
    List[Optional[Tensor]],
    List[Optional[Tensor]],
    List[Optional[Tensor]],
    List[Tensor],
]:
    """Validate upper-triangular automaton form and unpack `(C, A, B, D)`.

    Every site tensor must carry the block structure

        W[i] = [[I, C[i], D[i]],
                [0, A[i], B[i]],
                [0, 0,    I   ]]

    with `(IN, OUT)` bond directions, identity corners, and a vanishing lower
    triangle. Raises `ValueError` if called on a non-Hamiltonian `iMPO`.
    """
    N = len(tensors)

    int_ins: List[Optional[Index]] = []
    e_starts: List[Tensor] = []
    e_ints: List[Optional[Tensor]] = []
    e_finishes: List[Tensor] = []

    # Step 1: Check bond orientations and build start/interior/finish embeddings
    # on every bond `b` (the left bond of site `b`, shared with site `b - 1`).
    for b in range(N):
        bond_in = tensors[b].indices[0]
        bond_out = tensors[b].indices[1]

        if bond_in.direction != Direction.IN or bond_out.direction != Direction.OUT:
            raise ValueError(
                f"iMPO.compact requires bond directions (IN, OUT) at site {b}, "
                f"got ({bond_in.direction}, {bond_out.direction})"
            )

        int_in, e_s, e_m, e_f = _bond_projectors(
            bond_in, triv_in, dtype, tensors[b].device, is_abelian,
        )
        int_ins.append(int_in)
        e_starts.append(e_s)
        e_ints.append(e_m)
        e_finishes.append(e_f)

    # Step 2: For each site `i`, verify that `W[i]` has the upper-triangular
    # block form `[[I, C, D], [0, A, B], [0, 0, I]]` and extract `(C, A, B, D)`.
    c_blocks: List[Optional[Tensor]] = []
    a_blocks: List[Optional[Tensor]] = []
    b_blocks: List[Optional[Tensor]] = []
    d_blocks: List[Tensor] = []

    for i in range(N):
        j = (i + 1) % N

        # Retag a working copy to placeholder itags so `_project_automaton_block`
        # does not depend on the site-specific `W00`/`s00` tag names.
        w_i = tensors[i].clone()
        w_i.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))

        # Scale the structural tolerance by `||W[i]||` so large couplings do not
        # trigger false rejections from floating-point roundoff.
        tol = _IMPO_STRUCT_TOL * max(1.0, float(w_i.norm()))
        i4 = i4_list[i]

        # Verify both diagonal identity corners: `(start, start) == I4` and
        # `(finish, finish) == I4`. VUMPS environments rely on both corners
        # acting as exact identities on the physical space.
        w_00 = _project_automaton_block(w_i, e_starts[i], e_starts[j])
        w_22 = _project_automaton_block(w_i, e_finishes[i], e_finishes[j])

        if float((w_00 - i4).norm()) > tol:
            raise ValueError(
                f"iMPO.compact at site {i}: (start, start) block is not the "
                "physical identity"
            )
        if float((w_22 - i4).norm()) > tol:
            raise ValueError(
                f"iMPO.compact at site {i}: (finish, finish) block is not the "
                "physical identity"
            )

        # Verify that all three lower-triangular blocks vanish. Checking this
        # upfront catches non-Hamiltonian iMPOs (such as thermal or random iMPOs)
        # before any interior gauge transform runs.
        w_20 = _project_automaton_block(w_i, e_finishes[i], e_starts[j])
        if float(w_20.norm()) > tol:
            raise ValueError(
                f"iMPO.compact at site {i}: (finish, start) block is non-zero "
                "(not upper-triangular)"
            )

        if e_ints[i] is not None:
            w_10 = _project_automaton_block(w_i, e_ints[i], e_starts[j])
            if float(w_10.norm()) > tol:
                raise ValueError(
                    f"iMPO.compact at site {i}: (interior, start) block is "
                    "non-zero (not upper-triangular)"
                )

        if e_ints[j] is not None:
            w_21 = _project_automaton_block(w_i, e_finishes[i], e_ints[j])
            if float(w_21.norm()) > tol:
                raise ValueError(
                    f"iMPO.compact at site {i}: (finish, interior) block is "
                    "non-zero (not upper-triangular)"
                )

        # Extract the upper-triangular payload blocks:
        #   D[i] = (start, finish)    — on-site Hamiltonian terms
        #   C[i] = (start, int[j])    — leading transitions into interior
        #   B[i] = (int[i], finish)   — terminal transitions out of interior
        #   A[i] = (int[i], int[j])   — interior propagation transitions
        # Any block touching an empty interior bond stays `None`.
        d_blocks.append(_project_automaton_block(w_i, e_starts[i], e_finishes[j]))

        c_blocks.append(
            _project_automaton_block(w_i, e_starts[i], e_ints[j])
            if e_ints[j] is not None else None
        )
        b_blocks.append(
            _project_automaton_block(w_i, e_ints[i], e_finishes[j])
            if e_ints[i] is not None else None
        )
        a_blocks.append(
            _project_automaton_block(w_i, e_ints[i], e_ints[j])
            if (e_ints[i] is not None and e_ints[j] is not None) else None
        )

    return int_ins, c_blocks, a_blocks, b_blocks, d_blocks


def _left_canonicalize_interior(
    int_ins: List[Optional[Index]],
    c_blocks: List[Optional[Tensor]],
    a_blocks: List[Optional[Tensor]],
    b_blocks: List[Optional[Tensor]],
    sqrt_d: List[float],
    triv_in: Index,
    dtype: torch.dtype,
    is_abelian: bool,
) -> None:
    """Bring interior `(C, A)` blocks into left-isometric form via QR sweeps.

    At each site `i`, stacks `L[i] = [C[i]; A[i]]` along axis 0 and factors
    `L[i] / sqrt(d[i]) = Q R` under the normalized operator inner product
    `<X, Y> = Tr(X^dag Y) / d`, absorbing `R` into `(A[i+1], B[i+1])`. For any
    finite-range Hamiltonian `A` is nilpotent, so the sweeps reach `R = I` in
    at most `ceil(max_range / N) + 2` passes.
    """
    N = len(int_ins)

    # `R` is compared with the identity entry by entry, so its distance levels
    # off at a multiple of machine epsilon and the tolerance has to follow.
    tol = _scale_tol(_IMPO_SWEEP_TOL, dtype)

    # Repeatedly sweep left to right across the unit cell until every QR
    # triangular factor `R` settles to the identity. For finite-range terms the
    # interior block `A` is nilpotent, so this finishes in at most
    # `ceil(max_range / N) + 2` sweeps.
    for step in range(1, _IMPO_MAX_SWEEPS + 1):
        max_res = 0.0

        for i in range(N):
            j = (i + 1) % N

            # Skip sites whose outgoing interior bond is already empty.
            if int_ins[j] is None:
                continue

            # Stack `L[i] = [C[i]; A[i]]` along the left bond (axis 0) so that
            # QR orthogonalizes the columns of `C` and `A` jointly. If site `i`
            # has no incoming interior bond (`A[i] is None`), `L[i]` is just `C[i]`.
            l_i = (
                c_blocks[i]
                if a_blocks[i] is None
                else oplus(c_blocks[i], a_blocks[i], axes=0)
            )

            # If `L[i]` vanishes identically, no operator string can enter bond
            # `j` from the left. Collapse bond `j` to `None` and force another
            # sweep so downstream sites see the collapse.
            if float(l_i.norm()) == 0.0:
                int_ins[j] = None
                c_blocks[i] = None
                a_blocks[i] = None
                a_blocks[j] = None
                b_blocks[j] = None
                max_res = max(max_res, 1.0)
                continue

            # Factor `L[i] / sqrt(d[i]) = Q R` over `(left, bra, ket)`.
            # Dividing by `sqrt(d[i])` installs the normalized operator metric
            # `<X, Y> = Tr(X^dag Y) / d`, preventing `d^L` overflow on long
            # identity or Jordan-Wigner strings.
            # `flow='>>'` puts an OUT bond on `Q` (matching MPO axis 1) and an
            # IN bond on `R` (matching MPO axis 0). `_qr_positive` pins the
            # diagonal of `R` to be real non-negative so the fixed point is `I`
            # with no `+R / -R` sign flipping.
            q, r = _qr_positive(
                l_i * (1.0 / sqrt_d[i]), [0, 2, 3], _GAUGE_ITAG, flow='>>',
            )

            # Reduced QR can drop every sector if `L[i]` had no admissible data.
            if r.indices[0].dim == 0:
                int_ins[j] = None
                c_blocks[i] = None
                a_blocks[i] = None
                a_blocks[j] = None
                b_blocks[j] = None
                max_res = max(max_res, 1.0)
                continue

            # Check how close `R` is to the identity before absorbing it into
            # site `j`. We compare sector `{charge: dim}` maps instead of raw
            # `Index` equality because `decomp` may emit sectors in a different
            # order than the incoming bond index.
            r_dims_0 = {s.charge: s.dim for s in r.indices[0].sectors}
            r_dims_1 = {s.charge: s.dim for s in r.indices[1].sectors}

            if r_dims_0 == r_dims_1:
                id_r = identity(r.indices[0]).to(device=r.device, dtype=dtype)
                id_r.retag([0, 1], list(r.itags))
                res = float((r - id_r).norm()) / max(1.0, float(r.norm()))
                max_res = max(max_res, res)
            else:
                # Reduced QR shrank the bond dimension on this step, so at
                # least one more sweep is needed after absorbing `R`.
                max_res = max(max_res, 1.0)

            # `decomp` appends the new bond at the end, giving `Q` axes
            # `(left, bra, ket, new_R)`. Permute back to `(left, new_R, bra, ket)`
            # and restore the `sqrt(d[i])` factor so `L[i] = (sqrt(d) Q) R`.
            q.permute([0, 3, 1, 2], in_place=True)
            q.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))
            q = q * sqrt_d[i]

            # Split `Q` back into `(C[i], A[i])` using the *pre-update* left
            # interior index `int_ins[i]`. Doing the split before updating
            # `int_ins[j]` is critical when `N == 1`, where `j == i` and the
            # left and right bonds are the same bond.
            if a_blocks[i] is None:
                c_blocks[i] = q
            else:
                c_blocks[i], a_blocks[i] = _split_start_interior(
                    q, triv_in, int_ins[i], dtype, is_abelian,
                )

            # Absorb `R(o: new_IN, p: old_OUT)` into the left bond of site `j`:
            #   A[j] <- R A[j],   B[j] <- R B[j],
            # and record the new interior bond index on bond `j`.
            int_ins[j] = r.indices[0]
            r.retag([0, 1], ['_new_', '_wl_'])

            if a_blocks[j] is not None:
                a_next = einsum('op,pqrs->oqrs', r, a_blocks[j])
                a_next.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))
                a_blocks[j] = a_next

            b_next = einsum('op,pqrs->oqrs', r, b_blocks[j])
            b_next.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))
            b_blocks[j] = b_next

        if max_res < tol:
            logger.debug("iMPO.compact left QR converged in %d sweeps", step)
            return

    logger.warning(
        "iMPO.compact left QR did not reach tolerance %.1e in %d sweeps "
        "(residual %.3e)",
        tol, _IMPO_MAX_SWEEPS, max_res,
    )


def _triangular_factor(m: Tensor) -> Optional[Tensor]:
    """Compress `m` over all axes but the first into `R` with `R R^dag = m m^dag`.

    Returns `R` with axes `(bond_IN, col_OUT)`, or `None` when `m` vanishes.
    """
    if float(m.norm()) == 0.0:
        return None

    # `flow='<<'` gives the triangular factor axes `(col_OUT, bond_IN)`, so it
    # is transposed to bring the bond back to axis 0.
    _, r = decomp(
        m, axes=list(range(1, len(m.indices))), mode='QR', itag=_GAUGE_ITAG, flow='<<',
    )
    r.permute([1, 0], in_place=True)
    if r.indices[1].dim == 0:
        return None
    r.retag([0, 1], ['_wr_', '_rg_'])
    return r


def _right_gram_factors(
    int_ins: List[Optional[Index]],
    a_blocks: List[Optional[Tensor]],
    b_blocks: List[Optional[Tensor]],
    sqrt_d: List[float],
    dtype: torch.dtype,
) -> List[Optional[Tensor]]:
    """Solve the interior right Gram Lyapunov equation in square-root form.

    Solves

        Y[i] = (1 / d[i]) (A_L[i] Y[i+1] A_L[i]^dag + B_L[i] B_L[i]^dag)

    by iterating a square-root factor `R[i]` (`Y[i] = R[i] R[i]^dag`) via QR
    on `M[i] = [A_L[i] R[i+1], B_L[i]] / sqrt(d[i])`, avoiding squaring the
    condition number of small Hankel singular values.

    Each sweep extends the operator strings accounted for by one unit cell.
    The sweeps stop once the strings added last are negligible in amplitude
    relative to the largest `R[i]`, which makes the criterion invariant under
    `H -> alpha H`.
    """
    N = len(int_ins)
    r_gram: List[Optional[Tensor]] = [None] * N

    # Square-root factor of the change in `Y` made by the current sweep. The
    # Lyapunov map is affine, so the change obeys the homogeneous recursion
    #   dY[i] = (1 / d[i]) A_L[i] dY[i+1] A_L[i]^dag,
    # and one factor carried around the cell is enough to follow it.
    #
    # Neither `Y` nor `R` can be compared between sweeps for this purpose. A
    # term of relative strength `w` enters `Y` as `w^2`, so it drops below
    # roundoff long before it is negligible in the Hamiltonian, and `R` is not
    # unique when the bond is rank deficient. The factor of the change holds
    # `w` itself, free of cancellation.
    carry: Optional[Tensor] = None
    residual = 0.0

    # The carried factor decays without a roundoff floor, so the tolerance need
    # not be loosened as much as for the left sweeps. Strings weaker than machine
    # epsilon relative to the largest `R` cannot be resolved in any case.
    tol = max(_IMPO_SWEEP_TOL, torch.finfo(dtype).eps)

    for step in range(1, _IMPO_MAX_SWEEPS + 1):
        # Sweep right to left so each site's `R[j]` feeds immediately into
        # its left neighbor during the same pass.
        for i in range(N - 1, -1, -1):
            j = (i + 1) % N

            # No string crosses an empty bond, so the carried change ends here.
            if int_ins[i] is None:
                r_gram[i] = None
                carry = None
                continue

            # Stack the two right-hand contributions horizontally along axis 1:
            #   M[i] = [A_L[i] R[j], B_L[i]] / sqrt(d[i]).
            # Here `A_L[i](o, p, r, s)` contracts its right interior bond `p`
            # with `R[j](p, q)` (`q` = Gram column), preserving axis 0 (`int_i`).
            m_i = b_blocks[i]
            if a_blocks[i] is not None and r_gram[j] is not None:
                ar = einsum('oprs,pq->oqrs', a_blocks[i], r_gram[j])
                ar.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))
                m_i = oplus(ar, m_i, axes=1)
            r_gram[i] = _triangular_factor(m_i * (1.0 / sqrt_d[i]))

            # Carry the change through the same site, without the source `B_L`.
            if carry is not None:
                carry = (
                    None if a_blocks[i] is None
                    else _triangular_factor(
                        einsum('oprs,pq->oqrs', a_blocks[i], carry) * (1.0 / sqrt_d[i])
                    )
                )

        # The first sweep starts from `Y = 0`, so all of `Y[0]` is new.
        if step == 1:
            carry = r_gram[0]

        # `(C_L, A_L)` is left-isometric, so `A_L` is contractive: every later
        # sweep adds at most as much as this one did, and a finite-range string
        # leaves nothing but roundoff once its full length has been covered.
        scale = max((float(r.norm()) for r in r_gram if r is not None), default=0.0)
        residual = 0.0 if carry is None else float(carry.norm()) / scale
        if residual < tol:
            logger.debug("iMPO.compact right Gram converged in %d sweeps", step)
            return r_gram

    logger.warning(
        "iMPO.compact right Gram did not reach tolerance %.1e in %d sweeps "
        "(residual %.3e)",
        tol, _IMPO_MAX_SWEEPS, residual,
    )
    return r_gram


def _project_interior(
    c_blocks: List[Optional[Tensor]],
    a_blocks: List[Optional[Tensor]],
    b_blocks: List[Optional[Tensor]],
    r_gram: List[Optional[Tensor]],
    trunc: dict,
) -> Tuple[
    List[Optional[Index]],
    List[Optional[Tensor]],
    List[Optional[Tensor]],
    List[Optional[Tensor]],
]:
    """Compute scale-invariant Hankel SVD projectors and compress `(C, A, B)`.

    Because `(C_L, A_L)` are left-isometric, the singular values of `R[b]` are
    the Hankel singular values on bond `b`. Projecting via the left singular
    vectors `U[b]` gives

        C[i] <- C_L[i] U[i+1]
        A[i] <- U[i]^dag A_L[i] U[i+1]
        B[i] <- U[i]^dag B_L[i]

    requiring no singular-value inversion and keeping `A` contractive.
    """
    N = len(r_gram)

    # Compute one global scale across all bonds of the cell so `thresh` acts
    # relative to the Hamiltonian norm and is strictly invariant under
    # `H -> alpha H` (matching `MPO.compact`).
    norms = [0.0 if r is None else float(r.norm()) for r in r_gram]
    scale = max(norms) if norms else 0.0
    thresh = trunc.get('thresh', 0.0)

    proj: List[Optional[Tensor]] = [None] * N
    new_int_ins: List[Optional[Index]] = [None] * N

    # Because `(C_L, A_L)` are left-isometric, the singular values of `R[b]`
    # equal the Hankel singular values across bond `b`. Keep only the left
    # singular vectors `U[b]` above threshold.
    if scale > 0.0:
        for b in range(N):
            if r_gram[b] is None or norms[b] == 0.0:
                continue

            # If the entire bond Gram norm already sits below `thresh * scale`,
            # collapse the bond straight to `None` without calling SVD.
            if thresh > 0.0 and norms[b] / scale <= thresh:
                continue

            # `flow='>>'` produces `u_b` with axes `(old_int_IN, new_int_OUT)`.
            u_b, _, _ = decomp(
                r_gram[b] * (1.0 / scale), axes=0, mode='SVD', flow='>>', trunc=trunc,
            )

            # Record non-empty projectors; a dim-0 output collapses bond `b`.
            if u_b.indices[1].dim > 0:
                u_b.retag([0, 1], ['_old_', '_new_'])
                proj[b] = u_b
                new_int_ins[b] = u_b.indices[1].flip()

    # Project every site's interior blocks isometrically:
    #   C[i] <- C_L[i] U[i+1]
    #   B[i] <- U[i]^dag B_L[i]
    #   A[i] <- U[i]^dag A_L[i] U[i+1]
    # No singular values are inverted, and the compressed `A` stays contractive.
    c_new: List[Optional[Tensor]] = []
    a_new: List[Optional[Tensor]] = []
    b_new: List[Optional[Tensor]] = []

    for i in range(N):
        j = (i + 1) % N
        u_i = proj[i]
        u_j = proj[j]

        # Left projector `u_l = U[i]^dag` has axes `(old_int_i_OUT, new_int_i_IN)`
        # to contract against axis 0 (`'_wl_'`).
        u_l = None
        if u_i is not None:
            u_l = u_i.conj()
            u_l.retag([0, 1], ['_wl_', '_new_l_'])

        # Right projector `u_r = U[j]` has axes `(old_int_j_IN, new_int_j_OUT)`
        # to contract against axis 1 (`'_wr_'`).
        u_r = None
        if u_j is not None:
            u_r = u_j.clone()
            u_r.retag([0, 1], ['_wr_', '_new_r_'])

        # Project `C[i](o: start, p: old_int_j, r, s) * u_r(p, q: new_int_j)`.
        if c_blocks[i] is not None and u_r is not None:
            c_i = einsum('oprs,pq->oqrs', c_blocks[i], u_r)
            c_i.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))
            c_new.append(c_i)
        else:
            c_new.append(None)

        # Project `u_l(p: old_int_i, o: new_int_i) * B[i](p, q: finish, r, s)`.
        if b_blocks[i] is not None and u_l is not None:
            b_i = einsum('po,pqrs->oqrs', u_l, b_blocks[i])
            b_i.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))
            b_new.append(b_i)
        else:
            b_new.append(None)

        # Project `A[i]` from the right first and from the left second, keeping
        # each contraction binary over `(o, p, q)`.
        if a_blocks[i] is not None and u_l is not None and u_r is not None:
            tmp = einsum('oprs,pq->oqrs', a_blocks[i], u_r)
            a_i = einsum('po,pqrs->oqrs', u_l, tmp)
            a_i.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))
            a_new.append(a_i)
        else:
            a_new.append(None)

    return new_int_ins, c_new, a_new, b_new


def _pack_upper_triangular(
    i4: Tensor,
    c_i: Optional[Tensor],
    a_i: Optional[Tensor],
    b_i: Optional[Tensor],
    d_i: Tensor,
    int_in: Optional[Index],
    int_out: Optional[Index],
    itags: Tuple[str, ...],
    dtype: torch.dtype,
    is_abelian: bool,
) -> Tensor:
    """Pack `(I4, C, D; 0, A, B; 0, 0, I4)` back into a single site tensor.

    When `int_in` or `int_out` is `None`, the corresponding interior row or
    column is omitted so the site packs down to a 2x2, 2x3, or 3x2 block.
    """
    triv_in, triv_out = i4.indices[0], i4.indices[1]
    bra, ket = i4.indices[2], i4.indices[3]

    # Row 0 (start channel): `[I4, C[i], D[i]]`. When the right interior bond
    # collapsed (`int_out is None`), the middle column is omitted cleanly.
    row0_blks = [i4]
    if int_out is not None:
        row0_blks.append(c_i)
    row0_blks.append(d_i)

    row0 = reduce(lambda x, y: oplus(x, y, axes=1), row0_blks)
    rows = [row0]

    # Row 1 (interior channels): `[0, A[i], B[i]]`. Omitted altogether when the
    # left interior bond collapsed (`int_in is None`), shrinking the site to a
    # 2-row block tensor.
    if int_in is not None:
        row1_blks = [
            _empty_zero([int_in, triv_out, bra, ket], _IMPO_TMP_ITAGS, dtype, is_abelian)
        ]
        if int_out is not None:
            row1_blks.append(a_i)
        row1_blks.append(b_i)

        rows.append(reduce(lambda x, y: oplus(x, y, axes=1), row1_blks))

    # Row 2 (finish channel): `[0, 0, I4]`. Always present at the bottom so
    # `_FINISH` stays at vacuum offset `-1` on every bond.
    row2_blks = [
        _empty_zero([triv_in, triv_out, bra, ket], _IMPO_TMP_ITAGS, dtype, is_abelian)
    ]
    if int_out is not None:
        row2_blks.append(
            _empty_zero([triv_in, int_out, bra, ket], _IMPO_TMP_ITAGS, dtype, is_abelian)
        )
    row2_blks.append(i4)

    rows.append(reduce(lambda x, y: oplus(x, y, axes=1), row2_blks))

    # Stack the assembled rows vertically along axis 0 and restore the site's
    # original `(W_left, W_right, s_i, s_i)` itags.
    w_i = reduce(lambda x, y: oplus(x, y, axes=0), rows)
    w_i.retag([0, 1, 2, 3], list(itags))

    return w_i


class iMPO(iNetwork):  # noqa: N801 — physics convention
    """Infinite matrix product operator.

    Each site tensor has axes `(left_bond, right_bond, phys_in, phys_out)`
    where `phys_in` (ket, axis 2) and `phys_out` (bra, axis 3) both carry
    itag `s{i:02d}` at site *i*, differentiated by opposite directions.

    A Hamiltonian iMPO built by `build_ihamiltonian` additionally carries
    the upper-triangular automaton structure: offset `0` in the vacuum sector
    is the "start" channel and offset `-1` in the vacuum sector is the
    "finish" channel, both acting as the identity on the diagonal. `compact`
    compresses the interior operator channels in place while keeping both
    boundary channels intact for `boundary_vectors`, `window_mpo`, and VUMPS.
    """

    def __init__(
        self,
        tensors: List[Tensor],
        center: Optional[int] = None,
        itag_prefix: Optional[str] = None,
    ) -> None:
        """
        Parameters
        ----------
        tensors:
            Unit cell site tensors, each with exactly 4 axes
            `(left_bond, right_bond, phys_in, phys_out)`. Both physical axes
            at site *i* must carry itag `s{i:02d}` with opposite directions.
        center:
            Orthogonality center site index, or `None` if unspecified.
        itag_prefix:
            Bond itag prefix string. Defaults to `'W'` when `None`.

        Raises
        ------
        ValueError
            If any tensor has the wrong axis count, incorrect physical itags,
            physical axes with the same direction, or the unit cell does not
            tile consistently.
        """
        super().__init__(tensors, center, itag_prefix if itag_prefix is not None else 'W')

    def _validate(self) -> None:
        """Extend the cell validation with iMPO-specific axis and itag checks."""
        for i, t in enumerate(self._tensors):
            if len(t.indices) != 4:
                raise ValueError(
                    f"iMPO tensor at site {i} must have 4 axes, "
                    f"got {len(t.indices)}"
                )
            expected = f's{i:02d}'
            if t.itags[2] != expected or t.itags[3] != expected:
                raise ValueError(
                    f"iMPO tensor at site {i}: both physical axes (2, 3) must "
                    f"carry itag '{expected}', "
                    f"got ('{t.itags[2]}', '{t.itags[3]}')"
                )
            if t.indices[2].direction == t.indices[3].direction:
                raise ValueError(
                    f"iMPO tensor at site {i}: phys_in (axis 2) and phys_out "
                    f"(axis 3) must have opposite directions"
                )
        super()._validate()

    def __repr__(self) -> str:
        from alice.network.display import infinite_summary
        return infinite_summary(self)

    def compact(self, trunc: Optional[dict] = None) -> None:
        """Compress an upper-triangular Hamiltonian iMPO in place.

        Applies interior-only canonical compression (`G_b = diag(1, M_b, 1)`),
        reducing the interior operator channels while keeping the start channel
        (vacuum offset `0`), finish channel (vacuum offset `-1`), and diagonal
        identities untouched. Both VUMPS fixed-point equations and every finite
        cut `window_mpo(impo, L)` remain invariant up to the truncation
        threshold.

        Parameters
        ----------
        trunc:
            Truncation options forwarded to the interior Hankel SVD
            (`decomp(..., mode='SVD')`). Defaults to `{'thresh': 1e-14}` when
            `None`, raised to about `5e-6` in single precision, where `1e-14`
            would keep every channel. Pass `{'thresh': 0}` (without `'nkeep'`) to skip
            truncation. Note that `'nkeep'` caps the interior bond dimension,
            so the resulting total bond dimension is at most `nkeep + 2`.

        Raises
        ------
        ValueError
            If the iMPO does not carry the upper-triangular Hamiltonian
            automaton structure (missing start/finish channels in the vacuum
            sector, non-identity diagonal corners, or non-zero lower-triangular
            blocks).
        """
        dtype = self._tensors[0].dtype
        if trunc is None:
            trunc = {'thresh': _scale_tol(_IMPO_TRUNC_THRESH, dtype)}

        # Exact zero threshold (with no `nkeep` cap) disables truncation.
        if _is_no_trunc(trunc):
            return

        N = self.N
        is_abelian = self._tensors[0].intw is None

        # Build per-site physical identities with trivial vacuum bond indices,
        # along with `sqrt(d)` weights for the normalized operator inner product.
        i4_list: List[Tensor] = []
        sqrt_d: List[float] = []
        for i in range(N):
            spc_i = self._tensors[i].indices[2]
            sqrt_d.append(math.sqrt(spc_i.num_states))

            i4 = identity(spc_i).to(device=self._tensors[i].device, dtype=dtype)
            i4.insert_index(0, direction=Direction.IN, itag='_wl_')
            i4.insert_index(1, direction=Direction.OUT, itag='_wr_')
            i4.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))
            i4_list.append(i4)

        triv_in = i4_list[0].indices[0]

        # Stage 1: Validate upper-triangular automaton form and unpack blocks.
        int_ins, c_blocks, a_blocks, b_blocks, d_blocks = _extract_automaton_blocks(
            self._tensors, i4_list, triv_in, dtype, is_abelian,
        )
        if all(idx is None for idx in int_ins):
            return

        # Stage 2: Left-canonicalize `(C, A)` under the normalized metric.
        _left_canonicalize_interior(
            int_ins, c_blocks, a_blocks, b_blocks, sqrt_d, triv_in, dtype, is_abelian,
        )

        # Stage 3: Solve the right Gram Lyapunov equation in square-root form.
        r_gram = _right_gram_factors(int_ins, a_blocks, b_blocks, sqrt_d, dtype)

        # Stage 4: Truncate via scale-invariant Hankel SVD and project isometrically.
        new_int_ins, c_new, a_new, b_new = _project_interior(
            c_blocks, a_blocks, b_blocks, r_gram, trunc,
        )

        # Stage 5: Repack the compressed interior blocks with original itags.
        new_tensors: List[Tensor] = []
        for i in range(N):
            j = (i + 1) % N
            int_out = new_int_ins[j].flip() if new_int_ins[j] is not None else None
            w_i = _pack_upper_triangular(
                i4_list[i], c_new[i], a_new[i], b_new[i], d_blocks[i],
                new_int_ins[i], int_out, self._tensors[i].itags, dtype, is_abelian,
            )
            new_tensors.append(w_i)

        self._tensors = new_tensors
        self._validate()
