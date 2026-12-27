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


"""CBE complement isometry for 1-site-plus ('1sp') XTRG.

Implements the controlled bond expansion (CBE) step used by the 1s+ scheme
of Zhang & von Delft, arXiv:2510.25022 (Section III), adapted from Alice's
DMRG `'1sp'` scheme to XTRG's linear (non-eigenvalue) least-squares fitting
problem `C ≈ A · B`.

Unlike DMRG's `_cheap_factors` (a single joint SVD of the 2-site ket
`M_i ⊗ M_i1`), the cheap step here (Eq. 13 of the paper) is two *independent*
single-tensor SVDs: one factor-MPO tensor per connector bond (`A_j` for the
A-chain, `B_j` for the B-chain), each compressing only its own bond. This
never forms any object of size O(D²) — the key cost saving over a direct
2-site join.

Both ends project with an isometry, `C C†` being a projector only for one. The
neighbor side is one already; the center side is not, carrying the singular
values, so a 1-site split supplies an orthonormal basis of the space it spans.

Index convention (shared with `environ.py`, `scheme_1s.py`, `scheme_2s.py`):

- `a, b, c, d` — virtual bond indices of the compressed MPO C.
- `p, q`       — reduced (or exact) connector bonds of the A- and B-chains.
- `r, s`       — physical indices of site i (phys_in r, phys_out s).
- `u, v`       — physical indices of site j (phys_in u, phys_out v).

Tensor shapes used in this module:

- `left_half  [c, p, q, r, s]` — (C_left, A_connector, B_connector, phys_in, phys_out)
- `right_half [d, p, q, u, v]` — (C_right, A_connector, B_connector, phys_in, phys_out)
- `N_L        [c, k, r, s]`    — complement vectors for C_i's right bond.
- `N_R        [k, d, u, v]`    — complement vectors for C_j's left bond.
"""

from __future__ import annotations

from typing import Optional, Tuple

from nicole import Tensor, contract, decomp, einsum, oplus

from .environ import step_left_env, step_right_env
from .scheme_1s import local_update_1s
from .scheme_2s import left_partial, right_partial


# Itags assigned to the cheaply reduced A- and B-chain connector bonds.
_BOND_ITAG_A: str = '_cbe_bond_a_'
_BOND_ITAG_B: str = '_cbe_bond_b_'

# Itag assigned to the internal bond of the center tensor's own split, kept
# distinct from the connector itags so that a projection can carry both at once.
_CENTER_ITAG: str = '_cbe_center_'

# Itag assigned to the complement bond produced by the SVD of Θ'_disc.
_COMPLEMENT_ITAG: str = '_cbe_comp_'

# Relative size below which a complement direction counts as cancellation noise.
# Measured against `‖left_half‖ · ‖right_half‖` (the scale of the terms whose
# subtraction forms Θ'_disc), so the cutoff is invariant under rescaling of the
# operands and drops null-space noise on saturated or already-exact bonds.
_CBE_TOL: float = 1e-12


# ---------------------------------------------------------------------------
# Per-operand cheap bond compression (Eq. 13)
# ---------------------------------------------------------------------------

def _compress_bond(far_tensor: Tensor, axis: int, alpha: int, itag: str) -> Tensor:
    """Return the isometry compressing one connector bond of `far_tensor`.

    Performs a single-tensor truncated SVD of `far_tensor` (Eq. 13),
    treating `axis` (the connector bond shared with the near-side tensor) as
    the left partition and all other axes (own bond, physical indices) as the
    right partition. This SVD depends only on `far_tensor` itself — no
    object of size O(D²) is ever formed, which makes the compression cheap:
    cost `O(D³d²)` instead of the `O(D⁴d³)` of a direct 2-site join.

    Parameters
    ----------
    far_tensor:
        The far-side factor-MPO tensor (`A_j` or `B_j`) whose connector bond
        (shared with the near-side tensor) is compressed.
    axis:
        Axis index of the connector bond within `far_tensor`.
    alpha:
        Maximum bond dimension to keep.
    itag:
        Itag assigned to the reduced bond.

    Returns
    -------
    Tensor
        Isometry with axes `(connector_bond, reduced_bond)`.
    """
    iso, _ = decomp(far_tensor, axes=axis, mode='UR', trunc={'nkeep': alpha}, itag=itag)
    return iso


def _absorb_right(tensor: Tensor, iso: Tensor, axis: int) -> Tensor:
    """Absorb `iso` onto `tensor`'s connector `axis`, replacing it with `iso`'s reduced bond.

    Used for the near-side operand of a connector bond: the resulting
    tensor is `tensor · iso`, i.e. one half of the projector `iso · iso†`
    inserted onto the bond (Eq. 13-14). The reduced axis is placed at the
    same position `axis` occupied originally, preserving `tensor`'s usual
    `(left, right, phys_in, phys_internal)`-style axis convention.

    Parameters
    ----------
    tensor:
        Near-side factor-MPO tensor (`A_i` or `B_i`).
    iso:
        Isometry from `_compress_bond`, axes `(connector_bond, reduced_bond)`.
    axis:
        Axis index of the connector bond within `tensor`.

    Returns
    -------
    Tensor
        `tensor` with axis `axis` replaced by the reduced bond.
    """
    order = len(tensor.indices)
    perm = list(range(axis)) + [order - 1] + list(range(axis, order - 1))
    return contract(tensor, iso, axes=(axis, 0), perm=perm)


def _absorb_left(iso: Tensor, tensor: Tensor, axis: int) -> Tensor:
    """Absorb `iso.conj()` onto `tensor`'s connector `axis`.

    Companion to `_absorb_right`: contracts the conjugate isometry onto the
    far-side operand (the tensor `iso` was itself computed from), giving
    `iso† · tensor`, the other half of the projector `iso · iso†` on the
    connector bond. The reduced axis is placed at the same position `axis`
    occupied originally.

    Parameters
    ----------
    iso:
        Isometry from `_compress_bond`, axes `(connector_bond, reduced_bond)`.
    tensor:
        Far-side factor-MPO tensor (`A_j` or `B_j`) that `iso` was computed
        from.
    axis:
        Axis index of the connector bond within `tensor` (matches the
        `axis` originally passed to `_compress_bond`).

    Returns
    -------
    Tensor
        `tensor` with axis `axis` replaced by the reduced bond.
    """
    order = len(tensor.indices)
    perm = list(range(axis)) + [order - 1] + list(range(axis, order - 1))
    return contract(tensor, iso.conj(), axes=(axis, 0), perm=perm)


def _reduce_operands(
    A_near: Tensor,
    A_far: Tensor,
    B_near: Tensor,
    B_far: Tensor,
    alpha: Optional[int],
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Cheaply compress the A- and B-chain connector bonds (Eq. 13-14).

    Independently SVDs the far-side tensor of each factor MPO (`A_far`'s own
    axis 0, `B_far`'s own axis 0) and absorbs the resulting isometry (and
    its conjugate) onto both sides of that bond via `_absorb_right` /
    `_absorb_left`. Each SVD is `O(D³d²)` and depends on only one operand;
    no `O(D²)`-scale object is ever formed. `alpha=None` skips compression
    entirely and returns the operands unchanged (falls back to the exact,
    full-bond-dimension halves).

    Parameters
    ----------
    A_near:
        Factor MPO A at the near site, own right bond (axis 1) is the
        connector.
    A_far:
        Factor MPO A at the far site, own left bond (axis 0) is the
        connector.
    B_near:
        Factor MPO B at the near site, own right bond (axis 1) is the
        connector.
    B_far:
        Factor MPO B at the far site, own left bond (axis 0) is the
        connector.
    alpha:
        Maximum reduced bond dimension. `None` returns the operands as-is.

    Returns
    -------
    Tensor
        `A_near_reduced`.
    Tensor
        `A_far_reduced`.
    Tensor
        `B_near_reduced`.
    Tensor
        `B_far_reduced`.
    """
    if alpha is None:
        return A_near, A_far, B_near, B_far

    iso_a = _compress_bond(A_far, axis=0, alpha=alpha, itag=_BOND_ITAG_A)
    iso_b = _compress_bond(B_far, axis=0, alpha=alpha, itag=_BOND_ITAG_B)

    A_near_reduced = _absorb_right(A_near, iso_a, axis=1)
    A_far_reduced = _absorb_left(iso_a, A_far, axis=0)
    B_near_reduced = _absorb_right(B_near, iso_b, axis=1)
    B_far_reduced = _absorb_left(iso_b, B_far, axis=0)

    return A_near_reduced, A_far_reduced, B_near_reduced, B_far_reduced


# ---------------------------------------------------------------------------
# Orthonormal basis of the center tensor's kept space
# ---------------------------------------------------------------------------

def _center_isometry_forward(C_i: Tensor) -> Tensor:
    """Orthonormalize the center tensor's column space for a forward sweep.

    Returns the isometric factor of a 1-site split of the center tensor, which
    spans exactly what the center tensor spans over its `(left, phys_in,
    phys_out)` axes — the kept space the left end of the bond has to project
    out. The bond tensor the split also produces is discarded; it is the
    non-orthonormal part that makes the center tensor itself unusable here.

    Parameters
    ----------
    C_i:
        Center tensor, axes `(left, right, phys_in, phys_out)`.

    Returns
    -------
    Tensor
        Left-isometric tensor, axes `(left, internal, phys_in, phys_out)`.
    """
    # cols = own right bond only → LV gives the isometry with axes
    # (internal, left, phys_in, phys_out); restore the MPO axis order.
    _C, A = decomp(C_i, axes=1, flow='<<', mode='LV')
    A.permute([1, 0, 2, 3], in_place=True)
    A.retag(1, _CENTER_ITAG)
    return A


def _center_isometry_backward(C_i: Tensor) -> Tensor:
    """Orthonormalize the center tensor's row space for a backward sweep.

    Mirror of `_center_isometry_forward`, over the `(right, phys_in, phys_out)`
    axes.

    Parameters
    ----------
    C_i:
        Center tensor, axes `(left, right, phys_in, phys_out)`.

    Returns
    -------
    Tensor
        Right-isometric tensor, axes `(internal, right, phys_in, phys_out)`.
    """
    # rows = own left bond only → LV gives the isometry with axes
    # (internal, right, phys_in, phys_out), already in MPO axis order.
    _C, B = decomp(C_i, axes=0, flow='<<', mode='LV')
    B.retag(0, _CENTER_ITAG)
    return B


# ---------------------------------------------------------------------------
# Kept-subspace projection (Eq. 12)
# ---------------------------------------------------------------------------

def _project_complement_left(left_half: Tensor, A: Tensor) -> Tensor:
    """Project `left_half` onto the complement of the kept left subspace.

    `A` is left-isometric — `A† A = I` on its right bond — so the projector
    onto its `(left, phys_in, phys_out)` column space is `P_L = A A†`. The
    discarded part is `(I − P_L) left_half`.

    Parameters
    ----------
    left_half:
        Tensor with axes `(c, p, q, r, s)` = (C_left, A_connector,
        B_connector, phys_in, phys_out).
    A:
        Left-isometric tensor spanning the kept space, axes `(c, d, r, s)` =
        (left, internal, phys_in, phys_out).

    Returns
    -------
    Tensor
        Discarded component of `left_half`, same axes as `left_half`.
    """
    # proj[c,p,q,r,s] = Σ_{x,z,w,d} left_half[x,p,q,z,w] · A*[x,d,z,w] · A[c,d,r,s]
    proj = einsum('xpqzw,xdzw,cdrs->cpqrs', left_half, A.conj(), A)
    return left_half - proj


def _project_complement_right(right_half: Tensor, B: Tensor) -> Tensor:
    """Project `right_half` onto the complement of the kept right subspace.

    `B` is right-isometric — `B B† = I` on its left bond — so the projector
    onto its `(right, phys_in, phys_out)` row space is `P_R = B† B`. The
    discarded part is `(I − P_R) right_half`.

    Parameters
    ----------
    right_half:
        Tensor with axes `(d, p, q, u, v)` = (C_right, A_connector,
        B_connector, phys_in, phys_out).
    B:
        Right-isometric tensor spanning the kept space, axes `(e, d, u, v)` =
        (internal, right, phys_in, phys_out).

    Returns
    -------
    Tensor
        Discarded component of `right_half`, same axes as `right_half`.
    """
    # proj[d,p,q,u,v] = Σ_{x,y,z,w} right_half[x,p,q,y,z] · B*[w,x,y,z] · B[w,d,u,v]
    proj = einsum('xpqyz,wxyz,wduv->dpquv', right_half, B.conj(), B)
    return right_half - proj


# ---------------------------------------------------------------------------
# Complement direction extraction (Eq. 14-15)
# ---------------------------------------------------------------------------

def _join_disc(left_disc: Tensor, right_disc: Tensor) -> Tensor:
    """Join the discarded halves into the doubly-discarded bond tensor Θ'_disc.

    Contracts over the small `(p, q)` connector indices — cheap,
    `O(D²·alpha_a·alpha_b·d⁴)`, subdominant to the exact fill-in step.

    Parameters
    ----------
    left_disc:
        Discarded left half, axes `(c, p, q, r, s)`.
    right_disc:
        Discarded right half, axes `(d, p, q, u, v)`.

    Returns
    -------
    Tensor
        Θ'_disc with axes `(c, d, r, s, u, v)`.
    """
    return einsum('cpqrs,dpquv->cdrsuv', left_disc, right_disc)


def _noise_floor(left_half: Tensor, right_half: Tensor) -> float:
    """Absolute cutoff below which Θ'_disc entries are cancellation noise.

    Θ'_disc comes from subtracting kept-space projections of `left_half` and
    `right_half`, so `‖left_half‖ · ‖right_half‖` sets the scale at which
    roundoff enters. Both that product and Θ'_disc scale identically under
    operand rescaling, keeping the cutoff scale-invariant.

    Parameters
    ----------
    left_half:
        Unprojected left half-contraction.
    right_half:
        Unprojected right half-contraction.

    Returns
    -------
    float
        Absolute threshold on `‖Θ'_disc‖` and its singular values.
    """
    return _CBE_TOL * left_half.norm() * right_half.norm()


def _new_direction_right(
    left_disc: Tensor,
    right_disc: Tensor,
    k_expand: int,
    floor: float = 0.0,
) -> Optional[Tensor]:
    """Extract right-isometric complement vectors for the neighbor (forward sweep).

    Joins the discarded halves into Θ'_disc, then performs a truncated SVD
    keeping only the right-isometric factor `Vh` as `N_R` — the new left-bond
    directions for the far-side compressed-MPO tensor `C_j`. Leaving the
    singular values out keeps `N_R` unit-norm and scale-invariant, so
    `oplus(C_j, N_R)` remains right-isometric for `local_update_1s` and the
    subsequent canonical split.

    Parameters
    ----------
    left_disc:
        Discarded left half, axes `(c, p, q, r, s)`.
    right_disc:
        Discarded right half, axes `(d, p, q, u, v)`.
    k_expand:
        Maximum number of complement directions to keep.
    floor:
        Absolute singular-value cutoff from `_noise_floor`. Directions at or
        below `floor` are dropped; returns `None` when none survive.

    Returns
    -------
    Optional[Tensor]
        Right-isometric `N_R` with axes `(k, d, u, v)`, or `None` when Θ'_disc
        has no signal above `floor`.
    """
    theta_disc = _join_disc(left_disc, right_disc)
    if not theta_disc.data or (floor > 0.0 and theta_disc.norm() <= floor):
        return None

    trunc: dict = {'nkeep': k_expand}
    if floor > 0.0:
        trunc['thresh'] = floor

    # mode='LV' puts singular values in the discarded left factor L = U·S and
    # returns the right-isometric Vh as the second factor.
    _, N_R = decomp(
        theta_disc, axes=[0, 2, 3], mode='LV', trunc=trunc,
        itag=_COMPLEMENT_ITAG, flow='<<',
    )
    if N_R.indices[0].dim == 0:
        return None
    return N_R


def _new_direction_left(
    left_disc: Tensor,
    right_disc: Tensor,
    k_expand: int,
    floor: float = 0.0,
) -> Optional[Tensor]:
    """Extract left-isometric complement vectors for the neighbor (backward sweep).

    Mirror of `_new_direction_right`: joins the discarded halves into Θ'_disc,
    then performs a truncated SVD keeping only the left-isometric factor `U`
    as `N_L` — the new right-bond directions for the far-side compressed-MPO
    tensor `C_im1` (site i-1 in a backward sweep).

    Parameters
    ----------
    left_disc:
        Discarded left half, axes `(c, p, q, r, s)`.
    right_disc:
        Discarded right half, axes `(d, p, q, u, v)`.
    k_expand:
        Maximum number of complement directions to keep.
    floor:
        Absolute singular-value cutoff from `_noise_floor`. Directions at or
        below `floor` are dropped; returns `None` when none survive.

    Returns
    -------
    Optional[Tensor]
        Left-isometric `N_L` with axes `(c, k, r, s)`, or `None` when Θ'_disc
        has no signal above `floor`.
    """
    theta_disc = _join_disc(left_disc, right_disc)
    if not theta_disc.data or (floor > 0.0 and theta_disc.norm() <= floor):
        return None

    trunc: dict = {'nkeep': k_expand}
    if floor > 0.0:
        trunc['thresh'] = floor

    # mode='UR' returns the left-isometric U as the first factor and puts
    # singular values in the discarded right factor R = S·Vh.
    N_L, _ = decomp(
        theta_disc, axes=[0, 2, 3], mode='UR', trunc=trunc,
        itag=_COMPLEMENT_ITAG, flow='>>',
    )
    # N_L unmerged axes: (c, r, s, k); permute to (c, k, r, s).
    N_L.permute([0, 3, 1, 2], in_place=True)
    if N_L.indices[1].dim == 0:
        return None
    return N_L


# ---------------------------------------------------------------------------
# Neighbor re-orthogonalization
# ---------------------------------------------------------------------------

def _regauge_right(C_exp: Tensor, itag: str) -> Tensor:
    """Restore exact right-isometry on a neighbor just expanded by `oplus`.

    When `‖Θ'_disc‖` is much smaller than `‖left_half‖ · ‖right_half‖`,
    contraction roundoff leaks a small kept-space component into `N_R`. A
    1-site split of the stacked tensor drops the non-orthonormal bond factor
    and recovers machine-precision isometry over the same row space.

    Parameters
    ----------
    C_exp:
        Stacked neighbor from `oplus`, axes `(left_exp, right, phys_in, phys_out)`.
    itag:
        Bond itag to keep on axis 0.

    Returns
    -------
    Tensor
        Right-isometric tensor spanning the same space, same axis layout.
    """
    _C, B = decomp(C_exp, axes=0, flow='<<', mode='LV')
    B.retag(0, itag)
    return B


def _regauge_left(C_exp: Tensor, itag: str) -> Tensor:
    """Restore exact left-isometry on a neighbor just expanded by `oplus`.

    Mirror of `_regauge_right`, over the `(left, phys_in, phys_out)` axes.

    Parameters
    ----------
    C_exp:
        Stacked neighbor from `oplus`, axes `(left, right_exp, phys_in, phys_out)`.
    itag:
        Bond itag to keep on axis 1.

    Returns
    -------
    Tensor
        Left-isometric tensor spanning the same space, same axis layout.
    """
    _C, A = decomp(C_exp, axes=1, flow='<<', mode='LV')
    A.permute([1, 0, 2, 3], in_place=True)
    A.retag(1, itag)
    return A


# ---------------------------------------------------------------------------
# Public expansion functions
# ---------------------------------------------------------------------------

def expand_forward(
    A_i: Tensor,
    B_i: Tensor,
    C_i: Tensor,
    A_j: Tensor,
    B_j: Tensor,
    C_j: Tensor,
    E_left_i: Tensor,
    E_right_j: Tensor,
    k_expand: int,
    alpha: Optional[int],
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute the CBE complement and expand bond (i, i+1) for a forward sweep.

    The orthogonality center sits at site i. The procedure is:

    1. Cheap per-operand bond compression of `A_j`, `B_j` (Eq. 13).
    2. Factored half-contractions: `left_half` from `E_left_i` and the
       (compressed) `A_i`, `B_i`; `right_half` from `E_right_j` and the
       (compressed) `A_j`, `B_j`.
    3. Discarded-space projection of each half, against `C_j` itself and
       against an orthonormal basis of what `C_i` spans (Eq. 12).
    4. Truncated SVD of the joined discarded halves → right-isometric `N_R`,
       the new left-bond directions for `C_j` (Eq. 14). If no direction clears
       the cancellation-noise floor, the bond stays unexpanded.
    5. Expansion of `C_j` via `oplus`, re-orthogonalized to an exact right
       isometry.
    6. Exact environment step on the expanded `C_j` and direct 1-site fill-in
       at site i using the *uncompressed* `A_j`, `B_j` (Eq. 15/16).

    Parameters
    ----------
    A_i:
        Factor MPO A at site i, axes `(left, right, phys_in, phys_internal)`.
    B_i:
        Factor MPO B at site i, axes `(left, right, phys_internal_in, phys_out)`.
    C_i:
        Compressed MPO C at site i, axes `(left, right, phys_in, phys_out)`.
    A_j:
        Factor MPO A at site j=i+1, same axis convention as `A_i`.
    B_j:
        Factor MPO B at site j=i+1, same axis convention as `B_i`.
    C_j:
        Compressed MPO C at site j=i+1, same axis convention as `C_i`.
    E_left_i:
        Left environment at site i, axes `(C_left, A_left, B_left)`.
    E_right_j:
        Right environment at site j, axes `(C_right, A_right, B_right)`.
    k_expand:
        Maximum number of complement vectors to add to the bond.
    alpha:
        Truncated connector-bond dimension for the cheap compression
        (Eq. 13). `None` skips compression (uses the exact operands).

    Returns
    -------
    Tensor
        `C_i_exp` — new `C_i`, axes `(left, right, phys_in, phys_out)`.
    Tensor
        `C_j_exp` — expanded `C_j`, axes `(left_exp, right, phys_in, phys_out)`.
    Tensor
        `E_right_i_exp` — expanded right environment at site i, axes
        `(C_right_exp, A_right, B_right)`.
    """
    A_i_reduced, A_j_reduced, B_i_reduced, B_j_reduced = _reduce_operands(
        A_i, A_j, B_i, B_j, alpha,
    )

    left_half = left_partial(E_left_i, A_i_reduced, B_i_reduced)
    right_half = right_partial(E_right_j, A_j_reduced, B_j_reduced)

    # C_j is right-isometric and projects with itself; C_i is the center and has
    # to be orthonormalized first, `C C†` being a projector only for an isometry.
    left_disc = _project_complement_left(left_half, _center_isometry_forward(C_i))
    right_disc = _project_complement_right(right_half, C_j)

    floor = _noise_floor(left_half, right_half)
    N_R = _new_direction_right(left_disc, right_disc, k_expand, floor)

    # No genuine complement direction above roundoff: skip expansion and run a
    # plain 1-site update on the existing bond.
    if N_R is None:
        E_right_i = step_right_env(E_right_j, A_j, B_j, C_j)
        return local_update_1s(E_left_i, A_i, B_i, E_right_i), C_j, E_right_i

    # Expand and re-orthogonalize C_j, then build the exact expanded environment
    # in one step and fill in C_i using the uncompressed operands.
    C_j_exp = _regauge_right(oplus(C_j, N_R, axes=[0]), C_j.itags[0])
    E_right_i_exp = step_right_env(E_right_j, A_j, B_j, C_j_exp)
    C_i_exp = local_update_1s(E_left_i, A_i, B_i, E_right_i_exp)

    return C_i_exp, C_j_exp, E_right_i_exp


def expand_backward(
    A_i: Tensor,
    B_i: Tensor,
    C_i: Tensor,
    A_im1: Tensor,
    B_im1: Tensor,
    C_im1: Tensor,
    E_left_im1: Tensor,
    E_right_i: Tensor,
    k_expand: int,
    alpha: Optional[int],
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute the CBE complement and expand bond (i-1, i) for a backward sweep.

    Mirror of `expand_forward` for backward sweeps. The orthogonality
    center sits at site i; the exact fill-in happens at site i, and site
    i-1 is only expanded (it will be finalized in a later sweep step). The
    procedure is:

    1. Cheap per-operand bond compression of `A_im1`, `B_im1` (Eq. 13).
    2. Factored half-contractions: `left_half` from `E_left_im1` and the
       (compressed) `A_im1`, `B_im1`; `right_half` from `E_right_i` and the
       (compressed) `A_i`, `B_i`.
    3. Discarded-space projection against `C_im1` itself and against an
       orthonormal basis of what `C_i` spans (Eq. 12).
    4. Truncated SVD of the joined discarded halves → left-isometric `N_L`,
       the new right-bond directions for `C_im1` (Eq. 14). If no direction
       clears the cancellation-noise floor, the bond stays unexpanded.
    5. Expansion of `C_im1` via `oplus`, re-orthogonalized to an exact left
       isometry.
    6. Exact environment step on the expanded `C_im1` and direct 1-site
       fill-in at site i using the *uncompressed* `A_im1`, `B_im1` (Eq. 15/16).

    Parameters
    ----------
    A_i:
        Factor MPO A at site i, axes `(left, right, phys_in, phys_internal)`.
    B_i:
        Factor MPO B at site i, axes `(left, right, phys_internal_in, phys_out)`.
    C_i:
        Compressed MPO C at site i, axes `(left, right, phys_in, phys_out)`.
    A_im1:
        Factor MPO A at site i-1, same axis convention as `A_i`.
    B_im1:
        Factor MPO B at site i-1, same axis convention as `B_i`.
    C_im1:
        Compressed MPO C at site i-1, same axis convention as `C_i`.
    E_left_im1:
        Left environment at site i-1, axes `(C_left, A_left, B_left)`.
    E_right_i:
        Right environment at site i, axes `(C_right, A_right, B_right)`.
    k_expand:
        Maximum number of complement vectors to add to the bond.
    alpha:
        Truncated connector-bond dimension for the cheap compression
        (Eq. 13). `None` skips compression (uses the exact operands).

    Returns
    -------
    Tensor
        `C_i_exp` — new `C_i`, axes `(left, right, phys_in, phys_out)`.
    Tensor
        `C_im1_exp` — expanded `C_im1`, axes `(left, right_exp, phys_in, phys_out)`.
    Tensor
        `E_left_i_exp` — expanded left environment at site i, axes
        `(C_left_exp, A_left, B_left)`.
    """
    A_im1_reduced, A_i_reduced, B_im1_reduced, B_i_reduced = _reduce_operands(
        A_im1, A_i, B_im1, B_i, alpha,
    )

    left_half = left_partial(E_left_im1, A_im1_reduced, B_im1_reduced)
    right_half = right_partial(E_right_i, A_i_reduced, B_i_reduced)

    # C_im1 is left-isometric and projects with itself; C_i is the center and
    # has to be orthonormalized first.
    left_disc = _project_complement_left(left_half, C_im1)
    right_disc = _project_complement_right(right_half, _center_isometry_backward(C_i))

    floor = _noise_floor(left_half, right_half)
    N_L = _new_direction_left(left_disc, right_disc, k_expand, floor)

    # No genuine complement direction above roundoff: skip expansion and run a
    # plain 1-site update on the existing bond.
    if N_L is None:
        E_left_i = step_left_env(E_left_im1, A_im1, B_im1, C_im1)
        return local_update_1s(E_left_i, A_i, B_i, E_right_i), C_im1, E_left_i

    # Expand and re-orthogonalize C_im1, then build the exact expanded
    # environment in one step and fill in C_i using the uncompressed operands.
    C_im1_exp = _regauge_left(oplus(C_im1, N_L, axes=[1]), C_im1.itags[1])
    E_left_i_exp = step_left_env(E_left_im1, A_im1, B_im1, C_im1_exp)
    C_i_exp = local_update_1s(E_left_i_exp, A_i, B_i, E_right_i)

    return C_i_exp, C_im1_exp, E_left_i_exp
