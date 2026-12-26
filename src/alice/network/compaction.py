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


"""Interior-preserving compression of Hamiltonian iMPOs.

A Hamiltonian iMPO is an upper-triangular automaton,

    W[i] = [[I, C[i], D[i]],
            [0, A[i], B[i]],
            [0, 0,    I   ]],

whose first and last channels the environment solver relies on. The gauge
transformations used here therefore act on the interior only,
`G_b = diag(1, M_b, 1)`, and leave both boundary channels untouched. The
compression runs in five stages:

1. validate the automaton form and unpack the blocks `(C, A, B, D)`,
2. left-canonicalize `(C, A)` with QR sweeps around the cell,
3. solve for the right Gram matrices of the interior in square-root form,
4. truncate with an SVD of the Gram factors, whose singular values are the
   Hankel singular values of the bond,
5. pack the blocks back into site tensors.

`compact_automaton` runs all five and is the implementation of
`iMPO.compact`.
"""

from __future__ import annotations

import logging
import math
from functools import reduce
from typing import List, Optional, Tuple

import torch
from nicole import Direction, Index, Sector, Tensor, decomp, einsum, identity, oplus

from .infinite import _GAUGE_ITAG, _qr_positive

logger = logging.getLogger(__name__)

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


def compact_automaton(tensors: List[Tensor], trunc: Optional[dict] = None) -> List[Tensor]:
    """Compress the interior channels of an upper-triangular unit cell.

    Parameters
    ----------
    tensors:
        Site tensors of a Hamiltonian iMPO. They are not modified.
    trunc:
        Truncation options, as described in `iMPO.compact`.

    Returns
    -------
    List[Tensor]
        Compressed site tensors with the original itags, or `tensors` itself
        when there is nothing to compress.

    Raises
    ------
    ValueError
        If the tensors do not carry the upper-triangular Hamiltonian
        automaton structure.
    """
    dtype = tensors[0].dtype
    if trunc is None:
        trunc = {'thresh': _scale_tol(_IMPO_TRUNC_THRESH, dtype)}

    # Exact zero threshold (with no `nkeep` cap) disables truncation.
    if _is_no_trunc(trunc):
        return tensors

    N = len(tensors)
    is_abelian = tensors[0].intw is None

    # Build per-site physical identities with trivial vacuum bond indices,
    # along with `sqrt(d)` weights for the normalized operator inner product.
    i4_list: List[Tensor] = []
    sqrt_d: List[float] = []
    for i in range(N):
        spc_i = tensors[i].indices[2]
        sqrt_d.append(math.sqrt(spc_i.num_states))

        i4 = identity(spc_i).to(device=tensors[i].device, dtype=dtype)
        i4.insert_index(0, direction=Direction.IN, itag='_wl_')
        i4.insert_index(1, direction=Direction.OUT, itag='_wr_')
        i4.retag([0, 1, 2, 3], list(_IMPO_TMP_ITAGS))
        i4_list.append(i4)

    triv_in = i4_list[0].indices[0]

    # Stage 1: Validate upper-triangular automaton form and unpack blocks.
    int_ins, c_blocks, a_blocks, b_blocks, d_blocks = _extract_automaton_blocks(
        tensors, i4_list, triv_in, dtype, is_abelian,
    )
    if all(idx is None for idx in int_ins):
        return tensors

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
            new_int_ins[i], int_out, tensors[i].itags, dtype, is_abelian,
        )
        new_tensors.append(w_i)
    return new_tensors
