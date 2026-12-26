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


"""Infinite AutoMPO: automaton-based Hamiltonian iMPO construction.

Why this is not `build_hamiltonian`
-----------------------------------

The finite builder accumulates one term at a time with `oplus` on the outer
axes and then squeezes the result with `MPO.compact()`. Both steps lean on
the chain having a trivial dimension-1 bond at each end, and neither assumption
survives on an infinite chain:

- The left and right bonds of the unit cell are the *same* bond, and the
  Hamiltonian is recovered not from trivial boundaries but from a unique
  "start" channel and a unique "finish" channel of an upper-triangular

      W = [[I, C, D],
           [0, A, B],
           [0, 0, I]].

  A plain `oplus` of two such operators duplicates both channels. That is not
  a harmless redundancy: the start channel propagates "no term has begun yet"
  down the chain, and a second copy of it generates a whole extra family of
  spurious terms.
- `MPO.compact()` is an open-boundary two-sweep canonicalization. A unit cell
  has no open end for it to start from, and mixing start/finish with interior
  channels would scramble the upper-triangular structure that the VUMPS
  environment solver depends on.

So the unit cell is assembled directly as a finite-state automaton and then
compressed via `iMPO.compact()`, which restricts gauge transformations to the
interior block `diag(1, M_b, 1)` so both boundary channels stay intact.

The automaton
-------------

Read a Hamiltonian term as a walk that enters at the start channel, fires the
leading operator, carries an operator string across the intervening bonds, and
exits through the finish channel at the terminal operator. The bond index at
position `b` of the unit cell is therefore

    start (+) [live interior channels] (+) finish

and the entries of `W[i]` are exactly the transitions of that walk:

- A two-site interaction `k` with leading site `l_k` and span `d_k = t_k - l_k`
  contributes the channels `('2s', k, 1) … ('2s', k, d_k)`, where channel
  `('2s', k, j)` sits at bond `(l_k + j) % N`.
- A multi-site `InteractionNSite` anchored at `min(sites) in [0, N)` walks
  through its contiguous window `tnsrs[0 … n_win - 1]`. When truncation is
  enabled, identical prefixes share trie nodes before sparse assembly; when
  truncation is disabled (`thresh == 0`), each term keeps its own linear
  channel chain.

Because the step depth is part of the channel identity, an interaction
reaching beyond the unit cell simply places several channels on the same bond,
so the range is not restricted by `N`.

Both the start and the finish channel carry the vacuum charge, and they are
laid down first and last in the concatenation. Within the vacuum charge sector
of any bond index, start is therefore at offset `0` and finish at offset `-1`;
`boundary_vectors` and `iMPO.compact` rely on that convention.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Union

import torch
from nicole import Direction, Index, Sector, Tensor, einsum, identity, oplus

from .compaction import _empty_zero, _is_no_trunc
from .infinite import iMPO
from .interaction import (
    Interaction,
    Interaction1Site,
    Interaction2Site,
    InteractionNSite,
)
from .network import MPO

logger = logging.getLogger(__name__)

# Row/column labels for the two boundary channels of the automaton.
_START = '_start_'
_FINISH = '_finish_'

# Placeholder itags used while site blocks are assembled. The final bond and
# physical itags are applied once each site tensor is complete.
_TMP_ITAGS = ('_wl_', '_wr_', '_ws_', '_ws_')

_Label = Union[str, Tuple[str, int], Tuple[str, int, int]]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _sector_dims(idx: Index) -> dict:
    """Return `{charge: dim}` for all sectors of `idx`."""
    return {sec.charge: sec.dim for sec in idx.sectors}


def _validate_nsite_tensors(
    k: int,
    intr: InteractionNSite,
    bra: Index,
    ket: Index,
    vac_charge,
) -> None:
    """Validate shapes, directions, and bond compatibility of `intr.tnsrs`.

    Ensures every tensor in the window has the `(L_IN, R_OUT, bra, ket)` layout
    expected by the automaton, that both outer bonds are trivial dim-1 vacuum
    indices (matching the start/finish channels), and that consecutive internal
    bonds can be concatenated consistently.
    """
    bra_dims = _sector_dims(bra)
    ket_dims = _sector_dims(ket)
    n_win = len(intr.tnsrs)

    for offset, t in enumerate(intr.tnsrs):
        # Every MPO site tensor must have exactly 4 axes: (left, right, bra, ket).
        if len(t.indices) != 4:
            raise ValueError(
                f"interactions[{k}] (InteractionNSite sites={intr.sites}): "
                f"tnsrs[{offset}] must have 4 axes, got {len(t.indices)}"
            )

        # Physical indices must agree with the chain space `spc`.
        if (
            t.indices[2].direction != bra.direction
            or _sector_dims(t.indices[2]) != bra_dims
            or t.indices[3].direction != ket.direction
            or _sector_dims(t.indices[3]) != ket_dims
        ):
            raise ValueError(
                f"interactions[{k}] (InteractionNSite sites={intr.sites}): "
                f"tnsrs[{offset}] physical indices do not match spc"
            )

        # The first window tensor enters from `_START`, so its left bond must
        # be a trivial dim-1 vacuum IN index.
        if offset == 0:
            l_idx = t.indices[0]
            if (
                l_idx.direction != Direction.IN
                or l_idx.dim != 1
                or l_idx.sectors[0].charge != vac_charge
            ):
                raise ValueError(
                    f"interactions[{k}] (InteractionNSite sites={intr.sites}): "
                    "tnsrs[0] left bond must be a dim-1 vacuum IN index"
                )

        # The last window tensor exits into `_FINISH`, so its right bond must
        # be a trivial dim-1 vacuum OUT index.
        if offset == n_win - 1:
            r_idx = t.indices[1]
            if (
                r_idx.direction != Direction.OUT
                or r_idx.dim != 1
                or r_idx.sectors[0].charge != vac_charge
            ):
                raise ValueError(
                    f"interactions[{k}] (InteractionNSite sites={intr.sites}): "
                    "tnsrs[-1] right bond must be a dim-1 vacuum OUT index"
                )

        # Consecutive internal bonds must carry opposite directions `(OUT, IN)`
        # and matching sector dimensions so transitions connect cleanly.
        if offset > 0:
            prev_r = intr.tnsrs[offset - 1].indices[1]
            curr_l = t.indices[0]
            if prev_r.direction != Direction.OUT or curr_l.direction != Direction.IN:
                raise ValueError(
                    f"interactions[{k}] (InteractionNSite sites={intr.sites}): "
                    f"internal bond between tnsrs[{offset - 1}] and "
                    f"tnsrs[{offset}] must have directions (OUT, IN), "
                    f"got ({prev_r.direction}, {curr_l.direction})"
                )
            if _sector_dims(prev_r) != _sector_dims(curr_l):
                raise ValueError(
                    f"interactions[{k}] (InteractionNSite sites={intr.sites}): "
                    f"sector mismatch on internal bond between "
                    f"tnsrs[{offset - 1}] and tnsrs[{offset}]"
                )


def _split_active(
    interactions: List[Interaction],
    N: int,
    bra: Index,
    ket: Index,
    vac_charge,
) -> Tuple[List[Interaction2Site], List[Interaction1Site], List[InteractionNSite]]:
    """Separate active interactions into two-site, on-site, and N-site groups.

    Also checks everything the automaton assembly later takes for granted:
    site indices inside the unit cell, positive two-site spans, tensor slots,
    and N-site window consistency.

    Parameters
    ----------
    interactions:
        Interaction list from `build_interaction`, with tensors populated.
    N:
        Unit-cell size.
    bra:
        Physical bra `Index` shared by all sites.
    ket:
        Physical ket `Index` shared by all sites.
    vac_charge:
        Vacuum (neutral) symmetry charge.

    Returns
    -------
    tuple
        `(two_site, on_site, n_site)`, all filtered to `cpl != 0`.

    Raises
    ------
    ValueError
        If a site index falls outside the unit cell, a span is non-positive,
        a required tensor slot is `None`, or an `InteractionNSite` window is
        malformed.
    TypeError
        If an active interaction is not a supported subclass.
    """
    two_site: List[Interaction2Site] = []
    on_site: List[Interaction1Site] = []
    n_site: List[InteractionNSite] = []

    for k, intr in enumerate(interactions):
        # A zero coupling contributes nothing and may legitimately have its
        # tensor slots unset (e.g. NNN bonds with Jp = 0), so skip it before
        # validating anything.
        if intr.cpl == 0.0:
            continue

        if isinstance(intr, Interaction1Site):
            if not (0 <= intr.site < N):
                raise ValueError(
                    f"interactions[{k}] (Interaction1Site) has site={intr.site}, "
                    f"which is outside the unit cell [0, {N})"
                )
            if intr.tnsr is None:
                raise ValueError(
                    f"interactions[{k}] (Interaction1Site at site {intr.site}) "
                    f"has tnsr=None"
                )
            on_site.append(intr)

        elif isinstance(intr, Interaction2Site):
            if not (0 <= intr.leading_site < N):
                raise ValueError(
                    f"interactions[{k}] (Interaction2Site) has leading_site="
                    f"{intr.leading_site}, which is outside the unit cell "
                    f"[0, {N}). Every infinite-chain bond must be named by the "
                    f"cell site that leads it; the terminal site is the one "
                    f"allowed to run past the cell."
                )
            span = intr.terminal_site - intr.leading_site
            if span < 1:
                raise ValueError(
                    f"interactions[{k}] (Interaction2Site {intr.leading_site}"
                    f"\u2192{intr.terminal_site}) has span {span}; "
                    f"terminal_site must exceed leading_site"
                )
            if intr.leading_tnsr is None:
                raise ValueError(
                    f"interactions[{k}] (Interaction2Site leading_site="
                    f"{intr.leading_site}) has leading_tnsr=None"
                )
            if intr.terminal_tnsr is None:
                raise ValueError(
                    f"interactions[{k}] (Interaction2Site leading_site="
                    f"{intr.leading_site}) has terminal_tnsr=None"
                )
            if span > 1 and intr.intermid_tnsr is None:
                raise ValueError(
                    f"interactions[{k}] (Interaction2Site {intr.leading_site}"
                    f"\u2192{intr.terminal_site}) has intermid_tnsr=None but "
                    f"spans {span} bonds"
                )
            two_site.append(intr)

        elif isinstance(intr, InteractionNSite):
            if not intr.sites:
                raise ValueError(
                    f"interactions[{k}] (InteractionNSite) has empty sites"
                )

            # Anchor every infinite-chain window on `min(sites) in [0, N)`;
            # `max(sites)` is free to extend across any number of unit cells.
            i_min = min(intr.sites)
            i_max = max(intr.sites)
            if not (0 <= i_min < N):
                raise ValueError(
                    f"interactions[{k}] (InteractionNSite sites={intr.sites}) "
                    f"has min(sites)={i_min}, which is outside the unit cell "
                    f"[0, {N}). Every infinite-chain window must be anchored "
                    f"by min(sites) in [0, N); max(sites) may reach past the "
                    f"cell."
                )

            if intr.tnsrs is None:
                raise ValueError(
                    f"interactions[{k}] (InteractionNSite sites={intr.sites}) "
                    f"has tnsrs=None"
                )

            expected = i_max - i_min + 1
            if len(intr.tnsrs) != expected:
                raise ValueError(
                    f"interactions[{k}] (InteractionNSite sites={intr.sites}) "
                    f"has len(tnsrs)={len(intr.tnsrs)}, expected {expected} "
                    f"for window [{i_min}, {i_max}]"
                )

            _validate_nsite_tensors(k, intr, bra, ket, vac_charge)
            n_site.append(intr)

        else:
            raise TypeError(
                f"interactions[{k}] has unsupported type "
                f"'{type(intr).__name__}'; expected Interaction1Site, "
                f"Interaction2Site, or InteractionNSite"
            )

    return two_site, on_site, n_site


# ---------------------------------------------------------------------------
# Block and sparse assembly helpers
# ---------------------------------------------------------------------------

def _promote_dtype(
    base_dtype: torch.dtype,
    two_site: List[Interaction2Site],
    on_site: List[Interaction1Site],
    n_site: List[InteractionNSite],
) -> torch.dtype:
    """Promote a common block dtype across `I4`, active tensors, and couplings.

    All blocks scattered into a site tensor must share one dtype, so any
    complex coupling or complex operator tensor promotes the cell to
    `complex128`.
    """
    dtype = base_dtype

    # Any Python `complex` coupling promotes the assembled site tensors to
    # `complex128` so all scattered blocks share one dtype.
    def _absorb_cpl(cpl: complex) -> None:
        nonlocal dtype
        if isinstance(cpl, complex):
            dtype = torch.promote_types(dtype, torch.complex128)

    # Scan on-site terms.
    for intr in on_site:
        dtype = torch.promote_types(dtype, intr.tnsr.dtype)
        _absorb_cpl(intr.cpl)

    # Scan two-site leading, terminal, and optional intermediate tensors.
    for intr in two_site:
        dtype = torch.promote_types(dtype, intr.leading_tnsr.dtype)
        dtype = torch.promote_types(dtype, intr.terminal_tnsr.dtype)
        if intr.intermid_tnsr is not None:
            dtype = torch.promote_types(dtype, intr.intermid_tnsr.dtype)
        _absorb_cpl(intr.cpl)

    # Scan every tensor inside each N-site window.
    for intr in n_site:
        for t in intr.tnsrs:
            dtype = torch.promote_types(dtype, t.dtype)
        _absorb_cpl(intr.cpl)

    return dtype


def _prep(t: Tensor, dtype: torch.dtype) -> Tensor:
    """Return a clone of `t` cast to `dtype` and retagged to block itags."""
    # `Tensor.to(dtype=...)` returns a fresh cast tensor; otherwise clone so
    # callers never mutate the interaction tensors owned by the caller.
    out = t.to(dtype=dtype) if t.dtype != dtype else t.clone()
    out.retag([0, 1, 2, 3], list(_TMP_ITAGS))
    return out


def _canonical_bytes(arr: torch.Tensor) -> bytes:
    """Serialize tensor values to canonical bytes with `-0.0` normalized.

    Normalizing `-0.0` to `+0.0` in both real and imaginary parts ensures
    mathematically identical prefix tensors hash to the same trie key.
    """
    # Detach and move to CPU so `.numpy().tobytes()` works on any device.
    clean = arr.detach().cpu()

    # IEEE 754 gives `-0.0` and `+0.0` distinct bit patterns; zero both real
    # and imaginary parts explicitly so mathematically equal tensors hash
    # identically in the prefix trie.
    if clean.is_complex():
        re = torch.where(clean.real == 0, torch.zeros_like(clean.real), clean.real)
        im = torch.where(clean.imag == 0, torch.zeros_like(clean.imag), clean.imag)
        clean = torch.complex(re, im)
    else:
        clean = torch.where(clean == 0, torch.zeros_like(clean), clean)

    return clean.contiguous().numpy().tobytes()


def _tensor_fingerprint(t: Tensor) -> tuple:
    """Return an exact hashable key identifying a 4-index operator tensor.

    Includes dtype, index directions and sector tables, normalized block bytes,
    and `Bridge.weights` bytes for generic symmetry groups so two tensors share
    a prefix-trie edge if and only if they are algebraically identical.
    """
    # Capture exact axis directions and sector tables so two tensors with
    # different bond structures never collide in the prefix trie.
    idx_sig = tuple(
        (ix.direction, tuple((sec.charge, sec.dim) for sec in ix.sectors))
        for ix in t.indices
    )

    # Capture every charge-sector data block in deterministic key order.
    data_sig = tuple(
        (key, tuple(t.data[key].shape), _canonical_bytes(t.data[key]))
        for key in sorted(t.data)
    )

    # For generic symmetry groups (e.g. SU(2)), two blocks with the same data
    # tensor can still differ in their `Bridge.weights`, so hash those too.
    if t.intw is None:
        intw_sig = None
    else:
        intw_sig = tuple(
            (key, tuple(t.intw[key].weights.shape), _canonical_bytes(t.intw[key].weights))
            for key in sorted(t.intw)
        )

    return (t.dtype, idx_sig, data_sig, intw_sig)


def _oplus_tree(tensors: List[Tensor], axis: int) -> Tensor:
    """Concatenate `tensors` along `axis` via a balanced binary tree.

    Reduces repeated `oplus` copies from O(M^2) to O(M log M) while keeping the
    exact channel concatenation order.
    """
    # Left-folding `oplus` copies the growing accumulator on every step in
    # O(M^2) work. Pairwise reduction cuts that to O(M log M) while keeping
    # the exact channel concatenation order intact.
    cur = list(tensors)

    while len(cur) > 1:
        nxt: List[Tensor] = []

        # Combine adjacent pairs along `axis`.
        for idx in range(0, len(cur) - 1, 2):
            nxt.append(oplus(cur[idx], cur[idx + 1], axes=axis))

        # Carry an unpaired trailing tensor straight into the next level.
        if len(cur) % 2 == 1:
            nxt.append(cur[-1])

        cur = nxt

    return cur[0]


def _merge_indices(indices: List[Index], direction: Direction, group) -> Index:
    """Combine sector dimensions across a contiguous slice of bond indices.

    Used by `_assemble_generic_site` to collapse consecutive empty columns in
    an automaton row into one `_empty_zero` block.
    """
    # Sum sector dimensions charge by charge so a contiguous run of empty
    # columns can be represented by one wide `_empty_zero` block.
    totals: dict = {}
    for idx in indices:
        for sec in idx.sectors:
            totals[sec.charge] = totals.get(sec.charge, 0) + sec.dim

    sectors = tuple(Sector(charge=q, dim=d) for q, d in sorted(totals.items()))
    return Index(direction=direction, group=group, sectors=sectors)


def _assemble_abelian_site(
    row_indices: List[Index],
    col_indices: List[Index],
    bra: Index,
    ket: Index,
    entries: Dict[Tuple[int, int], Tensor],
    site_itags: Tuple[str, str, str, str],
    dtype: torch.dtype,
) -> Tensor:
    """Assemble one Abelian site tensor by direct $O(\\mathrm{nnz})$ scatter.

    Replaces repeated dense `oplus` calls with one pre-allocated scatter pass
    per `(q_l, q_r, q_b, q_k)` block, placing `_START` at vacuum offset `0` and
    `_FINISH` at offset `-1`.
    """
    group = bra.group

    # Pass 1 (rows): walk `row_indices` in automaton order (`_START`, interior,
    # `_FINISH`) to compute the `[start, end)` slice of every `(row, charge)`
    # inside the composite left bond `w_l`. Because `_START` is row 0 and
    # `_FINISH` is the last row, they land at vacuum offsets `0` and `-1`.
    l_totals: dict = {}
    l_offsets: Dict[Tuple[int, object], Tuple[int, int]] = {}

    for r_pos, idx in enumerate(row_indices):
        for sec in idx.sectors:
            start = l_totals.get(sec.charge, 0)
            l_offsets[(r_pos, sec.charge)] = (start, start + sec.dim)
            l_totals[sec.charge] = start + sec.dim

    # Pass 2 (columns): same per-sector offset calculation for the composite
    # right bond `w_r`.
    r_totals: dict = {}
    r_offsets: Dict[Tuple[int, object], Tuple[int, int]] = {}

    for c_pos, idx in enumerate(col_indices):
        for sec in idx.sectors:
            start = r_totals.get(sec.charge, 0)
            r_offsets[(c_pos, sec.charge)] = (start, start + sec.dim)
            r_totals[sec.charge] = start + sec.dim

    # Build the composite left (IN) and right (OUT) bond indices. Every channel
    # sector is preserved even if its blocks happen to be zero.
    bra_dims = _sector_dims(bra)
    ket_dims = _sector_dims(ket)

    w_l = Index(
        direction=Direction.IN,
        group=group,
        sectors=tuple(Sector(charge=q, dim=d) for q, d in sorted(l_totals.items())),
    )
    w_r = Index(
        direction=Direction.OUT,
        group=group,
        sectors=tuple(Sector(charge=q, dim=d) for q, d in sorted(r_totals.items())),
    )

    # Pass 3 (scatter): allocate each charge-conserving output block `(q_l,
    # q_r, q_b, q_k)` lazily on first write and scatter every non-zero entry
    # directly into its `[l0:l1, r0:r1, :, :]` slice in O(nnz) time.
    data: Dict[tuple, torch.Tensor] = {}

    for (r_pos, c_pos), t in entries.items():
        for key, blk in t.data.items():
            q_l, q_r, q_b, q_k = key
            l0, l1 = l_offsets[(r_pos, q_l)]
            r0, r1 = r_offsets[(c_pos, q_r)]

            dst = data.get(key)
            if dst is None:
                dst = torch.zeros(
                    (l_totals[q_l], r_totals[q_r], bra_dims[q_b], ket_dims[q_k]),
                    dtype=dtype,
                    device=blk.device,
                )
                data[key] = dst

            dst[l0:l1, r0:r1, :, :] += blk

    return Tensor(
        indices=(w_l, w_r, bra, ket),
        itags=site_itags,
        data=data,
        intw=None,
        dtype=dtype,
    )


def _assemble_generic_site(
    row_indices: List[Index],
    col_indices: List[Index],
    bra: Index,
    ket: Index,
    entries: Dict[Tuple[int, int], Tensor],
    site_itags: Tuple[str, str, str, str],
    dtype: torch.dtype,
) -> Tensor:
    """Assemble one generic-symmetry site tensor via gap-collapsed tree `oplus`.

    Delegates Clebsch-Gordan intertwiner arithmetic to Nicole's `oplus` while
    collapsing each contiguous run of zero columns into a single `_empty_zero`
    block so work scales with `O(nnz log D)`.
    """
    group = bra.group
    n_cols = len(col_indices)

    # Generic symmetry groups (e.g. SU(2), U1,SU2) carry Clebsch-Gordan bridges,
    # so we delegate block concatenation to Nicole's `oplus`. Group entries by
    # row first so each row can be swept left to right in O(nnz_row).
    by_row: Dict[int, List[Tuple[int, Tensor]]] = {}
    for (r_pos, c_pos), t in entries.items():
        by_row.setdefault(r_pos, []).append((c_pos, t))

    # Assemble each row horizontally. Every contiguous run of empty columns
    # between two non-zero entries is collapsed into a single `_empty_zero`
    # block, keeping the number of `oplus` operands proportional to `nnz_row`.
    row_tensors: List[Tensor] = []

    for r_pos, l_idx in enumerate(row_indices):
        row_items = sorted(by_row.get(r_pos, ()), key=lambda pair: pair[0])
        pieces: List[Tensor] = []
        cursor = 0

        for c_pos, t in row_items:
            # Emit one collapsed zero block covering all skipped columns `[cursor, c_pos)`.
            if cursor < c_pos:
                gap_idx = _merge_indices(col_indices[cursor:c_pos], Direction.OUT, group)
                pieces.append(
                    _empty_zero([l_idx, gap_idx, bra, ket], _TMP_ITAGS, dtype, False)
                )

            pieces.append(t)
            cursor = c_pos + 1

        # Emit one trailing zero block if empty columns remain after the last entry.
        if cursor < n_cols:
            gap_idx = _merge_indices(col_indices[cursor:n_cols], Direction.OUT, group)
            pieces.append(
                _empty_zero([l_idx, gap_idx, bra, ket], _TMP_ITAGS, dtype, False)
            )

        row_tensors.append(_oplus_tree(pieces, axis=1))

    # Stack all completed rows vertically along axis 0 via balanced tree `oplus`
    # and apply the final unit-cell bond and physical itags.
    w_i = _oplus_tree(row_tensors, axis=0)
    w_i.retag([0, 1, 2, 3], list(site_itags))

    return w_i


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------

def build_ihamiltonian(
    interactions: List[Interaction],
    N: int,
    spc: Index,
    trunc: Optional[dict] = None,
) -> iMPO:
    """Build a Hamiltonian iMPO for one unit cell of an infinite chain.

    Assembles the unit cell directly as an upper-triangular finite-state
    automaton (see the module docstring) and compresses its interior operator
    channels via `iMPO.compact(trunc)`.

    Interactions are consumed as in `build_hamiltonian`: tensor slots must be
    pre-filled, and the coupling `cpl` must *not* be baked in. It is applied
    here, scaling the on-site tensor, the terminal tensor of a two-site term,
    or the last window tensor of an `InteractionNSite`.

    Every multi-site term is anchored inside the unit cell `[0, N)`:

    - `Interaction2Site` requires `leading_site in [0, N)` and allows
      `terminal_site >= N` to reach into subsequent copies of the cell.
    - `InteractionNSite` requires `min(sites) in [0, N)` and allows
      `max(sites) >= N`.

    Parameters
    ----------
    interactions:
        List of `Interaction1Site`, `Interaction2Site`, or `InteractionNSite`
        objects with all required tensor fields set.
    N:
        Number of sites in the unit cell.
    spc:
        Physical `Index` (space) shared by all sites.
    trunc:
        Truncation options forwarded to `iMPO.compact()`. Defaults to
        `{'thresh': 1e-14}` when `None`, matching `build_hamiltonian` and
        `MPO.compact`. Pass `{'thresh': 0}` (without `'nkeep'`) to disable
        truncation and prefix-trie merging, returning the raw automaton.

    Returns
    -------
    iMPO
        Hamiltonian iMPO with bond itags `W{i % N:0M}` and physical itags
        `s{i:02d}`, where *M* is `max(2, len(str(N)))`.

    Raises
    ------
    ValueError
        If `N < 1`, if a site index falls outside the unit cell, if a two-site
        span is non-positive, if a required tensor slot is `None`, or if an
        `InteractionNSite` window is malformed.
    TypeError
        If an active interaction is not `Interaction1Site`,
        `Interaction2Site`, or `InteractionNSite`.

    Examples
    --------
    Heisenberg chain with a two-site unit cell:

    >>> cfg = {
    ...     'geometry': {'lattice': 'chain', 'lx': 2, 'bcx': 'IBC'},
    ...     'model': {'category': 'bosonic', 'label': 'Heisenberg',
    ...               'symmetry': 'U1', 'spin': 0.5, 'J': 1.0},
    ... }
    >>> interactions, spc, geo = build_interaction(cfg)
    >>> impo = build_ihamiltonian(interactions, geo.L, spc)
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")

    # Physical identity with trivial auxiliary bonds. Its axes supply the
    # trivial (vacuum) channel indices carried by start/finish and the shared
    # physical indices.
    I4 = identity(spc)
    I4.insert_index(0, direction=Direction.IN, itag='_aux_')
    I4.insert_index(1, direction=Direction.OUT, itag='_aux_')

    triv_in, triv_out = I4.indices[0], I4.indices[1]
    bra, ket = I4.indices[2], I4.indices[3]
    vac_charge = triv_in.sectors[0].charge

    # Validate and separate active interactions into the three independent kinds.
    two_site, on_site, n_site = _split_active(interactions, N, bra, ket, vac_charge)

    # Promote a single common dtype (supporting complex couplings and tensors)
    # and determine whether the Abelian direct-scatter fast path applies.
    dtype = _promote_dtype(I4.dtype, two_site, on_site, n_site)
    is_abelian = I4.intw is None
    I4 = _prep(I4, dtype)
    no_trunc = _is_no_trunc(trunc)

    # Bond channel lists and their right-side (OUT) indices, grouped by bond.
    channels_at: List[List[_Label]] = [[] for _ in range(N)]
    channel_out_idx: Dict[_Label, Index] = {_START: triv_out, _FINISH: triv_out}

    # Sparse automaton transitions per site: `(row_label, col_label) -> tensor`.
    site_entries: List[Dict[Tuple[_Label, _Label], Tensor]] = [{} for _ in range(N)]

    def _add_entry(site: int, row: _Label, col: _Label, t: Tensor) -> None:
        # Accumulate into existing entries when multiple on-site terms or
        # prefix-trie terminals target the same `(row, col)` slot.
        key = (row, col)
        prev = site_entries[site].get(key)
        site_entries[site][key] = t if prev is None else prev + t

    # 1. On-site terms (`Interaction1Site`) accumulate directly into the single
    #    `(start, finish)` entry of their site tensor.
    for intr in on_site:
        _add_entry(intr.site, _START, _FINISH, _prep(intr.tnsr, dtype) * intr.cpl)

    # 2. Two-site terms keep their direct channel structure separate from
    #    `InteractionNSite`: channel `('2s', k, j)` sits at bond `(l_site + j) % N`.
    for k, intr in enumerate(two_site):
        l_site = intr.leading_site
        span = intr.terminal_site - l_site
        ch_out = intr.leading_tnsr.indices[1]

        for j in range(1, span + 1):
            label: _Label = ('2s', k, j)
            channels_at[(l_site + j) % N].append(label)
            channel_out_idx[label] = ch_out

        # Leading step exits `_START`; intermediate steps advance along the string;
        # terminal step applies `cpl` and closes into `_FINISH`.
        _add_entry(l_site, _START, ('2s', k, 1), _prep(intr.leading_tnsr, dtype))
        for j in range(1, span):
            _add_entry(
                (l_site + j) % N,
                ('2s', k, j),
                ('2s', k, j + 1),
                _prep(intr.intermid_tnsr, dtype),
            )
        _add_entry(
            (l_site + span) % N,
            ('2s', k, span),
            _FINISH,
            _prep(intr.terminal_tnsr, dtype) * intr.cpl,
        )

    # 3. N-site terms: 1-site windows fold into `(start, finish)`. Multi-site
    #    windows share identical prefixes via an acyclic trie unless truncation
    #    is explicitly disabled (`thresh == 0`).
    trie_edges: Dict[tuple, int] = {}
    next_node = 0

    for m, intr in enumerate(n_site):
        start_site = min(intr.sites)
        n_win = len(intr.tnsrs)

        if n_win == 1:
            _add_entry(
                start_site, _START, _FINISH, _prep(intr.tnsrs[0], dtype) * intr.cpl,
            )
            continue

        if not no_trunc:
            # Each trie node strictly increases walk depth from `_START`, so
            # the transition graph stays acyclic (nilpotent interior block `A`).
            parent: _Label = _START
            for offset in range(n_win - 1):
                site = (start_site + offset) % N
                t = _prep(intr.tnsrs[offset], dtype)
                edge_key = (parent, site, _tensor_fingerprint(t))

                child_id = trie_edges.get(edge_key)
                if child_id is None:
                    child_id = next_node
                    next_node += 1
                    trie_edges[edge_key] = child_id

                    child_label: _Label = ('ns', child_id)
                    channels_at[(start_site + offset + 1) % N].append(child_label)
                    channel_out_idx[child_label] = t.indices[1]
                    _add_entry(site, parent, child_label, t)
                else:
                    child_label = ('ns', child_id)

                parent = child_label

            # Close the walk into `_FINISH` with the coupling applied on the
            # last window tensor; terms sharing the full prefix sum cleanly here.
            term_site = (start_site + n_win - 1) % N
            _add_entry(
                term_site, parent, _FINISH, _prep(intr.tnsrs[-1], dtype) * intr.cpl,
            )
        else:
            # Raw uncompressed mode: allocate an independent linear channel
            # chain for every `InteractionNSite` window.
            for j in range(1, n_win):
                label = ('ns', m, j)
                channels_at[(start_site + j) % N].append(label)
                channel_out_idx[label] = intr.tnsrs[j - 1].indices[1]

            _add_entry(start_site, _START, ('ns', m, 1), _prep(intr.tnsrs[0], dtype))
            for j in range(1, n_win - 1):
                _add_entry(
                    (start_site + j) % N,
                    ('ns', m, j),
                    ('ns', m, j + 1),
                    _prep(intr.tnsrs[j], dtype),
                )
            _add_entry(
                (start_site + n_win - 1) % N,
                ('ns', m, n_win - 1),
                _FINISH,
                _prep(intr.tnsrs[-1], dtype) * intr.cpl,
            )

    # 4. Assemble each site tensor in sparse form with `_START` first and
    #    `_FINISH` last on every bond.
    ndigits = max(2, len(str(N)))
    tensors: List[Tensor] = []
    assemble = _assemble_abelian_site if is_abelian else _assemble_generic_site

    for i in range(N):
        rows: List[_Label] = [_START, *channels_at[i], _FINISH]
        cols: List[_Label] = [_START, *channels_at[(i + 1) % N], _FINISH]
        row_pos = {lbl: pos for pos, lbl in enumerate(rows)}
        col_pos = {lbl: pos for pos, lbl in enumerate(cols)}

        row_indices = [channel_out_idx[lbl].flip() for lbl in rows]
        col_indices = [channel_out_idx[lbl] for lbl in cols]

        # Place the two diagonal identity corners `(start, start)` and
        # `(finish, finish)` alongside all active transitions at site `i`.
        entries: Dict[Tuple[int, int], Tensor] = {
            (0, 0): I4,
            (len(rows) - 1, len(cols) - 1): I4,
        }
        for (r_lbl, c_lbl), t in site_entries[i].items():
            entries[(row_pos[r_lbl], col_pos[c_lbl])] = t

        site_itags = (
            f'W{i % N:0{ndigits}d}',
            f'W{(i + 1) % N:0{ndigits}d}',
            f's{i:02d}',
            f's{i:02d}',
        )
        tensors.append(
            assemble(row_indices, col_indices, bra, ket, entries, site_itags, dtype)
        )

    # 5. Wrap into an `iMPO` and compress interior channels unless `thresh == 0`.
    impo = iMPO(tensors)
    raw_dims = list(impo.bond_dims)
    if not no_trunc:
        impo.compact(trunc)

    logger.debug(
        "build_ihamiltonian: N=%d, %d on-site, %d two-site, %d N-site terms, "
        "bond dims %s -> %s",
        N, len(on_site), len(two_site), len(n_site), raw_dims, impo.bond_dims,
    )
    return impo


# ---------------------------------------------------------------------------
# Boundary vectors and finite windows
# ---------------------------------------------------------------------------

def _cap_index(impo: iMPO) -> Index:
    """Return a dimension-1 IN index carrying the vacuum charge.

    Nicole rejects 1-index tensors, so a channel selector has to be a matrix
    with one trivial axis. `insert_index` is the public way to mint such an
    axis, so a throwaway identity on the physical space supplies it.
    """
    probe = identity(impo[0].indices[2])
    probe.insert_index(0, direction=Direction.IN, itag='_cap_')
    return probe.indices[0]


def _selector(
    cap: Index,
    idx: Index,
    itag: str,
    position: int,
    dtype: torch.dtype,
    device: torch.device,
    cap_first: bool,
) -> Tensor:
    """Build a unit vector picking one component of a bond index.

    The bond index passed in is the one the selector must *contract against*,
    so the selector carries its flip. Pairing it with the trivial `cap` axis
    leaves exactly one charge-conserving block — the vacuum sector, which is
    where both automaton boundary channels live — so there is no sector
    ambiguity to resolve.

    Parameters
    ----------
    cap:
        Dimension-1 vacuum index from `_cap_index`, used in the orientation
        the capped MPO axis needs.
    idx:
        Bond index to contract against.
    itag:
        itag for the bond axis, matching the axis it will contract with.
    position:
        Component to set within the vacuum block: `0` for start, `-1` for
        finish.
    dtype:
        Block dtype, taken from the iMPO.
    device:
        Block device, taken from the iMPO.
    cap_first:
        Whether the trivial axis comes before the bond axis. The start
        selector caps a left bond and so leads with the cap; the finish
        selector caps a right bond and so trails with it.

    Returns
    -------
    Tensor
        2-index tensor with a single unit entry.
    """
    indices = [cap, idx.flip()] if cap_first else [idx.flip(), cap]
    itags = ['_cap_', itag] if cap_first else [itag, '_cap_']
    v = Tensor.zeros(indices, dtype=dtype, device=device, itags=itags)

    _, blk = next(iter(v.data.items()))
    # The bond axis is whichever one is not the trivial cap. Collapsing every
    # other axis — the cap and, for a generic symmetry group, the trailing
    # multiplicity axis — covers the Abelian and generic cases with one line.
    bond_axis = 1 if cap_first else 0
    blk.movedim(bond_axis, 0).reshape(blk.shape[bond_axis], -1)[position, 0] = 1.0
    return v


def boundary_vectors(impo: iMPO, bond: int = 0) -> Tuple[Tensor, Tensor]:
    """Build the start and finish selector vectors for one iMPO bond.

    The automaton closes a Hamiltonian by entering at the start channel and
    leaving at the finish channel. These two 1-index tensors pick out those
    channels: contracting `start` into the left bond of a site tensor keeps
    only the "no term has begun yet" row, and contracting `finish` into a
    right bond keeps only the "the term is complete" column.

    Both channels carry the vacuum charge, and `build_ihamiltonian` lays
    start down first and finish last, so within the vacuum charge sector they
    sit at offsets `0` and `-1`. That convention is the only thing this
    function assumes about the bond layout.

    The two vectors attach to opposite ends, so they come back in opposite
    orientations. `start` has axes `(cap, bond)` and contracts with a left
    (IN) bond; `finish` has axes `(bond, cap)` and contracts with a right
    (OUT) bond. The `cap` axis is a dimension-1 vacuum index, which keeps
    both of them valid Nicole tensors and gives a capped MPO the trivial
    boundary axis it expects.

    Parameters
    ----------
    impo:
        Hamiltonian iMPO produced by `build_ihamiltonian`.
    bond:
        Bond position, taken modulo the unit-cell size. Bond `b` is the one
        between site `b-1` and site `b`. Defaults to `0`.

    Returns
    -------
    tuple
        `(start, finish)`, contractible with a left and a right bond at the
        chosen position respectively.
    """
    N = impo.N
    left_site = bond % N
    right_site = (bond - 1) % N
    cap = _cap_index(impo)

    start = _selector(
        cap, impo[left_site].indices[0], impo[left_site].itags[0],
        0, impo[left_site].dtype, impo[left_site].device, cap_first=True,
    )
    finish = _selector(
        cap.flip(), impo[right_site].indices[1], impo[right_site].itags[1],
        -1, impo[right_site].dtype, impo[right_site].device, cap_first=False,
    )
    return start, finish


def window_mpo(impo: iMPO, L: int) -> MPO:
    """Cut a finite open-boundary MPO out of an infinite Hamiltonian.

    Repeats the unit cell `L` times, caps the left bond with the start vector
    and the right bond with the finish vector, and returns the result as an
    ordinary finite `MPO`. The operator this encodes is the infinite
    Hamiltonian restricted to `L` consecutive sites, dropping every term that
    would reach outside the window — in other words, the open-boundary
    Hamiltonian on those sites.

    That makes it the natural way to check an infinite Hamiltonian: for a
    model both builders can express, `window_mpo` of the iMPO and
    `build_hamiltonian` of the same model must act identically on any state.

    Parameters
    ----------
    impo:
        Hamiltonian iMPO produced by `build_ihamiltonian`.
    L:
        Number of sites in the window. Must be at least 2.

    Returns
    -------
    MPO
        Finite MPO of length `L` with bond itags `W{i:02d}` and physical
        itags `s{i:02d}`.

    Raises
    ------
    ValueError
        If `L < 2`.
    """
    if L < 2:
        raise ValueError(f"window length must be at least 2, got {L}")

    N = impo.N
    # The left cap closes bond 0; the right cap closes the bond leaving site
    # L-1, which is bond L of the infinite chain.
    start, _ = boundary_vectors(impo, 0)
    _, finish = boundary_vectors(impo, L % N)

    tensors: List[Tensor] = []
    for i in range(L):
        W = impo[i % N].clone()
        # Retag before capping: in the finite convention the physical itags
        # follow the absolute site, not the position within the unit cell.
        W.retag([0, 1, 2, 3], ['_wl_', '_wr_', f's{i:02d}', f's{i:02d}'])

        # Each selector carries a trivial cap axis, so contracting it in both
        # closes the channel and leaves the 4-axis MPO layout intact.
        if i == 0:
            v = start.clone()
            v.retag([0, 1], ['_cap_', '_wl_'])
            W = einsum('xa,abrs->xbrs', v, W)
        if i == L - 1:
            v = finish.clone()
            v.retag([0, 1], ['_wr_', '_cap_'])
            W = einsum('abrs,by->ayrs', W, v)

        W.retag([0, 1], [f'W{i:02d}', f'W{i+1:02d}'])
        tensors.append(W)

    return MPO(tensors)
