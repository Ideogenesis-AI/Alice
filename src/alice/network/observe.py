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


"""Expectation-value computation for MPS and thermal MPO states."""

from __future__ import annotations

import math
from typing import Sequence, Union

from nicole import Direction, Tensor, einsum, identity

from .network import MPS, MPO


# ---------------------------------------------------------------------------
# Scalar extraction
# ---------------------------------------------------------------------------

# Tolerance on the imaginary part of an expectation value, relative to its
# magnitude but with an absolute floor of the same size. Contracting a
# Hermitian observable against a complex state leaves an imaginary residue at
# roundoff level, which is discarded; anything larger means the observable is
# not Hermitian and is reported as an error instead of silently dropped.
_IMAG_TOL = 1e-10


def _real_scalar(E: Tensor, label: str) -> float:
    """Read the single real scalar carried by a 1-element boundary tensor.

    The scalar is multiplied by the Bridge normalization weight, which is
    non-trivial for non-Abelian symmetry groups. For a complex tensor the
    imaginary part is discarded, provided it is at roundoff level. A tensor
    carrying no block at all represents an exactly vanishing scalar.

    Parameters
    ----------
    E:
        Boundary tensor holding at most one block of one element.
    label:
        Name of the quantity, used in the error message.

    Returns
    -------
    float
        The real part of the scalar, weighted.

    Raises
    ------
    ValueError
        If the imaginary part is too large to be roundoff, which indicates a
        non-Hermitian observable.
    """
    # Every symmetry sector can be annihilated, leaving no block at all — for
    # instance a number operator measured on a site that is certainly empty.
    # That is a vanishing expectation value, not a failure.
    if not E.data:
        return 0.0

    key, val = next(iter(E.data.items()))
    # `.real` is a no-op for a real weight and strips the (vanishing)
    # imaginary part of a Clebsch-Gordan coefficient promoted to complex.
    weight = 1.0 if E.intw is None else float(E.intw[key].weights[0, 0].real)
    z = complex(val.item()) * weight
    if abs(z.imag) > _IMAG_TOL * max(abs(z), 1.0):
        raise ValueError(
            f"{label} = {z!r} has a non-negligible imaginary part; the "
            "observable is not Hermitian on this state"
        )
    return z.real


def observe(
    state: Union[MPS, MPO, Sequence[Tensor]],
    observable: Union[MPO, Sequence[Tensor]],
) -> float:
    """Compute the expectation value of an observable for a given state.

    Dispatches to the appropriate contraction routine based on the type of
    `state`:

    - `MPS` (or a plain sequence of tensors): evaluates ⟨ψ|O|ψ⟩ via a
      left-to-right MPS-MPO-MPS transfer-matrix sweep.
    - `NormalMPO` (thermal density matrix): evaluates
      `Tr[ρ O] / Tr[ρ]` via a left-to-right transfer-matrix sweep that
      accumulates a small `(ρ_bond, O_bond)` environment, analogous to the
      MPS case.

    Complex states (e.g. produced by real-time evolution) are supported, and
    may be paired with a real observable. The imaginary part of the final
    scalar is discarded provided it is at roundoff level.

    Parameters
    ----------
    state:
        The state to evaluate. Either an `MPS` object, a plain sequence of
        MPS site tensors, or a `NormalMPO` thermal density matrix.
    observable:
        The observable encoded as an `MPO` object, or a plain sequence of
        MPO site tensors, of the same length as `state`.

    Returns
    -------
    float
        The expectation value of the observable.

    Raises
    ------
    TypeError
        If `state` is not an `MPS`, `NormalMPO`, or a sequence of tensors.
    NotImplementedError
        If `state` is a plain `MPO` (use a `NormalMPO` for thermal states).
    ValueError
        If the expectation value has a non-negligible imaginary part, which
        means `observable` is not Hermitian on `state`.
    """
    # Import here to avoid a top-level circular dependency
    # (thermal.py imports from network.py, which is fine, but we cannot
    # import NormalMPO at module load time without potential issues).
    from .thermal import NormalMPO

    if isinstance(state, NormalMPO):
        return _observe_thermal(state, observable)
    if isinstance(state, MPO):
        raise NotImplementedError(
            "observe() does not support a plain MPO as the state. "
            "Wrap the density matrix in a NormalMPO first."
        )
    if isinstance(state, (MPS, Sequence)):
        return _observe_mps(state, observable)
    raise TypeError(
        f"state must be an MPS, NormalMPO, or a sequence of tensors, "
        f"got {type(state).__name__!r}"
    )


def _observe_thermal(rho, observable: Union[MPO, Sequence[Tensor]]) -> float:
    """Compute the thermal expectation value `Tr[ρ O] / Tr[ρ]`.

    Evaluates the numerator via a left-to-right transfer-matrix sweep that
    accumulates a 2nd-order environment `E[ρ_bond, O_bond]`, analogous to
    `_observe_mps`'s bra-mpo-ket sweep. At each site, `ρ`'s phys_out is
    contracted against `O`'s phys_in (matrix product) and `ρ`'s phys_in
    against `O`'s phys_out (closing the physical trace loop) in a single
    `einsum` call.

    The ratio is computed via log-space combination, not as the quotient
    `trace() / trace()`, so it stays correct even when either trace would
    overflow float64 (e.g. deep into an XTRG run at low temperature), even
    though the ratio itself is a well-behaved O(1) number. The denominator
    uses `rho.log_trace()` directly (a single MPO trace sweep — already
    cheap). The numerator's raw magnitude comes from the environment sweep
    on `rho` and `O_norm`'s internal (unit-normed) tensors, so it is
    combined with `rho.log_scale + O_norm.log_scale` to recover the full
    log-magnitude.

    Parameters
    ----------
    rho:
        Thermal density matrix as a `NormalMPO`.
    observable:
        The observable as an `MPO` (or plain sequence of MPO site tensors).

    Returns
    -------
    float
        The thermal expectation value `Tr[ρ O] / Tr[ρ]`.

    Raises
    ------
    ValueError
        If `rho` and `observable` have different lengths, or if `Tr[ρ O]` has
        a non-negligible imaginary part.
    ZeroDivisionError
        If `Tr[ρ]` is exactly zero.

    Notes
    -----
    Letters used in the per-site `einsum`:

    - `a`, `c` — ρ's left and right bond
    - `b`, `d` — O's left and right bond
    - `s` — ρ's phys_out paired with O's phys_in (matrix-product contraction)
    - `r` — ρ's phys_in paired with O's phys_out (closes the trace loop)

    `a`, `b` are contracted against `E`; `c`, `d` become the updated `E`.
    """
    from .thermal import NormalMPO

    if not isinstance(observable, MPO):
        observable = MPO(list(observable))
    if len(observable) != rho.L:
        raise ValueError(
            f"rho and observable must have the same length, got {rho.L} and {len(observable)}"
        )

    O_norm = NormalMPO.from_mpo(observable)

    log_den, sign_den = rho.log_trace()
    if sign_den == 0.0:
        raise ZeroDivisionError("Tr[ρ] is numerically zero; cannot compute expectation value")

    # Left boundary: both rho[0] and O_norm[0] have their left bond in the
    # IN direction (standard MPO convention), so E needs two independent
    # OUT axes to contract against them. Build it via identity() (which
    # gives one IN, one OUT axis on rho[0]'s trivial left bond), insert a
    # second OUT axis for O_norm's left bond, then discard the leftover
    # (unused) IN axis with squeeze().
    E = identity(rho[0].indices[0])
    E.retag([0, 1], ['_thermal_env_', rho[0].itags[0]])
    E.insert_index(2, direction=Direction.OUT, itag=O_norm[0].itags[0])
    E.squeeze(0)
    # E axes: (rho_left=a, O_left=b), both OUT and dim-1.

    for i in range(rho.L):
        # absorb rho and O into E; see Notes for letter definitions
        E = einsum('ab,acrs,bdsr->cd', E, rho[i], O_norm[i])

    # E is now a 1×1 tensor at the right boundary.
    raw_num = _real_scalar(E, 'Tr[ρ O]')

    if raw_num == 0.0:
        return 0.0
    log_num = math.log(abs(raw_num)) + rho.log_scale + O_norm.log_scale
    sign_num = math.copysign(1.0, raw_num)

    return (sign_num * sign_den) * math.exp(log_num - log_den)


# ---------------------------------------------------------------------------
# Choi (doubled-β) observation path
# ---------------------------------------------------------------------------

# Einsum letters for the operator layers of a Choi sweep. Layer `k` has left
# bond `_LAYER_LEFT[k]` and right bond `_LAYER_RIGHT[k]`; the physical chain
# runs `r` (bra) through `_PHYS_MID` to `x` (ket). Uppercase keeps the layer
# bonds clear of the bra/ket letters `a, b, c, d` and the spectator `s`.
_LAYER_LEFT = 'ABCDEFGH'
_LAYER_RIGHT = 'IJKLMNOP'
_PHYS_MID = 'efghijk'
_MAX_LAYERS = len(_LAYER_LEFT)


def _choi_sweep(rho, layers: Sequence[MPO]) -> float:
    """Contract `⟨⟨ρ|(O_1 ⋯ O_n ⊗ 1)|ρ⟩⟩` on the internal tensors of `rho`.

    The density matrix is read as its Choi image, a super-MPS whose site
    tensors carry two physical axes. Every layer acts on `phys_in`, the same
    axis `NormalMPO.__matmul__` contracts on its left operand, while
    `phys_out` is a spectator closed directly from ket to bra. The
    environment has axes `(bra, o_1, …, o_n, ket)`, and each site is absorbed
    by one two-tensor `einsum` per operand: ket first, then the layers from
    `O_n` (nearest the ket) to `O_1`, then the bra.

    Neither `rho.log_scale` nor any layer's scale enters: the value is that of
    the unit-normed tensors as stored.

    Parameters
    ----------
    rho:
        Density matrix as a `NormalMPO`.
    layers:
        Operator MPOs, of the same length as `rho`, ordered from bra to ket.

    Returns
    -------
    float
        The real part of the contracted scalar, Bridge weight included.
    """
    n = len(layers)
    left = _LAYER_LEFT[:n]
    right = _LAYER_RIGHT[:n]
    # Physical letters from the bra (`r`) to the ket (`x`); with no layers the
    # bra and ket `phys_in` are contracted directly against each other.
    phys = 'r' + _PHYS_MID[:max(n - 1, 0)] + ('x' if n > 0 else '')

    # Left boundary: an identity on ρ's trivial left bond, its IN axis facing
    # the bra and its OUT axis facing the ket, with one OUT axis inserted per
    # layer for that layer's (IN) left bond.
    E = identity(rho[0].indices[0])
    E.retag([0, 1], [rho[0].itags[0], rho[0].itags[0]])
    for k, layer in enumerate(layers):
        E.insert_index(k + 1, direction=Direction.OUT, itag=layer[0].itags[0])
    # E axes: (a=bra, o_1 … o_n, b=ket)

    for i in range(rho.L):
        bonds = left
        # Absorb the ket: contract `b`, open `d`, its phys_in and the spectator.
        E = einsum(f'a{bonds}b,bd{phys[n]}s->a{bonds}d{phys[n]}s', E, rho[i])
        # Absorb the layers from the ket side inward, each one moving the open
        # physical axis one step toward the bra.
        for k in range(n - 1, -1, -1):
            out_bonds = bonds[:k] + right[k] + bonds[k + 1:]
            E = einsum(
                f'a{bonds}d{phys[k + 1]}s,{left[k]}{right[k]}{phys[k]}{phys[k + 1]}'
                f'->a{out_bonds}d{phys[k]}s',
                E, layers[k][i],
            )
            bonds = out_bonds
        # Absorb the bra, closing its phys_in against the chain and the
        # spectator phys_out against the ket's.
        E = einsum(f'a{bonds}d{phys[0]}s,ac{phys[0]}s->c{bonds}d', E, rho[i].conj())

    return _real_scalar(E, '⟨⟨ρ|O|ρ⟩⟩')


def choi_log_norm(rho) -> float:
    """Return `log Tr[ρ† ρ]`, the log squared norm of the Choi image of `ρ`.

    For a thermal density matrix `ρ(β) = e^{-βH}` this is `log Z(2β)`, read
    off `ρ(β)` without cooling any further. The scale tracked in
    `rho.log_scale` is folded in additively, so the value stays finite far
    outside float64 range.

    Parameters
    ----------
    rho:
        Density matrix as a `NormalMPO`.

    Returns
    -------
    float
        `log Tr[ρ† ρ]`.

    Raises
    ------
    ZeroDivisionError
        If `Tr[ρ† ρ]` is not positive, which no nonzero `ρ` allows.
    """
    raw = _choi_sweep(rho, [])
    if raw <= 0.0:
        raise ZeroDivisionError(
            f"Tr[ρ† ρ] = {raw!r} is not positive; the density matrix vanishes"
        )
    return 2.0 * rho.log_scale + math.log(raw)


def observe_choi(rho, *observables: Union[MPO, Sequence[Tensor]]) -> float:
    """Compute `Tr[ρ† O_1 ⋯ O_n ρ] / Tr[ρ† ρ]` on the Choi image of `ρ`.

    For a thermal density matrix `ρ(β) = e^{-βH}` this is the expectation
    value of `O_1 ⋯ O_n` at inverse temperature `2β`, since `ρ(β)† ρ(β) =
    ρ(2β)`. Reading `2β` off `ρ(β)` is the standard way to measure an XTRG or
    TgTRG run: the state at half the temperature needs a smaller bond
    dimension than the one it stands in for, and the measurement extends one
    doubling past the coldest density matrix the run produced.

    Each observable acts on `phys_in` of the ket copy of `ρ`, so several of
    them form the operator product in the order given; passing the
    Hamiltonian twice gives `⟨H²⟩` at `2β`, and with it the specific heat
    from the energy variance. The scale of `ρ` cancels from the ratio, so
    only the observables' own scales are combined, in log space.

    Parameters
    ----------
    rho:
        Density matrix as a `NormalMPO`.
    *observables:
        One or more observables, each an `MPO` (or a plain sequence of MPO
        site tensors) of the same length as `rho`, ordered from bra to ket.

    Returns
    -------
    float
        `Tr[ρ† O_1 ⋯ O_n ρ] / Tr[ρ† ρ]`.

    Raises
    ------
    ValueError
        If no observable is given, if more than eight are, if an observable
        has a different length from `rho`, or if the value has a
        non-negligible imaginary part.
    ZeroDivisionError
        If `Tr[ρ† ρ]` is not positive.

    Notes
    -----
    A compressed `ρ` is Hermitian only up to its truncation error, and the
    Choi inner product pairs the ket with `ρ†`. The numerator is therefore
    `Tr[ρ† O ρ]`, which agrees with `Tr[ρ O ρ]` to that error, and the
    denominator `‖ρ‖²` is positive by construction.
    """
    from .thermal import NormalMPO

    if not observables:
        raise ValueError("observe_choi needs at least one observable")
    if len(observables) > _MAX_LAYERS:
        raise ValueError(
            f"observe_choi supports at most {_MAX_LAYERS} observables, "
            f"got {len(observables)}"
        )

    layers = []
    log_layers = 0.0
    for O in observables:
        if not isinstance(O, MPO):
            O = MPO(list(O))
        if len(O) != rho.L:
            raise ValueError(
                f"rho and observable must have the same length, got {rho.L} and {len(O)}"
            )
        O_norm = NormalMPO.from_mpo(O)
        log_layers += O_norm.log_scale
        layers.append(O_norm)

    raw_den = _choi_sweep(rho, [])
    if raw_den <= 0.0:
        raise ZeroDivisionError(
            f"Tr[ρ† ρ] = {raw_den!r} is not positive; cannot compute expectation value"
        )
    raw_num = _choi_sweep(rho, layers)
    if raw_num == 0.0:
        return 0.0

    return math.copysign(1.0, raw_num) * math.exp(
        math.log(abs(raw_num)) - math.log(raw_den) + log_layers
    )


def _observe_mps(
    mps: Union[MPS, Sequence[Tensor]],
    mpo: Union[MPO, Sequence[Tensor]],
) -> float:
    """Compute ⟨ψ|O|ψ⟩ by a left-to-right MPS-MPO-MPS contraction.

    Performs a transfer-matrix sweep from site 0 to site L−1, accumulating a
    3rd-order environment `E[bra_bond, mpo_bond, ket_bond]` at each step.

    The MPO tensors must follow the axis layout:

        axis 0 — left bond  (IN direction)
        axis 1 — right bond (OUT direction)
        axis 2 — phys_bra   (IN direction,  contracts with conj MPS physical)
        axis 3 — phys_ket   (OUT direction, contracts with MPS physical)

    The MPS tensors must follow the standard layout:

        axis 0 — left bond  (IN direction)
        axis 1 — right bond (OUT direction)
        axis 2 — physical   (IN direction)

    Parameters
    ----------
    mps:
        Sequence of MPS site tensors (or an `MPS` object).
    mpo:
        Sequence of MPO site tensors (or an `MPO` object) of the same length.

    Returns
    -------
    float
        The expectation value ⟨ψ|O|ψ⟩.

    Notes
    -----
    The left boundary environment is initialized as an identity on the dim-1
    left bond of `mps[0]`, extended with a dim-1 MPO bond index. At each
    site the environment is updated via `einsum('aob,acr,oprs,bds->cpd', ...)`,
    where the letters denote:

    - a, c — bra (conj MPS) left and right bonds
    - b, d — ket (MPS) left and right bonds
    - o, p — MPO left and right bonds
    - r — physical bra index (shared between bra and MPO axis 2)
    - s — physical ket index (shared between MPO axis 3 and ket)

    a, o, b are contracted against E; c, p, d become the updated E.

    After the right boundary E is a 1×1×1 tensor. The scalar is read from
    its single data block, multiplied by the Bridge weight for non-Abelian
    symmetry groups, and its imaginary part (present only for a complex
    state) is discarded once checked to be at roundoff level.
    """
    L = len(mps)
    if len(mpo) != L:
        raise ValueError(
            f"mps and mpo must have the same length, got {L} and {len(mpo)}"
        )

    # Left boundary: identity on the dim-1 left bond of mps[0], then insert
    # a dim-1 MPO bond index so E has shape (bra_left, mpo_left, ket_left).
    E = identity(mps[0].indices[0])
    E.retag([0, 1], [mps[0].itags[0], mps[0].itags[0]])
    E.insert_index(1, direction=Direction.OUT, itag=mpo[0].itags[0])
    # E axes: (bra_left, mpo_left, ket_left)

    for i in range(L):
        # absorb bra, MPO, and ket into E; see Notes for letter definitions.
        # The bra side is `conj()`, which conjugates the blocks of a complex
        # tensor on top of flipping index directions, so ⟨ψ| is correct.
        ket = mps[i]
        E = einsum('aob,acr,oprs,bds->cpd', E, ket.conj(), mpo[i], ket)

    # E is now a 1×1×1 tensor at the right boundary.
    return _real_scalar(E, '⟨ψ|O|ψ⟩')
