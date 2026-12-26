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


"""Tests for the infinite network containers: iNetwork, iMPS, iMPO."""

from __future__ import annotations

import copy
import math

import pytest
import torch
from nicole import Direction, Tensor, einsum, identity
from nicole.index import Index, Sector

from alice.network import (
    MPS,
    build_ihamiltonian,
    build_interaction,
    iMPO,
    iMPS,
    iNetwork,
    init_mps,
    observe,
    window_mpo,
)
from alice.network.infinite import _qr_positive

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bond(group, sectors, direction=Direction.IN, dim=2):
    """Build a bond index with `dim` states in each of `sectors`."""
    return Index(
        direction=direction,
        group=group,
        sectors=tuple(Sector(charge=q, dim=dim) for q in sectors),
    )


def _imps(spin_space, N, sectors=(-1, 0, 1), dim=2, seed=0):
    """Build a random iMPS unit cell of `N` sites with a uniform bond index.

    Every bond carries the same index, which is the simplest way to satisfy
    the tiling requirement, including the bond onto the next cell.
    """
    Spc, _ = spin_space
    bulk = _bond(Spc.group, sectors, dim=dim)
    tensors = [
        Tensor.random(
            [bulk, bulk.flip(), Spc],
            seed=seed + i,
            itags=[f'A{i % N:02d}', f'A{(i + 1) % N:02d}', f's{i:02d}'],
        )
        for i in range(N)
    ]
    return iMPS(tensors)


def _gaugeable_imps(spin_space, N, width=2, dim=2, seed=1):
    """Build a random iMPS whose unit cell can actually be gauge fixed.

    `_imps` gives every bond the same charges, which for a spin-1/2 physical
    space makes the transfer operator bipartite: the physical charges are
    odd, so a bond charge reachable at even positions is not reachable at
    odd ones. Here bond `k` carries only charges of parity `k`, which is
    what a physical state looks like and what lets the power iteration
    converge. `N` must be even for the cell to close.
    """
    Spc, _ = spin_space
    def bond(k):
        charges = tuple(
            q for q in range(-2 * width, 2 * width + 1) if (q - k) % 2 == 0
        )
        return _bond(Spc.group, charges, dim=dim)

    return iMPS([
        Tensor.random(
            [bond(i), bond(i + 1).flip(), Spc],
            seed=seed * 10 + i,
            itags=[f'A{i % N:02d}', f'A{(i + 1) % N:02d}', f's{i:02d}'],
        )
        for i in range(N)
    ])


def _dimer_imps(spin_space):
    """Build the exact Majumdar-Ghosh dimer state as a 2-site iMPS.

    Sites 0 and 1 share a singlet and the pattern repeats, so bond 0 cuts
    no singlet (one Schmidt value) while bond 1 cuts one (two equal Schmidt
    values). That makes the Schmidt spectrum known in closed form, turning
    this into a real check instead of a self-consistency one.
    """
    Spc, _ = spin_space
    trivial = _bond(Spc.group, (0,), dim=1)
    half = _bond(Spc.group, (-1, 1), dim=1)

    opener = Tensor.zeros(
        [trivial, half.flip(), Spc], itags=['A00', 'A01', 's00'],
    )
    # The open singlet records which spin was left behind on site 0.
    opener.data[(0, 1, 1)][:] = 1.0
    opener.data[(0, -1, -1)][:] = 1.0

    closer = Tensor.zeros(
        [half, trivial.flip(), Spc], itags=['A01', 'A00', 's01'],
    )
    # ... and site 1 takes the opposite spin, antisymmetrically.
    closer.data[(1, 0, -1)][:] = 1.0 / math.sqrt(2.0)
    closer.data[(-1, 0, 1)][:] = -1.0 / math.sqrt(2.0)

    return iMPS([opener, closer])


def _neel_imps(spin_space, N):
    """Build the Neel product state as an `N`-site iMPS, `N` even.

    Every bond is one-dimensional, so the state is already canonical and
    every bond matrix is a number. A polarized product state would be the
    simpler choice but cannot tile under U(1): each site would push the
    bond charge up by one and nothing would bring it back.
    """
    Spc, _ = spin_space
    # The bond charge records the spin the previous site put there, so it
    # alternates with the pattern instead of staying at zero.
    bonds = [_bond(Spc.group, (k % 2,), dim=1) for k in range(N + 1)]
    tensors = []
    for i in range(N):
        spin = 1 if i % 2 == 0 else -1
        t = Tensor.zeros(
            [bonds[i], bonds[i + 1].flip(), Spc],
            itags=[f'A{i % N:02d}', f'A{(i + 1) % N:02d}', f's{i:02d}'],
        )
        t.data[(i % 2, (i + 1) % 2, spin)][:] = 1.0
        tensors.append(t)
    return iMPS(tensors)


def _deviation_from_identity(gram):
    """Return the largest entry by which `gram` misses the identity."""
    worst = 0.0
    for blk in gram.data.values():
        mat = blk.reshape(blk.shape[0], blk.shape[1], -1)[:, :, 0]
        eye = torch.eye(mat.shape[0], dtype=mat.dtype, device=mat.device)
        worst = max(worst, float((mat - eye).abs().max()))
    return worst


def _impo(spin_space, N, sectors=(0,), dim=3, seed=100):
    """Build a random iMPO unit cell of `N` sites with a uniform bond index."""
    Spc, _ = spin_space
    bulk = _bond(Spc.group, sectors, dim=dim)
    tensors = [
        Tensor.random(
            [bulk, bulk.flip(), Spc, Spc.flip()],
            seed=seed + i,
            itags=[f'W{i % N:02d}', f'W{(i + 1) % N:02d}', f's{i:02d}', f's{i:02d}'],
        )
        for i in range(N)
    ]
    return iMPO(tensors)


# ---------------------------------------------------------------------------
# Cell tiling
# ---------------------------------------------------------------------------

class TestCellTiling:
    """The unit cell must join to its own next copy, every bond included."""

    @pytest.mark.parametrize('N', [1, 2, 3, 4, 7])
    def test_accepts_tiling_cell(self, spin_space, N):
        imps = _imps(spin_space, N)
        assert imps.N == N
        assert imps.L == N

    def test_n1_cell_shares_one_bond(self, spin_space):
        # With a single site the left and right bonds are the same bond, so
        # both axes carry itag 'A00'. That is the translation-invariance
        # requirement, not a bug.
        imps = _imps(spin_space, 1)
        assert imps[0].itags[0] == imps[0].itags[1] == 'A00'
        assert imps[0].indices[0].direction != imps[0].indices[1].direction

    def test_rejects_open_wrap_bond(self, spin_space):
        # A cell whose last right bond is dimension 1 (an open end) cannot
        # tile; the error must name the bond onto the next cell.
        Spc, _ = spin_space
        bulk = _bond(Spc.group, (-1, 0, 1))
        trivial = _bond(Spc.group, (0,), dim=1)
        tensors = [
            Tensor.random([bulk, bulk.flip(), Spc], seed=1, itags=['A00', 'A01', 's00']),
            Tensor.random([bulk, trivial.flip(), Spc], seed=2, itags=['A01', 'A00', 's01']),
        ]
        with pytest.raises(ValueError, match='cell boundary'):
            iMPS(tensors)

    def test_rejects_wrap_itag_mismatch(self, spin_space):
        Spc, _ = spin_space
        bulk = _bond(Spc.group, (-1, 0, 1))
        tensors = [
            Tensor.random([bulk, bulk.flip(), Spc], seed=1, itags=['A00', 'A01', 's00']),
            # Right bond tagged 'A02' instead of wrapping back to 'A00'.
            Tensor.random([bulk, bulk.flip(), Spc], seed=2, itags=['A01', 'A02', 's01']),
        ]
        with pytest.raises(ValueError, match='cell boundary'):
            iMPS(tensors)

    def test_rejects_wrap_direction_clash(self, spin_space):
        Spc, _ = spin_space
        bulk = _bond(Spc.group, (-1, 0, 1))
        tensors = [
            Tensor.random([bulk, bulk.flip(), Spc], seed=1, itags=['A00', 'A01', 's00']),
            # Right bond left as IN, same direction as site 0's left bond.
            Tensor.random([bulk, bulk, Spc], seed=2, itags=['A01', 'A00', 's01']),
        ]
        with pytest.raises(ValueError, match='opposite directions'):
            iMPS(tensors)

    def test_rejects_empty_cell(self):
        with pytest.raises(ValueError, match='non-empty'):
            iNetwork([])


# ---------------------------------------------------------------------------
# Bond bookkeeping
# ---------------------------------------------------------------------------

class TestBondBookkeeping:
    """A cell of N sites has N bonds, not N-1."""

    @pytest.mark.parametrize('N', [1, 2, 5])
    def test_bond_dims_length_equals_cell_size(self, spin_space, N):
        imps = _imps(spin_space, N)
        assert len(imps.bond_dims) == N
        assert len(imps.bond_states) == N

    def test_bond_dims_values(self, spin_space):
        # Three sectors of dimension 2 each.
        imps = _imps(spin_space, 3, sectors=(-1, 0, 1), dim=2)
        assert imps.bond_dims == [6, 6, 6]

    def test_phys_dims(self, spin_space):
        imps = _imps(spin_space, 3)
        assert imps.phys_dims == [2, 2, 2]

    def test_bond_itag_wraps(self, spin_space):
        imps = _imps(spin_space, 4)
        assert imps._bond_itag(0) == 'A00'
        assert imps._bond_itag(3) == 'A03'
        # Bond 4 is bond 0: that identification makes the cell tile.
        assert imps._bond_itag(4) == 'A00'
        assert imps._bond_itag(5) == 'A01'

    def test_bond_itag_digit_width_grows(self, spin_space):
        imps = _imps(spin_space, 12)
        assert imps._bond_itag(0) == 'A00'
        assert imps._bond_itag(11) == 'A11'


# ---------------------------------------------------------------------------
# Per-type validation
# ---------------------------------------------------------------------------

class TestValidation:
    """iMPS and iMPO each enforce their own axis and itag conventions."""

    def test_imps_rejects_four_axes(self, spin_space):
        impo = _impo(spin_space, 2)
        with pytest.raises(ValueError, match='must have 3 axes'):
            iMPS(list(impo))

    def test_imps_rejects_wrong_phys_itag(self, spin_space):
        imps = _imps(spin_space, 2)
        t = imps[1].clone()
        t.retag(2, 's99')
        with pytest.raises(ValueError, match="itag 's01'"):
            iMPS([imps[0], t])

    def test_impo_rejects_three_axes(self, spin_space):
        imps = _imps(spin_space, 2)
        with pytest.raises(ValueError, match='must have 4 axes'):
            iMPO(list(imps))

    def test_impo_rejects_parallel_phys_axes(self, spin_space):
        Spc, _ = spin_space
        bulk = _bond(Spc.group, (0,), dim=3)
        # Both physical axes IN — they must be opposite for an operator.
        tensors = [
            Tensor.random(
                [bulk, bulk.flip(), Spc, Spc],
                seed=1, itags=['W00', 'W00', 's00', 's00'],
            ),
        ]
        with pytest.raises(ValueError, match='opposite directions'):
            iMPO(tensors)


# ---------------------------------------------------------------------------
# Separation from the finite family
# ---------------------------------------------------------------------------

class TestSeparateFromFinite:
    """An infinite network must not pass for a finite one."""

    def test_imps_is_not_an_mps(self, spin_space):
        imps = _imps(spin_space, 2)
        assert not isinstance(imps, MPS)

    def test_dmrg_rejects_infinite_input(self, spin_space):
        from alice import dmrg

        imps = _imps(spin_space, 2)
        impo = _impo(spin_space, 2)
        with pytest.raises(TypeError, match='vumps.run'):
            dmrg.run(imps, impo)


# ---------------------------------------------------------------------------
# Container protocol, device, serialization
# ---------------------------------------------------------------------------

class TestContainerAndIO:

    def test_len_and_indexing(self, spin_space):
        imps = _imps(spin_space, 3)
        assert len(imps) == 3
        t = imps[1]
        imps[1] = t
        assert imps[1] is t

    def test_to_dtype(self, spin_space):
        imps = _imps(spin_space, 2)
        imps.to(dtype=torch.complex128)
        assert all(t.dtype == torch.complex128 for t in imps)

    @pytest.mark.parametrize('N', [1, 3])
    def test_serialize_roundtrip(self, spin_space, N):
        imps = _imps(spin_space, N)
        restored = iNetwork.deserialize(imps.serialize())
        assert isinstance(restored, iMPS)
        assert restored.N == imps.N
        assert restored.bond_dims == imps.bond_dims
        assert [t.itags for t in restored] == [t.itags for t in imps]

    def test_serialize_roundtrip_impo(self, spin_space):
        impo = _impo(spin_space, 2)
        restored = iNetwork.deserialize(impo.serialize())
        assert isinstance(restored, iMPO)
        assert restored.bond_dims == impo.bond_dims

    def test_deserialize_rejects_finite_payload(self, spin_space):
        # The two registries are separate, so a finite payload cannot be
        # revived as an infinite network.
        Spc, _ = spin_space
        trivial = _bond(Spc.group, (0,), dim=1)
        bulk = _bond(Spc.group, (-1, 1), dim=1)
        mps = MPS([
            Tensor.random([trivial, bulk.flip(), Spc], seed=1, itags=['A00', 'A01', 's00']),
            Tensor.random([bulk, trivial.flip(), Spc], seed=2, itags=['A01', 'A02', 's01']),
        ])
        with pytest.raises(ValueError, match='Unknown infinite network class'):
            iNetwork.deserialize(mps.serialize())

    def test_deserialize_rejects_bad_version(self, spin_space):
        payload = _imps(spin_space, 2).serialize()
        payload['version'] = 2
        with pytest.raises(ValueError, match='Unsupported serialization version'):
            iNetwork.deserialize(payload)


# ---------------------------------------------------------------------------
# Sign-fixed QR
# ---------------------------------------------------------------------------

class TestQRPositive:
    """The QR factorization behind the gauge iterations."""

    @pytest.mark.parametrize("dtype", [
        torch.float32, torch.complex64, torch.float64, torch.complex128,
    ])
    def test_subnormal_diagonal_stays_finite(self, spin_space, dtype):
        """A diagonal entry too small to divide by does not produce NaN."""
        Spc, _ = spin_space
        bond = _bond(Spc.group, (0,), dim=2)
        t = Tensor.zeros([bond, bond.flip()], itags=['a', 'b'], dtype=dtype)
        blk = next(iter(t.data.values()))
        blk[0, 0] = -1.0
        blk[1, 1] = -torch.finfo(dtype).tiny / 1024

        # The factorization groups at least two axes, so add a trivial one.
        t.insert_index(1, direction=Direction.IN, itag='c')

        q, r = _qr_positive(t, [0, 1], 'bond')

        for factor in (q, r):
            assert all(torch.isfinite(b).all() for b in factor.data.values())
        assert float((einsum('acd,db->acb', q, r) - t).norm()) < 1e-6


# ---------------------------------------------------------------------------
# Canonical form
# ---------------------------------------------------------------------------

class TestCanonicalForm:
    """`canonical` must leave the three defining relations exactly satisfied."""

    @pytest.mark.parametrize('N', [2, 4, 6])
    def test_isometries_are_orthonormal(self, spin_space, N):
        imps = _gaugeable_imps(spin_space, N)
        imps.canonical()
        for i in range(N):
            left = imps.left_isometries()[i]
            right = imps.right_isometries()[i]
            assert _deviation_from_identity(
                einsum('las,lbs->ab', left.conj(), left)
            ) < 1e-10
            assert _deviation_from_identity(
                einsum('als,bls->ab', right.conj(), right)
            ) < 1e-10

    @pytest.mark.parametrize('N', [2, 4, 6])
    def test_gauge_relation_holds(self, spin_space, N):
        # AL[i] C[i+1] == C[i] AR[i] makes AL, AR and C describe one state
        # instead of three unrelated ones.
        imps = _gaugeable_imps(spin_space, N)
        imps.canonical()
        for i in range(N):
            through_left = einsum(
                'lms,mb->lbs', imps.left_isometries()[i], imps.bond_matrix(i + 1),
            )
            assert float((through_left - imps.center_tensor(i)).norm()) < 1e-10

    @pytest.mark.parametrize('N', [2, 4])
    def test_schmidt_weights_are_normalized(self, spin_space, N):
        imps = _gaugeable_imps(spin_space, N)
        imps.canonical()
        for bond in range(N):
            values = imps.schmidt_values(bond)
            assert values == sorted(values, reverse=True)
            assert sum(v * v for v in values) == pytest.approx(1.0)

    def test_bond_matrix_wraps(self, spin_space):
        imps = _gaugeable_imps(spin_space, 2)
        imps.canonical()
        assert imps.bond_matrix(2) is imps.bond_matrix(0)
        assert imps.bond_matrix(-1) is imps.bond_matrix(1)

    def test_center_defaults_to_target(self, spin_space):
        imps = _gaugeable_imps(spin_space, 4)
        imps.canonical(target=2)
        assert imps.center == 2
        expected = einsum(
            'ab,brs->ars', imps.bond_matrix(2), imps.right_isometries()[2],
        )
        assert float((imps.center_tensor() - expected).norm()) < 1e-12

    def test_negative_target_counts_from_the_end(self, spin_space):
        imps = _gaugeable_imps(spin_space, 4)
        imps.canonical(target=-1)
        assert imps.center == 3

    def test_bond_dimensions_are_untouched(self, spin_space):
        # QR keeps every bond exactly as wide as it was; truncation is the
        # sweep's job, not the gauge's.
        imps = _gaugeable_imps(spin_space, 4)
        before = imps.bond_dims
        imps.canonical()
        assert imps.bond_dims == before

    def test_second_call_is_a_fixed_point(self, spin_space):
        imps = _gaugeable_imps(spin_space, 4)
        imps.canonical()
        first = [imps.schmidt_values(k) for k in range(imps.N)]
        imps.canonical()
        for before, after in zip(first, (imps.schmidt_values(k) for k in range(imps.N))):
            assert after == pytest.approx(before, abs=1e-10)


    @pytest.mark.parametrize('N', [2, 4])
    def test_bond_matrices_are_diagonal(self, spin_space, N):
        # The gauge iteration leaves C triangular; a final rotation into the
        # Schmidt basis makes it diagonal, which gives it a cheap inverse
        # and makes its entries the Schmidt values themselves.
        imps = _gaugeable_imps(spin_space, N)
        imps.canonical()
        for bond in range(N):
            for blk in imps.bond_matrix(bond).data.values():
                flat = blk.reshape(blk.shape[0], blk.shape[1], -1)[:, :, 0]
                off = flat - torch.diag_embed(torch.diagonal(flat))
                assert float(off.abs().max()) < 1e-12


class TestSetCanonical:
    """Installing a canonical form computed elsewhere."""

    def test_reinstalling_the_current_gauge_changes_nothing(self, spin_space):
        imps = _gaugeable_imps(spin_space, 4)
        imps.canonical()
        before = [imps.schmidt_values(k) for k in range(imps.N)]
        tensors = [t for t in imps.right_isometries()]
        imps.set_canonical(
            imps.left_isometries(),
            imps.right_isometries(),
            [imps.bond_matrix(k) for k in range(imps.N)],
        )
        for k in range(imps.N):
            assert imps.schmidt_values(k) == pytest.approx(before[k], abs=1e-10)
        for before_t, after_t in zip(tensors, imps.right_isometries()):
            assert float((before_t - after_t).norm()) < 1e-10

    def test_installed_bond_matrices_are_diagonalized(self, spin_space):
        # The caller's C need not be diagonal; the installer rotates it,
        # exactly as canonical does.
        imps = _gaugeable_imps(spin_space, 2)
        imps.canonical()
        skewed = [
            einsum('ab,bc->ac', imps.bond_matrix(k), imps.bond_matrix(k))
            for k in range(imps.N)
        ]
        imps.set_canonical(imps.left_isometries(), imps.right_isometries(), skewed)
        for bond in range(imps.N):
            for blk in imps.bond_matrix(bond).data.values():
                flat = blk.reshape(blk.shape[0], blk.shape[1], -1)[:, :, 0]
                off = flat - torch.diag_embed(torch.diagonal(flat))
                assert float(off.abs().max()) < 1e-12

    def test_the_rotations_relate_what_went_in_to_what_is_stored(self, spin_space):
        # The returned U and Vh are the only record of how the bond bases
        # moved, and a caller holding anything written in the old ones
        # relies on them: applying them by hand to the tensors handed in
        # has to reproduce the tensors now stored.
        imps = _gaugeable_imps(spin_space, 2)
        imps.canonical()
        left_isos, right_isos = imps.left_isometries(), imps.right_isometries()
        skewed = [
            einsum('ars,brs->ba', left_isos[k].conj(), right_isos[k])
            for k in range(imps.N)
        ]
        rot_l, rot_r = imps.set_canonical(left_isos, right_isos, skewed)

        for i in range(imps.N):
            j = (i + 1) % imps.N
            al = einsum('am,ars,rn->mns', rot_l[i].conj(), left_isos[i], rot_l[j])
            ar = einsum('nb,bcs,mc->nms', rot_r[i], right_isos[i], rot_r[j].conj())
            al.retag([0, 1], list(imps.left_isometries()[i].itags[:2]))
            ar.retag([0, 1], list(imps.right_isometries()[i].itags[:2]))
            assert float((al - imps.left_isometries()[i]).norm()) < 1e-12
            assert float((ar - imps.right_isometries()[i]).norm()) < 1e-12

    def test_center_is_recorded(self, spin_space):
        imps = _gaugeable_imps(spin_space, 4)
        imps.canonical()
        imps.set_canonical(
            imps.left_isometries(),
            imps.right_isometries(),
            [imps.bond_matrix(k) for k in range(imps.N)],
            target=-1,
        )
        assert imps.center == 3

    def test_wrong_length_is_rejected(self, spin_space):
        imps = _gaugeable_imps(spin_space, 4)
        imps.canonical()
        with pytest.raises(ValueError, match='bond_matrices must have 4 entries'):
            imps.set_canonical(
                imps.left_isometries(), imps.right_isometries(), [imps.bond_matrix(0)],
            )

    def test_out_of_range_target_is_rejected(self, spin_space):
        imps = _gaugeable_imps(spin_space, 2)
        imps.canonical()
        with pytest.raises(IndexError, match='out of range'):
            imps.set_canonical(
                imps.left_isometries(),
                imps.right_isometries(),
                [imps.bond_matrix(k) for k in range(imps.N)],
                target=5,
            )


class TestCanonicalKnownStates:
    """States whose canonical form is known in closed form."""

    def test_dimer_schmidt_spectrum(self, spin_space):
        # Bond 0 lies inside no singlet and bond 1 cuts exactly one, so the
        # spectra are [1] and [1/sqrt(2), 1/sqrt(2)] with nothing in between.
        imps = _dimer_imps(spin_space)
        imps.canonical()
        assert imps.schmidt_values(0) == pytest.approx([1.0])
        assert imps.schmidt_values(1) == pytest.approx(
            [1.0 / math.sqrt(2.0)] * 2
        )

    @pytest.mark.parametrize('N', [2, 4])
    def test_product_state_is_unentangled(self, spin_space, N):
        imps = _neel_imps(spin_space, N)
        imps.canonical()
        for bond in range(N):
            assert imps.schmidt_values(bond) == pytest.approx([1.0])


class TestCanonicalFailures:
    """Gauge fixing must refuse instead of handing back an inconsistent state."""

    def test_two_cycle_is_reported(self, spin_space):
        # A uniform bond index mixes both charge parities, which the odd
        # physical charges then swap, so the iteration alternates forever.
        with pytest.raises(ValueError, match='two-cycle'):
            _imps(spin_space, 3).canonical()

    def test_zero_amplitude_cell_is_reported(self, spin_space):
        # Even bond charges are unreachable from each other through odd
        # physical ones, so every tensor in this cell is identically zero.
        with pytest.raises(ValueError, match='no amplitude'):
            _imps(spin_space, 2, sectors=(-2, 0, 2)).canonical()

    def test_iteration_cap_is_reported(self, spin_space):
        with pytest.raises(ValueError, match='did not converge in 2 sweeps'):
            _gaugeable_imps(spin_space, 4).canonical(maxiter=2)

    @pytest.mark.parametrize('target', [4, -5])
    def test_target_out_of_range(self, spin_space, target):
        with pytest.raises(IndexError, match='out of range'):
            _gaugeable_imps(spin_space, 4).canonical(target=target)

    @pytest.mark.parametrize(
        'call',
        [
            lambda m: m.bond_matrix(0),
            lambda m: m.left_isometries(),
            lambda m: m.right_isometries(),
            lambda m: m.center_tensor(0),
            lambda m: m.schmidt_values(0),
        ],
    )
    def test_accessors_require_canonical(self, spin_space, call):
        with pytest.raises(ValueError, match='not gauge fixed'):
            call(_gaugeable_imps(spin_space, 2))


class TestCanonicalLifetime:
    """The gauge must not outlive the tensors it describes."""

    def test_setitem_discards_the_gauge(self, spin_space):
        imps = _gaugeable_imps(spin_space, 2)
        imps.canonical()
        imps[0] = imps[0]
        assert imps.center is None
        with pytest.raises(ValueError, match='not gauge fixed'):
            imps.bond_matrix(0)

    def test_serialize_roundtrip_keeps_the_gauge(self, spin_space):
        imps = _gaugeable_imps(spin_space, 2)
        imps.canonical(target=1)
        restored = iNetwork.deserialize(imps.serialize())
        assert restored.center == 1
        for bond in range(imps.N):
            assert restored.schmidt_values(bond) == pytest.approx(
                imps.schmidt_values(bond)
            )
        for before, after in zip(imps.left_isometries(), restored.left_isometries()):
            assert float((before - after).norm()) < 1e-12

    def test_serialize_roundtrip_without_a_gauge(self, spin_space):
        restored = iNetwork.deserialize(_gaugeable_imps(spin_space, 2).serialize())
        with pytest.raises(ValueError, match='not gauge fixed'):
            restored.bond_matrix(0)

    def test_to_dtype_carries_the_gauge(self, spin_space):
        imps = _gaugeable_imps(spin_space, 2)
        imps.canonical()
        imps.to(dtype=torch.complex128)
        assert imps.bond_matrix(0).dtype == torch.complex128
        assert all(t.dtype == torch.complex128 for t in imps.left_isometries())


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

class TestRepr:

    def test_imps_repr_marks_repetition(self, spin_space):
        text = repr(_imps(spin_space, 3))
        assert 'Infinite Matrix Product State (iMPS)' in text
        assert '···' in text
        assert 'cell:   3' in text

    def test_impo_repr(self, spin_space):
        text = repr(_impo(spin_space, 2))
        assert 'Infinite Matrix Product Operator (iMPO)' in text

    def test_inetwork_repr_is_compact(self, spin_space):
        # The bare base class has no diagram renderer; it falls back to the
        # one-line form that reports all N bonds.
        imps = _imps(spin_space, 3)
        text = repr(iNetwork(list(imps), itag_prefix='A'))
        assert text.startswith('iNetwork(N=3,')
        assert text.count('-') == 2


# ---------------------------------------------------------------------------
# iMPO.compact
# ---------------------------------------------------------------------------

class TestIMPOCompact:
    """Interior-preserving compression of upper-triangular Hamiltonian iMPOs."""

    def _mg_impo(self, symmetry='U1', N=2, trunc=None):
        """Build a Majumdar-Ghosh iMPO whose NN and NNN terms share a prefix."""
        cfg = {
            'geometry': {
                'lattice': 'chain', 'lx': N, 'bcx': 'IBC', 'n2x': True, 'n3x': True,
            },
            'model': {
                'category': 'bosonic', 'label': 'Heisenberg',
                'symmetry': symmetry, 'spin': 0.5, 'J': 1.0, 'Jp': 0.5,
            },
        }
        intrs, spc, geo = build_interaction(cfg)
        return build_ihamiltonian(intrs, geo.L, spc, trunc=trunc)

    def test_compact_compresses_raw_majumdar_ghosh(self, spin_space):
        """Compacting a raw Majumdar-Ghosh iMPO reduces [11, 11] to [8, 8]."""
        # Build without truncation so NN and NNN keep separate spin channels.
        impo = self._mg_impo('U1', N=2, trunc={'thresh': 0})
        assert impo.bond_dims == [11, 11]

        spc, ops = spin_space
        mps = init_mps(6, spc, ops, bond_dim=8, seed=4)
        ref = observe(mps, window_mpo(impo, 6))

        # Interior compression merges the shared leading S4 channel.
        impo.compact()
        assert impo.bond_dims == [8, 8]
        assert observe(mps, window_mpo(impo, 6)) == pytest.approx(ref, abs=1e-12)

    def test_compact_zero_thresh_is_noop(self):
        """Passing exact thresh=0 leaves the iMPO untouched."""
        impo = self._mg_impo('U1', N=2, trunc={'thresh': 0})
        before = [t.clone() for t in impo]

        impo.compact({'thresh': 0})

        assert impo.bond_dims == [11, 11]
        for orig, curr in zip(before, impo):
            assert float((orig - curr).norm()) == 0.0

    def test_compact_is_idempotent(self, spin_space):
        """Compacting an already compacted iMPO keeps dims and physics intact."""
        impo = self._mg_impo('U1', N=2)
        assert impo.bond_dims == [8, 8]

        spc, ops = spin_space
        mps = init_mps(6, spc, ops, bond_dim=8, seed=9)
        ref = observe(mps, window_mpo(impo, 6))

        impo.compact()

        assert impo.bond_dims == [8, 8]
        assert observe(mps, window_mpo(impo, 6)) == pytest.approx(ref, abs=1e-12)

    def _long_range_impo(self, couplings, trunc=None):
        """Build a one-site Heisenberg iMPO with `couplings[r - 1]` at range `r`."""
        intrs, spc, _ = build_interaction({
            'geometry': {'lattice': 'chain', 'lx': 1, 'bcx': 'IBC'},
            'model': {
                'category': 'bosonic', 'label': 'Heisenberg',
                'symmetry': 'U1', 'spin': 0.5, 'J': 1.0,
            },
        })
        stretched = []
        for intr in intrs:
            # An identity string carries the operator charge across the sites
            # between the two ends.
            charge = identity(intr.leading_tnsr.indices[1].flip())
            string = einsum('ab,rs->abrs', charge, identity(spc))
            for r, cpl in enumerate(couplings, start=1):
                term = copy.copy(intr)
                term.terminal_site = term.leading_site + r
                term.intermid_tnsr = string
                term.cpl = intr.cpl * cpl
                stretched.append(term)
        return build_ihamiltonian(stretched, 1, spc, trunc=trunc)

    @pytest.mark.parametrize("scale", [1e-8, 1e-5, 1.0, 1e5])
    def test_compact_keeps_long_range_terms_at_any_scale(self, spin_space, scale):
        """A small overall coupling does not cut the longest strings short."""
        couplings = [scale / r**2 for r in range(1, 9)]
        impo = self._long_range_impo(couplings)

        spc, ops = spin_space
        mps = init_mps(12, spc, ops, bond_dim=8, seed=3)
        raw = self._long_range_impo(couplings, trunc={'thresh': 0})
        ref = observe(mps, window_mpo(raw, 12))

        # Three spin channels on each of the eight ranges, plus start and finish.
        assert impo.bond_dims == [26]
        assert observe(mps, window_mpo(impo, 12)) == pytest.approx(ref, rel=1e-10, abs=0)

    @pytest.mark.parametrize("tail, bond_dim", [(1e-3, 26), (1e-5, 26), (1e-8, 23)])
    def test_compact_keeps_weak_long_range_tail(self, spin_space, tail, bond_dim):
        """A weak tail survives next to a nearest-neighbor term of order one.

        The tail enters the Gram matrix squared, so `1e-8` is invisible there
        in double precision although it is well above the default threshold.

        The couplings `J(a + b - 1)` form an anti-triangular matrix, whose
        smallest singular value scales as `tail**2`. At `1e-8` that one is
        below the threshold, and its spin triplet is rightly truncated.
        """
        couplings = [1.0] + [tail / r**2 for r in range(2, 9)]
        impo = self._long_range_impo(couplings)

        spc, ops = spin_space
        mps = init_mps(12, spc, ops, bond_dim=8, seed=3)
        raw = self._long_range_impo(couplings, trunc={'thresh': 0})
        ref = observe(mps, window_mpo(raw, 12))

        assert impo.bond_dims == [bond_dim]
        assert observe(mps, window_mpo(impo, 12)) == pytest.approx(ref, abs=1e-13)

    def test_compact_nkeep_caps_interior_bond(self):
        """`nkeep` caps the interior bond dimension so total dim <= nkeep + 2."""
        impo = self._mg_impo('U1', N=2, trunc={'thresh': 0})

        impo.compact({'nkeep': 3})

        assert all(d <= 5 for d in impo.bond_dims)

    def test_compact_su2(self):
        """Interior compression works for generic SU(2) symmetry."""
        from nicole import load_space

        impo = self._mg_impo('SU2', N=2, trunc={'thresh': 0})
        assert impo.bond_dims == [5, 5]

        spc, ops = load_space('Spin', 'SU2', {'J': 0.5})
        mps = init_mps(6, spc, ops, bond_dim=8, seed=2)
        ref = observe(mps, window_mpo(impo, 6))

        impo.compact()

        assert impo.bond_dims == [4, 4]
        assert observe(mps, window_mpo(impo, 6)) == pytest.approx(ref, abs=1e-12)

    def test_compact_complex128(self, spin_space):
        """Interior compression preserves complex128 tensors and expectation values."""
        impo = self._mg_impo('U1', N=2, trunc={'thresh': 0})
        impo.to(dtype=torch.complex128)

        spc, ops = spin_space
        mps = init_mps(6, spc, ops, bond_dim=8, seed=6)
        mps.to(dtype=torch.complex128)
        ref = observe(mps, window_mpo(impo, 6))

        impo.compact()

        assert impo.bond_dims == [8, 8]
        assert all(t.dtype == torch.complex128 for t in impo)
        assert observe(mps, window_mpo(impo, 6)) == pytest.approx(ref, abs=1e-12)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
    def test_compact_single_precision(self, spin_space, caplog, dtype):
        """Single precision converges and compresses with the default options."""
        couplings = [1.0 / r**2 for r in range(1, 9)]
        impo = self._long_range_impo(couplings, trunc={'thresh': 0})

        spc, ops = spin_space
        mps = init_mps(12, spc, ops, bond_dim=8, seed=3)
        ref = observe(mps, window_mpo(impo, 12))

        impo.to(dtype=dtype)
        with caplog.at_level('WARNING', logger='alice.network.compaction'):
            impo.compact()

        # Neither sweep may run into its budget on a finite-range Hamiltonian.
        assert not caplog.records
        assert impo.bond_dims == [26]
        assert all(t.dtype == dtype for t in impo)

        # Measure in double precision so that only the compression is tested.
        impo.to(dtype=torch.promote_types(dtype, torch.float64))
        mps.to(dtype=impo[0].dtype)
        assert observe(mps, window_mpo(impo, 12)) == pytest.approx(ref, rel=1e-5)

    @pytest.mark.parametrize("device", [
        pytest.param('cuda', marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA is not available")),
        pytest.param('mps', marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="MPS is not available")),
    ])
    @pytest.mark.parametrize("symmetry, bond_dim", [('U1', 8), ('SU2', 4)])
    def test_compact_stays_on_device(self, device, symmetry, bond_dim):
        """An iMPO away from the default device is compressed where it lives."""
        impo = self._mg_impo(symmetry, N=2, trunc={'thresh': 0})
        # MPS has no double precision, so the comparison runs in single.
        impo.to(device=device, dtype=torch.float32)

        impo.compact({'thresh': 1e-5})

        assert impo.bond_dims == [bond_dim, bond_dim]
        assert all(t.device.type == device for t in impo)
        assert all(t.dtype == torch.float32 for t in impo)

    def test_compact_rejects_random_impo(self, spin_space):
        """A random non-Hamiltonian iMPO cannot be compacted as an automaton."""
        with pytest.raises(ValueError):
            _impo(spin_space, 2).compact()

    def test_compact_rejects_small_vacuum_sector(self, spin_space):
        """Bonds with vacuum sector dim < 2 lack start/finish channels."""
        Spc, _ = spin_space
        bulk = _bond(Spc.group, (0,), dim=1)
        tensors = [
            Tensor.random(
                [bulk, bulk.flip(), Spc, Spc.flip()],
                seed=i,
                itags=[f'W{i % 2:02d}', f'W{(i + 1) % 2:02d}', f's{i:02d}', f's{i:02d}'],
            )
            for i in range(2)
        ]

        with pytest.raises(ValueError, match='vacuum'):
            iMPO(tensors).compact()

    def test_compact_rejects_nonzero_lower_triangle(self):
        """Breaking upper-triangularity is detected and rejected."""
        impo = self._mg_impo('U1', N=2)
        w0 = impo[0].clone()

        # Perturb the (finish, start) entry inside the vacuum-vacuum block.
        for key, blk in w0.data.items():
            if key[0] == 0 and key[1] == 0:
                blk[-1, 0, :, :] = 0.5
        impo[0] = w0

        with pytest.raises(ValueError, match='upper-triangular'):
            impo.compact()

    def test_compact_rejects_non_identity_corner(self):
        """Scaling the (start, start) identity corner is detected and rejected."""
        impo = self._mg_impo('U1', N=2)
        w0 = impo[0].clone()

        # Break the diagonal identity in the (start, start) vacuum slot.
        for key, blk in w0.data.items():
            if key[0] == 0 and key[1] == 0:
                blk[0, 0, :, :] *= 2.0
        impo[0] = w0

        with pytest.raises(ValueError, match='identity'):
            impo.compact()
