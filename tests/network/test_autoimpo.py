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


"""Tests for the infinite AutoMPO finite-state-automaton builder.

The central check compares a finite window cut from the infinite MPO against
the finite MPO built term by term for the same open chain. The two encode the
same operator, so every expectation value must agree to machine precision.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import pytest
import torch
from nicole import Direction, Tensor, einsum, identity, load_space

from alice.network import (
    Interaction,
    Interaction1Site,
    Interaction2Site,
    InteractionNSite,
    boundary_vectors,
    build_hamiltonian,
    build_ihamiltonian,
    build_interaction,
    iMPO,
    init_mps,
    observe,
    window_mpo,
)
from alice.physics.system import build_bosonic, build_fermionic


@pytest.fixture(autouse=True)
def _quiet(caplog):
    with caplog.at_level(logging.WARNING, logger='alice'):
        yield


# ---------------------------------------------------------------------------
# Model configurations
# ---------------------------------------------------------------------------

# Each entry is (model config, load_space arguments) for a model whose infinite
# MPO must reproduce the corresponding finite one.
MODELS = {
    'heisenberg_u1': (
        dict(category='bosonic', label='Heisenberg', symmetry='U1', spin=0.5, J=1.0),
        ('Spin', 'U1', {'J': 0.5}),
        False,
    ),
    'heisenberg_su2': (
        dict(category='bosonic', label='Heisenberg', symmetry='SU2', spin=0.5, J=1.0),
        ('Spin', 'SU2', {'J': 0.5}),
        False,
    ),
    'heisenberg_s1': (
        dict(category='bosonic', label='Heisenberg', symmetry='U1', spin=1.0, J=1.0),
        ('Spin', 'U1', {'J': 1.0}),
        False,
    ),
    'majumdar_ghosh': (
        dict(category='bosonic', label='Heisenberg', symmetry='U1',
             spin=0.5, J=1.0, Jp=0.5),
        ('Spin', 'U1', {'J': 0.5}),
        True,
    ),
    'free_fermion': (
        dict(category='fermionic', label='FreeFermion', symmetry='U1', t=1.0),
        ('Ferm', 'U1'),
        False,
    ),
    'free_fermion_nnn': (
        dict(category='fermionic', label='FreeFermion', symmetry='U1',
             t=1.0, tp=0.3, mu=0.7),
        ('Ferm', 'U1'),
        True,
    ),
    'hubbard': (
        dict(category='conductor', label='Hubbard', symmetry='U1,U1', t=1.0, U=4.0),
        ('Band', 'U1,U1'),
        False,
    ),
}


def _geo_cfg(lx, bcx, n3x):
    return {'lattice': 'chain', 'lx': lx, 'bcx': bcx, 'n2x': True, 'n3x': n3x}


def _build_inf(key, N, trunc=None):
    """Build the infinite MPO for a named model with unit cell size `N`."""
    model, _, n3x = MODELS[key]
    intrs, spc, geo = build_interaction(
        {'geometry': _geo_cfg(N, 'IBC', n3x), 'model': model}
    )
    return build_ihamiltonian(intrs, geo.L, spc, trunc=trunc)


def _build_fin(key, L):
    """Build the finite open-boundary MPO for a named model on `L` sites."""
    model, _, n3x = MODELS[key]
    intrs, spc, geo = build_interaction(
        {'geometry': _geo_cfg(L, 'OBC', n3x), 'model': model}
    )
    return build_hamiltonian(intrs, geo.L, spc)


# ---------------------------------------------------------------------------
# Equivalence with the finite MPO
# ---------------------------------------------------------------------------

class TestWindowMatchesFinite:
    """A capped window of the infinite MPO is the finite open-chain MPO."""

    @pytest.mark.parametrize("key", list(MODELS))
    @pytest.mark.parametrize("N", [1, 2, 3])
    def test_expectation_values_agree(self, key, N):
        """Window and finite MPO give identical expectation values."""
        L = 6
        model, space, _ = MODELS[key]
        window = window_mpo(_build_inf(key, N), L)
        finite = _build_fin(key, L)

        spc, ops = load_space(*space)
        for seed in (1, 2, 3):
            mps = init_mps(L, spc, ops, bond_dim=10, seed=seed)
            got = observe(mps, window)
            ref = observe(mps, finite)
            assert got == pytest.approx(ref, rel=1e-10, abs=1e-12)

    @pytest.mark.parametrize("L", [2, 3, 4, 7, 9])
    def test_window_length_independence(self, L):
        """Windows of any length reproduce the finite chain of that length."""
        window = window_mpo(_build_inf('heisenberg_u1', 2), L)
        finite = _build_fin('heisenberg_u1', L)

        spc, ops = load_space('Spin', 'U1', {'J': 0.5})
        mps = init_mps(L, spc, ops, bond_dim=10, seed=7)
        assert observe(mps, window) == pytest.approx(observe(mps, finite), abs=1e-12)

    def test_window_shorter_than_unit_cell(self):
        """A window may be shorter than the unit cell it was cut from."""
        window = window_mpo(_build_inf('heisenberg_u1', 4), 2)
        finite = _build_fin('heisenberg_u1', 2)

        spc, ops = load_space('Spin', 'U1', {'J': 0.5})
        mps = init_mps(2, spc, ops, bond_dim=4, seed=3)
        assert observe(mps, window) == pytest.approx(observe(mps, finite), abs=1e-12)

    @pytest.mark.parametrize("N", [1, 2, 3, 4, 6])
    def test_unit_cell_size_independence(self, N):
        """The operator does not depend on how the unit cell was chosen."""
        L = 8
        window = window_mpo(_build_inf('heisenberg_u1', N), L)
        finite = _build_fin('heisenberg_u1', L)

        spc, ops = load_space('Spin', 'U1', {'J': 0.5})
        mps = init_mps(L, spc, ops, bond_dim=10, seed=11)
        assert observe(mps, window) == pytest.approx(observe(mps, finite), abs=1e-12)


# ---------------------------------------------------------------------------
# Cell tiling and structure
# ---------------------------------------------------------------------------

class TestCellStructure:
    """Shape, itags and bond matching across the unit cell."""

    @pytest.mark.parametrize("N", [1, 2, 3, 5])
    def test_is_impo_of_right_length(self, N):
        """The builder returns an iMPO with one tensor per unit-cell site."""
        impo = _build_inf('heisenberg_u1', N)
        assert isinstance(impo, iMPO)
        assert impo.N == N
        assert len(impo.bond_dims) == N

    @pytest.mark.parametrize("N", [1, 2, 3, 5])
    def test_cell_boundary_bond_matches(self, N):
        """The last tensor's right index is dual to the first tensor's left."""
        impo = _build_inf('heisenberg_u1', N)
        right = impo[N - 1].indices[1]
        left  = impo[0].indices[0]
        assert right.flip() == left
        assert impo[N - 1].itags[1] == impo[0].itags[0]

    @pytest.mark.parametrize("N", [1, 2, 3, 5])
    def test_bond_itags_wrap(self, N):
        """Bond itags are numbered modulo the unit-cell size."""
        impo = _build_inf('heisenberg_u1', N)
        ndigits = max(2, len(str(N)))
        for i in range(N):
            assert impo[i].itags[0] == f'W{i:0{ndigits}d}'
            assert impo[i].itags[1] == f'W{(i + 1) % N:0{ndigits}d}'

    @pytest.mark.parametrize("N", [1, 2, 3, 5])
    def test_physical_itags(self, N):
        """Both physical axes of a site carry that site's physical itag."""
        impo = _build_inf('heisenberg_u1', N)
        for i in range(N):
            assert impo[i].itags[2] == f's{i:02d}'
            assert impo[i].itags[3] == f's{i:02d}'

    @pytest.mark.parametrize("N", [1, 2, 3, 5])
    def test_bond_dim_uniform_for_uniform_model(self, N):
        """A translationally invariant model has one bond dimension."""
        impo = _build_inf('heisenberg_u1', N)
        assert len(set(impo.bond_dims)) == 1

    def test_nearest_neighbor_bond_dim(self):
        """A single NN interaction with 3 operators gives bond dimension 5."""
        # One start channel, three operator channels (S+, Sz, S-), one finish.
        assert _build_inf('heisenberg_u1', 2).bond_dims == [5, 5]

    def test_su2_bond_dim(self):
        """Under SU(2) the three spin channels fuse into one spin-1 channel."""
        assert _build_inf('heisenberg_su2', 2).bond_dims == [3, 3]

    def test_next_nearest_neighbor_bond_dim(self):
        """NNN terms share the leading spin channel under default compression."""
        # Default exact compression merges the shared S4 prefix: 2 + 3 + 3 = 8.
        assert _build_inf('majumdar_ghosh', 2).bond_dims == [8, 8]
        # Exact zero threshold keeps the raw automaton: start + 3 (NN) + 6 (NNN) + finish.
        assert _build_inf('majumdar_ghosh', 2, trunc={'thresh': 0}).bond_dims == [11, 11]


# ---------------------------------------------------------------------------
# Charge conservation
# ---------------------------------------------------------------------------

class TestChargeConservation:
    """Symmetry structure of the assembled tensors."""

    @pytest.mark.parametrize("key", list(MODELS))
    @pytest.mark.parametrize("N", [1, 2, 3])
    def test_every_block_is_admissible(self, key, N):
        """Nicole validates charge conservation, so construction must succeed."""
        impo = _build_inf(key, N)
        for tensor in impo:
            assert len(tensor.data) > 0

    @pytest.mark.parametrize("key", ['heisenberg_u1', 'free_fermion', 'hubbard'])
    def test_boundary_channels_are_in_the_vacuum_sector(self, key):
        """Start and finish channels carry no charge, so a window is neutral."""
        impo = _build_inf(key, 2)
        start, finish = boundary_vectors(impo)
        # One admissible block each: the trivial cap forces the vacuum sector.
        assert len(start.data) == 1
        assert len(finish.data) == 1

    def test_bond_sectors_match_across_the_cell(self):
        """Sectors agree on the bond onto the next cell, so the cell tiles."""
        impo = _build_inf('hubbard', 3)
        for i in range(impo.N):
            j = (i + 1) % impo.N
            assert impo[i].indices[1].flip() == impo[j].indices[0]


# ---------------------------------------------------------------------------
# Boundary vectors
# ---------------------------------------------------------------------------

class TestBoundaryVectors:
    """Selector vectors that cap the automaton at a chosen bond."""

    def test_shapes_and_itags(self):
        """Start leads with the cap axis; finish trails with it."""
        impo = _build_inf('heisenberg_u1', 2)
        start, finish = boundary_vectors(impo, bond=0)
        assert start.itags == ('_cap_', impo[0].itags[0])
        assert finish.itags == (impo[1].itags[1], '_cap_')

    @pytest.mark.parametrize("bond", [0, 1, 2, 3, -1])
    def test_bond_taken_modulo_unit_cell(self, bond):
        """Any bond index is valid; it is taken modulo the unit cell."""
        impo = _build_inf('heisenberg_u1', 2)
        start, finish = boundary_vectors(impo, bond=bond)
        assert start.itags[1] == impo[bond % 2].itags[0]

    def test_single_unit_entry(self):
        """Each selector picks exactly one automaton channel."""
        impo = _build_inf('heisenberg_u1', 2)
        for vec in boundary_vectors(impo):
            total = sum(float(blk.abs().sum()) for blk in vec.data.values())
            assert total == pytest.approx(1.0)

    @pytest.mark.parametrize("device", [
        pytest.param('cuda', marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA is not available")),
        pytest.param('mps', marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="MPS is not available")),
    ])
    @pytest.mark.parametrize("key", ['heisenberg_u1', 'heisenberg_su2'])
    def test_selectors_follow_the_device(self, device, key):
        """Selectors and windows live where the iMPO does and match the CPU ones."""
        impo = _build_inf(key, 2)
        # MPS has no double precision, so the comparison runs in single.
        impo.to(dtype=torch.float32)
        ref = window_mpo(impo, 4)

        impo.to(device=device)
        window = window_mpo(impo, 4)

        assert all(v.device.type == device for v in boundary_vectors(impo))
        assert all(W.device.type == device for W in window)
        for W, W_ref in zip(window, ref):
            assert float((W.to(device='cpu') - W_ref).norm()) < 1e-6


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class TestValidation:
    """Rejections for inputs the automaton cannot express."""

    def _spc(self):
        _, spc, _ = build_interaction({
            'geometry': _geo_cfg(2, 'IBC', False),
            'model': MODELS['heisenberg_u1'][0],
        })
        return spc

    def _intrs(self, N=2):
        intrs, _, _ = build_interaction({
            'geometry': _geo_cfg(N, 'IBC', False),
            'model': MODELS['heisenberg_u1'][0],
        })
        return intrs

    def test_leading_site_outside_unit_cell(self):
        """A leading site must index into the unit cell."""
        intrs = self._intrs()
        intrs[0].leading_site = 5
        with pytest.raises(ValueError, match='leading_site'):
            build_ihamiltonian(intrs, 2, self._spc())

    def test_non_positive_span(self):
        """An interaction must reach forward by at least one site."""
        intrs = self._intrs()
        intrs[0].terminal_site = intrs[0].leading_site
        with pytest.raises(ValueError, match='span'):
            build_ihamiltonian(intrs, 2, self._spc())

    def test_unsupported_interaction_type_rejected(self):
        """Unknown Interaction subclasses are rejected with TypeError."""
        @dataclass
        class InteractionUnknown(Interaction):
            pass

        intrs = self._intrs()
        intrs.append(InteractionUnknown(cpl=1.0))
        with pytest.raises(TypeError, match='InteractionUnknown'):
            build_ihamiltonian(intrs, 2, self._spc())

    def test_missing_tensors_rejected(self):
        """An active interaction must carry its operator tensors."""
        intrs = self._intrs()
        intrs[0].leading_tnsr = None
        with pytest.raises(ValueError, match='leading_tnsr'):
            build_ihamiltonian(intrs, 2, self._spc())

    def test_zero_coupling_interactions_are_dropped(self):
        """A zero coupling contributes no channel, shrinking the bond."""
        intrs = self._intrs()
        for intr in intrs:
            intr.cpl = 0.0
        impo = build_ihamiltonian(intrs, 2, self._spc())
        # Only the start and finish channels survive.
        assert impo.bond_dims == [2, 2]

    def test_identity_only_mpo_measures_norm(self):
        """With no interactions the MPO is the identity on every window."""
        intrs = self._intrs()
        for intr in intrs:
            intr.cpl = 0.0
        impo = build_ihamiltonian(intrs, 2, self._spc())

        spc, ops = load_space('Spin', 'U1', {'J': 0.5})
        mps = init_mps(6, spc, ops, bond_dim=8, seed=5)
        assert observe(mps, window_mpo(impo, 6)) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Long-range interactions
# ---------------------------------------------------------------------------

class TestLongRange:
    """Interactions reaching several unit cells ahead.

    The chain geometry only emits ranges 1 and 2, so these build their own
    interaction lists by stretching a next-nearest-neighbor template, which
    already carries the `intermid_tnsr` a multi-bond string needs.
    """

    # Heisenberg with a J' term, so the geometry emits range-2 bonds.
    _MODEL = MODELS['majumdar_ghosh'][0]

    def _template(self, L):
        """A range-2 interaction with all three operator tensors populated."""
        intrs, spc, _ = build_interaction(
            {'geometry': _geo_cfg(L, 'OBC', True), 'model': self._MODEL}
        )
        nnn = [i for i in intrs if 'NNN' in i.label]
        return nnn[0], spc

    def _stretch(self, template, sites, span):
        """Copy `template` onto each leading site, reaching `span` sites ahead."""
        copies = []
        for site in sites:
            intr = Interaction2Site(
                label=list(template.label),
                leading_site=site,
                terminal_site=site + span,
                cpl=template.cpl,
            )
            intr.leading_tnsr  = template.leading_tnsr
            intr.terminal_tnsr = template.terminal_tnsr
            intr.intermid_tnsr = template.intermid_tnsr
            copies.append(intr)
        return copies

    @pytest.mark.parametrize("span", [1, 2, 3, 4, 5])
    @pytest.mark.parametrize("N", [1, 2, 3])
    def test_long_range_term_matches_finite(self, span, N):
        """Interactions of any span reproduce their finite counterpart."""
        L = 8
        template, spc = self._template(L)

        impo = build_ihamiltonian(
            self._stretch(template, range(N), span), N, spc
        )
        finite = build_hamiltonian(
            self._stretch(template, range(L - span), span), L, spc
        )

        pspc, ops = load_space(*MODELS['majumdar_ghosh'][1])
        mps = init_mps(L, pspc, ops, bond_dim=10, seed=13)
        assert observe(mps, window_mpo(impo, L)) == pytest.approx(
            observe(mps, finite), abs=1e-11
        )

    @pytest.mark.parametrize("span", [1, 2, 3, 4])
    def test_span_grows_the_bond(self, span):
        """A span of d holds the operator string across d bonds."""
        template, spc = self._template(8)
        impo = build_ihamiltonian(self._stretch(template, [0], span), 1, spc)
        # Start and finish, plus the 3-dimensional spin channel on each of the
        # d bonds the string has to cross.
        assert impo.bond_dims == [2 + 3 * span]


# ---------------------------------------------------------------------------
# Fermionic N-site window helpers
# ---------------------------------------------------------------------------

def _make_leading4(op3: Tensor) -> Tensor:
    """Wrap a 3-axis `(bra, ket, op_OUT)` operator with a trivial left IN bond."""
    op4 = op3.clone()
    op4.insert_index(0, direction=Direction.IN, itag='_aux_')
    return op4.permute([0, 3, 1, 2])


def _make_terminal4(op3: Tensor) -> Tensor:
    """Wrap a 3-axis `(bra, ket, op_IN)` operator with a trivial right OUT bond."""
    op4 = op3.clone()
    op4.insert_index(3, direction=Direction.OUT, itag='_aux_')
    return op4.permute([2, 3, 0, 1])


def _make_intermid4(string_op: Tensor, leading_tnsr: Tensor) -> Tensor:
    """Dress `string_op(r, s)` with an identity over `leading_tnsr`'s op bond."""
    op_idx_out = leading_tnsr.indices[1]
    op_id = identity(op_idx_out.flip())
    return einsum('op,rs->oprs', op_id, string_op)


def _fermion_channels(ops):
    """Build single-channel fermionic MPO templates matching `test_autompo.py`."""
    c4 = _make_leading4(ops['C'])
    c4dag = _make_terminal4(ops['Cd'])
    f4 = _make_leading4(ops['F'])
    f4dag = _make_terminal4(ops['Fd'])

    return {
        'C4': c4, 'C4dag': c4dag, 'C4mid': _make_intermid4(ops['Z'], c4),
        'F4': f4, 'F4dag': f4dag, 'F4mid': _make_intermid4(ops['Z'], f4),
        'I4': ops['I4'], 'N4': ops['N4'],
        'G4': ops['G4'], 'G4dag': ops['G4dag'], 'Z4mid': ops['Z4mid'],
    }


def _onebody_window(i: int, j: int, ch: dict) -> list:
    """Build a contiguous MPO window for the one-body channel `c†_j c_i`."""
    if i == j:
        return [ch['N4'].clone()]

    left, right = (i, j) if i < j else (j, i)
    span = right - left + 1

    # Select F4 (annihilate left, create right) or C4 (create left, annihilate right).
    if j > i:
        leading, mid, terminal = ch['F4'], ch['F4mid'], ch['F4dag']
    else:
        leading, mid, terminal = ch['C4'], ch['C4mid'], ch['C4dag']

    window = [leading.clone()]
    for _ in range(span - 2):
        window.append(mid.clone())
    window.append(terminal.clone())
    return window


def _four_op_window(m: int, n: int, k: int, j: int, ch: dict) -> list:
    """Concatenate two disjoint one-body windows for `(c†_m c_j)(c†_n c_k)`."""
    a_hi = max(m, j)
    b_lo = min(n, k)
    assert a_hi < b_lo

    win_a = _onebody_window(j, m, ch)
    win_b = _onebody_window(k, n, ch)
    gap = [ch['I4'].clone() for _ in range(b_lo - a_hi - 1)]
    return win_a + gap + win_b


def _tile_nsite_finite(cell_intrs, N: int, L: int):
    """Replicate unit-cell `InteractionNSite` terms across an open chain of length `L`."""
    fin = []
    for intr in cell_intrs:
        for shift in range(0, L, N):
            shifted = [s + shift for s in intr.sites]
            if max(shifted) < L:
                fin.append(InteractionNSite(
                    cpl=intr.cpl,
                    label=list(intr.label),
                    sites=shifted,
                    tnsrs=[t.clone() for t in intr.tnsrs],
                ))
    return fin


@pytest.fixture(scope='module')
def ferm_u1():
    spc, ops = build_fermionic('U1')
    return spc, ops, _fermion_channels(ops)


# ---------------------------------------------------------------------------
# InteractionNSite validation
# ---------------------------------------------------------------------------

class TestInteractionNSiteValidation:
    """Validation errors for malformed InteractionNSite inputs."""

    def test_empty_sites_rejected(self, ferm_u1):
        spc, _, _ = ferm_u1
        intr = InteractionNSite(cpl=1.0, sites=[], tnsrs=[])
        with pytest.raises(ValueError, match='empty sites'):
            build_ihamiltonian([intr], 2, spc)

    def test_negative_min_site_rejected(self, ferm_u1):
        spc, ops, _ = ferm_u1
        intr = InteractionNSite(cpl=1.0, sites=[-1, 0], tnsrs=[ops['I4']] * 2)
        with pytest.raises(ValueError, match='min\\(sites\\)'):
            build_ihamiltonian([intr], 2, spc)

    def test_min_site_past_unit_cell_rejected(self, ferm_u1):
        spc, ops, _ = ferm_u1
        intr = InteractionNSite(cpl=1.0, sites=[2, 3], tnsrs=[ops['I4']] * 2)
        with pytest.raises(ValueError, match='min\\(sites\\)'):
            build_ihamiltonian([intr], 2, spc)

    def test_tnsrs_none_rejected(self, ferm_u1):
        spc, _, _ = ferm_u1
        intr = InteractionNSite(cpl=1.0, sites=[0, 1, 2], tnsrs=None)
        with pytest.raises(ValueError, match='tnsrs=None'):
            build_ihamiltonian([intr], 2, spc)

    def test_wrong_window_length_rejected(self, ferm_u1):
        spc, ops, _ = ferm_u1
        intr = InteractionNSite(cpl=1.0, sites=[0, 3], tnsrs=[ops['I4']] * 2)
        with pytest.raises(ValueError, match='len\\(tnsrs\\)'):
            build_ihamiltonian([intr], 2, spc)

    def test_wrong_tensor_rank_rejected(self, ferm_u1):
        spc, ops, _ = ferm_u1
        intr = InteractionNSite(cpl=1.0, sites=[0], tnsrs=[ops['F']])
        with pytest.raises(ValueError, match='4 axes'):
            build_ihamiltonian([intr], 2, spc)

    def test_mismatched_physical_space_rejected(self, ferm_u1):
        spc, _, _ = ferm_u1
        _, spin_ops = build_bosonic('U1', spin=1.0)
        intr = InteractionNSite(cpl=1.0, sites=[0], tnsrs=[spin_ops['I4']])
        with pytest.raises(ValueError, match='physical indices'):
            build_ihamiltonian([intr], 2, spc)

    def test_nontrivial_outer_left_bond_rejected(self, ferm_u1):
        spc, _, ch = ferm_u1
        intr = InteractionNSite(cpl=1.0, sites=[0, 1], tnsrs=[ch['C4dag'], ch['I4']])
        with pytest.raises(ValueError, match='left bond'):
            build_ihamiltonian([intr], 2, spc)

    def test_nontrivial_outer_right_bond_rejected(self, ferm_u1):
        spc, _, ch = ferm_u1
        intr = InteractionNSite(cpl=1.0, sites=[0, 1], tnsrs=[ch['I4'], ch['C4']])
        with pytest.raises(ValueError, match='right bond'):
            build_ihamiltonian([intr], 2, spc)

    def test_mismatched_internal_bond_sectors_rejected(self, ferm_u1):
        spc, _, ch = ferm_u1
        # C4 right bond carries charge +1; F4dag left bond carries charge -1.
        intr = InteractionNSite(cpl=1.0, sites=[0, 1], tnsrs=[ch['C4'], ch['F4dag']])
        with pytest.raises(ValueError, match='sector mismatch'):
            build_ihamiltonian([intr], 2, spc)


# ---------------------------------------------------------------------------
# Generic InteractionNSite support
# ---------------------------------------------------------------------------

class TestInteractionNSite:
    """Infinite MPO construction from arbitrary InteractionNSite terms."""

    def test_single_site_nsite_matches_1site(self, ferm_u1):
        """A 1-site InteractionNSite behaves identically to Interaction1Site."""
        spc, _, ch = ferm_u1
        intrs_n = [
            InteractionNSite(cpl=0.7, sites=[0], tnsrs=[ch['N4'].clone()]),
            InteractionNSite(cpl=-0.3, sites=[1], tnsrs=[ch['N4'].clone()]),
        ]
        intrs_1 = [
            Interaction1Site(cpl=0.7, site=0, tnsr=ch['N4'].clone()),
            Interaction1Site(cpl=-0.3, site=1, tnsr=ch['N4'].clone()),
        ]
        impo_n = build_ihamiltonian(intrs_n, 2, spc)
        impo_1 = build_ihamiltonian(intrs_1, 2, spc)
        assert impo_n.bond_dims == [2, 2]

        pspc, pops = load_space('Ferm', 'U1')
        mps = init_mps(6, pspc, pops, bond_dim=8, seed=1)
        assert observe(mps, window_mpo(impo_n, 6)) == pytest.approx(
            observe(mps, window_mpo(impo_1, 6)), abs=1e-12,
        )

    @pytest.mark.parametrize("N", [1, 2, 3])
    def test_four_fermion_dens_and_pair_match_finite(self, ferm_u1, N):
        """Contiguous, gapped, and unsorted 4-fermion windows match finite MPO."""
        spc, _, ch = ferm_u1
        L = 8
        cell_intrs = []
        for s in range(N):
            # Density-density n_s n_{s+2} (gapped).
            cell_intrs.append(InteractionNSite(
                cpl=0.6, label=['DENS'], sites=[s, s + 2],
                tnsrs=[ch['N4'].clone(), ch['I4'].clone(), ch['N4'].clone()],
            ))
            # Pair p>0 with unsorted sites: [s+1, s+2, s+3, s] (min=s).
            cell_intrs.append(InteractionNSite(
                cpl=0.4, label=['PAIR+'], sites=[s + 1, s + 2, s + 3, s],
                tnsrs=_four_op_window(s + 1, s + 2, s + 3, s, ch),
            ))
            # Pair p<0 with gap: [s, s+4, s+3, s+1].
            cell_intrs.append(InteractionNSite(
                cpl=-0.25, label=['PAIR-'], sites=[s, s + 4, s + 3, s + 1],
                tnsrs=_four_op_window(s, s + 4, s + 3, s + 1, ch),
            ))

        impo = build_ihamiltonian(cell_intrs, N, spc)
        impo_raw = build_ihamiltonian(cell_intrs, N, spc, trunc={'thresh': 0})
        fin = build_hamiltonian(_tile_nsite_finite(cell_intrs, N, L), L, spc)

        pspc, pops = load_space('Ferm', 'U1')
        for seed in (1, 2, 3):
            mps = init_mps(L, pspc, pops, bond_dim=10, seed=seed)
            ref = observe(mps, fin)
            assert observe(mps, window_mpo(impo, L)) == pytest.approx(ref, abs=1e-11)
            assert observe(mps, window_mpo(impo_raw, L)) == pytest.approx(ref, abs=1e-11)

    @pytest.mark.parametrize("N", [1, 2])
    def test_multi_cell_span_and_multisector_internal_bond(self, ferm_u1, N):
        """Windows spanning several cells with dim > 1 multi-sector internal bonds."""
        spc, _, ch = ferm_u1
        L = 8
        # G4 -> Z4mid -> Z4mid -> G4dag has a dim-2 multi-sector internal bond (+1, -1)
        # and spans 4 sites (crossing 4 cells for N=1 and 2 cells for N=2).
        cell_intrs = []
        for s in range(N):
            win = [
                ch['G4'].clone(),
                ch['Z4mid'].clone(),
                ch['Z4mid'].clone(),
                ch['G4dag'].clone(),
            ]
            cell_intrs.append(InteractionNSite(
                cpl=0.8, label=['LONG_HOP'], sites=[s, s + 3], tnsrs=win,
            ))

        impo = build_ihamiltonian(cell_intrs, N, spc)
        fin = build_hamiltonian(_tile_nsite_finite(cell_intrs, N, L), L, spc)
        pspc, pops = load_space('Ferm', 'U1')
        mps = init_mps(L, pspc, pops, bond_dim=10, seed=5)
        assert observe(mps, window_mpo(impo, L)) == pytest.approx(
            observe(mps, fin), abs=1e-11,
        )

    @pytest.mark.parametrize("N", [1, 2])
    def test_su2_four_site_interaction(self, N):
        """Generic SU(2) 4-site term (S_i . S_{i+1})(S_{i+3} . S_{i+4}) matches finite."""
        spc, ops = build_bosonic('SU2', spin=0.5)
        L = 8
        # Build (S_s . S_{s+1}) * I_{s+2} * (S_{s+3} . S_{s+4}) as a 5-site window.
        cell_intrs = []
        for s in range(N):
            win = [
                ops['S4'].clone(),
                ops['S4dag'].clone(),
                ops['I4'].clone(),
                ops['S4'].clone(),
                ops['S4dag'].clone(),
            ]
            cell_intrs.append(InteractionNSite(
                cpl=0.5, label=['RING4'], sites=[s, s + 1, s + 3, s + 4], tnsrs=win,
            ))

        impo = build_ihamiltonian(cell_intrs, N, spc)
        impo_raw = build_ihamiltonian(cell_intrs, N, spc, trunc={'thresh': 0})
        fin = build_hamiltonian(_tile_nsite_finite(cell_intrs, N, L), L, spc)

        pspc, pops = load_space('Spin', 'SU2', {'J': 0.5})
        for seed in (1, 2):
            mps = init_mps(L, pspc, pops, bond_dim=10, seed=seed)
            ref = observe(mps, fin)
            assert observe(mps, window_mpo(impo, L)) == pytest.approx(ref, abs=1e-11)
            assert observe(mps, window_mpo(impo_raw, L)) == pytest.approx(ref, abs=1e-11)

    def test_complex_couplings_and_tensors(self, ferm_u1):
        """Complex couplings and complex128 tensors produce an exact complex iMPO."""
        spc, _, ch = ferm_u1
        N, L = 2, 6
        c4_cplx = ch['C4'].to(dtype=torch.complex128) * (1.0 + 0.25j)
        c4dag_cplx = ch['C4dag'].to(dtype=torch.complex128)
        f4_cplx = ch['F4'].to(dtype=torch.complex128) * (1.0 - 0.25j)
        f4dag_cplx = ch['F4dag'].to(dtype=torch.complex128)

        cell_intrs = []
        for s in range(N):
            # Chiral Peierls hopping (c†_s c_{s+1} e^{i phi} + h.c.)
            cell_intrs.append(InteractionNSite(
                cpl=0.5 + 0.3j, sites=[s, s + 1],
                tnsrs=[c4_cplx.clone(), c4dag_cplx.clone()],
            ))
            cell_intrs.append(InteractionNSite(
                cpl=0.5 - 0.3j, sites=[s, s + 1],
                tnsrs=[f4_cplx.clone(), f4dag_cplx.clone()],
            ))

        impo = build_ihamiltonian(cell_intrs, N, spc)
        assert all(t.dtype == torch.complex128 for t in impo)
        fin = build_hamiltonian(_tile_nsite_finite(cell_intrs, N, L), L, spc)

        pspc, pops = load_space('Ferm', 'U1')
        mps = init_mps(L, pspc, pops, bond_dim=8, seed=3)
        mps.to(dtype=torch.complex128)
        assert observe(mps, window_mpo(impo, L)) == pytest.approx(
            observe(mps, fin), abs=1e-11,
        )

    def test_mixed_1site_2site_nsite(self, ferm_u1):
        """Mixing Interaction1Site, Interaction2Site, and InteractionNSite works."""
        spc, ops, ch = ferm_u1
        N, L = 2, 6

        cell_intrs: list = []
        fin_intrs: list = []
        for s in range(N):
            cell_intrs.append(Interaction1Site(cpl=0.3, site=s, tnsr=ops['N4'].clone()))
            cell_intrs.append(Interaction2Site(
                cpl=1.0, leading_site=s, terminal_site=s + 1,
                leading_tnsr=ops['G4'].clone(), terminal_tnsr=ops['G4dag'].clone(),
            ))
            cell_intrs.append(InteractionNSite(
                cpl=0.4, sites=[s, s + 2],
                tnsrs=[ch['N4'].clone(), ch['I4'].clone(), ch['N4'].clone()],
            ))
        for s in range(L):
            fin_intrs.append(Interaction1Site(cpl=0.3, site=s, tnsr=ops['N4'].clone()))
            if s + 1 < L:
                fin_intrs.append(Interaction2Site(
                    cpl=1.0, leading_site=s, terminal_site=s + 1,
                    leading_tnsr=ops['G4'].clone(), terminal_tnsr=ops['G4dag'].clone(),
                ))
            if s + 2 < L:
                fin_intrs.append(InteractionNSite(
                    cpl=0.4, sites=[s, s + 2],
                    tnsrs=[ch['N4'].clone(), ch['I4'].clone(), ch['N4'].clone()],
                ))

        impo = build_ihamiltonian(cell_intrs, N, spc)
        fin = build_hamiltonian(fin_intrs, L, spc)
        pspc, pops = load_space('Ferm', 'U1')
        mps = init_mps(L, pspc, pops, bond_dim=10, seed=7)
        assert observe(mps, window_mpo(impo, L)) == pytest.approx(
            observe(mps, fin), abs=1e-11,
        )


# ---------------------------------------------------------------------------
# Compression, edge cases, and moire-like long-range integration
# ---------------------------------------------------------------------------

class TestCompressionAndEdgeCases:
    """Interior compression invariants, edge cases, and VUMPS integration."""

    def test_partial_empty_interior_bond(self):
        """A dimerized N=2 cell with only bond 0->1 has bond 0 empty ([5, 2])."""
        intrs, spc, _ = build_interaction({
            'geometry': _geo_cfg(2, 'IBC', False),
            'model': MODELS['heisenberg_u1'][0],
        })
        # Drop the cell-crossing bond 1->2 so only bond 0->1 is active.
        only_intra = [intr for intr in intrs if intr.leading_site == 0]
        impo = build_ihamiltonian(only_intra, 2, spc)
        # Right bond of site 0 has dim 5; right bond of site 1 (bond 0) has dim 2.
        assert impo.bond_dims == [5, 2]

        L = 6
        fin_intrs = []
        for s in range(0, L, 2):
            t = only_intra[0]
            fin_intrs.append(Interaction2Site(
                cpl=t.cpl, leading_site=s, terminal_site=s + 1,
                leading_tnsr=t.leading_tnsr, terminal_tnsr=t.terminal_tnsr,
            ))
        fin = build_hamiltonian(fin_intrs, L, spc)
        pspc, pops = load_space('Spin', 'U1', {'J': 0.5})
        mps = init_mps(L, pspc, pops, bond_dim=8, seed=4)
        assert observe(mps, window_mpo(impo, L)) == pytest.approx(
            observe(mps, fin), abs=1e-12,
        )

    def test_exact_cancellation_collapses_interior(self):
        """Adding +T and -T on the same window collapses interior bonds to [2] * N."""
        spc, ops = build_fermionic('U1')
        ch = _fermion_channels(ops)
        win = [ch['G4'].clone(), ch['Z4mid'].clone(), ch['G4dag'].clone()]
        intrs = [
            InteractionNSite(cpl=1.5, sites=[0, 2], tnsrs=[t.clone() for t in win]),
            InteractionNSite(cpl=-1.5, sites=[0, 2], tnsrs=[t.clone() for t in win]),
        ]
        impo = build_ihamiltonian(intrs, 2, spc)
        assert impo.bond_dims == [2, 2]

        pspc, pops = load_space('Ferm', 'U1')
        mps = init_mps(6, pspc, pops, bond_dim=8, seed=2)
        assert observe(mps, window_mpo(impo, 6)) == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("scale", [1e-6, 1e6])
    def test_scale_invariance(self, scale):
        """Scaling all couplings preserves compressed bond dims and scales energy."""
        intrs_ref, spc, geo = build_interaction({
            'geometry': _geo_cfg(2, 'IBC', True),
            'model': MODELS['majumdar_ghosh'][0],
        })
        impo_ref = build_ihamiltonian(intrs_ref, geo.L, spc)

        intrs_scaled, _, _ = build_interaction({
            'geometry': _geo_cfg(2, 'IBC', True),
            'model': MODELS['majumdar_ghosh'][0],
        })
        for intr in intrs_scaled:
            intr.cpl *= scale
        impo_scaled = build_ihamiltonian(intrs_scaled, geo.L, spc)

        assert impo_scaled.bond_dims == impo_ref.bond_dims
        pspc, pops = load_space('Spin', 'U1', {'J': 0.5})
        mps = init_mps(6, pspc, pops, bond_dim=8, seed=8)
        assert observe(mps, window_mpo(impo_scaled, 6)) == pytest.approx(
            scale * observe(mps, window_mpo(impo_ref, 6)), rel=1e-11,
        )

    @pytest.mark.parametrize("key", list(MODELS))
    def test_default_vs_no_trunc_agree(self, key):
        """Default compression matches exact thresh=0 on every built-in model."""
        L = 6
        _, space, _ = MODELS[key]
        impo_comp = _build_inf(key, 2)
        impo_raw = _build_inf(key, 2, trunc={'thresh': 0})

        pspc, pops = load_space(*space)
        mps = init_mps(L, pspc, pops, bond_dim=10, seed=11)
        assert observe(mps, window_mpo(impo_comp, L)) == pytest.approx(
            observe(mps, window_mpo(impo_raw, L)), rel=1e-11, abs=1e-12,
        )

    def test_synthetic_moire_4fermion_compression(self, ferm_u1):
        """Long-range Yukawa 4-fermion model compresses strongly and matches finite MPO."""
        spc, ops, ch = ferm_u1
        N, L = 2, 8
        kappa = 0.7

        cell_intrs: list = []
        for s in range(N):
            # Chemical potential (1-site).
            cell_intrs.append(Interaction1Site(cpl=-0.4, site=s, tnsr=ops['N4'].clone()))

            # Decaying hopping (2-site) up to range 4.
            for r in range(1, 5):
                cpl = -math.exp(-kappa * (r - 1))
                cell_intrs.append(Interaction2Site(
                    cpl=cpl, leading_site=s, terminal_site=s + r,
                    leading_tnsr=ops['G4'].clone(),
                    terminal_tnsr=ops['G4dag'].clone(),
                    intermid_tnsr=ops['Z4mid'].clone() if r > 1 else None,
                ))

            # Decaying density-density (N-site) up to range 5.
            for r in range(1, 6):
                cpl = 0.8 * math.exp(-kappa * r)
                win = [ch['N4'].clone()] + [ch['I4'].clone()] * (r - 1) + [ch['N4'].clone()]
                cell_intrs.append(InteractionNSite(
                    cpl=cpl, label=['DENS'], sites=[s, s + r], tnsrs=win,
                ))

            # Decaying 4-fermion pair + Hermitian conjugate terms over multiple gaps.
            for d1 in (1, 2):
                for gap in (1, 2, 3):
                    for d2 in (1, 2):
                        a, b = s, s + d1
                        c, d_site = b + gap, b + gap + d2
                        cpl = 0.25 * math.exp(-kappa * (d1 + gap + d2))
                        cell_intrs.append(InteractionNSite(
                            cpl=cpl, label=['PAIR'],
                            sites=[b, c, d_site, a],
                            tnsrs=_four_op_window(b, c, d_site, a, ch),
                        ))
                        cell_intrs.append(InteractionNSite(
                            cpl=cpl, label=['PAIR_HC'],
                            sites=[a, d_site, c, b],
                            tnsrs=_four_op_window(a, d_site, c, b, ch),
                        ))

        impo_raw = build_ihamiltonian(cell_intrs, N, spc, trunc={'thresh': 0})
        impo = build_ihamiltonian(cell_intrs, N, spc, trunc={'thresh': 1e-12})
        assert max(impo.bond_dims) * 3 < max(impo_raw.bond_dims)

        # Verify finite window matches finite build_hamiltonian.
        fin_intrs: list = []
        for s in range(L):
            fin_intrs.append(Interaction1Site(cpl=-0.4, site=s, tnsr=ops['N4'].clone()))
            for r in range(1, 5):
                if s + r < L:
                    fin_intrs.append(Interaction2Site(
                        cpl=-math.exp(-kappa * (r - 1)),
                        leading_site=s, terminal_site=s + r,
                        leading_tnsr=ops['G4'].clone(),
                        terminal_tnsr=ops['G4dag'].clone(),
                        intermid_tnsr=ops['Z4mid'].clone() if r > 1 else None,
                    ))

        fin_intrs.extend(_tile_nsite_finite(
            [i for i in cell_intrs if isinstance(i, InteractionNSite)], N, L,
        ))
        fin = build_hamiltonian(fin_intrs, L, spc)

        pspc, pops = load_space('Ferm', 'U1')
        mps = init_mps(L, pspc, pops, bond_dim=10, seed=3)
        assert observe(mps, window_mpo(impo, L)) == pytest.approx(
            observe(mps, fin), rel=1e-10, abs=1e-11,
        )

    def test_exponential_long_range_hankel_collapse(self, ferm_u1):
        """Truncated exponential hopping collapses from [274, 274] -> [34, 34] -> [4, 4]."""
        spc, _, ch = ferm_u1
        N, R, lam = 2, 16, 0.35

        intrs = []
        for s in range(N):
            for r in range(1, R + 1):
                cpl = -(lam ** (r - 1))
                intrs.append(InteractionNSite(
                    cpl=cpl, label=['LR_HOP_R'], sites=[s, s + r],
                    tnsrs=_onebody_window(s, s + r, ch),
                ))
                intrs.append(InteractionNSite(
                    cpl=cpl, label=['LR_HOP_L'], sites=[s + r, s],
                    tnsrs=_onebody_window(s + r, s, ch),
                ))

        # Raw automaton allocates O(R^2) wires; default 1e-14 hits exact rank
        # 2 + 2*R = 34 (cutoff edge lam^15 ~ 1.4e-7 > 1e-14); 1e-6 drops the
        # cutoff edge and collapses all 16 ranges into the rank-1 exponential
        # representation [4, 4] (start + c† + c + finish).
        impo_raw = build_ihamiltonian(intrs, N, spc, trunc={'thresh': 0})
        impo_14 = build_ihamiltonian(intrs, N, spc)
        impo_6 = build_ihamiltonian(intrs, N, spc, trunc={'thresh': 1e-6})

        assert impo_raw.bond_dims == [274, 274]
        assert impo_14.bond_dims == [34, 34]
        assert impo_6.bond_dims == [4, 4]

        # All three iMPOs must agree on finite cuts up to their respective thresholds.
        L = 8
        pspc, pops = load_space('Ferm', 'U1')
        mps = init_mps(L, pspc, pops, bond_dim=10, seed=4)
        e_raw = observe(mps, window_mpo(impo_raw, L))
        e_14 = observe(mps, window_mpo(impo_14, L))
        e_6 = observe(mps, window_mpo(impo_6, L))

        assert e_14 == pytest.approx(e_raw, abs=1e-12)
        assert e_6 == pytest.approx(e_raw, abs=1e-6)
