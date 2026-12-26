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


"""Pytest configuration and fixtures for alice tests."""

from __future__ import annotations

import logging

import pytest
from nicole import Direction, Tensor, einsum, identity, load_space
from nicole.index import Index, Sector

from alice.network import build_hamiltonian
from alice.physics.geometry import build_geometry
from alice.physics.models import build_heisenberg
from alice.physics.square import intrcmap_square


@pytest.fixture(autouse=True)
def configure_logging():
    """Configure logging to suppress info messages during tests."""
    logging.getLogger('alice.physics.geometry').setLevel(logging.WARNING)


# ------------------------------------------------------------------
# Network / MPS / MPO fixtures
# ------------------------------------------------------------------

@pytest.fixture(scope='session')
def spin_space():
    """Spin-1/2 U(1) physical space and operators (shared across session)."""
    return load_space("Spin", "U1", {"J": 0.5})


_L = 10   # chain length for both fixtures
# Bulk bond: sectors {-3, …, 3} each with dim 2 → bond dimension 14.
_BULK_SECTORS = tuple(range(-3, 4))
_BULK_DIM_PER_SECTOR = 2


@pytest.fixture
def mps_tensors(spin_space):
    """Fresh L=10 random MPS tensors for each test.

    Site *i* has axes `(left_bond, right_bond, physical)` with physical itag
    `s{i:02d}`. Bond itags follow the MPS convention: the left bond of site
    *i* carries itag `A{i:02d}` and the right bond carries `A{i+1:02d}`.
    Interior bonds carry U(1) sectors {-3, …, 3} each with dimension 2 (total
    bond dim 14). Boundary bonds use the vacuum index from `spin_space` (dim
    1). A fixed seed per site makes tests reproducible.
    """
    Spc, Op = spin_space
    bulk = Index(direction=Direction.IN, group=Spc.group,
                 sectors=tuple(Sector(charge=q, dim=_BULK_DIM_PER_SECTOR)
                               for q in _BULK_SECTORS))
    vac = Op["vac"]
    tensors = []
    for i in range(_L):
        l = vac  if i == 0      else bulk
        r = (vac if i == _L - 1 else bulk).flip()
        T = Tensor.random([l, r, Spc], seed=i,
                          itags=[f'A{i:02d}', f'A{i + 1:02d}', f's{i:02d}'])
        tensors.append(T)
    return tensors


@pytest.fixture
def mpo_tensors(spin_space):
    """Fresh L=10 random MPO tensors for each test.

    Site *i* has axes `(left_bond, right_bond, phys_in, phys_out)` with both
    physical axes carrying itag `s{i:02d}` and opposite directions (IN/OUT).
    Bond itags follow the MPO convention: the left bond of site *i* carries
    itag `W{i:02d}` and the right bond carries `W{i+1:02d}`. Same bulk bond
    structure as `mps_tensors` (bond dim 14).
    """
    Spc, Op = spin_space
    bulk = Index(direction=Direction.IN, group=Spc.group,
                 sectors=tuple(Sector(charge=q, dim=_BULK_DIM_PER_SECTOR)
                               for q in _BULK_SECTORS))
    vac = Op["vac"]
    tensors = []
    for i in range(_L):
        l = vac  if i == 0      else bulk
        r = (vac if i == _L - 1 else bulk).flip()
        W = Tensor.random([l, r, Spc, Spc.flip()], seed=100 + i,
                          itags=[f'W{i:02d}', f'W{i + 1:02d}', f's{i:02d}', f's{i:02d}'])
        tensors.append(W)
    return tensors


# ------------------------------------------------------------------
# SU(2) Network / MPS / MPO fixtures
# ------------------------------------------------------------------

@pytest.fixture(scope='session')
def spin_space_su2():
    """Spin-1/2 SU(2) physical space and operators (shared across session)."""
    return load_space("Spin", "SU2", {"J": 0.5})


_SU2_BULK_SECTORS       = (0, 1, 2)  # j = 0, 1/2, 1 in 2j notation
_SU2_BULK_DIM_PER_SECTOR = 2         # 2 multiplets per irrep → total dim = 6


@pytest.fixture
def mps_tensors_su2(spin_space_su2):
    """Fresh L=10 random SU(2) MPS tensors for each test.

    Site *i* has axes `(left_bond, right_bond, physical)` with physical itag
    `s{i:02d}`. Bond itags follow the MPS convention: the left bond of site
    *i* carries itag `A{i:02d}` and the right bond carries `A{i+1:02d}`.
    Interior bonds carry SU(2) sectors j=0, 1/2, 1 (charges 0, 1, 2 in the
    2j convention) each with 2 multiplets. Boundary bonds use the vacuum
    index from `spin_space_su2` (j=0 singlet). A fixed seed per site makes
    tests reproducible.
    """
    Spc, Op = spin_space_su2
    bulk = Index(direction=Direction.IN, group=Spc.group,
                 sectors=tuple(Sector(charge=q, dim=_SU2_BULK_DIM_PER_SECTOR)
                               for q in _SU2_BULK_SECTORS))
    vac = Op["vac"]
    tensors = []
    for i in range(_L):
        l = vac if i == 0 else bulk
        r = (vac if i == _L - 1 else bulk).flip()
        T = Tensor.random([l, r, Spc], seed=200 + i,
                          itags=[f'A{i:02d}', f'A{i + 1:02d}', f's{i:02d}'])
        tensors.append(T)
    return tensors


@pytest.fixture
def mpo_tensors_su2(spin_space_su2):
    """Fresh L=10 random SU(2) MPO tensors for each test.

    Site *i* has axes `(left_bond, right_bond, phys_in, phys_out)` with both
    physical axes carrying itag `s{i:02d}` and opposite directions (IN/OUT).
    Bond itags follow the MPO convention: the left bond of site *i* carries
    itag `W{i:02d}` and the right bond carries `W{i+1:02d}`. Same bulk bond
    structure as `mps_tensors_su2`.
    """
    Spc, Op = spin_space_su2
    bulk = Index(direction=Direction.IN, group=Spc.group,
                 sectors=tuple(Sector(charge=q, dim=_SU2_BULK_DIM_PER_SECTOR)
                               for q in _SU2_BULK_SECTORS))
    vac = Op["vac"]
    tensors = []
    for i in range(_L):
        l = vac if i == 0 else bulk
        r = (vac if i == _L - 1 else bulk).flip()
        W = Tensor.random([l, r, Spc, Spc.flip()], seed=300 + i,
                          itags=[f'W{i:02d}', f'W{i + 1:02d}', f's{i:02d}', f's{i:02d}'])
        tensors.append(W)
    return tensors


# ------------------------------------------------------------------
# Heisenberg Hamiltonian MPO fixtures (for observe()/thermal_mpo tests)
# ------------------------------------------------------------------

_HEISENBERG_L = 4  # short enough to keep thermal_mpo's Taylor sweep fast


def _nn_chain(L: int) -> list:
    """Return L-1 nearest-neighbor Interaction2Site objects for a 1D chain."""
    geo = build_geometry({
        'lattice': 'square',
        'lx': L, 'ly': 1,
        'bcx': 'OBC', 'bcy': 'OBC',
        'n2x': True, 'n2y': False,
    })
    return intrcmap_square(geo)


@pytest.fixture(scope='session')
def heisenberg_mpo_u1():
    """`H = J Σ S_i · S_{i+1}` Heisenberg chain MPO, U(1) (Sz-conserving) symmetry.

    Returns `(H_mpo, Spc)`. `thermal_mpo`/`observe` never mutate `H_mpo`, so
    this is safe to share (unmodified) across the whole test session.
    """
    interactions = _nn_chain(_HEISENBERG_L)
    Spc, _ = build_heisenberg(interactions, symmetry='U1', spin=0.5, J=1.0)
    H_mpo = build_hamiltonian(interactions, _HEISENBERG_L, Spc)
    return H_mpo, Spc


@pytest.fixture(scope='session')
def heisenberg_mpo_su2():
    """`H = J Σ S_i · S_{i+1}` Heisenberg chain MPO, full SU(2) symmetry.

    Same physical Hamiltonian as `heisenberg_mpo_u1`, built with full
    spin-rotation symmetry instead of just its U(1) subgroup — used to
    exercise the non-Abelian Bridge-weight code paths, and to cross-check
    against the U(1) fixture for a real numerical correctness signal.
    """
    interactions = _nn_chain(_HEISENBERG_L)
    Spc, _ = build_heisenberg(interactions, symmetry='SU2', spin=0.5, J=1.0)
    H_mpo = build_hamiltonian(interactions, _HEISENBERG_L, Spc)
    return H_mpo, Spc


# ------------------------------------------------------------------
# Lattice geometry fixtures (symmetry-agnostic)
# ------------------------------------------------------------------

@pytest.fixture
def basic_1d_config():
    """Basic 1D chain configuration (50 sites)."""
    return {
        'lx': 50,
        'ly': 1,
        'bcx': 'OBC',
        'bcy': 'OBC',
        'label': 'SpinSqLatt',
        'cpl': 1.0,
        'cplp': [0.0, 0.0]
    }


@pytest.fixture
def basic_2d_config():
    """Basic 2D lattice configuration (6x4 = 24 sites)."""
    return {
        'lx': 6,
        'ly': 4,
        'bcx': 'OBC',
        'bcy': 'OBC',
        'label': 'SpinSqLatt',
        'cpl': 1.0,
        'cplp': [0.0, 0.0]
    }


@pytest.fixture
def pbc_cylinder_config():
    """Cylinder (PBC in Y) configuration (8x4 = 32 sites)."""
    return {
        'lx': 8,
        'ly': 4,
        'bcx': 'OBC',
        'bcy': 'PBC',
        'label': 'SpinSqLatt',
        'cpl': 1.0,
        'cplp': [0.0, 0.0]
    }


@pytest.fixture
def j2_config():
    """Configuration with J2 (NNN) interactions (6x6 = 36 sites)."""
    return {
        'lx': 6,
        'ly': 6,
        'bcx': 'OBC',
        'bcy': 'OBC',
        'label': 'SpinSqLatt',
        'cpl': 1.0,
        'cplp': [0.5, 0.3]
    }


@pytest.fixture
def torus_config():
    """Torus (PBC in both directions) configuration (8x6 = 48 sites)."""
    return {
        'lx': 8,
        'ly': 6,
        'bcx': 'PBC',
        'bcy': 'PBC',
        'label': 'SpinSqLatt',
        'cpl': 1.0,
        'cplp': [0.2, 0.1]
    }


# ------------------------------------------------------------------
# Fermionic operator windows for InteractionNSite
# ------------------------------------------------------------------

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


def fermion_channels(ops):
    """Build single-channel fermionic MPO templates from `build_fermionic` ops."""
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


def onebody_window(i: int, j: int, ch: dict) -> list:
    """Build a contiguous MPO window for the one-body channel `c†_j c_i`.

    The channels follow the pairing of `oplus(G, Gdag)` at `cpl=+1`:

    - create left, annihilate right: `C4`, `C4dag` give `c†_left c_right`,
    - annihilate left, create right: `F4`, `F4dag` give `c†_right c_left`.

    The templates already absorb the Jordan-Wigner strings, so both channels
    take a positive coupling when combined into Hermitian hopping.
    """
    if i == j:
        return [ch['N4'].clone()]

    left, right = (i, j) if i < j else (j, i)
    span = right - left + 1

    if j > i:
        leading, mid, terminal = ch['F4'], ch['F4mid'], ch['F4dag']
    else:
        leading, mid, terminal = ch['C4'], ch['C4mid'], ch['C4dag']

    window = [leading.clone()]
    for _ in range(span - 2):
        window.append(mid.clone())
    window.append(terminal.clone())
    return window


def four_op_window(m: int, n: int, k: int, j: int, ch: dict) -> list:
    """Concatenate two disjoint one-body windows for `(c†_m c_j)(c†_n c_k)`."""
    a_hi = max(m, j)
    b_lo = min(n, k)
    assert a_hi < b_lo, 'the two windows must be disjoint and ordered'

    win_a = onebody_window(j, m, ch)
    win_b = onebody_window(k, n, ch)
    gap = [ch['I4'].clone() for _ in range(b_lo - a_hi - 1)]
    return win_a + gap + win_b
