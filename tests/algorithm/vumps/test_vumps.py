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


"""Tests for the VUMPS driver: options, summary, and the run loop."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from nicole import Direction, Tensor, einsum, identity, load_space

from alice.algorithm.vumps import (
    Options,
    Summary,
    left_environment,
    right_environment,
    run,
)
from alice.network import (
    Interaction1Site,
    Interaction2Site,
    InteractionNSite,
    build_ihamiltonian,
    iMPS,
    init_imps,
)
from alice.physics.system import build_bosonic, build_fermionic

from .conftest import (
    HEISENBERG,
    MAJUMDAR_GHOSH,
    MAJUMDAR_GHOSH_SU2,
    dimer_imps,
    dimer_imps_su2,
    ihamiltonian,
    neel_imps,
    random_imps,
)

DIMER_ENERGY = -0.375

# Alice's spin operators reach Nicole as single-precision table entries
# promoted to double, which caps any U(1) spin energy at roughly eight
# digits. The SU(2) tensors avoid those tables.
TABLE_TOL = 1e-7

# The critical Heisenberg chain converges only algebraically in the bond
# dimension, so the small cells used here are nowhere near the exact value
# and are checked for ordering, not accuracy.
HEISENBERG_EXACT = 0.25 - math.log(2.0)


def _options(**kwargs):
    """Run options tuned for a small test: loose environments, few iterations.

    Pinned to the one-site scheme, so that a test which says nothing about
    the bond dimension is about the driver, not about growth.
    """
    defaults = dict(
        scheme='1s', n_iters=60, grad_tol=1e-8, env_tol=1e-10, env_maxiter=400,
    )
    defaults.update(kwargs)
    return Options(**defaults)


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------

class TestOptions:
    """Alias resolution, defaults, and the TOML round trip."""

    def test_default_scheme_is_two_site(self):
        # The only scheme that can change the bond dimension, so it is what
        # a caller who has not thought about it should get.
        assert Options().scheme == '2s'

    @pytest.mark.parametrize('alias', ['1s', '1-site', 'one-site'])
    def test_one_site_aliases(self, alias):
        assert Options(scheme=alias).scheme == '1s'

    @pytest.mark.parametrize('alias', ['2s', '2-site', 'two-site'])
    def test_two_site_aliases(self, alias):
        assert Options(scheme=alias).scheme == '2s'

    @pytest.mark.parametrize('alias', ['1sp', '1-site-plus', 'one-site-plus'])
    def test_one_site_plus_aliases(self, alias):
        assert Options(scheme=alias).scheme == '1sp'

    def test_unknown_scheme_raises(self):
        with pytest.raises(ValueError, match='unknown VUMPS scheme'):
            Options(scheme='no-such-scheme')

    def test_directories_survive_a_toml_round_trip(self, tmp_path):
        # Both directories are held as str instead of Path so that a run
        # can be configured entirely from a TOML file.
        original = Options(checkpoint_dir='/tmp/ckpt', artifacts_dir='/tmp/archive')
        path = tmp_path / 'vumps.toml'
        original.to_toml(path)
        loaded = Options.load_toml(path)
        assert loaded.checkpoint_dir == '/tmp/ckpt'
        assert loaded.artifacts_dir == '/tmp/archive'


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

class TestSummary:
    """Round-tripping the result through disk and back."""

    def test_fields_exist(self):
        names = {f.name for f in dataclasses.fields(Summary)}
        assert {
            'energy', 'state', 'energies', 'converged',
            'n_iters', 'bond_dims', 'gradients', 'discarded_weights',
        } <= names

    def test_serialize_deserialize(self, spin_half):
        imps = dimer_imps(spin_half)
        summary = run(imps, ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True), _options(n_iters=2))
        restored = Summary.deserialize(summary.serialize())
        assert abs(restored.energy - summary.energy) < 1e-12
        assert restored.converged == summary.converged
        assert restored.n_iters == summary.n_iters
        assert restored.bond_dims == summary.bond_dims
        assert restored.gradients == summary.gradients
        assert restored.discarded_weights == summary.discarded_weights
        assert isinstance(restored.state, iMPS)

    def test_deserialize_tolerates_a_missing_gradient_history(self, spin_half):
        imps = dimer_imps(spin_half)
        summary = run(imps, ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True), _options(n_iters=1))
        data = summary.serialize()
        del data['gradients']
        assert Summary.deserialize(data).gradients == []

    def test_save_load_round_trip(self, spin_half, tmp_path):
        imps = dimer_imps(spin_half)
        summary = run(imps, ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True), _options(n_iters=2))
        path = tmp_path / 'summary.pt'
        summary.save(path)
        loaded = Summary.load(path)
        assert abs(loaded.energy - summary.energy) < 1e-12
        assert loaded.n_iters == summary.n_iters
        assert isinstance(loaded.state, iMPS)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class TestRunValidation:
    """The driver must reject what it cannot handle, with a usable message."""

    def test_finite_state_is_rejected(self):
        from nicole import load_space

        from alice import build_hamiltonian, build_interaction
        from alice.network.automps import init_mps

        interactions, spc, geo = build_interaction({
            'geometry': {'lattice': 'chain', 'lx': 4, 'bcx': 'OBC', 'n2x': True},
            'model': HEISENBERG,
        })
        _, op = load_space('Spin', 'U1', {'J': 0.5})
        mps = init_mps(geo.L, spc, op, bond_dim=4)
        with pytest.raises(TypeError, match='use dmrg.run'):
            run(mps, build_hamiltonian(interactions, geo.L, spc))

    def test_mismatched_unit_cells_are_rejected(self, spin_half):
        imps = random_imps(spin_half, 2)
        with pytest.raises(ValueError, match='same unit cell'):
            run(imps, ihamiltonian(HEISENBERG, 4))

    def test_unimplemented_scheme_is_rejected(self, spin_half):
        # Every recognised scheme runs today, so the guard has to be reached
        # past the alias resolution that would otherwise refuse the name.
        imps = random_imps(spin_half, 2)
        opts = Options()
        opts.scheme = 'planned'
        with pytest.raises(NotImplementedError, match='not yet implemented'):
            run(imps, ihamiltonian(HEISENBERG, 2), opts)


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------

class TestRun:
    """End-to-end runs: energies against known values, files against the
    documented layout."""

    @pytest.mark.parametrize('N', [2, 4])
    def test_majumdar_ghosh_is_found_from_a_random_start(self, spin_half, N):
        # Gapped and exactly representable at a small bond dimension, so
        # this is the tight accuracy check.
        summary = run(
            random_imps(spin_half, N),
            ihamiltonian(MAJUMDAR_GHOSH, N, n3x=True),
            _options(),
        )
        assert summary.converged
        assert summary.energy == pytest.approx(DIMER_ENERGY, abs=TABLE_TOL)

    def test_majumdar_ghosh_under_su2(self, spin_half_su2):
        # The SU(2) tensors are pure Clebsch-Gordan and avoid the spin
        # tables, so the same physical check tightens by five orders. The
        # fixture starts from random entries on bond indices that leave no
        # freedom, so this is still a run and not a lookup.
        summary = run(
            dimer_imps_su2(spin_half_su2),
            ihamiltonian(MAJUMDAR_GHOSH_SU2, 2, n3x=True),
            _options(),
        )
        assert summary.converged
        assert summary.energy == pytest.approx(DIMER_ENERGY, abs=1e-11)

    def test_result_is_independent_of_the_unit_cell(self, spin_half):
        two = run(
            random_imps(spin_half, 2),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(),
        )
        four = run(
            random_imps(spin_half, 4),
            ihamiltonian(MAJUMDAR_GHOSH, 4, n3x=True),
            _options(),
        )
        assert four.energy == pytest.approx(two.energy, abs=TABLE_TOL)

    def test_an_exact_ground_state_converges_immediately(self, spin_half):
        summary = run(
            dimer_imps(spin_half),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(),
        )
        assert summary.converged
        assert summary.n_iters == 1

    def test_energy_and_gradient_histories_are_recorded(self, spin_half):
        summary = run(
            random_imps(spin_half, 2),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(),
        )
        assert len(summary.energies) == summary.n_iters
        assert len(summary.gradients) == summary.n_iters
        assert summary.energy == summary.energies[-1]
        # The loop stops on the gradient, so it must have fallen.
        assert summary.gradients[-1] < summary.gradients[0]

    def test_one_site_leaves_the_bond_dimension_alone(self, spin_half):
        imps = random_imps(spin_half, 2)
        before = list(imps.bond_dims)
        summary = run(imps, ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True), _options())
        assert summary.bond_dims == before

    def test_heisenberg_improves_with_bond_dimension(self, spin_half):
        # The chain is critical, so the energy approaches the exact value
        # only algebraically. What must hold is that it approaches from
        # above and that a wider cell does better.
        narrow = run(
            random_imps(spin_half, 2, width=2, dim=1),
            ihamiltonian(HEISENBERG, 2),
            _options(n_iters=120),
        )
        wide = run(
            random_imps(spin_half, 2, width=2, dim=2),
            ihamiltonian(HEISENBERG, 2),
            _options(n_iters=120),
        )
        assert narrow.energy > HEISENBERG_EXACT
        assert wide.energy > HEISENBERG_EXACT
        assert wide.energy < narrow.energy

    def test_two_site_reaches_the_dimer_from_a_product_state(self, spin_half):
        # The Neel state has one-dimensional bonds, so the one-site scheme
        # is stuck with it forever. This is the test that justifies the
        # two-site scheme existing at all.
        imps = neel_imps(spin_half, 2)
        assert imps.bond_dims == [1, 1]
        summary = run(
            imps,
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(scheme='2s', max_bond=8),
        )
        assert summary.converged
        assert max(summary.bond_dims) > 1
        assert summary.energy == pytest.approx(DIMER_ENERGY, abs=TABLE_TOL)

    def test_two_site_agrees_with_one_site_where_both_can_run(self, spin_half):
        # Given a cell wide enough for the one-site scheme to represent the
        # answer, the two schemes must land on the same state.
        one = run(
            random_imps(spin_half, 2),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(scheme='1s'),
        )
        two = run(
            random_imps(spin_half, 2),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(scheme='2s', max_bond=8),
        )
        assert two.energy == pytest.approx(one.energy, abs=TABLE_TOL)

    def test_two_site_under_su2(self, spin_half_su2):
        # The SU(2) tensors are pure Clebsch-Gordan and avoid the spin
        # tables, so this pins the two-site scheme to machine precision
        # and not to the eight digits U(1) allows.
        summary = run(
            dimer_imps_su2(spin_half_su2),
            ihamiltonian(MAJUMDAR_GHOSH_SU2, 2, n3x=True),
            _options(scheme='2s', max_bond=8),
        )
        assert summary.converged
        assert summary.energy == pytest.approx(DIMER_ENERGY, abs=1e-11)

    def test_two_site_result_is_independent_of_the_unit_cell(self, spin_half):
        two = run(
            neel_imps(spin_half, 2),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(scheme='2s', max_bond=8),
        )
        four = run(
            neel_imps(spin_half, 4),
            ihamiltonian(MAJUMDAR_GHOSH, 4, n3x=True),
            _options(scheme='2s', max_bond=8),
        )
        assert four.energy == pytest.approx(two.energy, abs=TABLE_TOL)

    def test_two_site_growth_respects_the_bond_cap(self, spin_half):
        summary = run(
            neel_imps(spin_half, 2),
            ihamiltonian(HEISENBERG, 2),
            _options(scheme='2s', max_bond=6, n_iters=8),
        )
        assert max(summary.bond_dims) == 6
        assert len(summary.discarded_weights) == summary.n_iters

    @pytest.mark.parametrize('alias', ['1sp', 'one-site-plus'])
    def test_one_site_plus_reaches_the_dimer_from_a_product_state(
        self, spin_half, alias,
    ):
        # The same check that justifies the two-site scheme, passed by a
        # scheme whose local problem never leaves one site.
        imps = neel_imps(spin_half, 2)
        assert imps.bond_dims == [1, 1]
        summary = run(
            imps,
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(scheme=alias, max_bond=8),
        )
        assert summary.converged
        assert max(summary.bond_dims) > 1
        assert summary.energy == pytest.approx(DIMER_ENERGY, abs=TABLE_TOL)

    def test_one_site_plus_agrees_with_two_site(self, spin_half):
        # Both schemes reach the bond dimension the answer needs, by
        # different routes, so they must land on the same state.
        expanded = run(
            random_imps(spin_half, 2, width=1, dim=1),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(scheme='1sp', max_bond=8),
        )
        two = run(
            random_imps(spin_half, 2, width=1, dim=1),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(scheme='2s', max_bond=8),
        )
        assert expanded.energy == pytest.approx(two.energy, abs=TABLE_TOL)

    def test_one_site_plus_under_su2(self, spin_half_su2):
        summary = run(
            dimer_imps_su2(spin_half_su2),
            ihamiltonian(MAJUMDAR_GHOSH_SU2, 2, n3x=True),
            _options(scheme='1sp', max_bond=8),
        )
        assert summary.converged
        assert summary.energy == pytest.approx(DIMER_ENERGY, abs=1e-11)

    def test_one_site_plus_growth_respects_the_bond_cap(self, spin_half):
        summary = run(
            neel_imps(spin_half, 2),
            ihamiltonian(HEISENBERG, 2),
            _options(scheme='1sp', max_bond=6, n_iters=8),
        )
        assert max(summary.bond_dims) == 6
        assert len(summary.discarded_weights) == summary.n_iters

    def test_one_site_plus_grows_by_the_expansion_width(self, spin_half):
        # What `expand_k` controls is the rate: each iteration expands a bond
        # by at most that much, where a two-site split multiplies it.
        summary = run(
            neel_imps(spin_half, 2),
            ihamiltonian(HEISENBERG, 2),
            _options(scheme='1sp', max_bond=64, n_iters=3, expand_k=2),
        )
        assert max(summary.bond_dims) <= 1 + 3 * 2

    def test_a_cheaper_expansion_lands_where_the_full_one_does(self, spin_half):
        # `expand_alpha` truncates the two-site tensor the expansion applies
        # the iMPO to, which changes the directions it proposes but not the
        # state those directions are converging on.
        cheap = run(
            random_imps(spin_half, 2, width=1, dim=1),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(scheme='1sp', max_bond=8, expand_alpha=2),
        )
        full = run(
            random_imps(spin_half, 2, width=1, dim=1),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(scheme='1sp', max_bond=8),
        )
        assert cheap.energy == pytest.approx(full.energy, abs=TABLE_TOL)

    def test_artifact_is_archived(self, spin_half, tmp_path):
        run(
            dimer_imps(spin_half),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(checkpoint_dir=str(tmp_path)),
        )
        assert (tmp_path / 'artifacts' / 'state.ckpt').exists()
        # The per-iteration checkpoint is redundant once the run finishes.
        assert not (tmp_path / 'vumps.ckpt').exists()

    def test_artifact_is_written_under_cwd_by_default(self, spin_half):
        # An unset checkpoint_dir resolves to the working directory as it
        # stands when run() is called, the same convention as .logging.
        run(
            dimer_imps(spin_half),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(),
        )
        assert (Path.cwd() / 'artifacts' / 'state.ckpt').exists()

    def test_artifacts_dir_is_decoupled_from_checkpoint_dir(self, spin_half, tmp_path):
        # An explicit archive can live on storage of its own, so it must be
        # used verbatim and not nested under the checkpoints.
        ckpt_dir = tmp_path / 'ckpt'
        archive = tmp_path / 'elsewhere' / 'archive'
        run(
            dimer_imps(spin_half),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(checkpoint_dir=str(ckpt_dir), artifacts_dir=str(archive)),
        )
        assert (archive / 'state.ckpt').exists()
        assert not (ckpt_dir / 'artifacts').exists()

    def test_no_lock_file_outlives_the_run(self, spin_half, tmp_path):
        # Both the checkpoint and the archive are written to a lock file and
        # renamed into place, so a surviving lock means a rename was missed.
        run(
            dimer_imps(spin_half),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(checkpoint_dir=str(tmp_path)),
        )
        assert not (tmp_path / 'vumps_lock.ckpt').exists()
        assert not (tmp_path / 'artifacts' / 'state_lock.ckpt').exists()

    def test_archived_artifact_agrees_with_the_summary(self, spin_half, tmp_path):
        # The archive is built after the loop exits, unlike the per-iteration
        # checkpoint, which reports converged=False however the run ends.
        summary = run(
            dimer_imps(spin_half),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(checkpoint_dir=str(tmp_path)),
        )
        loaded = Summary.load(tmp_path / 'artifacts' / 'state.ckpt')
        assert loaded.converged is True
        assert loaded.n_iters == summary.n_iters
        assert abs(loaded.energy - summary.energy) < 1e-12


# ---------------------------------------------------------------------------
# Caching the environments
# ---------------------------------------------------------------------------

def _refuses_to_run(*args, **kwargs):
    """Stand in for `cell_update` to make a run fail inside its loop."""
    raise RuntimeError("no iteration for you")


class TestEnvironmentWarmStart:
    """Starting a solve near its answer may cost cells, not accuracy."""

    @pytest.mark.parametrize('scheme', ['1s', '2s', '1sp'])
    def test_a_warm_run_lands_where_a_cold_one_does(self, spin_half, scheme):
        # The guess is only the starting point of a solve that has one
        # fixed point, so every number a run reports comes out the same.
        imps = random_imps(spin_half, 2)
        impo = ihamiltonian(HEISENBERG, 2)
        cold = run(imps, impo, _options(scheme=scheme, n_iters=8, max_bond=8,
                                        env_warm_start=False))
        warm = run(random_imps(spin_half, 2), impo,
                   _options(scheme=scheme, n_iters=8, max_bond=8))
        assert warm.energy == pytest.approx(cold.energy, abs=1e-10)
        assert warm.bond_dims == cold.bond_dims
        assert warm.gradients[-1] == pytest.approx(cold.gradients[-1], rel=1e-6)

    def test_warm_starting_is_the_default(self):
        assert Options().env_warm_start is True


class TestEnvironmentCache:
    """Putting the right blocks on disk must change nothing but memory."""

    def _dimer_run(self, spin_half, **kwargs):
        """A run that converges in one iteration, so the cache is the subject."""
        return run(
            dimer_imps(spin_half),
            ihamiltonian(MAJUMDAR_GHOSH, 2, n3x=True),
            _options(**kwargs),
        )

    @pytest.mark.parametrize('scheme', ['1s', '2s'])
    def test_a_cached_run_lands_where_an_uncached_one_does(
        self, spin_half, tmp_path, scheme,
    ):
        plain = self._dimer_run(spin_half, scheme=scheme)
        cached = self._dimer_run(
            spin_half, scheme=scheme, env_cache_dir=str(tmp_path),
        )
        assert cached.energy == pytest.approx(plain.energy, abs=1e-12)
        assert cached.n_iters == plain.n_iters
        assert cached.converged == plain.converged

    @pytest.mark.parametrize('window', [2, 3, 8])
    def test_the_window_width_does_not_move_the_answer(
        self, spin_half, tmp_path, window,
    ):
        # Two is the narrowest both schemes run at and eight is wider than
        # the cell, which evicts nothing; the answer cannot tell.
        plain = self._dimer_run(spin_half)
        cached = self._dimer_run(
            spin_half, env_cache_dir=str(tmp_path), env_window=window,
        )
        assert cached.energy == pytest.approx(plain.energy, abs=1e-12)

    def test_synchronous_io_lands_where_asynchronous_io_does(
        self, spin_half, tmp_path,
    ):
        plain = self._dimer_run(spin_half)
        cached = self._dimer_run(
            spin_half, env_cache_dir=str(tmp_path), env_async_io=False,
        )
        assert cached.energy == pytest.approx(plain.energy, abs=1e-12)

    def test_the_run_cleans_up_after_itself(self, spin_half, tmp_path):
        # Blocks go into a subdirectory named for the run, which is removed
        # on the way out so that the root does not fill up over many runs.
        root = tmp_path / 'cache'
        root.mkdir()
        self._dimer_run(spin_half, env_cache_dir=str(root))
        assert list(root.iterdir()) == []

    def test_a_failing_run_cleans_up_too(self, spin_half, tmp_path, monkeypatch):
        # The teardown sits in a finally, so a run that gives up partway
        # still has to release its I/O thread and drop its directory.
        root = tmp_path / 'cache'
        root.mkdir()
        monkeypatch.setattr(
            'alice.algorithm.vumps.vumps.cell_update', _refuses_to_run,
        )
        with pytest.raises(RuntimeError, match='no iteration for you'):
            self._dimer_run(spin_half, env_cache_dir=str(root))
        assert list(root.iterdir()) == []

    def test_a_column_sized_cell_runs_under_the_cache(self, spin_half, tmp_path):
        # Eight sites stands in for a cylinder circumference, the case the
        # cache exists for: more bonds than the window, so most of them
        # spend the pass on disk.
        summary = run(
            neel_imps(spin_half, 8),
            ihamiltonian(MAJUMDAR_GHOSH, 8, n3x=True),
            _options(scheme='2s', max_bond=4, n_iters=3, env_cache_dir=str(tmp_path)),
        )
        assert summary.n_iters >= 1
        assert summary.energy == pytest.approx(DIMER_ENERGY, abs=1e-3)


# ---------------------------------------------------------------------------
# Compressed InteractionNSite iMPOs and analytic multi-site benchmarks
# ---------------------------------------------------------------------------

def _fermion_nsite_channels(ops: dict) -> dict:
    """Build single-channel fermionic MPO templates for multi-site VUMPS tests."""
    def _leading4(op3: Tensor) -> Tensor:
        op4 = op3.clone()
        op4.insert_index(0, direction=Direction.IN, itag='_aux_')
        return op4.permute([0, 3, 1, 2])

    def _terminal4(op3: Tensor) -> Tensor:
        op4 = op3.clone()
        op4.insert_index(3, direction=Direction.OUT, itag='_aux_')
        return op4.permute([2, 3, 0, 1])

    def _intermid4(string_op: Tensor, leading_tnsr: Tensor) -> Tensor:
        op_id = identity(leading_tnsr.indices[1].flip())
        return einsum('op,rs->oprs', op_id, string_op)

    c4 = _leading4(ops['C'])
    f4 = _leading4(ops['F'])
    return {
        'C4': c4, 'C4dag': _terminal4(ops['Cd']), 'C4mid': _intermid4(ops['Z'], c4),
        'F4': f4, 'F4dag': _terminal4(ops['Fd']), 'F4mid': _intermid4(ops['Z'], f4),
        'I4': ops['I4'], 'N4': ops['N4'],
        'G4': ops['G4'], 'G4dag': ops['G4dag'], 'Z4mid': ops['Z4mid'],
    }


def _onebody_window(i: int, j: int, ch: dict) -> list:
    """Build a contiguous MPO window for the one-body channel `c†_j c_i`."""
    if i == j:
        return [ch['N4'].clone()]

    left, right = (i, j) if i < j else (j, i)
    span = right - left + 1
    if j > i:
        leading, mid, terminal = ch['F4'], ch['F4mid'], ch['F4dag']
    else:
        leading, mid, terminal = ch['C4'], ch['C4mid'], ch['C4dag']

    return [leading.clone()] + [mid.clone()] * (span - 2) + [terminal.clone()]


def _four_op_window(m: int, n: int, k: int, j: int, ch: dict) -> list:
    """Concatenate two disjoint one-body windows for `(c†_m c_j)(c†_n c_k)`."""
    a_hi = max(m, j)
    b_lo = min(n, k)
    assert a_hi < b_lo

    win_a = _onebody_window(j, m, ch)
    win_b = _onebody_window(k, n, ch)
    gap = [ch['I4'].clone() for _ in range(b_lo - a_hi - 1)]
    return win_a + gap + win_b


class TestCompressedNSiteVUMPS:
    """End-to-end VUMPS checks on compressed `InteractionNSite` Hamiltonians."""

    def test_su2_four_site_dimer_parent_exact_energy(self):
        """Frustration-free 4-site SU(2) parent Hamiltonian reaches exact e0 = -0.75."""
        # Let P_{i,i+1} = 3/4 + S_i . S_{i+1} >= 0 be the triplet projector.
        # Because {i, i+1} and {i+3, i+4} are disjoint with opposite parity,
        # P_{i,i+1} P_{i+3,i+4} >= 0 annihilates the dimer state at every site.
        # Dropping the constant 9/16 per site and adding 0.5 * H_MG (e0 = -3/8)
        # fixes a gapped dimer ground state with exact energy density -0.75.
        spc, ops = build_bosonic('SU2', spin=0.5)
        N = 2
        intrs = []

        for s in range(N):
            # NN term: 3/2 from P*P expansion + 1/2 from 0.5 * H_MG = 2.0.
            intrs.append(Interaction2Site(
                cpl=2.0, leading_site=s, terminal_site=s + 1,
                leading_tnsr=ops['S4'].clone(), terminal_tnsr=ops['S4dag'].clone(),
            ))

            # NNN term: 0.25 from 0.5 * H_MG.
            intrs.append(Interaction2Site(
                cpl=0.25, leading_site=s, terminal_site=s + 2,
                leading_tnsr=ops['S4'].clone(), terminal_tnsr=ops['S4dag'].clone(),
                intermid_tnsr=ops['I4mid'].clone(),
            ))

            # 4-site spin-spin product (S_s . S_{s+1}) * I_{s+2} * (S_{s+3} . S_{s+4}).
            intrs.append(InteractionNSite(
                cpl=1.0, label=['RING4'], sites=[s, s + 1, s + 3, s + 4],
                tnsrs=[
                    ops['S4'].clone(), ops['S4dag'].clone(),
                    ops['I4'].clone(),
                    ops['S4'].clone(), ops['S4dag'].clone(),
                ],
            ))

        impo_raw = build_ihamiltonian(intrs, N, spc, trunc={'thresh': 0})
        impo = build_ihamiltonian(intrs, N, spc)
        assert impo_raw.bond_dims == [9, 9]
        assert impo.bond_dims == [6, 6]

        pspc, pops = load_space('Spin', 'SU2', {'J': 0.5})
        imps = init_imps(N, pspc, pops, bond_dim=2, seed=0)
        opts = Options(
            scheme='2s', n_iters=30, max_bond=2, grad_tol=1e-12, env_tol=1e-13,
        )
        summary = run(imps, impo, opts)

        assert summary.energy == pytest.approx(-0.75, abs=1e-12)
        assert summary.gradients[-1] < 1e-12

    def test_u1_four_fermion_bonding_dimer_exact_energy(self):
        """Frustration-free 4-fermion U(1) parent Hamiltonian reaches exact e0 = -1.0."""
        # Define Q_{i,i+1} = 1 - 1/2 (n_i + n_{i+1}) + 2 n_i n_{i+1}
        #                    + 1/2 (c†_i c_{i+1} + c†_{i+1} c_i) >= 0.
        # Its unique zero eigenstate is the 1-particle bonding dimer
        # (|10> - |01>) / sqrt(2), so H = sum_i (Q_{i,i+1} Q_{i+3,i+4} - 1)
        # has exact half-filled ground-state energy density e0 = -1.0.
        spc, ops = build_fermionic('U1')
        ch = _fermion_nsite_channels(ops)
        N = 2

        # Decompose Q = 1 + A into four 2-site operator blocks.
        a_terms = [
            (-0.5, [ch['N4'], ch['I4']]),
            (-0.5, [ch['I4'], ch['N4']]),
            (2.0,  [ch['N4'], ch['N4']]),
            (0.5,  [ch['G4'], ch['G4dag']]),
        ]

        intrs: list = []
        for s in range(N):
            # Linear part of Q_a Q_b - 1: sum_i (A_{i,i+1} + A_{i+3,i+4}) = 2 sum_i A_{i,i+1}.
            intrs.append(Interaction1Site(cpl=-2.0, site=s, tnsr=ch['N4'].clone()))
            intrs.append(InteractionNSite(
                cpl=4.0, label=['NN_DENS'], sites=[s, s + 1],
                tnsrs=[ch['N4'].clone(), ch['N4'].clone()],
            ))
            intrs.append(Interaction2Site(
                cpl=1.0, leading_site=s, terminal_site=s + 1,
                leading_tnsr=ch['G4'].clone(), terminal_tnsr=ch['G4dag'].clone(),
            ))

            # Quadratic 4-fermion part: A_{s,s+1} * I_{s+2} * A_{s+3,s+4}.
            for c1, w1 in a_terms:
                for c2, w2 in a_terms:
                    win = [
                        w1[0].clone(), w1[1].clone(),
                        ch['I4'].clone(),
                        w2[0].clone(), w2[1].clone(),
                    ]
                    intrs.append(InteractionNSite(
                        cpl=c1 * c2, label=['FOUR_FERM'],
                        sites=[s, s + 1, s + 3, s + 4], tnsrs=win,
                    ))

        impo_raw = build_ihamiltonian(intrs, N, spc, trunc={'thresh': 0})
        impo = build_ihamiltonian(intrs, N, spc)
        assert impo_raw.bond_dims == [77, 77]
        assert impo.bond_dims == [12, 12]

        pspc, pops = load_space('Ferm', 'U1')
        imps = init_imps(N, pspc, pops, bond_dim=4, seed=1)
        opts = Options(
            scheme='2s', n_iters=40, max_bond=4, grad_tol=1e-12, env_tol=1e-13,
        )
        summary = run(imps, impo, opts)

        assert summary.energy == pytest.approx(-1.0, abs=1e-12)
        assert summary.gradients[-1] < 1e-11

    def test_compressed_yukawa_four_fermion_environments_and_run(self):
        """Compressed long-range Yukawa 4-fermion iMPO gives consistent VUMPS runs."""
        spc, ops = build_fermionic('U1')
        ch = _fermion_nsite_channels(ops)
        N, kappa = 2, 0.7

        cell_intrs: list = []
        for s in range(N):
            cell_intrs.append(Interaction1Site(cpl=-0.4, site=s, tnsr=ops['N4'].clone()))

            for r in range(1, 5):
                cell_intrs.append(Interaction2Site(
                    cpl=-math.exp(-kappa * (r - 1)),
                    leading_site=s, terminal_site=s + r,
                    leading_tnsr=ops['G4'].clone(),
                    terminal_tnsr=ops['G4dag'].clone(),
                    intermid_tnsr=ops['Z4mid'].clone() if r > 1 else None,
                ))

            for r in range(1, 6):
                win = [ch['N4'].clone()] + [ch['I4'].clone()] * (r - 1) + [ch['N4'].clone()]
                cell_intrs.append(InteractionNSite(
                    cpl=0.8 * math.exp(-kappa * r), label=['DENS'],
                    sites=[s, s + r], tnsrs=win,
                ))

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

        impo = build_ihamiltonian(cell_intrs, N, spc, trunc={'thresh': 1e-12})

        # Verify left and right environment fixed points agree on energy per cell.
        pspc, pops = load_space('Ferm', 'U1')
        imps = init_imps(N, pspc, pops, bond_dim=6, seed=1)
        imps.canonical()
        _, e_l = left_environment(imps, impo, tol=1e-12)
        _, e_r = right_environment(imps, impo, tol=1e-12)
        assert e_l == pytest.approx(e_r, rel=1e-10, abs=1e-11)

        # Verify VUMPS decreases the variational gradient smoothly.
        opts = Options(
            scheme='1s', n_iters=6, max_bond=6, grad_tol=1e-6, env_tol=1e-10,
        )
        summary = run(imps, impo, opts)
        assert math.isfinite(summary.energy)
        assert summary.gradients[-1] < summary.gradients[0]

    def test_exponential_long_range_vumps_matches_exact_integral(self):
        """Rank-4 compressed staggered exponential iMPO matches the 2-band Bloch integral."""
        spc, ops = build_fermionic('U1')
        ch = _fermion_nsite_channels(ops)
        N, R, lam, delta = 2, 16, 0.35, 0.5

        intrs: list = [
            # Staggered potential opens a band gap on the 2-site cell so VUMPS
            # converges exponentially fast while keeping the model analytically solvable.
            Interaction1Site(cpl=+delta, site=0, tnsr=ops['N4'].clone()),
            Interaction1Site(cpl=-delta, site=1, tnsr=ops['N4'].clone()),
        ]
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

        # Compress [274, 274] down to the minimal rank-4 exponential iMPO [4, 4].
        impo = build_ihamiltonian(intrs, N, spc, trunc={'thresh': 1e-6})
        assert impo.bond_dims == [4, 4]

        # Exact half-filling energy density of the 2-band staggered model on the
        # reduced Brillouin zone k in [-pi/2, pi/2]:
        #   eps_even(k) = (eps(k) + eps(k + pi)) / 2
        #   eps_odd(k)  = (eps(k) - eps(k + pi)) / 2
        #   E_-(k)      = eps_even(k) - sqrt(eps_odd(k)^2 + delta^2).
        k_grid = np.linspace(-np.pi / 2, np.pi / 2, 200_000, endpoint=False)
        eps_k = -2.0 * (np.cos(k_grid) - lam) / (1.0 - 2.0 * lam * np.cos(k_grid) + lam ** 2)
        eps_kpi = -2.0 * (-np.cos(k_grid) - lam) / (1.0 + 2.0 * lam * np.cos(k_grid) + lam ** 2)
        e_minus = 0.5 * (eps_k + eps_kpi) - np.sqrt((0.5 * (eps_k - eps_kpi)) ** 2 + delta ** 2)
        e_exact = float(np.mean(e_minus)) * 0.5

        pspc, pops = load_space('Ferm', 'U1')
        imps = init_imps(N, pspc, pops, bond_dim=8, seed=2)
        opts = Options(
            scheme='2s', n_iters=20, max_bond=16, grad_tol=1e-7, env_tol=1e-10,
        )
        summary = run(imps, impo, opts)

        assert summary.energy == pytest.approx(e_exact, abs=1e-7)
