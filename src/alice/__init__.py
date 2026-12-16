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


"""Alice: 1D tensor network algorithms built on Nicole."""

from importlib.metadata import version

from .network import (
    Interaction, Interaction1Site, Interaction2Site, InteractionNSite,
    build_interaction,
    build_hamiltonian,
    build_ihamiltonian,
    MPS, MPO, Network,
    iMPS, iMPO, iNetwork,
    init_mps,
    init_imps,
    observe,
    observe_choi,
)
from .algorithm import dmrg, tdvp, tgtrg, vumps, xtrg
from .logging import configure_logging

__version__ = version('alice-net')

__all__ = [
    # data types
    'Interaction',
    'Interaction1Site',
    'Interaction2Site',
    'InteractionNSite',
    # high-level entry points
    'build_interaction',
    'build_hamiltonian',
    'build_ihamiltonian',
    # finite tensor network
    'MPS',
    'MPO',
    'Network',
    # infinite tensor network
    'iMPS',
    'iMPO',
    'iNetwork',
    # initializers
    'init_mps',
    'init_imps',
    # measurement
    'observe',
    'observe_choi',
    # algorithms (as submodules)
    'dmrg',
    'tdvp',
    'tgtrg',
    'vumps',
    'xtrg',
    # logging
    'configure_logging',
]
