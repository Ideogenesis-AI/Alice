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


"""Network module for MPS/MPO operations."""

from .interaction import (
    Interaction,
    Interaction1Site,
    Interaction2Site,
    InteractionNSite,
    build_interaction,
)
from .network import MPS, MPO, Network
from .infinite import iMPS, iMPO, iNetwork
from .automps import init_mps
from .autoimps import init_imps
from .observe import choi_log_norm, observe, observe_choi
from .autompo import build_hamiltonian
from .autoimpo import boundary_vectors, build_ihamiltonian, window_mpo
from .thermal import NormalMPO, thermal_mpo

__all__ = [
    # interaction
    'Interaction',
    'Interaction1Site',
    'Interaction2Site',
    'InteractionNSite',
    'build_interaction',
    # network
    'MPS',
    'MPO',
    'Network',
    # infinite network
    'iMPS',
    'iMPO',
    'iNetwork',
    # automps
    'init_mps',
    # autoimps
    'init_imps',
    # observe
    'observe',
    'observe_choi',
    'choi_log_norm',
    # autompo
    'build_hamiltonian',
    # autoimpo
    'build_ihamiltonian',
    'boundary_vectors',
    'window_mpo',
    # thermal
    'NormalMPO',
    'thermal_mpo',
]
