# build_ihamiltonian

Build a Hamiltonian iMPO over a unit cell from a list of `Interaction` objects.

::: alice.build_ihamiltonian
    options:
      show_source: false
      heading_level: 2

## Notes

The interactions come from `build_interaction` on a geometry whose `bcx` is `IBC` and whose `lx` is the length of the unit cell, not of a chain. Every multi-site term is anchored inside `[0, N)`: `leading_site` for `Interaction2Site` and `min(sites)` for `InteractionNSite` must lie in `[0, N)`, while `terminal_site` or `max(sites)` may reach past the end of the cell onto subsequent copies.

By default (`trunc=None`), `build_ihamiltonian` deduplicates shared `InteractionNSite` prefixes and calls `iMPO.compact()` with its default threshold (`1e-14` in double precision), compressing the interior operator channels while keeping the start and finish channels intact for `boundary_vectors`, `window_mpo`, and VUMPS; see [iMPO](../network/impo.md). Pass `trunc={'thresh': 0}` (without `'nkeep'`) to skip both prefix merging and compression and return the raw automaton.

## See Also

- [build_interaction](../interaction/build-interaction.md) — produces the `interactions` list.
- [InteractionNSite](../interaction/interaction-nsite.md) — multi-site interaction windows.
- [build_hamiltonian](build-hamiltonian.md) — the finite counterpart.
- [iMPO](../network/impo.md) — returned type and `compact()` compression method.
- [vumps.run](../../algorithms/vumps/run.md) — passes this iMPO to the VUMPS solver.
