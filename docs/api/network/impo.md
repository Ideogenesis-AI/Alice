# iMPO

Infinite matrix product operator: a unit cell of `N` site tensors that tiles the chain.

::: alice.iMPO
    options:
      show_source: false
      heading_level: 2
      members:
        - compact

## Notes

A Hamiltonian iMPO carries the upper-triangular automaton structure the environment solver reads: offset `0` in the vacuum sector is the start channel, offset `-1` is the finish channel, and both act as the identity on the diagonal. Unlike [MPO](mpo.md), an `iMPO` is not swept into open-boundary canonical form; instead, `iMPO.compact()` compresses only the interior operator channels via block-diagonal gauge transforms `diag(1, M_b, 1)`, leaving both boundary channels, VUMPS fixed-point equations, and finite cuts from `window_mpo` intact.

## See Also

- [iNetwork](inetwork.md) — base class providing bond bookkeeping and `serialize()`.
- [iMPS](imps.md) — infinite matrix product state.
- [MPO](mpo.md) — the finite counterpart.
- [build_ihamiltonian](../hamiltonian/build-ihamiltonian.md) — assemble a Hamiltonian iMPO.
- [vumps.run](../../algorithms/vumps/run.md) — the solver that consumes it.
