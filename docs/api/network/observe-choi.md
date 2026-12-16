# observe_choi

Measure a density matrix at doubled inverse temperature through its Choi image.

::: alice.network.observe.observe_choi
    options:
      show_source: false
      heading_level: 2

::: alice.network.observe.choi_log_norm
    options:
      show_source: false
      heading_level: 2

## Notes

The Choi image reads the density matrix `ρ` as a super-MPS over the doubled physical space, so `Tr[ρ† O ρ]` is an MPS–MPO–MPS sandwich with the observable acting on `phys_in` and `phys_out` closed directly from ket to bra. It is the same contraction the TgTRG environments perform with the Hamiltonian in place of `O`. Several observables stack as layers of the sandwich, so `observe_choi(rho, H, H)` gives `⟨H²⟩` without building the MPO for `H²`.

For `ρ(β) = e^{-βH}`, `ρ(β)† ρ(β) = ρ(2β)`. `observe_choi(rho, O)` is therefore `⟨O⟩` at `2β`, and `choi_log_norm(rho)` is `log Z(2β)`. Both [xtrg.run](../../algorithms/xtrg/run.md) and [tgtrg.run](../../algorithms/tgtrg/run.md) record these quantities under `Options.obs_2beta`.

## See Also

- [observe](observe.md) — `Tr[ρ O] / Tr[ρ]` at the density matrix's own β.
- [NormalMPO](normal-mpo.md) — the density matrix type.
- [thermal_mpo](thermal-mpo.md) — build `ρ(β)` by Taylor expansion.
