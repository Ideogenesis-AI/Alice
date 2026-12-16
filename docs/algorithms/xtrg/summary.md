# Summary

XTRG thermodynamic summary: β grid, log Z, and derived observables at each
cooling step. Density matrices are returned separately as
[`Artifact`](artifact.md).

::: alice.algorithm.xtrg.Summary
    options:
      heading_level: 2

## Serialization

`Summary` supports save/load via `torch.save` / `torch.load`:

```python
# Save after a run.
summary.save("thermal_result.ckpt")

# Load later.
from alice.algorithm.xtrg import Summary
summary = Summary.load("thermal_result.ckpt")
```

During `run()`, the latest summary is written to `thermal.ckpt` under
`Options.checkpoint_dir` (or the current working directory when that option
is unset). Serialization version is `2` (no density matrix in the payload).

`thermal.ckpt` is also where a resumed or continued run recovers its β/log Z
history from. A continued run appends to that history, so a single summary may
merge segments computed under different options (a larger `max_bond`, say). The
merged history records no marker of where the options changed, and the `u` /
`c_V` finite differences spanning the junction mix both accuracies — copy the
checkpoint directory beforehand to keep the original series for comparison.

## The Exact Energy

With `Options.obs_exact` enabled (and the Hamiltonian passed to `run()`),
`exact_energies` holds `Tr[ρH] / (Tr[ρ] L)` at each entry of `betas`. It
involves no finite difference, so comparing it against `energies` on the same
run measures the `ln 2` discretization error of the doubling grid.

## The 2β columns

With `Options.obs_2beta` enabled (and the Hamiltonian passed to `run()`),
`log_z_2beta`, `energies_2beta` and `specific_heats_2beta` are read off each
`ρ(β_n)` through its Choi image, a super-MPS over the doubled physical space,
using `ρ(β)† ρ(β) = ρ(2β)`:

| Column | Source |
|--------|--------|
| `log_z_2beta` | `log Tr[ρ† ρ]` |
| `energies_2beta` | `Tr[ρ† H ρ] / (Tr[ρ† ρ] L)` |
| `specific_heats_2beta` | `(2β)² (⟨H²⟩ − ⟨H⟩²) / L` |

They sit at twice each entry of `betas`, which on the doubling grid is the
next grid point, and reach one doubling past `β_max`. The energy and specific
heat involve no finite difference, so they avoid the `ln 2` discretization
error of `energies` and `specific_heats`. A compressed `ρ` is Hermitian only up
to its truncation error, so `Tr[ρ† H ρ]` agrees with `Tr[ρ H ρ]` to that error.

## See Also

- [Artifact](artifact.md) — density-matrix snapshot at one cooling step.
- [Options](options.md) — configuration for the run that produced this summary.
- [run](run.md) — returns `(Summary, Artifact)`.
