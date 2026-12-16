# run

Top-level XTRG entry point.

::: alice.algorithm.xtrg.run
    options:
      heading_level: 2

## Measuring the Energy

The squaring never refers back to `H`, so `run()` takes the Hamiltonian only
when an option measures the energy: `Options.obs_exact` at each `β`, or
`Options.obs_2beta` at `2β`:

```python
opts = xtrg.Options(tau_0=2 ** -12, n_steps=20, obs_exact=True, obs_2beta=True)
summary, artifact = xtrg.run(xtrg.Artifact(rho=rho0, beta=opts.tau_0, step=0), opts, H)
```

## See Also

- [Options](options.md) — configure the run.
- [Summary](summary.md) — thermodynamic history.
- [Artifact](artifact.md) — final density matrix.
