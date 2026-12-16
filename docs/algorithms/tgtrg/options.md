# Options

TgTRG run options.

::: alice.algorithm.tgtrg.Options
    options:
      heading_level: 2

## TOML Loading

`Options` can be loaded directly from a TOML section:

```python
import tomllib
from alice.algorithm import tgtrg

with open("config.toml", "rb") as f:
    cfg = tomllib.load(f)

opts = tgtrg.Options.from_toml(cfg["free_fermion"]["algorithm"])
```

Every option but `taus` is a scalar or a string, so a stacked schedule is two
sections:

```toml
[free_fermion.cooling_exp]
scheme       = "2s"
grid         = "exp"
tau_0        = 0.000244140625   # 2^{-12}
n_steps      = 13               # -> beta = 2
order        = 2
max_bond     = 64
trunc_thresh = 1e-12

[free_fermion.cooling_lin]
scheme       = "2s"
grid         = "lin"
tau_0        = 0.000244140625
tau          = 0.5
n_steps      = 33               # -> beta = 2 + 31 * 0.5
order        = 2
max_bond     = 64
trunc_thresh = 1e-12
```

`tau_0` is carried into the linear section because the recovered history was
built on it; `n_steps` counts from the Taylor state in both.

A custom phase takes its step sizes as a TOML array. It is anchored on its
end: the phase starts at step `n_steps - len(taus)`, so continuing the
exponential section above with four custom steps ends at step 17:

```toml
[free_fermion.cooling_custom]
scheme       = "2s"
grid         = "custom"
taus         = [0.25, 0.5, 0.5, 1.0]
n_steps      = 17               # 13 + len(taus) -> beta = 2 + 2.25
obs_2beta    = true
max_bond     = 64
trunc_thresh = 1e-12
```

Resuming an interrupted custom phase reuses the same section unchanged. The
step it stopped at selects the next entry of `taus`, and the increments
already recorded in `thermal.ckpt` are checked against the head of the list.

## See Also

- [Overview](index.md) — grid modes, step size, and the stacked schedule.
- [Lessons](lessons.md) — how large a step may be, and why `max_bond` is the knob that moves the floor.
- [Summary](summary.md) — thermodynamic history.
- [Artifact](artifact.md) — density-matrix snapshots.
- [run](run.md) — pass `Options` here.
