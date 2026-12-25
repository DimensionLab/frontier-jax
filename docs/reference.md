# frontier-jax reference

What a run writes, several GPUs, precision, and how to add a framework. Start with the
[README](../README.md).

## What a run gives

- `train/...`, `sim/...` and `perf/...` metrics while it runs, `eval/...` against the example's
  reference: a closed-form solution, a published table or a finer solve. The run's summary names it.
- Checkpoints in one format for all six frameworks (`frontier_jax.runtime.checkpoint`), and
  resuming from them.
- `export/stablehlo/model.stablehlo`: the trained model or the solver step as a program that JAX
  runs without the framework, and `export/onnx/model.onnx` where the converter supports the model.
  Both are checked against the original on the example's inputs before they are kept.
- One data split for each job: `val/...` metrics while a neural operator trains, `eval/...` on a
  test set that nothing else has used. The operator with the lowest `val/` error is the one reported;
  an `eval/` metric cannot choose it.
- `predictions/`: the fields with their reference and error for the app's viewers (thinned to
  64 MB a sample, `viewer_mb`), and `films/`, some of them also without text (`*-clean.mp4`). Films
  are drawn on the machine that ran the example and need no OpenGL.
- `records/`: a benchmark record and an evaluation record of the run, in a job of a Frontier
  server. Elsewhere `params: { records: true }` writes them.

## Several GPUs

`resources: { gpus: 2, distribution: devices }`. A training gives every GPU its own batch and averages
the gradients, a set of Exponax simulations is divided between them, and XLB splits its grid. XLB
and Exponax give the same result on one and two GPUs; a training draws other random batches, so its
error agrees only roughly.

If a run on several GPUs stands still with the GPUs at full utilisation and little power drawn, the
machine may not be able to exchange data between them; try another machine.

## Precision

The runtime asks JAX for true float32 matrix products. JAX's own default lets recent NVIDIA GPUs
use TF32, with 10 bits of mantissa. On the lid-driven cavity that makes the error to the published
velocities 3.5 times larger. `params: { matmul_precision: tensorfloat32 }` turns
it back on; the two 2D turbulence emulators do, because their error is learned, not rounded.
Every record names the setting.

## Add a framework

A framework is a folder with a `framework.toml`, an adapter that lists its cases, and the cases:

```python
class AcmeAdapter(JaxAdapter):
    cases = {"burgers-1d": "frontier_acme.cases.burgers:Burgers"}
```

A case is a `LearnCase` (an initial state and a loss) or a `SimulateCase` (an initial state and a
step), with `evaluate`, `predict` and `fields`. The compiled loops, sharding over GPUs,
checkpoints, export, films and records come from `frontier_jax`. A run may also name a case of
your own with the parameter `case: module:Class`.

`frontier_jax/case.py` documents the contract; `frontier_jax/exponax` is the shortest example.

## Limits

`python -m frontier.frameworks describe <id>` lists what each framework cannot do and why. JaxSSO
and tatva compute in float64 on one device and export StableHLO only. Exponax's steppers use
multi-dimensional FFTs, which have no ONNX conversion. JAX has no Metal backend, so a Mac uses
its CPU.
