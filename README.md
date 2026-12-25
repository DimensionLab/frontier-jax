# frontier-jax

Run open-source physics-AI and simulation frameworks for JAX through one command: train a network
that solves an equation, learn to predict turbulence, simulate a flow or optimise a structure. Each
example installs what it needs, runs on your GPU, checks its result against a reference and draws
it.

![A trained network predicts turbulence next to the solver it learned from](media/unet.webp)

*Left: a trained PDEquinox U-Net predicts 2D turbulence it has not seen. Right: the Exponax solver
it learned from. The error grows with time: 2.5 % after 10 steps, 20 % after 60, mean of 16 flows.
Computed beforehand, with more training than the example's default.*

## Install

You need Linux with an NVIDIA GPU and a recent driver (580 or newer for CUDA 13), 20 GB of free disk
and [uv](https://docs.astral.sh/uv/getting-started/installation/). On a Mac or without a GPU, JAX
uses the CPU. No Frontier account or server is needed.

```bash
git clone https://github.com/DimensionLab/frontier-jax && cd frontier-jax
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
```

No machine at hand? See
[Run it on any GPU](https://github.com/DimensionLab/frontier-sdk/blob/main/docs/run-on-any-gpu.md).

## First result

```bash
python -m frontier.frameworks run --framework exponax --example kolmogorov-flow-2d --provision --out runs/turbulence
```

A fluid is stirred until it becomes turbulent. `--provision` first installs JAX for CUDA and
Exponax. After one to two minutes, that included, the command ends with

```text
Result
  eval/rel_l2: 9.759e-06 (as expected: at most 9.76e-05)
Pictures and films
  runs/turbulence/films/final.png
  runs/turbulence/films/rollout.mp4
  ...
```

This example is a classical solver, not a trained model. The number compares it with the same solver
at half the time step, so it checks the stepping in time. `final.png` shows the vortices:

![The computed vortices, the reference and the difference](media/turbulence.jpg)

## More examples

Put the framework and the example into the same command.

| Framework and example | What is solved | Solver | | GPU memory | Time |
|---|---|---|---|---|---|
| `exponax` `kolmogorov-flow-2d` | Forced turbulence | classical | 2D | 0.3 GB | 1 min |
| `xlb` `lid-driven-cavity-2d` | Flow in a box with a sliding lid, against published values | classical | 2D | not measured | 1 min |
| `exponax` `swift-hohenberg-3d` | Patterns that form from noise | classical | 3D | 0.7 GB | 1 min |
| `jinns` `burgers-1d` | A wave that steepens into a shock, from the equation alone | trained | 1D in time | 0.5 GB | 3 min |
| `pdequinox` `kolmogorov-unet-2d` | A network that predicts turbulence | trained | 2D | 3 GB | 15 min |
| `xlb` `flow-past-sphere-3d` | Flow around a sphere | classical | 3D | 1.6 GB | 3 min |
| `jaxsso` `gridshell-station-shape` | The stiffest shape of a grid shell roof | classical, optimised through the solver | 3D | 0.5 GB | 2 min |
| `tatva` `elastodynamics-3d` | A stress wave in a bar | classical | 3D | 0.2 GB | 1 min |

Times and memory are from single runs on an NVIDIA RTX A5000 or RTX 4000 Ada, without the
installation. `python -m frontier.frameworks examples jinns` lists every example of a framework.

XLB needs two system packages: `sudo apt-get install -y libgl1 libxrender1` on Ubuntu or Debian.
tatva needs Python 3.12 or newer.

![Patterns forming in a cube](media/swift-hohenberg-3d.webp)

*`exponax` `swift-hohenberg-3d`: a classical solver, not a trained model. Computed beforehand on a
finer grid than the example's default.*

## The frameworks

| Framework | What it is | Licence |
|---|---|---|
| [jinns](https://gitlab.com/mia_jinns/jinns) | physics-informed networks, forward and inverse | Apache-2.0 |
| [Exponax](https://github.com/Ceyron/exponax) | spectral solvers in 1D, 2D and 3D | MIT |
| [PDEquinox](https://github.com/Ceyron/pdequinox) | U-Net, FNO and other neural operators | MIT |
| [XLB](https://github.com/Autodesk/XLB) | differentiable lattice Boltzmann flow solver | Apache-2.0 |
| [JaxSSO](https://github.com/GaoyuanWu/JaxSSO) | shape optimisation of trusses, beams and shells | MIT |
| [tatva](https://github.com/smec-ethz/tatva) | differentiable finite elements | LGPL-3.0 |

They are installed as published and are not part of this package. Please cite the framework you
use.

## In the Frontier app

This is also an extension of [Frontier](https://frontier.dimensionlab.org), a commercial platform.
There every example is a template with live curves, results in 3D in the browser and runs on your
own or rented machines. Everything above works without it.

## Change it

Change an example's numbers with, for example, `--set params.num_points=512`, or fork the repository and edit the case under
`src/frontier_jax/`. [The reference](docs/reference.md) shows how to add your own case or a new
framework, use several GPUs and export a model.

```bash
uv pip install pytest && python -m pytest tests -m "not slow"
```

## Licence, citation, help

Apache-2.0, see [LICENSE](LICENSE). In research, cite the framework whose example you ran (the
example's description names the paper) and link this repository.
[Open an issue](https://github.com/DimensionLab/frontier-jax/issues) with the command, its output
and the output of `nvidia-smi`.
