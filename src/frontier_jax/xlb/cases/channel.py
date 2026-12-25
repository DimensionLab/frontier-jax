# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""Turbulent channel flow at a friction Reynolds number of 180, XLB's
``turbulent_channel_3d`` example, with the mean velocity profile compared with the direct
numerical simulation of Moser, Kim & Mansour (1999)."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample
from frontier_jax.volume import q_criterion

from .lattice import FlowCase

log = logging.getLogger(__name__)

#: the profile file of the upstream example (mean velocity over wall distance, wall units)
DNS_URL = (
    "https://raw.githubusercontent.com/Autodesk/XLB/"
    "f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/data/turbulent_channel_dns_data.json"
)
DNS_SHA256 = "12fb2a17fcfbd2256dc0d61d5db52f4b86560a415f271aec8f2db94f50787867"
DNS_FILE = "turbulent_channel_dns_data.json"
#: the Reynolds stresses of the same simulation, from its authors' database
STRESS_URL = "https://turbulence.oden.utexas.edu/data/MKM/chan180/profiles/chan180.reystress"
STRESS_SHA256 = "61f282379b80192ac8eba087aabdc41e891e854926161db866ca23fbf9111608"


def reichardt(y_plus: np.ndarray) -> np.ndarray:
    """Reichardt's composite law of the wall: the mean velocity u+ at the distance y+."""
    y = np.asarray(y_plus, dtype=np.float64)
    return 2.5 * np.log1p(0.4 * y) + 7.8 * (1 - np.exp(-y / 11) - y / 11 * np.exp(-0.33 * y))


def disturbed_profile(
    shape: tuple[int, ...], re_tau: float, amplitude: float, rng: np.random.Generator
) -> np.ndarray:
    """``(3, X, Y, Z)`` in friction velocities: the mean profile of a turbulent channel and
    a disturbance that is the curl of random waves, so free of divergence and zero at the
    walls. ``amplitude`` is its root mean square."""
    nx, ny, nz = shape
    zeta = np.linspace(-1.0, 1.0, nz)
    x = 2 * np.pi * np.arange(nx) / nx
    y = 2 * np.pi * np.arange(ny) / ny
    fade, slope = (1 - zeta**2) ** 2, -4 * zeta * (1 - zeta**2)
    # the box is 6 x 3 x 2 half-widths: derivatives per half-width
    fx, fy = 2 * np.pi / (2.0 * nx / nz), 2 * np.pi / (2.0 * ny / nz)
    u = np.zeros((3, nx, ny, nz))
    for _ in range(48):
        kx, ky, kz = int(rng.integers(0, 7)), int(rng.integers(1, 9)), int(rng.integers(1, 5))
        a = rng.normal(size=3) / np.sqrt(kx**2 + ky**2 + kz**2)
        phase = (kx * x[:, None] + ky * y[None, :] + rng.uniform(0, 2 * np.pi))[..., None]
        wave = kz * np.pi / 2 * (zeta + 1) + rng.uniform(0, 2 * np.pi)
        shape_z = fade * np.cos(wave)
        shape_dz = slope * np.cos(wave) - fade * kz * np.pi / 2 * np.sin(wave)
        c, s = np.cos(phase), -np.sin(phase)
        dx, dy, dz = kx * fx * s * shape_z, ky * fy * s * shape_z, c * shape_dz
        u += np.stack([a[2] * dy - a[1] * dz, a[0] * dz - a[2] * dx, a[1] * dx - a[0] * dy])
    u *= amplitude / np.sqrt(np.mean(np.sum(u**2, axis=0) / 3))
    u[0] += reichardt(re_tau * (1 - np.abs(zeta)))
    u[..., 0] = u[..., -1] = 0.0
    return u


def _relative(profile: Mapping[str, np.ndarray], name: str) -> float:
    reference = profile[f"{name}_reference"]
    return float(np.linalg.norm(profile[name] - reference) / np.linalg.norm(reference))


class TurbulentChannel(FlowCase):
    """A periodic channel between two no-slip walls, driven by a constant body force.

    Parameters: ``half_width`` (lattice nodes; the grid is 6 x 3 x 2 half-widths, walls
    normal to z), ``reynolds_tau`` (friction Reynolds number), ``friction_velocity``
    (lattice units), ``collision`` (upstream uses the entropic ``KBC``), ``steps``.

    ``start`` is ``developed`` (Reichardt's mean profile with divergence-free disturbances
    of ``disturbance`` friction velocities, which turn into turbulence within a few eddy
    turnover times) or ``noise`` (upstream's small random velocities, which take tens of
    them). One turnover time is ``half_width / friction_velocity`` steps. The mean profile
    compared with the reference is averaged over time from the turnover time
    ``statistics_from`` on, sampled every ``statistics_every`` steps.

    The body force is of the order of 1e-8 to 1e-7 per step, near the rounding of float32
    populations: run this example with ``resources.precision: float64``, as upstream does.
    """

    velocity_set = "D3Q27"
    defaults: ClassVar[Mapping[str, Any]] = {
        **FlowCase.defaults,
        "half_width": 50,
        "reynolds_tau": 180.0,
        "friction_velocity": 0.005,
        "collision": "KBC",
        "start": "developed",
        "disturbance": 3.0,
        "statistics_from": 6.0,
        "statistics_every": 20,
        "steps": 140000,
        "log_every": 1000,
        "frame_every": 0,
        "checkpoint_every": 0,
    }

    def prepare(self) -> None:
        self.dns_path = self.fetch(DNS_URL, DNS_FILE, DNS_SHA256)
        self.stress_path = self.fetch(STRESS_URL, "chan180.reystress", STRESS_SHA256)

    def build(self) -> None:
        self.h = int(self.p["half_width"])
        self.re_tau = float(self.p["reynolds_tau"])
        self.velocity_scale = float(self.p["friction_velocity"])
        self.viscosity = self.velocity_scale * self.h / self.re_tau
        # films and series are shown in eddy turnover times: half-width / friction velocity
        self.time_scale = self.h / self.velocity_scale
        self.title = f"Channel, Re\u03c4 {self.re_tau:g}, {6 * self.h}x{3 * self.h}x{2 * self.h}"
        if self.rt.precision != "float64":
            log.warning(
                "the turbulent channel is running in float32: its body force is below the "
                "rounding of the populations; use resources.precision float64"
            )
        super().build()
        dns = json.loads(self.dns_path.read_text())
        self.dns_y = np.asarray(dns["y+"], dtype=np.float64)
        self.dns_u = np.asarray(dns["Umean"], dtype=np.float64)
        nodes = np.arange(self.shape[2])
        distance = np.minimum(nodes, nodes[::-1]) * self.velocity_scale / self.viscosity
        self.dns_on_grid = np.interp(distance, self.dns_y, self.dns_u)
        # columns: y, y+, R_uu, R_vv, R_ww, R_uv (v is normal to the wall there, w here)
        self.dns_stress = np.loadtxt(self.stress_path)[:, 1:6].T
        self._profile: dict[str, np.ndarray] | None = None

    def grid_shape(self) -> tuple[int, ...]:
        return (6 * self.h, 3 * self.h, 2 * self.h)

    def relaxation(self) -> float:
        return 1.0 / (3.0 * self.viscosity + 0.5)

    def force(self) -> Any:
        drive = np.zeros(3)
        drive[0] = self.re_tau**2 * self.viscosity**2 / self.h**3
        return drive

    def boundary_conditions(self, grid: Any) -> list[Any]:
        from xlb.operator.boundary_condition import RegularizedBC

        box = grid.bounding_box_indices(remove_edges=True)
        walls = [box["bottom"][d] + box["top"][d] for d in range(3)]
        return [RegularizedBC("velocity", prescribed_value=(0.0, 0.0, 0.0), indices=walls)]

    def start_velocity(self, key: Any) -> Any:
        import jax

        if self.p["start"] == "noise":
            return 1e-2 * jax.random.uniform(key, (3, *self.shape))
        if self.p["start"] != "developed":
            raise ValueError(f"unknown start {self.p['start']!r} (known: developed, noise)")
        rng = np.random.default_rng(np.asarray(jax.random.key_data(key)).tolist())
        return self.velocity_scale * disturbed_profile(
            self.shape, self.re_tau, float(self.p["disturbance"]), rng
        )

    # -- statistics --------------------------------------------------------------------------

    def initial(self, key: Any) -> Any:
        import jax.numpy as jnp

        empty = jnp.zeros((7, self.shape[2]), dtype=self.policy.compute_precision.jax_dtype)
        return {**super().initial(key), "sums": empty, "samples": jnp.zeros((), empty.dtype)}

    def step(self, state: Any, index: Any) -> Any:
        import jax
        import jax.numpy as jnp

        state = super().step(state, index)
        begin = float(self.p["statistics_from"]) * self.time_scale
        due = (index >= begin) & (index % int(self.p["statistics_every"]) == 0)

        def add(s: Any) -> Any:
            _, u = self.macro(s["f"])
            u = u / self.velocity_scale
            products = jnp.stack([u[0] ** 2, u[1] ** 2, u[2] ** 2, u[0] * u[2]])
            seen = jnp.mean(jnp.concatenate([u, products]), axis=(1, 2))
            return {**s, "sums": s["sums"] + seen, "samples": s["samples"] + 1}

        return jax.lax.cond(due, add, lambda s: s, state)

    def monitor(self, state: Any, rho: Any, u: Any) -> dict[str, Any]:
        import jax.numpy as jnp

        mean = jnp.mean(u[0], axis=(0, 1)) / self.velocity_scale
        # the running average against the DNS profile: it levels off when it has converged
        average = state["sums"][0] / jnp.maximum(state["samples"], 1)
        away = jnp.where(state["samples"] > 0, average - self.dns_on_grid, 0.0)
        return {
            "bulk_velocity": jnp.mean(mean),
            "centre_velocity": mean[self.shape[2] // 2],
            "mean_profile_rms": jnp.sqrt(jnp.mean(away**2)),
        }

    # -- reference ---------------------------------------------------------------------------

    def profile(self, state: Any) -> dict[str, np.ndarray]:
        """Mean velocity and velocity fluctuations over wall distance in wall units, the two
        halves of the channel averaged, with the DNS values at the same distances."""
        samples = float(state["samples"])
        if samples:
            sums = np.asarray(state["sums"], dtype=np.float64) / samples
        else:  # stopped before the statistics began: this instant
            seen = self._viewed(state)
            u = np.stack([seen[n] for n in ("u", "v", "w")]).astype(np.float64)
            products = np.stack([u[0] ** 2, u[1] ** 2, u[2] ** 2, u[0] * u[2]])
            sums = np.concatenate([u, products]).mean(axis=(1, 2))
        mean = sums[:3]
        spread = np.sqrt(np.maximum(sums[3:6] - mean**2, 0.0))
        shear = sums[6] - mean[0] * mean[2]
        half = (mean.shape[1] + 1) // 2

        def fold(a: np.ndarray, sign: float = 1.0) -> np.ndarray:
            return 0.5 * (a[:half] + sign * a[::-1][:half])

        y_plus = np.arange(half) * self.velocity_scale / self.viscosity
        keep = (y_plus > 0) & (y_plus <= self.dns_y.max())
        y_dns, uu, vv, ww, uv = self.dns_stress
        ours = {
            "u_plus": fold(mean[0]),
            "streamwise_rms": fold(spread[0]),
            "spanwise_rms": fold(spread[1]),
            "wall_normal_rms": fold(spread[2]),
            "shear_stress": -fold(shear, -1.0),
        }
        theirs = {
            "u_plus": (self.dns_y, self.dns_u),
            "streamwise_rms": (y_dns, np.sqrt(uu)),
            "spanwise_rms": (y_dns, np.sqrt(ww)),
            "wall_normal_rms": (y_dns, np.sqrt(vv)),
            "shear_stress": (y_dns, -uv),
        }
        out = {"y_plus": y_plus[keep]}
        for name, values in ours.items():
            out[name] = values[keep]
            out[f"{name}_reference"] = np.interp(out["y_plus"], *theirs[name])
        return out

    def evaluate(self, state: Any) -> dict[str, float]:
        got = self.profile(state)
        self._profile = got
        diff = got["u_plus"] - got["u_plus_reference"]
        out = {
            "eval/u_plus_rms": float(np.sqrt(np.mean(diff**2))),
            "eval/u_plus_max": float(np.max(np.abs(diff))),
            "eval/u_plus_rel_l2": _relative(got, "u_plus"),
            "eval/u_plus_centre": float(got["u_plus"][-1]),
            "eval/u_plus_centre_reference": float(got["u_plus_reference"][-1]),
        }
        for name in ("streamwise_rms", "wall_normal_rms", "spanwise_rms", "shear_stress"):
            out[f"eval/{name}_rel_l2"] = _relative(got, name)
            out[f"eval/{name}_peak"] = float(np.max(got[name]))
            out[f"eval/{name}_peak_reference"] = float(np.max(got[f"{name}_reference"]))
        # the total shear stress falls linearly from the wall: its value there gives the
        # friction velocity the flow really has, whatever the force was meant to give
        y, total = got["y_plus"], np.gradient(got["u_plus"], got["y_plus"]) + got["shear_stress"]
        middle = (y > 30) & (y < 0.85 * self.re_tau)
        if middle.sum() > 2:
            at_wall = float(np.polyfit(y[middle], total[middle], 1)[1])
            out["eval/reynolds_tau"] = float(self.re_tau * np.sqrt(max(at_wall, 0.0)))
        out["eval/turnover_times"] = float(int(self.p["steps"]) / self.time_scale)
        out["eval/statistics_turnover_times"] = (
            float(state["samples"]) * int(self.p["statistics_every"]) / self.time_scale
        )
        return out

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "reynolds_tau": self.re_tau,
            "body_force": float(self.force()[0]),
            "steps_per_turnover": self.time_scale,
            "selection": "Limits of the comparison: the box (6 x 3 half-widths) is smaller than "
            "that of the DNS, the centreline Mach number is about "
            f"{18.3 * self.velocity_scale * 3**0.5:.2f} where the DNS is incompressible, and the "
            "flow starts from a turbulent mean profile with random disturbances.",
            "reference": {
                "kind": "solver",
                "name": "Moser, Kim & Mansour, Phys. Fluids 11 (1999) 943-945: spectral DNS of "
                "turbulent channel flow at Re_tau = 178",
                "detail": "mean velocity, velocity fluctuations and Reynolds shear stress in "
                "wall units at the lattice nodes of one half-channel, averaged over planes "
                "and over time",
            },
        }

    # -- frames ------------------------------------------------------------------------------

    def frame(self, state: Any) -> dict[str, Any]:
        """The vortices (Q-criterion) and the streamwise velocity, both in wall units and
        half precision: a few hundred frames of the whole channel fit in memory."""
        import jax
        import jax.numpy as jnp

        if getattr(self, "_seen", None) is None:
            wall = self.velocity_scale / self.viscosity  # wall units per lattice length

            def seen(f: Any) -> dict[str, Any]:
                _, u = self.macro(f)
                u = (u / self.velocity_scale).astype(jnp.float32)
                q = q_criterion(u, (wall,) * 3, (True, True, False))
                return {"q": q.astype(jnp.float16), "u": u[0].astype(jnp.float16)}

            self._seen = jax.jit(seen)
        return self._seen(state["f"])

    def series(self, frames: dict[str, Any], times: Any) -> Iterable[FieldSample]:
        t = np.asarray(times, dtype=np.float64) / self.time_scale
        u = frames["u"]
        # a node near y+ = 15, where the streaks are strongest
        near = max(1, round(15.0 * self.viscosity / self.velocity_scale))
        space = (1.0 / self.h,) * 3
        about = {"time_label": "t u_tau / h", "fps": 30}
        yield FieldSample(
            "streaks",
            {"u_plus": u[:, :, :, near].astype(np.float32)},
            times=t,
            spacing=space[:2],
            meta={"title": f"{self.title}: streaks at y+ = {near * self.re_tau / self.h:.0f}"}
            | about,
        )
        yield FieldSample(
            "side",
            {"u_plus": u[:, :, self.shape[1] // 2, :].astype(np.float32)},
            times=t,
            spacing=(space[0], space[2]),
            meta={"title": f"{self.title}: a plane along the flow"} | about,
        )
        yield FieldSample(
            "volume",
            {"u_plus": u[:: max(1, len(t) // 20)].astype(np.float32)},
            times=t[:: max(1, len(t) // 20)],
            spacing=space,
            meta={"title": self.title, "slice_axis": 1} | about | {"fps": 4},
        )

    def _closing(self) -> str:
        """The mean profile against the DNS, once it was evaluated on averaged statistics."""
        if self._profile is None:
            return ""
        away = 100 * _relative(self._profile, "u_plus")
        return f"Mean profile {away:.2g} % from Moser, Kim and Mansour (1999)"

    def volumes(self, frames: dict[str, list[Any]], steps: Any) -> Iterable[Any]:
        from frontier_jax.volume import VolumeFilm

        t = np.asarray(steps, dtype=np.float64) / self.time_scale
        half = self.shape[2] // 2 + 1  # the lower half of the channel, seen from the middle
        near = max(1, round(15.0 * self.viscosity / self.velocity_scale))
        yield VolumeFilm(
            name="vortices",
            count=len(t),
            volume=lambda i: frames["q"][i][:, :, :half],
            level=float(self.p.get("vortex_level", 0.012)),
            size=(6.0, 3.0, half / self.h),
            colour=lambda i: frames["u"][i][:, :, :half],
            limits=(2.0, 20.0),
            cmap="RdYlBu_r",
            title=f"Turbulent channel flow, Re\u03c4 = {self.re_tau:g}: vortices above one wall",
            subtitle="XLB: a classical lattice Boltzmann solver in JAX, not a trained model",
            closing=self._closing(),
            label="streamwise velocity u\u207a",
            clock=lambda i: f"t u\u03c4 / h = {t[i]:.2f}",
            floor=lambda i: frames["u"][i][:, :, near],
            floor_limits=(2.0, 18.0),
            azimuth=(-62.0, -50.0),
            elevation=32.0,
            zoom=1.12,
            edges=False,
        )

    def fields(self, state: Any) -> Iterable[FieldSample]:
        yield from super().fields(state)
        got = self._profile or self.profile(state)
        for sample, names, title in (
            ("mean-profile", ["u_plus"], "Mean velocity"),
            (
                "fluctuations",
                ["streamwise_rms", "spanwise_rms", "wall_normal_rms", "shear_stress"],
                "Velocity fluctuations and Reynolds shear stress",
            ),
        ):
            values = {n: got[n] for n in names}
            values |= {f"{n}_reference": got[f"{n}_reference"] for n in names}
            values |= {f"{n}_error": np.abs(got[n] - got[f"{n}_reference"]) for n in names}
            yield FieldSample(
                sample,
                values,
                coords={"x": got["y_plus"]},
                meta={"title": f"{title} over wall distance y+, against the DNS"},
            )
