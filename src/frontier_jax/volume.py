# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""Films of 3D fields as lit isosurfaces, ray-marched with JAX on the device of the run.

A case yields :class:`VolumeFilm` objects; :func:`render_film` writes each twice, with its
title, clock and colour scale (``<name>.mp4``) and without any text (``<name>-clean.mp4``).
No OpenGL is involved, so it works on a headless machine.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

BACKGROUND = (0.030, 0.039, 0.055)


@dataclass
class VolumeFilm:
    """An isosurface moving in time.

    ``volume(i)`` and ``colour(i)`` give frame ``i`` as ``(X, Y, Z)`` arrays: the surface is
    where the volume crosses ``level`` from below, painted with ``colour`` over ``limits``.
    ``floor(i)``, when given, is an ``(X, Y)`` image laid on the plane ``z = 0`` over
    ``floor_limits``. ``size`` is the extent of the box in x, y and z. ``subtitle`` stands
    under the title and says what computed the film; ``closing`` appears for the last three
    seconds, at the upper right.
    """

    name: str
    count: int
    volume: Callable[[int], np.ndarray]
    level: float
    size: tuple[float, float, float]
    colour: Callable[[int], np.ndarray]
    limits: tuple[float, float]
    title: str = ""
    subtitle: str = ""
    closing: str = ""
    label: str = ""
    clock: Callable[[int], str] | None = None
    floor: Callable[[int], np.ndarray] | None = None
    floor_limits: tuple[float, float] = (0.0, 1.0)
    cmap: str = "turbo"
    floor_cmap: str = "bone"
    azimuth: tuple[float, float] = (-60.0, -45.0)  # degrees, first and last frame
    elevation: float = 28.0
    zoom: float = 1.0
    edges: bool = True  # outline the box
    fps: int = 30
    width: int = 1920
    height: int = 1080


def _camera(azimuth: float, elevation: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(view, right, up)`` unit vectors of an orbiting camera; ``view`` points away from
    the eye."""
    a, e = np.radians(azimuth), np.radians(elevation)
    eye = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    view = -eye
    right = np.cross(view, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return view, right, np.cross(right, view)


def _trilinear(volume: Any, q: Any) -> Any:
    """``volume`` at the points ``q (..., 3)`` in cell units, clamped at the border."""
    import jax.numpy as jnp

    shape = jnp.array(volume.shape)
    q = jnp.clip(q, 0.0, shape - 1.001)
    base = jnp.floor(q).astype(jnp.int32)
    f = q - base
    flat = volume.reshape(-1)
    sy, sz = volume.shape[1] * volume.shape[2], volume.shape[2]
    corner = base[..., 0] * sy + base[..., 1] * sz + base[..., 2]
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (
                    (f[..., 0] if dx else 1 - f[..., 0])
                    * (f[..., 1] if dy else 1 - f[..., 1])
                    * (f[..., 2] if dz else 1 - f[..., 2])
                )
                out = out + w * flat[corner + dx * sy + dy * sz + dz].astype(jnp.float32)
    return out


def _march(
    volume: Any,
    colour: Any,
    floor: Any,
    camera: Any,
    lut: Any,
    floor_lut: Any,
    *,
    level: float,
    size: tuple[float, float, float],
    limits: tuple[float, float],
    floor_limits: tuple[float, float],
    zoom: float,
    width: int,
    height: int,
    steps: int,
) -> Any:
    """One frame, ``(height, width, 3)`` in 0..1."""
    import jax
    import jax.numpy as jnp

    view, right, up = camera
    extent = jnp.array(size)
    cells = (jnp.array(volume.shape) - 1) / extent
    # a perspective camera on the middle of the box, far enough to hold it
    radius = 0.5 * float(np.linalg.norm(size))
    distance = 5.0 * radius
    half = 0.62 * radius / zoom / distance
    x = (jnp.arange(width) + 0.5) / width * 2 - 1
    y = 1 - (jnp.arange(height) + 0.5) / height * 2
    xx, yy = jnp.meshgrid(x * half * width / height, y * half, indexing="xy")
    rays = view + xx[..., None] * right + yy[..., None] * up
    rays = rays / jnp.linalg.norm(rays, axis=-1, keepdims=True)
    eye = 0.5 * extent - distance * view

    safe = jnp.where(jnp.abs(rays) < 1e-9, 1e-9, rays)
    a, b = (0.0 - eye) / safe, (extent - eye) / safe
    near = jnp.max(jnp.minimum(a, b), axis=-1)
    far = jnp.min(jnp.maximum(a, b), axis=-1)
    inside = far > near
    dt = jnp.where(inside, (far - near) / steps, 0.0)

    def at(t: Any) -> Any:
        return (eye + t[..., None] * rays) * cells

    def look(carry: Any, k: Any) -> tuple[Any, None]:
        hit, found, before = carry
        t = near + (k + 1) * dt
        now = _trilinear(volume, at(t))
        crossed = inside & ~found & (now >= level) & (before < level)
        share = (level - before) / jnp.where(now == before, 1.0, now - before)
        hit = jnp.where(crossed, t - dt + share * dt, hit)
        return (hit, found | crossed, now), None

    first = _trilinear(volume, at(near))
    # what the surface encloses at the border of the box is cut open there: a hit at once
    start = (near, inside & (first >= level), first)
    (hit, found, _), _ = jax.lax.scan(look, start, jnp.arange(steps))

    p = at(hit)
    axes = jnp.eye(3)
    grad = jnp.stack(
        [_trilinear(volume, p + axes[d]) - _trilinear(volume, p - axes[d]) for d in range(3)], -1
    )
    grad = grad * cells
    normal = -grad / jnp.maximum(jnp.linalg.norm(grad, axis=-1, keepdims=True), 1e-12)
    normal = jnp.where(jnp.sum(normal * rays, -1, keepdims=True) > 0, -normal, normal)
    # surface that lies just above darkens the point: contact shadows between structures
    cover = 0.0
    for reach in (2.0, 4.0, 7.0, 11.0):
        over = _trilinear(volume, p + reach * normal * cells / jnp.max(cells))
        cover = cover + (over >= level) / 4.0
    light = -view * 0.55 + up * 0.75 - right * 0.45
    light = light / jnp.linalg.norm(light)
    toward = jnp.maximum(jnp.sum(normal * light, -1), 0.0)
    middle = light - rays
    middle = middle / jnp.linalg.norm(middle, axis=-1, keepdims=True)
    shine = jnp.maximum(jnp.sum(normal * middle, -1), 0.0) ** 40

    def paint(value: Any, table: Any, between: tuple[float, float]) -> Any:
        s = (value - between[0]) / max(between[1] - between[0], 1e-12)
        return table[jnp.clip(s * 255, 0, 255).astype(jnp.int32)]

    lit = (0.34 + 0.78 * toward) * (1.0 - 0.55 * cover)
    surface = paint(_trilinear(colour, p), lut, limits) * lit[..., None] + 0.28 * shine[..., None]
    # structures at the back fade into the background a little
    depth = jnp.clip((hit - (distance - radius)) / (2 * radius), 0.0, 1.0)
    dark = jnp.array(BACKGROUND)
    surface = surface * (1 - 0.35 * depth[..., None]) + dark * 0.35 * depth[..., None]

    image = jnp.broadcast_to(dark, (height, width, 3))
    if floor is not None:
        ground = (0.0 - eye[2]) / safe[..., 2]
        g = at(ground)
        on = (ground > 0) & (g[..., 0] >= 0) & (g[..., 1] >= 0)
        on = on & (g[..., 0] <= volume.shape[0] - 1) & (g[..., 1] <= volume.shape[1] - 1)
        plane = _trilinear(jnp.stack([floor, floor], -1), g * jnp.array([1.0, 1.0, 0.0]))
        image = jnp.where(on[..., None], 0.62 * paint(plane, floor_lut, floor_limits), image)
    image = jnp.where((found & inside)[..., None], surface, image)
    return jnp.clip(image, 0.0, 1.0)


def _edges(film: VolumeFilm, camera: Any) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """The edges of the box in pixels, to frame the scene."""
    view, right, up = camera
    size = np.array(film.size)
    radius = 0.5 * float(np.linalg.norm(size))
    distance = 5.0 * radius
    half = 0.62 * radius / film.zoom / distance
    eye = 0.5 * size - distance * view

    def pixel(corner: np.ndarray) -> tuple[float, float]:
        d = corner - eye
        z = float(d @ view)
        x = float(d @ right) / z / (half * film.width / film.height)
        y = float(d @ up) / z / half
        return (0.5 * (x + 1) * film.width, 0.5 * (1 - y) * film.height)

    out = []
    for axis in range(3):
        others = [d for d in range(3) if d != axis]
        for i in (0, 1):
            for j in (0, 1):
                start = np.zeros(3)
                start[others[0]], start[others[1]] = i * size[others[0]], j * size[others[1]]
                stop = start.copy()
                stop[axis] = size[axis]
                out.append((pixel(start), pixel(stop)))
    return out


def _annotate(image: np.ndarray, film: VolumeFilm, i: int, lut: np.ndarray, fonts: Any) -> Any:
    from PIL import Image, ImageDraw

    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    large, small = fonts
    # a dark rim keeps the text readable over a bright surface
    rim: dict[str, Any] = {"stroke_width": 3, "stroke_fill": (8, 10, 14)}
    margin = round(0.035 * film.width)
    bright, muted = (236, 240, 246), (160, 170, 184)
    line = margin * 0.7
    draw.text((margin, line), film.title, font=large, fill=bright, **rim)
    line += 1.5 * large.size
    if film.subtitle:
        draw.text((margin, line), film.subtitle, font=small, fill=muted, **rim)
        line += 1.6 * small.size
    if film.clock is not None:
        draw.text((margin, line), film.clock(i), font=small, fill=muted, **rim)
    if film.closing and i >= film.count - 3 * film.fps:
        wide = draw.textlength(film.closing, font=small)
        place = (film.width - margin - wide, margin * 0.7 + 1.5 * large.size)
        draw.text(place, film.closing, font=small, fill=bright, **rim)
    # the colour scale, bottom left
    long, tall = round(0.26 * film.width), round(0.016 * film.height)
    top = film.height - round(1.25 * margin)
    ramp = np.repeat(lut[np.linspace(0, 255, long).astype(int)][None], tall, 0)
    picture.paste(Image.fromarray((ramp * 255).astype(np.uint8)), (margin, top))
    draw.text((margin, top - 2.1 * small.size), film.label, font=small, fill=(200, 208, 220), **rim)
    for share in (0.0, 0.5, 1.0):
        value = film.limits[0] + share * (film.limits[1] - film.limits[0])
        text = f"{value:.3g}"
        x = margin + share * (long - draw.textlength(text, font=small))
        draw.text((x, top + tall + 4), text, font=small, fill=(200, 208, 220), **rim)
    return np.asarray(picture)


def _fonts(height: int) -> Any:
    from matplotlib import font_manager
    from PIL import ImageFont

    path = font_manager.findfont("DejaVu Sans")
    return (
        ImageFont.truetype(path, round(0.036 * height)),
        ImageFont.truetype(path, round(0.024 * height)),
    )


class _Encoder:
    """Raw frames into an H.264 file."""

    def __init__(self, path: Path, width: int, height: int, fps: int) -> None:
        from .film import ffmpeg

        exe = ffmpeg()
        if exe is None:
            raise RuntimeError("a film needs ffmpeg (on PATH, or the package imageio-ffmpeg)")
        self.path = path
        self.process = subprocess.Popen(  # noqa: S603
            [exe, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
            + ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264"]
            + ["-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE,
        )

    def add(self, image: np.ndarray) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(np.ascontiguousarray(image).tobytes())

    def close(self) -> Path:
        assert self.process.stdin is not None
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError(f"ffmpeg could not write {self.path.name}")
        return self.path


def _table(name: str) -> np.ndarray:
    import matplotlib

    return np.asarray(matplotlib.colormaps[name](np.linspace(0, 1, 256)))[:, :3]


def render_film(film: VolumeFilm, out_dir: str | Path, *, clean: bool = True) -> list[Path]:
    """Write ``film`` to ``out_dir``: the titled version, the version without text and a
    still of each. Returns the files."""
    import jax
    import jax.numpy as jnp
    from PIL import Image, ImageDraw

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lut, floor_lut = _table(film.cmap), _table(film.floor_cmap)
    shape = film.volume(0).shape
    draw_one = jax.jit(
        partial(
            _march,
            level=film.level,
            size=film.size,
            limits=film.limits,
            floor_limits=film.floor_limits,
            zoom=film.zoom,
            width=film.width,
            height=film.height,
            steps=int(1.3 * float(np.linalg.norm(shape))),
        )
    )
    tables = jnp.asarray(lut, jnp.float32), jnp.asarray(floor_lut, jnp.float32)
    fonts = _fonts(film.height)
    titled = _Encoder(out / f"{film.name}.mp4", film.width, film.height, film.fps)
    plain = (
        _Encoder(out / f"{film.name}-clean.mp4", film.width, film.height, film.fps)
        if clean
        else None
    )
    files: list[Path] = []
    still = film.count * 2 // 3
    for i in range(film.count):
        share = i / max(film.count - 1, 1)
        turn = film.azimuth[0] + share * (film.azimuth[1] - film.azimuth[0])
        camera = _camera(turn, film.elevation)
        picture = draw_one(
            jnp.asarray(film.volume(i)),
            jnp.asarray(film.colour(i)),
            None if film.floor is None else jnp.asarray(film.floor(i), jnp.float32),
            tuple(jnp.asarray(v, jnp.float32) for v in camera),
            *tables,
        )
        image = np.array(jnp.round(picture * 255).astype(jnp.uint8))
        if film.edges:
            framed = Image.fromarray(image)
            pen = ImageDraw.Draw(framed, "RGBA")
            for start, stop in _edges(film, camera):
                pen.line([start, stop], fill=(160, 172, 190, 60), width=2)
            image = np.asarray(framed)
        if plain is not None:
            plain.add(image)
        marked = _annotate(image, film, i, lut, fonts)
        titled.add(marked)
        if i == still:
            for name, a in ((film.name, marked), (f"{film.name}-clean", image)):
                files.append(out / f"{name}.png")
                Image.fromarray(a).save(files[-1])
    files.append(titled.close())
    if plain is not None:
        files.append(plain.close())
    return files


def q_criterion(u: Any, spacing: Sequence[float], periodic: Sequence[bool]) -> Any:
    """The Q-criterion of a velocity field ``(3, X, Y, Z)``: positive where rotation
    outweighs strain, the usual marker of a vortex. Central differences, one-sided at the
    ends of an axis that is not periodic."""
    import jax.numpy as jnp

    def slope(a: Any, axis: int) -> Any:
        if periodic[axis]:
            return (jnp.roll(a, -1, axis) - jnp.roll(a, 1, axis)) / (2 * spacing[axis])
        return jnp.gradient(a, spacing[axis], axis=axis)

    grad = [[slope(u[i], j) for j in range(3)] for i in range(3)]
    return -0.5 * sum(grad[i][j] * grad[j][i] for i in range(3) for j in range(3))
