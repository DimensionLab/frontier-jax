# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""Films of 2D and 3D results: prediction, reference and error side by side.

:func:`render_samples` takes the field samples of a run and writes one ``.mp4`` per sample
(or a ``.png`` when there is nothing to animate or no encoder). What moves depends on the
sample: a time series plays; a space-time solution (``meta["time_axis"]``) is swept in
time beside its profile; a 3D volume plays on the faces of its box beside a slice, or is
swept slice by slice; a 3D mesh turns.

Needs ``matplotlib`` and an ``ffmpeg`` (on ``PATH`` or from ``imageio-ffmpeg``),
packages every framework here lists. Without them the stage writes stills or nothing, and says so.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .case import FieldSample

BACKGROUND = "#0e1116"
PANEL = "#151a21"
TEXT = "#d7dde5"
MUTED = "#8b96a5"
FIELD_MAP = "viridis"
SIGNED_MAP = "RdBu_r"
ERROR_MAP = "magma"
MAX_FRAMES = 240


def ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None


def _groups(fields: dict[str, Any]) -> list[tuple[str, list[tuple[str, np.ndarray]]]]:
    """``[(base, [(role, array), ...])]``: a field with its reference and error."""
    names = list(fields)
    bases = [n for n in names if not n.endswith(("_reference", "_error"))]
    out = []
    for base in bases:
        row = [("result" if f"{base}_reference" in fields else base, np.asarray(fields[base]))]
        if f"{base}_reference" in fields:
            row.append(("reference", np.asarray(fields[f"{base}_reference"])))
        if f"{base}_error" in fields:
            row.append(("error", np.asarray(fields[f"{base}_error"])))
        out.append((base, row))
    return out


def _signed(a: np.ndarray) -> bool:
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    return lo < 0 < hi and min(-lo, hi) > 0.15 * max(-lo, hi)


def _limits(role: str, arrays: Sequence[np.ndarray]) -> tuple[float, float, str]:
    # a few million values say the range of a film as well as all of them, and a 3D series
    # of hundreds of frames would not fit in memory again
    room = 4_000_000 // max(len(arrays), 1)
    seen = [np.ravel(a)[:: max(1, int(np.size(a)) // room)] for a in arrays]
    stack = np.concatenate([a.astype(np.float32) for a in seen])
    stack = stack[np.isfinite(stack)]
    if stack.size == 0:
        return 0.0, 1.0, FIELD_MAP
    if role == "error":
        return 0.0, float(np.percentile(np.abs(stack), 99.5)) or 1e-12, ERROR_MAP
    lo, hi = float(np.percentile(stack, 0.5)), float(np.percentile(stack, 99.5))
    if hi <= lo:
        hi = lo + 1e-12
    if _signed(stack):
        m = max(abs(lo), abs(hi))
        return -m, m, SIGNED_MAP
    return lo, hi, FIELD_MAP


def _style(fig: Any, axes: Iterable[Any]) -> None:
    fig.patch.set_facecolor(BACKGROUND)
    for ax in axes:
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=MUTED, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#2a313b")
        ax.title.set_color(TEXT)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)


def _colourbar(fig: Any, image: Any, ax: Any) -> None:
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    bar.outline.set_edgecolor("#2a313b")


def _extent(sample: FieldSample, shape: tuple[int, ...]) -> tuple[float, float, float, float]:
    c = sample.coords or {}
    if "x" in c and "y" in c:
        x, y = np.asarray(c["x"]), np.asarray(c["y"])
        return float(x.min()), float(x.max()), float(y.min()), float(y.max())
    given = 1.0 if sample.spacing is None else sample.spacing
    sx, sy = (float(v) for v in (np.ravel(given)[:2] if np.ndim(given) else (given, given)))
    ox, oy = (0.0, 0.0) if sample.origin is None else (float(v) for v in sample.origin[:2])
    return ox, ox + sx * shape[0], oy, oy + sy * shape[1]


def _pick(count: int) -> np.ndarray:
    return np.unique(np.linspace(0, count - 1, min(count, MAX_FRAMES)).round().astype(int))


def _write(fig: Any, update: Any, frames: Sequence[int], path: Path, fps: int) -> Path:
    """Encode ``update(i)`` for each frame into ``path`` (mp4), or save a still."""
    import matplotlib.pyplot as plt
    from matplotlib import animation

    exe = ffmpeg()
    if exe is None or len(frames) < 2:
        update(frames[-1])
        still = path.with_suffix(".png")
        fig.savefig(still, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        return still
    plt.rcParams["animation.ffmpeg_path"] = exe
    writer = animation.FFMpegWriter(
        fps=fps,
        codec="libx264",
        extra_args=[
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # H.264 needs even sides
        ],
    )
    with writer.saving(fig, str(path), dpi=150):
        for i in frames:
            update(i)
            writer.grab_frame(facecolor=fig.get_facecolor())
    update(frames[-1])
    fig.savefig(path.with_suffix(".png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _title(fig: Any, sample: FieldSample) -> Any:
    title = str(sample.meta.get("title") or sample.name)
    fig.suptitle(
        title,
        color=TEXT,
        fontsize=13 if fig.get_figwidth() > 8 else 10.5,
        x=0.02,
        ha="left",
        y=0.975,
    )
    return fig.text(0.98, 0.965, "", color=MUTED, fontsize=10, ha="right", va="center")


def _grid_planes(sample: FieldSample, out: Path, fps: int) -> Path:
    """Grids shown as images: a 2D time series, a 3D volume swept by slice, a 3D time
    series at its middle slice, or a single 2D field."""
    import matplotlib.pyplot as plt

    groups = _groups(sample.fields)
    timed = sample.times is not None
    first = groups[0][1][0][1]
    space = first.ndim - (1 if timed else 0)
    axis = int(sample.meta.get("slice_axis", 2))

    def plane(a: np.ndarray, i: int) -> np.ndarray:
        if timed and space == 2:
            return a[i]
        if timed and space == 3:
            return np.take(a[i], a.shape[1 + axis] // 2, axis=axis)
        if space == 3:
            return np.take(a, i, axis=axis)
        return a

    count = first.shape[0] if timed else (first.shape[axis] if space == 3 else 1)
    cells = [(base, row, k) for base, row in groups for k in range(len(row))]
    if len(cells) == len(groups):  # nothing to compare: the fields side by side
        cols = min(len(groups), 3)
        places = [divmod(k, cols) for k in range(len(cells))]
    else:  # one row a field: prediction, reference, error
        cols = max(len(row) for _, row in groups)
        places = [(r, k) for r, (_, row) in enumerate(groups) for k in range(len(row))]
    rows = 1 + max(r for r, _ in places)
    shape = plane(first, 0).shape
    ext = _extent(sample, shape)
    aspect = (ext[1] - ext[0]) / max(ext[3] - ext[2], 1e-12)
    panel = {1: 7.4, 2: 6.4}.get(cols, 5.2)
    width = panel * cols
    height = min(max(2.4, 0.9 * panel / max(aspect, 0.4)) * rows, 9.6) + 0.9
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False)
    _style(fig, axes.ravel())
    stamp = _title(fig, sample)
    clock = str(sample.meta.get("time_label", "t"))
    for ax in axes.ravel():
        ax.set_visible(False)
    images = []
    for (base, row, k), (r, c) in zip(cells, places, strict=True):
        role, a = row[k]
        shared = _limits("field", [b for other, b in row if other != "error"])
        lo, hi, cmap = _limits("error", [a]) if role == "error" else shared
        ax = axes[r][c]
        ax.set_visible(True)
        im = ax.imshow(
            plane(a, 0).T,
            origin="lower",
            extent=ext,
            cmap=cmap,
            vmin=lo,
            vmax=hi,
            aspect="equal" if 0.2 < aspect < 5 else "auto",
            interpolation="bilinear",
        )
        unit = sample.units.get(base, "")
        label = base if role == base else f"{base}: {role}"
        ax.set_title(label + (f" [{unit}]" if unit else ""), fontsize=10)
        _colourbar(fig, im, ax)
        images.append((im, a))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    times = np.asarray(sample.times) if timed else None

    def update(i: int) -> None:
        for im, a in images:
            im.set_data(plane(a, i).T)
        if times is not None:
            stamp.set_text(f"{clock} = {times[i]:.4g}")
        elif space == 3:
            stamp.set_text(f"slice {i + 1}/{count}")

    return _write(fig, update, list(_pick(count)), out / f"{sample.name}.mp4", fps)


def _cube(sample: FieldSample, out: Path, fps: int) -> Path:
    """A time series of 3D volumes: each field on the faces of its box, seen from a corner,
    beside the slice through its middle."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from matplotlib.transforms import Affine2D

    groups = _groups(sample.fields)
    panels = [(base, role, a) for base, row in groups for role, a in row if role != "error"][:3]
    n = np.asarray(panels[0][2].shape[1:], float)
    sp = np.ones(3) if sample.spacing is None else np.broadcast_to(sample.spacing, (3,))
    size = n * sp / float(np.max(n * sp))
    ex, ey, ez = np.array([0.87, -0.40]), np.array([0.87, 0.40]), np.array([0.0, 1.0])
    ex, ey, ez = ex * size[0], ey * size[1], ez * size[2]
    # (origin, first edge, second edge, values of the face, shade)
    faces = [
        (ez, ex, ey, lambda v: v[:, :, -1], 0.0),  # top
        (np.zeros(2), ex, ez, lambda v: v[:, 0, :], 0.16),  # front
        (ex, ey, ez, lambda v: v[-1, :, :], 0.32),  # side
    ]
    rows = 2 if len(panels) > 1 else 1
    cols = len(panels) if rows == 2 else 2
    fig = plt.figure(figsize=(5.4 * cols if rows == 2 else 13.0, 9.6 if rows == 2 else 6.4))
    fig.patch.set_facecolor(BACKGROUND)
    stamp = _title(fig, sample)
    clock = str(sample.meta.get("time_label", "t"))
    drawn = []
    for k, (base, role, a) in enumerate(panels):
        lo, hi, cmap = _limits("field", [b for g, _, b in panels if g == base])
        ax = fig.add_subplot(rows, cols, k + 1)
        for origin, e1, e2, pick, shade in faces:
            to = Affine2D(
                np.array([[e1[0], e2[0], origin[0]], [e1[1], e2[1], origin[1]], [0, 0, 1]])
            )
            im = ax.imshow(
                pick(a[0]).T,
                origin="lower",
                extent=(0, 1, 0, 1),
                cmap=cmap,
                vmin=lo,
                vmax=hi,
                interpolation="bilinear",
                transform=to + ax.transData,
            )
            corners = [origin, origin + e1, origin + e1 + e2, origin + e2]
            ax.add_patch(Polygon(corners, facecolor=(0, 0, 0, shade), edgecolor="#c9d1d9", lw=0.6))
            drawn.append((im, a, pick))
        ax.set_xlim(-0.04, float(ex[0] + ey[0]) + 0.04)
        ax.set_ylim(float(ex[1]) - 0.04, float(ey[1] + ez[1]) + 0.04)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(base if role == base else f"{base}: {role}", color=TEXT, fontsize=11)
        cut = fig.add_subplot(rows, cols, (cols if rows == 2 else 1) + k + 1)
        _style(fig, [cut])

        def middle(v: np.ndarray) -> np.ndarray:
            return v[:, :, v.shape[2] // 2]

        im = cut.imshow(
            middle(a[0]).T,
            origin="lower",
            extent=(0, float(n[0] * sp[0]), 0, float(n[1] * sp[1])),
            cmap=cmap,
            vmin=lo,
            vmax=hi,
            interpolation="bilinear",
        )
        cut.set_title("slice through the middle", fontsize=10)
        _colourbar(fig, im, cut)
        drawn.append((im, a, middle))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    times = np.asarray(sample.times)

    def update(i: int) -> None:
        for im, a, pick in drawn:
            im.set_data(pick(a[i]).T)
        stamp.set_text(f"{clock} = {times[i]:.4g}")

    return _write(fig, update, list(_pick(len(times))), out / f"{sample.name}.mp4", fps)


def _space_time(sample: FieldSample, out: Path, fps: int) -> Path:
    """A solution over (x, t) on a grid: the map with a moving time line, and the profile
    at that time with the reference."""
    import matplotlib.pyplot as plt

    groups = _groups(sample.fields)
    t_axis = 1 if sample.meta.get("time_axis", "y") == "y" else 0
    c = sample.coords or {}
    first = groups[0][1][0][1]
    x = np.asarray(c.get("x" if t_axis == 1 else "y", np.arange(first.shape[1 - t_axis])))
    t = np.asarray(c.get("y" if t_axis == 1 else "x", np.arange(first.shape[t_axis])))
    rows = len(groups)
    fig, axes = plt.subplots(rows, 2, figsize=(12.5, 3.6 * rows + 0.8), squeeze=False)
    _style(fig, axes.ravel())
    stamp = _title(fig, sample)
    clock = str(sample.meta.get("time_label", "t"))
    moving = []
    for r, (base, row) in enumerate(groups):
        fields = {role: (a if t_axis == 1 else a.T) for role, a in row}  # (x, t)
        main = next(a for role, a in fields.items() if role != "error")
        lo, hi, cmap = _limits("field", [a for role, a in fields.items() if role != "error"])
        ax = axes[r][0]
        im = ax.imshow(
            main.T,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=lo,
            vmax=hi,
            extent=(float(x.min()), float(x.max()), float(t.min()), float(t.max())),
            interpolation="bilinear",
        )
        ax.set_xlabel("x")
        ax.set_ylabel("t")
        ax.set_title(f"{base}(x, t)", fontsize=10)
        _colourbar(fig, im, ax)
        cursor = ax.axhline(float(t[0]), color="#ffffff", lw=1.2, alpha=0.9)
        ax2 = axes[r][1]
        pad = 0.08 * (hi - lo)
        ax2.set_ylim(lo - pad, hi + pad)
        ax2.set_xlim(float(x.min()), float(x.max()))
        ax2.set_xlabel("x")
        ax2.set_title(f"{base}(x) at time t", fontsize=10)
        ax2.grid(color="#232a33", lw=0.6)
        lines = {}
        if "reference" in fields:
            (lines["reference"],) = ax2.plot(
                x, fields["reference"][:, 0], color="#8b96a5", lw=3.0, alpha=0.8, label="reference"
            )
        role = "result" if "result" in fields else base
        (lines[role],) = ax2.plot(x, fields[role][:, 0], color="#4cc2ff", lw=1.6, label=role)
        legend = ax2.legend(loc="upper right", fontsize=8, facecolor=PANEL, edgecolor="#2a313b")
        for text in legend.get_texts():
            text.set_color(TEXT)
        moving.append((cursor, lines, fields))
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    def update(i: int) -> None:
        for cursor, lines, fields in moving:
            cursor.set_ydata([float(t[i]), float(t[i])])
            for role, line in lines.items():
                line.set_ydata(fields[role][:, i])
        stamp.set_text(f"{clock} = {t[i]:.4g}")

    return _write(fig, update, list(_pick(len(t))), out / f"{sample.name}.mp4", fps)


def _lines_1d(sample: FieldSample, out: Path, fps: int) -> Path:
    """A 1D time series ``(T, X)``: the profile moving in time over its space-time map."""
    fields = {k: np.asarray(v).T for k, v in sample.fields.items()}  # (x, t)
    c = sample.coords or {}
    n = next(iter(fields.values())).shape[0]
    x = (
        np.asarray(c["x"])
        if "x" in c
        else np.arange(n)
        * (float(np.ravel(sample.spacing)[0]) if sample.spacing is not None else 1.0)
    )
    swept = FieldSample(
        sample.name,
        fields,
        coords={"x": x, "y": np.asarray(sample.times)},
        units=sample.units,
        meta={**sample.meta, "time_axis": "y"},
    )
    return _space_time(swept, out, fps)


def _profile(sample: FieldSample, out: Path) -> Path:
    """A single 1D field: prediction over reference, error below. A still."""
    import matplotlib.pyplot as plt

    groups = _groups(sample.fields)
    c = sample.coords or {}
    n = np.asarray(groups[0][1][0][1]).shape[0]
    x = (
        np.asarray(c["x"])
        if "x" in c
        else np.arange(n)
        * (float(np.ravel(sample.spacing)[0]) if sample.spacing is not None else 1.0)
    )
    fig, axes = plt.subplots(len(groups), 1, figsize=(9.5, 3.4 * len(groups) + 0.6), squeeze=False)
    _style(fig, axes.ravel())
    _title(fig, sample)
    for ax, (base, row) in zip(axes.ravel(), groups, strict=True):
        for role, a in row:
            if role == "error":
                continue
            ax.plot(
                x,
                a,
                lw=3.0 if role == "reference" else 1.6,
                alpha=0.8 if role == "reference" else 1.0,
                color="#8b96a5" if role == "reference" else "#4cc2ff",
                label=role,
            )
        ax.set_title(base, fontsize=10)
        ax.grid(color="#232a33", lw=0.6)
        legend = ax.legend(fontsize=8, facecolor=PANEL, edgecolor="#2a313b")
        for text in legend.get_texts():
            text.set_color(TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    still = out / f"{sample.name}.png"
    fig.savefig(still, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return still


def _mesh(sample: FieldSample, out: Path, fps: int) -> Path:
    """A mesh in 2D or 3D, coloured by its fields; a 3D mesh turns, a time series plays."""
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    pts = np.asarray(sample.points, dtype=float)
    cells = np.asarray(sample.cells) if sample.cells is not None else np.zeros((0, 2), int)
    groups = _groups(sample.fields)
    timed = sample.times is not None
    moved = sample.meta.get("positions")  # (T, N, d): points per frame
    three = pts.shape[1] == 3 and float(np.ptp(pts[:, 2])) > 0
    panels = [(base, role, a) for base, row in groups for role, a in row]
    cols = min(len(panels), 3)
    rows = int(np.ceil(len(panels) / cols))
    fig = plt.figure(figsize=(5.4 * cols, 4.6 * rows + 0.7))
    fig.patch.set_facecolor(BACKGROUND)
    stamp = _title(fig, sample)
    clock = str(sample.meta.get("time_label", "t"))
    drawn = []
    polys = [[int(i) for i in cell if i >= 0] for cell in cells]
    for k, (base, role, a) in enumerate(panels):
        lo, hi, cmap = _limits("error" if role == "error" else "field", [a])
        norm = colors.Normalize(lo, hi)
        if cmap == FIELD_MAP:  # its darkest third is lost in thin members on a dark ground
            shades = plt.get_cmap(cmap)(np.linspace(0.25, 1.0, 256))
            cmap = colors.ListedColormap(shades)
        mapper = cm.ScalarMappable(norm=norm, cmap=cmap)
        ax: Any = fig.add_subplot(rows, cols, k + 1, projection="3d" if three else None)
        ax.set_facecolor(BACKGROUND if three else PANEL)
        label = base if role == base else f"{base}: {role}"
        unit = sample.units.get(base, "")
        ax.set_title(label + (f" [{unit}]" if unit else ""), color=TEXT, fontsize=10)

        def values(i: int, a: np.ndarray = a) -> np.ndarray:
            return a[i] if timed and a.ndim == 2 else a

        def place(i: int) -> np.ndarray:
            return np.asarray(moved[i], float) if moved is not None else pts

        def colour(v: np.ndarray, poly: list[int], mapper: Any = mapper) -> Any:
            return mapper.to_rgba(np.asarray(np.mean(v[poly]) if v.shape[0] == len(pts) else 0.0))

        v0, p0 = values(0), place(0)
        per_cell = v0.shape[0] == len(polys) and v0.shape[0] != len(pts)
        face = [
            mapper.to_rgba(np.asarray(v0[j])) if per_cell else colour(v0, q)
            for j, q in enumerate(polys)
        ]
        if three:
            if polys and len(polys[0]) == 2:
                coll = Line3DCollection([p0[q] for q in polys], colors=face, linewidths=3.0)
            else:
                coll = Poly3DCollection(
                    [p0[q] for q in polys], facecolors=face, edgecolors="#0e1116", linewidths=0.15
                )
            ax.add_collection3d(coll)
            span = np.ptp(pts, axis=0)
            ax.set_box_aspect(tuple(np.maximum(span, 0.02 * span.max())))
            for d, setter in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
                setter(pts[:, d].min(), pts[:, d].max())
            ax.set_axis_off()
        else:
            from matplotlib.collections import LineCollection, PolyCollection

            if polys and len(polys[0]) == 2:
                coll = LineCollection([p0[q][:, :2] for q in polys], colors=face, linewidths=3.0)
            else:
                coll = PolyCollection(
                    [p0[q][:, :2] for q in polys], facecolors=face, edgecolors="none"
                )
            ax.add_collection(coll)
            ax.set_xlim(pts[:, 0].min(), pts[:, 0].max())
            ax.set_ylim(pts[:, 1].min(), pts[:, 1].max())
            ax.set_aspect("equal")
            _style(fig, [ax])
        bar = fig.colorbar(mapper, ax=ax, fraction=0.035, pad=0.02, shrink=0.75)
        bar.ax.tick_params(colors=MUTED, labelsize=8)
        bar.outline.set_edgecolor("#2a313b")
        drawn.append((ax, coll, values, place, mapper, per_cell))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    count = len(sample.times) if timed else (90 if three else 1)
    times = np.asarray(sample.times) if timed else None

    def update(i: int) -> None:
        for ax, coll, values, place, mapper, per_cell in drawn:
            if timed:
                v, p = values(i), place(i)
                face = [
                    mapper.to_rgba(float(v[j]) if per_cell else float(np.mean(v[q])))
                    for j, q in enumerate(polys)
                ]
                if three:
                    coll.set_segments([p[q] for q in polys]) if len(
                        polys[0]
                    ) == 2 else coll.set_verts([p[q] for q in polys])
                    coll.set_color(face) if len(polys[0]) == 2 else coll.set_facecolor(face)
                else:
                    coll.set_segments([p[q][:, :2] for q in polys]) if len(
                        polys[0]
                    ) == 2 else coll.set_verts([p[q][:, :2] for q in polys])
                    coll.set_color(face) if len(polys[0]) == 2 else coll.set_facecolor(face)
            if three:
                ax.view_init(
                    elev=24, azim=-60 + 360.0 * i / max(count, 1) * (0.25 if timed else 1.0)
                )
        if times is not None:
            stamp.set_text(f"{clock} = {times[i]:.4g}")

    return _write(fig, update, list(_pick(count)), out / f"{sample.name}.mp4", fps)


def _points(sample: FieldSample, out: Path, fps: int) -> Path:
    import matplotlib.pyplot as plt

    pts = np.asarray(sample.points, dtype=float)
    groups = _groups(sample.fields)
    timed = sample.times is not None
    panels = [(base, role, a) for base, row in groups for role, a in row]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.8), squeeze=False)
    _style(fig, axes.ravel())
    stamp = _title(fig, sample)
    clock = str(sample.meta.get("time_label", "t"))
    drawn = []
    for ax, (base, role, a) in zip(axes.ravel(), panels, strict=True):
        lo, hi, cmap = _limits("error" if role == "error" else "field", [a])
        sc = ax.scatter(
            pts[:, 0], pts[:, 1], c=a[0] if timed else a, s=6, cmap=cmap, vmin=lo, vmax=hi
        )
        ax.set_aspect("equal")
        ax.set_title(base if role == base else f"{base}: {role}", fontsize=10)
        _colourbar(fig, sc, ax)
        drawn.append((sc, a))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    times = np.asarray(sample.times) if timed else None

    def update(i: int) -> None:
        if times is None:
            return
        for sc, a in drawn:
            sc.set_array(a[i])
        stamp.set_text(f"{clock} = {times[i]:.4g}")

    count = len(times) if times is not None else 1
    return _write(fig, update, list(_pick(count)), out / f"{sample.name}.mp4", fps)


def clean(sample: FieldSample, out: Path, fps: int) -> Path | None:
    """A 2D time series as pictures alone, 1920 x 1080 without text or axes: the first field
    with its reference beside it, or up to three fields side by side."""
    import matplotlib
    from PIL import Image

    from .volume import BACKGROUND as DARK
    from .volume import _Encoder

    groups = _groups(sample.fields)
    paired = [row for _, row in groups if len(row) > 1]
    if paired:
        panels = [a for role, a in paired[0] if role != "error"]
        limits = [_limits("field", panels)] * len(panels)
    else:
        panels = [row[0][1] for _, row in groups[:3]]
        limits = [_limits("field", [a]) for a in panels]
    ext = _extent(sample, panels[0].shape[1:])
    aspect = (ext[1] - ext[0]) / max(ext[3] - ext[2], 1e-12)
    across = aspect < 2.4  # long fields are stacked, the others stand side by side
    count, gap = len(panels), 36
    wide = (1920 - gap * (count + 1)) / count if across else 1920 - 2 * gap
    tall = 1080 - 2 * gap if across else (1080 - gap * (count + 1)) / count
    tall = min(tall, wide / aspect)
    w, h = int(tall * aspect), int(tall)
    tables = [
        np.asarray(matplotlib.colormaps[c](np.linspace(0, 1, 256)))[:, :3] for *_, c in limits
    ]
    ground = np.tile((np.array(DARK) * 255).astype(np.uint8), (1080, 1920, 1))
    film = _Encoder(out / f"{sample.name}-clean.mp4", 1920, 1080, fps)
    for i in _pick(panels[0].shape[0]):
        canvas = ground.copy()
        for k, (a, (lo, hi, _), table) in enumerate(zip(panels, limits, tables, strict=True)):
            values = Image.fromarray(np.flipud(np.asarray(a[i], np.float32).T)).resize(
                (w, h), Image.Resampling.BICUBIC
            )
            share = np.clip((np.asarray(values) - lo) / max(hi - lo, 1e-30), 0, 1)
            picture = (table[(share * 255).astype(int)] * 255).astype(np.uint8)
            if across:
                left = (1920 - count * w - (count - 1) * gap) // 2 + k * (w + gap)
                top = (1080 - h) // 2
            else:
                left = (1920 - w) // 2
                top = (1080 - count * h - (count - 1) * gap) // 2 + k * (h + gap)
            canvas[top : top + h, left : left + w] = picture
        film.add(canvas)
    return film.close()


def render(sample: FieldSample, out_dir: str | Path, fps: int | None = None) -> Path:
    """One film (or still) of ``sample`` in ``out_dir``."""
    import matplotlib

    matplotlib.use("Agg")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fps = int(fps or sample.meta.get("fps", 30))
    if sample.kind == "mesh":
        return _mesh(sample, out, fps)
    if sample.kind == "points":
        return _points(sample, out, fps)
    first = np.asarray(next(iter(sample.fields.values())))
    timed = sample.times is not None
    space = first.ndim - (1 if timed else 0)
    if timed and space == 1:
        return _lines_1d(sample, out, fps)
    if not timed and space == 1:
        return _profile(sample, out)
    if not timed and space == 2 and "time_axis" in sample.meta:
        return _space_time(sample, out, fps)
    if timed and space == 3 and "slice_axis" not in sample.meta:
        return _cube(sample, out, fps)
    return _grid_planes(sample, out, fps)


def render_samples(
    samples: Iterable[FieldSample], out_dir: str | Path, fps: int | None = None
) -> list[Path]:
    """Films of every sample. A sample that cannot be drawn is skipped; missing
    ``matplotlib`` gives an empty list."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return []
    written: list[Path] = []
    for sample in samples:
        try:
            written.append(render(sample, out_dir, fps))
            first = np.asarray(next(iter(sample.fields.values())))
            if sample.kind == "grid" and sample.times is not None and first.ndim == 3 and ffmpeg():
                file = clean(sample, Path(out_dir), int(fps or sample.meta.get("fps", 30)))
                written.extend([file] if file else [])
        except Exception as exc:  # a film must never fail a run
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            broken = Path(out_dir) / f"{sample.name}.mp4"
            if broken.exists():
                broken.unlink()
            (Path(out_dir) / f"{sample.name}.error.txt").write_text(
                f"{type(exc).__name__}: {exc}\n"
            )
    return written
