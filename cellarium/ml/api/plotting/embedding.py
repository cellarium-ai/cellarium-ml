# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import colorsys
import html
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from anndata import AnnData

if TYPE_CHECKING:
    import plotly.graph_objects as go

_NA_COLOR = "#D3D3D3"  # light gray, for cells with a missing value
_NO_COLOR = "#4C78A8"  # for the cells when there is nothing to color by
_FALSE_COLOR = "#D3D3D3"  # light gray, for False in a boolean column
_TRUE_COLOR = "#D62728"  # tab:red, for True in a boolean column
_CONTINUOUS_SCALE = "Oranges"
_CONTINUOUS_SCALE_START = 0.15  # Oranges starts almost white, which vanishes on a white background
_LEGEND_MAX_CATEGORIES = 300  # by default, a categorical with more categories than this has no legend
_SLIDER_SIZES = range(1, 16)  # the marker sizes of the slider, in pixels (with the initial size added)


def _qualitative_palette() -> list[str]:
    """
    A long list of distinguishable colors, for categoricals with many categories (the colors repeat beyond the end of
    it). It is made of the qualitative palettes of plotly, without the colors that are grayish (these would be
    confused with the color of missing values) or pale (these are hard to see on a white background).
    """
    import plotly.express as px

    names = ["Plotly", "D3", "T10", "G10", "Alphabet", "Dark24", "Light24", "Set1", "Bold", "Vivid", "Safe", "Dark2"]
    palette: list[str] = []
    for name in names:
        for color in getattr(px.colors.qualitative, name):
            color = _to_hex(color)
            if color not in palette and _is_usable(color):
                palette.append(color)
    return palette


def _to_hex(color: str) -> str:
    """``color`` (``#rrggbb`` or ``rgb(r, g, b)``) as upper case ``#RRGGBB``."""
    if color.startswith("#"):
        return color.upper()
    red, green, blue = (int(float(part)) for part in color[color.index("(") + 1 : color.index(")")].split(",")[:3])
    return f"#{red:02X}{green:02X}{blue:02X}"


def _is_usable(color: str) -> bool:
    red, green, blue = (int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    _, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    return saturation >= 0.35 and 0.2 <= lightness <= 0.7


def _find_basis(adata: AnnData, basis: str) -> str:
    """The key in ``adata.obsm`` of the embedding ``basis``: ``X_<basis>`` first, as in scanpy, and then ``basis``."""
    for key in (f"X_{basis}", basis):
        if key in adata.obsm:
            return key
    raise KeyError(
        f"There is no embedding '{basis}' in adata.obsm (looked for 'X_{basis}' and '{basis}'). "
        f"It has {list(adata.obsm.keys())}."
    )


def _check_obs_columns(adata: AnnData, columns: Sequence[str], argument: str) -> None:
    missing = [column for column in columns if column not in adata.obs.columns]
    if missing:
        raise KeyError(f"{argument} {missing} are not columns of adata.obs. It has {list(adata.obs.columns)}.")


def _format_values(values: pd.Series) -> np.ndarray:
    """The values of a column as the (html-escaped) text for the tooltip, with ``NA`` for the missing ones."""
    missing = values.isna().to_numpy()
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        as_float = values.to_numpy(dtype=float, na_value=np.nan)
        text = np.array(
            [str(int(v)) if np.isfinite(v) and v == int(v) and abs(v) < 1e15 else f"{v:.4g}" for v in as_float],
            dtype=object,
        )
    else:
        text = values.astype(str).to_numpy(dtype=object)
    text = np.array([html.escape(str(t)) for t in text], dtype=object)
    text[missing] = "NA"
    return text


def _category_colors(
    adata: AnnData,
    color: str,
    levels: list[Any],
    palette: Sequence[str] | Mapping[str, str] | None,
) -> list[str]:
    """The color of each category in ``levels``, the categories of the column ``color``."""
    stored = adata.uns.get(f"{color}_colors")
    if palette is None and stored is not None and len(stored) == len(levels):
        palette = list(stored)  # the colors that scanpy stored for the categories
    if isinstance(palette, Mapping):
        missing = [level for level in levels if level not in palette]
        if missing:
            raise ValueError(f"palette has no color for the categories {missing[:5]} of '{color}'.")
        level_colors = [palette[level] for level in levels]
    else:
        colors = list(palette) if palette is not None else _qualitative_palette()
        if len(colors) == 0:
            raise ValueError("palette is empty.")
        level_colors = [colors[i % len(colors)] for i in range(len(levels))]  # repeats if there are too many categories
    return level_colors


def _add_size_slider(figure: "go.Figure", initial_size: float) -> None:
    """
    Add to ``figure`` a slider below the plot that sets the size of the markers of all its traces, starting at
    ``initial_size``. It is a plotly slider, so it works in a notebook and in a saved HTML file alike.
    """
    sizes = sorted({float(s) for s in _SLIDER_SIZES} | {initial_size})
    figure.update_layout(
        sliders=[
            {
                "active": sizes.index(initial_size),
                "currentvalue": {"prefix": "Marker size: ", "suffix": " px"},
                "steps": [{"method": "restyle", "args": [{"marker.size": s}], "label": f"{s:g}"} for s in sizes],
                "x": 0,
                "len": 0.5,
                "xanchor": "left",
                "y": 0,
                "yanchor": "top",
                "pad": {"t": 50},  # below the title of the x axis
            }
        ],
        margin={"b": 150},
    )


def embedding(
    adata: AnnData,
    basis: str = "umap",
    color: str | None = None,
    hover_data: str | Sequence[str] | None = None,
    components: tuple[int, int] = (0, 1),
    palette: Sequence[str] | Mapping[str, str] | None = None,
    size: float | None = None,
    legend: bool | None = None,
    size_slider: bool = True,
    title: str | None = None,
    width: int | None = None,
    height: int | None = 700,
    show: bool = False,
    save_html: str | os.PathLike[str] | None = None,
) -> "go.Figure":
    """
    An interactive, zoomable scatter plot of an embedding of the cells (for example a UMAP), in the manner of
    :func:`scanpy.pl.embedding` but as a `plotly <https://plotly.com/python/>`_ figure that can be zoomed and panned,
    and whose cells show a tooltip with their metadata when hovered. It is meant for exploring (for example a sketch of
    a large dataset).

    A categorical ``color`` has a legend on the right, which scrolls if it is taller than the plot: click a category
    to hide or show its cells, and double-click it to show only its cells (double-click it again to show them all).
    Each category is then drawn as its own layer, the largest first, so that the cells of rare categories are on top.
    By default there is no legend for more than 300 categories (see ``legend``). A slider below the plot changes the
    size of the markers.

    The tooltip of a cell is titled with its value of ``color`` (in bold) and lists its values of the columns in
    ``hover_data`` below it. The name of the cell is not shown. If there is no ``color`` and no ``hover_data`` there is
    no tooltip.

    This needs plotly, which is not a dependency of cellarium-ml: ``pip install plotly``.

    Args:
        adata: The cells. The embedding is in ``adata.obsm`` and the metadata of the cells in ``adata.obs``.
        basis: The embedding to plot, ``"umap"`` for example. It is the key ``"X_<basis>"`` in ``adata.obsm`` or, if
            there is no such key, ``basis`` itself.
        color: The column of ``adata.obs`` to color the cells by, or ``None`` for one color. A categorical (or text or
            boolean) column gives each category a color, and a numeric column a continuous color scale (``Oranges``).
            Cells with a missing value are light gray. A boolean column (or a categorical with boolean categories)
            is red for True and light gray for False, and the True cells are drawn on top of the others.
        hover_data: The columns of ``adata.obs`` to show in the tooltip, a name or a list of names.
        components: The two dimensions of the embedding to plot, as indices (starting at 0).
        palette: The colors of the categories, a list of colors (given to the categories in order, repeating if there
            are fewer colors than categories) or a dictionary from category to color. By default the colors in
            ``adata.uns["<color>_colors"]``, which scanpy stores, if there are any, and otherwise a long list of
            distinguishable colors that repeats if there are more categories than colors. For a boolean ``color`` the
            default is red for True and light gray for False; a list is then in the order ``[False, True]``.
        size: The diameter of the markers, in pixels. By default it decreases with the number of cells. It is the
            initial value of the slider, if there is one.
        legend: Whether a categorical (or text or boolean) ``color`` has a legend. By default (``None``) it has one
            if it has at most 300 categories (with cells). Without a legend the cells of all the categories are
            drawn as one layer, in the order of the cells, which is faster for very many categories. A numeric
            ``color`` has a color bar instead, whatever ``legend`` is.
        size_slider: Whether to add a slider below the plot that changes the size of the markers.
        title: The title of the figure.
        width: The width of the figure in pixels, by default (``None``) as wide as the space it is displayed in.
        height: The height of the figure in pixels, ``None`` for the default of plotly.
        show: Whether to also display the figure (in a notebook the figure that is returned is displayed anyway).
        save_html: The path of an HTML file to save the figure to, which must end in ``.html``. The file is
            self-contained (plotly.js is embedded in it, which adds about 5 MB), so it opens offline and can be shared.
            It is large for many cells, because the text of the tooltip of each cell is stored in it. An existing file
            is overwritten. The directory of the file must exist.

    Returns:
        The plotly figure.

    Raises:
        ImportError: If plotly is not installed.
        KeyError: If the embedding or a column is not found.
        ValueError: If ``save_html`` does not end in ``.html``.
        FileNotFoundError: If the directory of ``save_html`` does not exist.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as error:
        raise ImportError(
            "cellarium.ml.api.plotting.embedding needs plotly, which is not a dependency of cellarium-ml: "
            "install it with `pip install plotly`."
        ) from error

    if save_html is not None:  # checked first, so that a bad path does not cost the time of making the figure
        save_path = Path(save_html)
        if save_path.suffix.lower() != ".html":
            raise ValueError(f"save_html must be a path that ends in '.html', got '{save_html}'.")
        if not save_path.resolve().parent.is_dir():
            raise FileNotFoundError(f"The directory of save_html does not exist: '{save_path.resolve().parent}'.")

    key = _find_basis(adata, basis)
    coordinates = adata.obsm[key]
    coordinates = coordinates.to_numpy() if isinstance(coordinates, pd.DataFrame) else np.asarray(coordinates)
    if coordinates.ndim != 2 or len(components) != 2 or max(components) >= coordinates.shape[1] or min(components) < 0:
        raise ValueError(
            f"components {components} do not select two dimensions of obsm['{key}'], which has shape "
            f"{coordinates.shape}."
        )
    x, y = coordinates[:, components[0]], coordinates[:, components[1]]
    n_obs = len(x)

    hover_columns = [hover_data] if isinstance(hover_data, str) else list(hover_data or [])
    hover_columns = [column for column in hover_columns if column != color]  # the color is the title of the tooltip
    _check_obs_columns(adata, hover_columns, "hover_data")
    if color is not None:
        _check_obs_columns(adata, [color], "color")

    # the tooltip: the first line is the (bold) value of the color, then one line for each column of hover_data
    texts: list[np.ndarray] = []
    lines: list[str] = []
    categorical = False
    values: pd.Series | None = None
    if color is not None:
        values = adata.obs[color]
        categorical = not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)
        if categorical:
            texts.append(_format_values(values))
        else:  # a number: its name is part of the title
            texts.append(np.array([f"{html.escape(str(color))}: {t}" for t in _format_values(values)], dtype=object))
        lines.append(f"<b>%{{customdata[{len(texts) - 1}]}}</b>")
    for column in hover_columns:
        texts.append(_format_values(adata.obs[column]))
        lines.append(f"{html.escape(str(column))}: %{{customdata[{len(texts) - 1}]}}")
    has_tooltip = len(texts) > 0
    customdata = np.stack(texts, axis=1) if has_tooltip else None
    hover = {
        "hovertemplate": "<br>".join(lines) + "<extra></extra>" if has_tooltip else None,
        "hoverinfo": None if has_tooltip else "skip",
    }

    if size is not None:
        marker_size = float(size)
    else:  # rounded, so that it is a round step of the slider
        marker_size = round(float(np.clip(8 * (1000 / max(n_obs, 1)) ** 0.25, 2, 8)), 1)
    figure = go.Figure()
    show_legend = False  # only a categorical color can have a legend

    def add_trace(selection: np.ndarray | slice, marker: dict[str, Any], **extra: Any) -> None:
        figure.add_trace(
            go.Scattergl(
                x=x[selection],
                y=y[selection],
                mode="markers",
                marker={"size": marker_size, **marker},
                customdata=None if customdata is None else customdata[selection],
                **{"showlegend": False, **hover, **extra},
            )
        )

    def add_category_trace(selection: np.ndarray, name: str, category_color: Any, rank: int) -> None:
        # a tooltip with the color of the category as its background
        add_trace(
            selection,
            {"color": category_color},
            hoverlabel={"bgcolor": category_color},
            name=name,
            legendrank=rank,
            showlegend=show_legend,
        )

    everything = slice(None)
    if values is None:
        add_trace(everything, {"color": _NO_COLOR})
    elif categorical:
        categories = values if isinstance(values.dtype, pd.CategoricalDtype) else values.astype("category")
        is_bool = pd.api.types.is_bool_dtype(values)  # also a categorical whose categories are booleans
        if is_bool and palette is None:
            palette = {False: _FALSE_COLOR, True: _TRUE_COLOR}  # type: ignore[dict-item]
        levels = list(categories.cat.categories)
        level_colors = _category_colors(adata, color, levels, palette)  # type: ignore[arg-type]
        codes = categories.cat.codes.to_numpy()
        is_missing = codes < 0
        counts = np.bincount(codes[~is_missing], minlength=len(levels))
        present = [i for i in range(len(levels)) if counts[i] > 0]
        show_legend = len(present) <= _LEGEND_MAX_CATEGORIES if legend is None else legend
        if is_bool or show_legend:
            # one trace for each category, which the legend can hide: the missing values are drawn first; then, for a
            # boolean, False and then True, so that the (usually rare) True cells are on top; otherwise the largest
            # categories first, so that the rare ones are on top (the sort is stable: ties are in category order).
            # The legend lists the categories in their order, and the missing values last.
            if is_bool:
                order = sorted(present, key=lambda i: levels[i] is True)
            else:
                order = sorted(present, key=lambda i: -counts[i])
            if is_missing.any():
                add_category_trace(is_missing, "NA", _NA_COLOR, len(levels))
            for i in order:
                add_category_trace(codes == i, html.escape(str(levels[i])), level_colors[i], i)
        else:
            # one trace in the order of the cells, with a tooltip with the color of the cell as its background
            lookup = np.array([*level_colors, _NA_COLOR], dtype=object)
            colors = list(lookup[np.where(is_missing, len(levels), codes)])
            add_trace(everything, {"color": colors}, hoverlabel={"bgcolor": colors})
    else:
        numbers = values.to_numpy(dtype=float, na_value=np.nan)
        missing = np.isnan(numbers)
        if missing.any():  # drawn first, so below the others
            add_trace(missing, {"color": _NA_COLOR})
        from plotly.colors import sample_colorscale

        scale = sample_colorscale(_CONTINUOUS_SCALE, list(np.linspace(_CONTINUOUS_SCALE_START, 1, 11)))
        add_trace(
            ~missing,
            {
                "color": numbers[~missing],
                "colorscale": [[i / 10, c] for i, c in enumerate(scale)],
                "colorbar": {"title": {"text": str(color)}},
                "showscale": True,
            },
        )

    prefix = basis.removeprefix("X_").upper()
    axis = {"showgrid": False, "zeroline": False, "showticklabels": False, "ticks": ""}
    figure.update_layout(
        title=title,
        template="plotly_white",
        width=width,
        height=height,
        showlegend=show_legend,
        # the legend scrolls if it is taller than the plot; its markers do not change with the size of the cells
        legend=(
            {"title": {"text": html.escape(str(color))}, "itemsizing": "constant", "yanchor": "top", "y": 1}
            if show_legend
            else None
        ),
        xaxis={**axis, "title": f"{prefix}{components[0] + 1}"},
        yaxis={**axis, "title": f"{prefix}{components[1] + 1}", "scaleanchor": "x", "scaleratio": 1},
    )
    if size_slider:
        _add_size_slider(figure, marker_size)
    if save_html is not None:
        figure.write_html(save_path, include_plotlyjs=True, full_html=True)
    if show:
        figure.show()
    return figure
