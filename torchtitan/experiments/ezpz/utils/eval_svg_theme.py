# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kitty light/dark colors for the documentation eval SVGs."""

import re
from html import escape
from pathlib import Path

# Family hues from the Kitty-inspired palette, converted to sRGB at
# OKLCH L=0.55 (light theme), L=0.76 (dark theme), and C=0.12 in both.
# Use line patterns and markers to distinguish runs within a family.
_BLUE = ("#3275b4", "#73b6fa")  # h=250
_GREEN = ("#3e8343", "#7fc581")  # h=145
_PINK = ("#a4517b", "#ea91bc")  # h=350
_ORANGE = ("#a85a28", "#ee9a69")  # h=50
_PURPLE = ("#7761b0", "#b7a1f5")  # h=295

EVAL_COLORS = {
    "#64b5f6": _BLUE,
    "#0d47a1": _BLUE,
    "#81c784": _GREEN,
    "#1b5e20": _GREEN,
    "#008f7c": _GREEN,
    "#78909c": ("#666666", "#999999"),
    "#8e24aa": _BLUE,
    "#ec407a": _PURPLE,
    "#6f17ff": _PURPLE,
    "#fe3399": _PINK,
    "#ff5723": _ORANGE,
    "#808080": ("#777777", "#999999"),
}

PILOT_COLORS = {
    "#4c78a8": EVAL_COLORS["#64b5f6"],
    "#f58518": EVAL_COLORS["#ff5723"],
    "#54a24b": EVAL_COLORS["#81c784"],
    "#202124": ("#4d5069", "#cccccc"),
    "#666666": ("#666666", "#999999"),
    "#b7bec8": ("#b7bec8", "#555555"),
    "#ffffff": ("#ffffff", "#1c1c1c"),
}


def theme_svg(
    path: Path, colors: dict[str, tuple[str, str]], title: str, description: str
) -> None:
    """Add a solid canvas, accessible metadata, and dark-mode SVG styles."""
    colors = {**colors, "#838383": ("#4d5069", "#cccccc")}
    svg = path.read_text()
    svg = re.sub(
        r"#[0-9a-fA-F]{6}\b",
        lambda match: colors.get(match[0].lower(), (match[0],))[0],
        svg,
    )
    rules = []
    for light, dark in dict(colors.values()).items():
        for attr in ("stroke", "fill"):
            rules.append(
                f' [{attr}="{light}"], [style*="{attr}: {light}"] '
                f"{{ {attr}: {dark} !important; }}"
            )
    background = '<rect id="eval-canvas" width="100%" height="100%" fill="#ffffff"/>'
    style = "\n".join(rules)
    metadata = (
        f'<title id="eval-title">{escape(title)}</title>\n'
        f'<desc id="eval-description">{escape(description)}</desc>\n'
        '<style type="text/css">\n'
        '@media (prefers-color-scheme: dark) {\n'
        ' #eval-canvas { fill: #1c1c1c; }\n'
        f"{style}\n"
        "}\n</style>"
    )
    svg = re.sub(
        r"(<svg\b[^>]*)(>)",
        lambda m: (
            f'{m[1]} role="img" aria-labelledby="eval-title eval-description">'
            f"\n{metadata}\n{background}"
        ),
        svg,
        count=1,
    )
    path.write_text(svg)
