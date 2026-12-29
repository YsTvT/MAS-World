"""Print an SVG of the paired change from four to eight builders to stdout."""

from xml.sax.saxutils import escape

from masworld.paper import reproduce


def figure() -> str:
    pooled = reproduce("scaling")["scaling"]["pooled"]
    effects = pooled["eight_minus_four"]
    conditions = pooled["conditions"]
    ink, secondary = "#102943", "#47647d"
    center, unit = 562, 480  # Pixels per percentage point, shared across both budgets.
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="286" '
        'viewBox="0 0 880 286" role="img" aria-labelledby="title desc">',
        "<title>Score change from four to eight builders</title>",
        "<desc>Paired differences in percentage points. Bars left of zero indicate a "
        "lower mean score with eight builders. Bars right of zero indicate a higher score.</desc>",
        '<rect width="880" height="286" rx="12" fill="#f1f7fb"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, value, size=16, color=ink, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    label(28, 36, "4 → 8 builders", 22, weight=700)
    label(center, 35, "Mean score change (percentage points)", 17, secondary, anchor="middle")
    svg.append('<path d="M28 54H852 M28 153H852" stroke="#d0dfe9"/>')
    for tick in (-0.5, -0.25, 0, 0.25, 0.5):
        x = center + round(unit * tick)
        color = "#7893aa" if tick == 0 else "#d0dfe9"
        svg.append(f'<path d="M{x} 62V240" stroke="{color}" stroke-width="{1 + (tick == 0)}"/>')
        value = f"{tick:+.2f}".replace("-", "−") if tick else "0"
        label(x, 267, value, 15, secondary, anchor="middle")

    for i, (key, title) in enumerate((("time", "Two hours"), ("match", "Matched rounds"))):
        y = 103 + 99 * i
        before, after = (conditions[key + n]["mean_rounds"] for n in ("4", "8"))
        rounds = f"{before:.2f} → {after:.2f}"
        label(28, y - 4, title, 19, weight=700)
        label(28, y + 21, f"{rounds} mean rounds", 15, secondary)
        for metric, offset, color in (("BHR", -18, "#285ca3"), ("VHR", 18, "#007d77")):
            row = y + offset
            delta = effects[key][f"delta_{metric}_pp"]
            if abs(delta) > 0.5:
                raise ValueError("Adjust the shared plot scale for the new archive")
            end = center + round(unit * delta, 2)
            label(241, row + 6, metric, 16, color, 700)
            svg.append(
                f'<rect x="{min(center, end)}" y="{row - 10}" width="{abs(end - center):.2f}" '
                f'height="20" rx="2" fill="{color}"/>'
            )
            side = 1 if delta >= 0 else -1
            label(
                round(end + side * 9, 2),
                row + 6,
                f"{delta:+.2f}".replace("-", "−"),
                18,
                ink,
                700,
                "start" if side == 1 else "end",
            )
    return "\n".join([*svg, "</g>", "</svg>"])


if __name__ == "__main__":
    print(figure())
