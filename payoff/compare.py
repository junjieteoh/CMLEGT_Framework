"""Render the same three comparisons for the README and the offline replay."""

# Full effort costs 15 and earns 10 plus the bonus. The minimum nets 7.
COMPARISONS = [(11, "1 less"), (12, "Same pay"), (13, "1 more")]


def cases(curves):
    for bonus, label in COMPARISONS:
        yield bonus, bonus - 5, label, curves[bonus]["mean"][-1][0]


def comparison_rows(curves):
    return "\n".join(
        f'<li data-bonus="{bonus}">'
        f"<div><strong>{net} points</strong> <span>{label}</span></div>"
        f"<b>{share:.0f}%</b>"
        f'<div class="track" aria-hidden="true"><i style="transform:scaleX({share / 100:.6f})"></i></div>'
        f"</li>"
        for bonus, net, label, share in cases(curves)
    )


def comparison_svg(curves):
    """Use direct labels and a 0–100% scale so the figure works on a phone."""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 446" width="760" height="446" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Teams choosing full effort after 40 rounds</title>',
        '<desc id="desc">Doing the bare minimum pays 7 points. '
        + " ".join(
            f"When full effort pays {net} points, {share:.0f}% choose it."
            for _, net, _, share in cases(curves)
        )
        + " All start at 33%. Each bar averages 100 simulations.</desc>",
        '<rect width="760" height="446" rx="14" fill="#f2f5fa"/>',
        '<g font-family="Helvetica Neue,Arial,sans-serif" fill="#0c1528">',
        '<text x="32" y="51" font-weight="700" font-size="36" letter-spacing="-1">'
        "Teams choosing full effort</text>",
        '<text x="32" y="91" font-size="26">100 teams share an AI. Doing the minimum pays 7.</text>',
        '<path d="M32 115H728" stroke="#b2becc"/>',
        '<g font-size="24" fill="#445269">',
        '<text x="32" y="154">Full effort pays</text>',
        '<text x="728" y="154" text-anchor="end">After 40 rounds</text></g>',
    ]
    for index, (_, net, label, share) in enumerate(cases(curves)):
        y = 209 + index * 76
        svg.extend(
            [
                f'<text x="32" y="{y}" font-size="33" font-weight="700">{net} points</text>',
                f'<text x="32" y="{y + 26}" font-size="23" fill="#445269">{label}</text>',
                f'<rect x="205" y="{y - 16}" width="395" height="30" fill="#d8dfeb"/>',
                f'<rect x="205" y="{y - 16}" width="{395 * share / 100:.2f}" height="30" fill="#1249ee"/>',
                f'<text x="728" y="{y + 14}" font-size="47" text-anchor="end" font-weight="700" '
                f'letter-spacing="-1" fill="#0b3ece">{share:.0f}%</text>',
            ]
        )
    svg += [
        '<text x="32" y="423" font-size="23" fill="#445269">'
        "All start at 33%. Each bar averages 100 simulations.</text>",
        "</g></svg>",
    ]
    return "\n".join(svg) + "\n"
