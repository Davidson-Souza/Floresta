#!/usr/bin/env python3

# SPDX-License-Identifier: MIT OR Apache-2.0

"""Render the latest peer-selection statistics run as an SVG dashboard.

The renderer only uses the Python standard library. SVG is always produced;
PNG output additionally requires ``rsvg-convert``.

Examples:
    contrib/plot_peer_selection_stats.py
    contrib/plot_peer_selection_stats.py /tmp/peer_selection_stats.jsonl -o /tmp/peers.svg
    contrib/plot_peer_selection_stats.py --png
    contrib/plot_peer_selection_stats.py --png /tmp/peers.png
"""

import argparse
from collections import Counter
from datetime import datetime
from html import escape
import json
from math import ceil, floor, log10
from pathlib import Path
import shutil
import subprocess
import sys


WIDTH = 1500
HEIGHT = 1430
BACKGROUND = "#09111f"
PANEL = "#111c2e"
PANEL_DARK = "#0d1728"
GRID = "#26354d"
TEXT = "#e7edf7"
MUTED = "#91a0b8"
GREEN = "#5ee6a8"
RED = "#ff6b78"
AMBER = "#f5c451"
BLUE = "#62a8ff"
VIOLET = "#b58cff"
CYAN = "#4dd8e8"


class Svg:
    def __init__(self):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
            f'height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
            f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{BACKGROUND}"/>',
            '<style>text{font-family:"DejaVu Sans",sans-serif}</style>',
        ]

    def text(self, x, y, value, size=14, fill=TEXT, anchor="start", bold=False):
        weight = "bold" if bold else "normal"
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    def rect(self, x, y, width, height, fill=PANEL, radius=16, stroke=None, opacity=1):
        stroke_attr = f' stroke="{stroke}"' if stroke else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
            f'rx="{radius}" fill="{fill}" opacity="{opacity}"{stroke_attr}/>'
        )

    def line(self, x1, y1, x2, y2, color=GRID, width=1, opacity=1):
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}" opacity="{opacity}"/>'
        )

    def polyline(self, points, color, width=2.6, opacity=1):
        encoded = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(
            f'<polyline points="{encoded}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" opacity="{opacity}" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def area(self, points, baseline, color, opacity=0.08):
        polygon = points + [(x, baseline) for x, _ in reversed(points)]
        encoded = " ".join(f"{x:.1f},{y:.1f}" for x, y in polygon)
        self.parts.append(f'<polygon points="{encoded}" fill="{color}" opacity="{opacity}"/>')

    def finish(self):
        return "".join(self.parts + ["</svg>\n"])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path.home() / ".floresta" / "peer_selection_stats.jsonl",
        help="JSONL statistics file (default: ~/.floresta/peer_selection_stats.jsonl)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("peer_selection_stats.svg"),
        help="SVG output path (default: ./peer_selection_stats.svg)",
    )
    parser.add_argument(
        "--png",
        nargs="?",
        const="",
        metavar="PATH",
        help="also render PNG, optionally at PATH (requires rsvg-convert)",
    )
    return parser.parse_args()


def read_latest_run(path):
    rows = []
    with path.open(encoding="utf-8") as stats_file:
        for line_number, line in enumerate(stats_file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                row["timestamp"]
                row["stats_started_at"]
                row["counters"]
                row["distribution"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"invalid statistics at {path}:{line_number}: {error}") from error
            rows.append(row)

    if not rows:
        raise ValueError(f"no statistics found in {path}")

    latest_start = rows[-1]["stats_started_at"]
    run = [row for row in rows if row["stats_started_at"] == latest_start]
    run.sort(key=lambda row: row["timestamp"])
    if len(run) < 2:
        counts = Counter(row["stats_started_at"] for row in rows)
        longest_start, count = counts.most_common(1)[0]
        if count < 2:
            raise ValueError("at least two samples from one run are required")
        run = [row for row in rows if row["stats_started_at"] == longest_start]
        run.sort(key=lambda row: row["timestamp"])
        print("latest run has one sample; plotting the longest run instead", file=sys.stderr)
    return run


def value(row, dotted_path):
    result = row
    for part in dotted_path.split("."):
        result = result[part]
    return result


def series(rows, dotted_path):
    return [value(row, dotted_path) for row in rows]


def deltas(values):
    return [max(0, current - previous) for previous, current in zip(values, values[1:])]


def format_count(number):
    return f"{number / 1000:.1f}k" if abs(number) >= 1000 else f"{number:.0f}"


def panel(svg, bounds, title, subtitle):
    x, y, width, height = bounds
    svg.rect(x, y, width, height)
    svg.text(x + 22, y + 32, title, 17, bold=True)
    svg.text(x + 22, y + 53, subtitle, 12, MUTED)
    return x + 58, y + 76, width - 82, height - 116


def x_positions(left, width, count):
    denominator = max(count - 1, 1)
    return [left + width * index / denominator for index in range(count)]


def time_axis(svg, rows, left, top, width, height):
    datetimes = [datetime.fromtimestamp(row["timestamp"]) for row in rows]
    for tick in range(6):
        x = left + width * tick / 5
        index = round((len(rows) - 1) * tick / 5)
        svg.text(x, top + height + 24, datetimes[index].strftime("%H:%M"), 11, MUTED, "middle")


def y_grid(svg, left, top, width, height, low, high, formatter, ticks=4, right=False):
    span = high - low or 1
    for tick in range(ticks + 1):
        current = low + span * tick / ticks
        y = top + height - (current - low) / span * height
        svg.line(left, y, left + width, y, GRID, 1, 0.72)
        x = left + width + 10 if right else left - 10
        svg.text(x, y + 4, formatter(current), 11, MUTED, "start" if right else "end")


def legend(svg, x, y, label, color):
    svg.line(x, y, x + 15, y, color, 4)
    svg.text(x + 20, y + 4, label, 11, MUTED)


def line_chart(svg, rows, bounds, paths, colors, low, high):
    left, top, width, height = bounds
    xs = x_positions(left, width, len(rows))
    for path, color in zip(paths, colors):
        values = series(rows, path)
        points = [
            (x, top + height - (current - low) / (high - low or 1) * height)
            for x, current in zip(xs, values)
        ]
        svg.polyline(points, color, 2.7)
    time_axis(svg, rows, left, top, width, height)


def render(rows):
    svg = Svg()
    first = datetime.fromtimestamp(rows[0]["timestamp"])
    last = datetime.fromtimestamp(rows[-1]["timestamp"])
    duration_hours = (rows[-1]["timestamp"] - rows[0]["timestamp"]) / 3600
    latest = rows[-1]
    counters = latest["counters"]
    requests = counters["selection_requests"]
    successes = counters["connection_successes"]
    failures = counters["connection_failures"]
    outcomes = successes + failures
    success_rate = 100 * successes / outcomes if outcomes else 0
    timeouts = counters["request_timeouts"]
    timeout_rate = 100 * timeouts / requests if requests else 0
    novel_rate = 100 * counters["selected_unrepresented_group"] / requests if requests else 0
    utreexo_successes = counters.get("utreexo_connection_successes", 0)
    utreexo_failures = counters.get("utreexo_connection_failures", 0)
    archive_successes = counters.get("utreexo_archive_connection_successes", 0)
    archive_failures = counters.get("utreexo_archive_connection_failures", 0)
    if archive_successes + archive_failures:
        service_name = "Archive"
        service_successes = archive_successes
        service_failures = archive_failures
    elif utreexo_successes + utreexo_failures:
        service_name = "Utreexo"
        service_successes = utreexo_successes
        service_failures = utreexo_failures
    else:
        service_name = None
        service_successes = 0
        service_failures = 0
    service_outcomes = service_successes + service_failures
    service_rate = (
        100 * service_successes / service_outcomes if service_outcomes else None
    )
    service_card = (
        (f"{service_name.upper()} SUCCESS", f"{service_rate:.1f}%", VIOLET)
        if service_name is not None
        else ("NEW GROUP PICKS", f"{novel_rate:.1f}%", VIOLET)
    )

    svg.parts.extend([
        f'<circle cx="48" cy="52" r="8" fill="{GREEN}"/>',
        f'<circle cx="48" cy="52" r="16" fill="none" stroke="{GREEN}" opacity=".25"/>',
    ])
    svg.text(74, 61, "Peer selection health", 34, bold=True)
    svg.text(
        74,
        88,
        f"Continuous run · {len(rows)} samples · {duration_hours:.1f} hours · "
        f"snapshot {last:%Y-%m-%d %H:%M}",
        14,
        MUTED,
    )

    cards = [
        ("SELECTION REQUESTS", f"{requests:,}", BLUE),
        ("CONNECTION SUCCESS", f"{success_rate:.1f}%", GREEN),
        ("REQUEST TIMEOUTS", f"{timeouts:,} ({timeout_rate:.1f}%)", AMBER),
        ("CONNECTED NOW", str(latest["addresses"]["connected"]), CYAN),
        service_card,
    ]
    gap = 14
    card_width = (WIDTH - 72 - gap * 4) / 5
    for index, (label, card_value, color) in enumerate(cards):
        x = 36 + index * (card_width + gap)
        svg.rect(x, 118, card_width, 100, PANEL, 14)
        svg.rect(x, 118, 5, 100, color, 3)
        svg.text(x + 22, 148, label, 12, MUTED, bold=True)
        svg.text(x + 22, 192, card_value, 28, bold=True)

    gap = 18
    panel_width = (WIDTH - 72 - gap) / 2
    panels = [
        (36, 240, panel_width, 330),
        (36 + panel_width + gap, 240, panel_width, 330),
        (36, 588, panel_width, 330),
        (36 + panel_width + gap, 588, panel_width, 330),
        (36, 936, panel_width, 330),
        (36 + panel_width + gap, 936, panel_width, 330),
    ]

    # Connection outcomes by five-minute interval.
    chart = panel(svg, panels[0], "Connection outcomes by interval", "Sample deltas; line is interval success rate")
    left, top, width, height = chart
    succeeded = deltas(series(rows, "counters.connection_successes"))
    failed = deltas(series(rows, "counters.connection_failures"))
    rates = [100 * good / (good + bad) if good + bad else 0 for good, bad in zip(succeeded, failed)]
    maximum = max((good + bad for good, bad in zip(succeeded, failed)), default=1)
    maximum = max(50, ceil(maximum / 50) * 50)
    y_grid(svg, left, top, width, height, 0, maximum, lambda number: f"{number:.0f}")
    bar_width = max(3, width / max(len(succeeded), 1) * 0.68)
    for index, (good, bad) in enumerate(zip(succeeded, failed)):
        x = left + width * (index + 0.5) / len(succeeded)
        bad_height = bad / maximum * height
        good_height = good / maximum * height
        svg.rect(x - bar_width / 2, top + height - bad_height, bar_width, bad_height, RED, 1, opacity=0.78)
        svg.rect(x - bar_width / 2, top + height - bad_height - good_height, bar_width, good_height, GREEN, 1)
    rate_maximum = max(15, ceil(max(rates, default=0) / 5) * 5)
    rate_points = [
        (left + width * (index + 0.5) / len(rates), top + height - rate / rate_maximum * height)
        for index, rate in enumerate(rates)
    ]
    svg.polyline(rate_points, AMBER, 2.2)
    for tick in range(4):
        current = rate_maximum * tick / 3
        y = top + height - current / rate_maximum * height
        svg.text(left + width + 10, y + 4, f"{current:.0f}%", 11, AMBER)
    time_axis(svg, rows, left, top, width, height)
    legend(svg, panels[0][0] + panels[0][2] - 260, panels[0][1] + 30, "failed", RED)
    legend(svg, panels[0][0] + panels[0][2] - 174, panels[0][1] + 30, "succeeded", GREEN)
    legend(svg, panels[0][0] + panels[0][2] - 88, panels[0][1] + 30, "success rate", AMBER)

    # Probability assigned to each address-state bucket.
    chart = panel(svg, panels[1], "Selector probability mix", "Weight assigned to each address state")
    left, top, width, height = chart
    y_grid(svg, left, top, width, height, 0, 1, lambda number: f"{number * 100:.0f}%")
    probability_paths = [
        "distribution.never_tried_probability",
        "distribution.tried_probability",
        "distribution.failed_probability",
    ]
    line_chart(svg, rows, chart, probability_paths, [BLUE, GREEN, RED], 0, 1)
    probability_values = [series(rows, path)[-1] for path in probability_paths]
    legend(svg, panels[1][0] + panels[1][2] - 376, panels[1][1] + 30, f"never {probability_values[0] * 100:.1f}%", BLUE)
    legend(svg, panels[1][0] + panels[1][2] - 246, panels[1][1] + 30, f"tried {probability_values[1] * 100:.1f}%", GREEN)
    legend(svg, panels[1][0] + panels[1][2] - 134, panels[1][1] + 30, f"failed {probability_values[2] * 100:.1f}%", RED)

    # Connected and in-flight peer slots.
    chart = panel(svg, panels[2], "Active peer slots", "Connected peers and in-flight attempts")
    left, top, width, height = chart
    connected = series(rows, "addresses.connected")
    attempting = series(rows, "addresses.attempting")
    maximum = max(4, ceil(max(connected + attempting) / 4) * 4)
    y_grid(svg, left, top, width, height, 0, maximum, lambda number: f"{number:.0f}")
    xs = x_positions(left, width, len(rows))
    for values, color in ((connected, CYAN), (attempting, VIOLET)):
        points = [(x, top + height - current / maximum * height) for x, current in zip(xs, values)]
        svg.area(points, top + height, color)
        svg.polyline(points, color, 2.7)
    time_axis(svg, rows, left, top, width, height)
    legend(svg, panels[2][0] + panels[2][2] - 218, panels[2][1] + 30, f"connected {connected[-1]}", CYAN)
    legend(svg, panels[2][0] + panels[2][2] - 110, panels[2][1] + 30, f"attempting {attempting[-1]}", VIOLET)

    # Entropy-equivalent pool and network-group sizes.
    chart = panel(svg, panels[3], "Effective selection diversity", "Entropy-equivalent address and network-group counts")
    effective_addresses = series(rows, "distribution.effective_addresses")
    effective_groups = series(rows, "distribution.effective_groups")
    low = floor(min(effective_addresses + effective_groups) / 1000) * 1000
    high = ceil(max(effective_addresses + effective_groups) / 1000) * 1000
    left, top, width, height = chart
    y_grid(svg, left, top, width, height, low, high, format_count)
    line_chart(
        svg,
        rows,
        chart,
        ["distribution.effective_addresses", "distribution.effective_groups"],
        [BLUE, VIOLET],
        low,
        high,
    )
    legend(svg, panels[3][0] + panels[3][2] - 235, panels[3][1] + 30, f"addresses {format_count(effective_addresses[-1])}", BLUE)
    legend(svg, panels[3][0] + panels[3][2] - 117, panels[3][1] + 30, f"groups {format_count(effective_groups[-1])}", VIOLET)

    # Probability mass assigned to each special service. Services overlap by design.
    chart = panel(
        svg,
        panels[4],
        "Selection probability by service",
        "Probability mass; peers may contribute to multiple service lines",
    )
    left, top, width, height = chart
    service_probability = [
        [row["distribution"].get("compact_filters_probability", 0) for row in rows],
        [row["distribution"].get("utreexo_probability", 0) for row in rows],
        [row["distribution"].get("utreexo_archive_probability", 0) for row in rows],
    ]
    service_labels = ["filters", "utreexo", "archive"]
    service_colors = [CYAN, GREEN, VIOLET]
    y_grid(svg, left, top, width, height, 0, 1, lambda number: f"{number * 100:.0f}%")
    xs = x_positions(left, width, len(rows))
    for values, color in zip(service_probability, service_colors):
        points = [(x, top + height - current * height) for x, current in zip(xs, values)]
        svg.polyline(points, color, 2.7)
    time_axis(svg, rows, left, top, width, height)
    for index, (label, color, values) in enumerate(
        zip(service_labels, service_colors, service_probability)
    ):
        legend(
            svg,
            panels[4][0] + panels[4][2] - 330 + index * 110,
            panels[4][1] + 30,
            f"{label} {values[-1] * 100:.1f}%",
            color,
        )

    # Eligible advertised peers by service. A logarithmic scale keeps scarce Utreexo peers
    # visible next to the much larger compact-filter population.
    chart = panel(
        svg,
        panels[5],
        "Eligible peers by service",
        "Advertised service claims on a logarithmic count scale",
    )
    left, top, width, height = chart
    xs = x_positions(left, width, len(rows))
    service_peers = [
        [row["eligible_services"].get("compact_filters", 0) for row in rows],
        [row["eligible_services"].get("utreexo", 0) for row in rows],
        [row["eligible_services"].get("utreexo_archive", 0) for row in rows],
    ]
    maximum_service_peers = max(max(values, default=0) for values in service_peers)
    maximum_exponent = max(1, ceil(log10(max(maximum_service_peers, 1))))
    for exponent in range(maximum_exponent + 1):
        y = top + height - exponent / maximum_exponent * height
        svg.line(left, y, left + width, y, GRID, 1, 0.72)
        svg.text(left - 10, y + 4, format_count(10**exponent), 11, MUTED, "end")
    for values, color in zip(service_peers, service_colors):
        points = [
            (
                x,
                top
                + height
                - log10(max(current, 1)) / maximum_exponent * height,
            )
            for x, current in zip(xs, values)
        ]
        svg.polyline(points, color, 2.7)
    time_axis(svg, rows, left, top, width, height)
    for index, (label, color, values) in enumerate(
        zip(service_labels, service_colors, service_peers)
    ):
        legend(
            svg,
            panels[5][0] + panels[5][2] - 330 + index * 110,
            panels[5][1] + 30,
            f"{label} {values[-1]:,}",
            color,
        )


    # Plain-language summary for quick diagnosis.
    svg.rect(36, 1288, WIDTH - 72, 118, PANEL_DARK, 16, GRID)
    svg.text(60, 1322, "Snapshot signal", 13, AMBER, bold=True)
    selected_failed = 100 * counters["selected_failed"] / requests if requests else 0
    failed_probability = 100 * latest["distribution"]["failed_probability"]
    svg.text(
        60,
        1353,
        f"{failures:,} connection failures vs {successes:,} successes ({success_rate:.1f}% success). "
        f"Failed addresses were selected {selected_failed:.1f}% of the time and now hold "
        f"{failed_probability:.1f}% of selector probability.",
        18,
    )
    if service_name is None:
        detail = (
            f"{timeouts:,} request timeouts · {counters['utreexo_service_timeouts']} "
            f"Utreexo service timeouts · connected range {min(connected)}–{max(connected)} "
            f"peers · group-collision picks {counters['selected_represented_group']:,}/{requests:,}."
        )
    else:
        detail = (
            f"{service_name} attempts {service_successes:,} succeeded / {service_failures:,} failed · "
            f"getaddr timeouts {counters.get('getaddr_timeouts', 0):,} · stable sessions "
            f"{counters.get('stable_sessions', 0):,} · connected range {min(connected)}–{max(connected)} peers."
        )
    svg.text(60, 1381, detail, 14, MUTED)
    return svg.finish()


def render_png(svg_path, png_path):
    converter = shutil.which("rsvg-convert")
    if converter is None:
        raise RuntimeError("--png requires rsvg-convert (usually provided by librsvg)")
    subprocess.run([converter, "-o", str(png_path), str(svg_path)], check=True)


def main():
    args = parse_args()
    if args.output.suffix.lower() != ".svg":
        raise ValueError("--output must use the .svg extension")

    rows = read_latest_run(args.input.expanduser())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(rows), encoding="utf-8")
    print(f"wrote {args.output}")

    if args.png is not None:
        png_path = Path(args.png) if args.png else args.output.with_suffix(".png")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        render_png(args.output, png_path)
        print(f"wrote {png_path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
