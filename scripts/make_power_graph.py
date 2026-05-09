#!/usr/bin/env python3
"""Generate a simple output-vs-power SVG and optional PNG."""

from __future__ import annotations

import argparse
import csv
import html
import pathlib
import shutil
import subprocess


def read_rows(path: pathlib.Path) -> list[dict[str, float]]:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "power_limit_w": float(row["power_limit_w"]),
                "avg_power_w": float(row["avg_power_w"]),
                "tok_s": float(row["tok_s"]),
                "tok_per_w": float(row["tok_per_w"]),
            })
    rows.sort(key=lambda item: item["power_limit_w"])
    if len(rows) < 2:
        raise SystemExit(f"need at least two rows in {path}")
    return rows


def polyline(points: list[dict[str, float]], y_key: str, x_map, y_map) -> str:
    chunks = [f"M{x_map(points[0]['power_limit_w']):.1f},{y_map(points[0][y_key]):.1f}"]
    for row in points[1:]:
        chunks.append(f"L{x_map(row['power_limit_w']):.1f},{y_map(row[y_key]):.1f}")
    return " ".join(chunks)


def render(rows: list[dict[str, float]], title: str) -> str:
    width, height = 640, 480
    left, right, top, bottom = 72, 560, 30, 438
    plot_w, plot_h = right - left, bottom - top
    min_power = min(row["power_limit_w"] for row in rows)
    max_power = max(row["power_limit_w"] for row in rows)
    max_tok = max(row["tok_s"] for row in rows) * 1.08
    max_eff = max(row["tok_per_w"] for row in rows) * 1.08
    best = max(rows, key=lambda row: row["tok_per_w"])

    def x_map(value: float) -> float:
        return left + (value - min_power) / (max_power - min_power) * plot_w

    def y_tok(value: float) -> float:
        return bottom - value / max_tok * plot_h

    def y_eff(value: float) -> float:
        return bottom - value / max_eff * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="320" y="22" text-anchor="middle" font-family="Arial, sans-serif" font-size="18">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="black"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="black"/>',
        f'<line x1="{right}" y1="{top}" x2="{right}" y2="{bottom}" stroke="black"/>',
        f'<line x1="{left}" y1="{top}" x2="{right}" y2="{top}" stroke="black"/>',
        '<text x="320" y="472" text-anchor="middle" font-family="Arial, sans-serif" font-size="15">Power limit (Watts)</text>',
        '<text x="20" y="240" text-anchor="middle" font-family="Arial, sans-serif" font-size="15" fill="red" transform="rotate(-90 20 240)">Output (tok/s)</text>',
        '<text x="622" y="240" text-anchor="middle" font-family="Arial, sans-serif" font-size="15" fill="blue" transform="rotate(-90 622 240)">tok/s/W</text>',
    ]

    measured_ticks = [row["power_limit_w"] for row in rows]
    major_ticks = [tick for tick in measured_ticks if tick % 50 == 0]
    for tick in measured_ticks:
        x = x_map(tick)
        parts.append(f'<line x1="{x:.1f}" y1="{bottom}" x2="{x:.1f}" y2="{bottom + 5}" stroke="black"/>')
    for tick in major_ticks:
        x = x_map(tick)
        parts.append(f'<text x="{x:.1f}" y="{bottom + 20}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12">{tick:.0f}</text>')

    for index in range(6):
        tok = max_tok / 5 * index
        y = y_tok(tok)
        parts.append(f'<line x1="{left - 5}" y1="{y:.1f}" x2="{left}" y2="{y:.1f}" stroke="black"/>')
        parts.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="12" fill="red">{tok:.0f}</text>')
        eff = max_eff / 5 * index
        ey = y_eff(eff)
        parts.append(f'<line x1="{right}" y1="{ey:.1f}" x2="{right + 5}" y2="{ey:.1f}" stroke="black"/>')
        parts.append(f'<text x="{right + 10}" y="{ey + 4:.1f}" font-family="Arial, sans-serif" font-size="12" fill="blue">{eff:.2f}</text>')

    parts.append(f'<path d="{polyline(rows, "tok_s", x_map, y_tok)}" fill="none" stroke="red" stroke-width="2"/>')
    parts.append(f'<path d="{polyline(rows, "tok_per_w", x_map, y_eff)}" fill="none" stroke="blue" stroke-width="2"/>')

    for row in rows:
        x = x_map(row["power_limit_w"])
        parts.append(f'<circle cx="{x:.1f}" cy="{y_tok(row["tok_s"]):.1f}" r="5" fill="black"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="{y_eff(row["tok_per_w"]):.1f}" r="5" fill="blue"/>')

    bx = x_map(best["power_limit_w"])
    parts.append(f'<line x1="{bx:.1f}" y1="{top}" x2="{bx:.1f}" y2="{bottom}" stroke="black" stroke-width="2" stroke-dasharray="8 5"/>')
    parts.append(f'<text x="{bx + 10:.1f}" y="210" font-family="Arial, sans-serif" font-size="15">Max efficiency: {best["power_limit_w"]:.0f}W</text>')

    legend_x, legend_y = 378, 326
    parts.extend([
        f'<rect x="{legend_x}" y="{legend_y}" width="154" height="72" fill="white" stroke="#cccccc"/>',
        f'<line x1="{legend_x + 12}" y1="{legend_y + 18}" x2="{legend_x + 42}" y2="{legend_y + 18}" stroke="red" stroke-width="2"/>',
        f'<text x="{legend_x + 50}" y="{legend_y + 23}" font-family="Arial, sans-serif" font-size="13">Output</text>',
        f'<line x1="{legend_x + 12}" y1="{legend_y + 39}" x2="{legend_x + 42}" y2="{legend_y + 39}" stroke="blue" stroke-width="2"/>',
        f'<text x="{legend_x + 50}" y="{legend_y + 44}" font-family="Arial, sans-serif" font-size="13">Efficiency</text>',
        f'<line x1="{legend_x + 12}" y1="{legend_y + 60}" x2="{legend_x + 42}" y2="{legend_y + 60}" stroke="black" stroke-width="2" stroke-dasharray="8 5"/>',
        f'<text x="{legend_x + 50}" y="{legend_y + 65}" font-family="Arial, sans-serif" font-size="13">Max Eff.</text>',
        "</svg>",
    ])
    return "\n".join(parts)


def write_png(svg_path: pathlib.Path, png_path: pathlib.Path) -> bool:
    if shutil.which("sips"):
        subprocess.run(["sips", "-s", "format", "png", str(svg_path), "--out", str(png_path)], check=True)
        return True
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-o", str(png_path), str(svg_path)], check=True)
        return True
    if shutil.which("cairosvg"):
        subprocess.run(["cairosvg", str(svg_path), "-o", str(png_path)], check=True)
        return True
    return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output-stem", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--no-png", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.csv)
    svg_path = args.output_dir / f"{args.output_stem}.svg"
    png_path = args.output_dir / f"{args.output_stem}.png"
    svg_path.write_text(render(rows, args.title), encoding="utf-8")
    print(svg_path)
    if not args.no_png:
        if write_png(svg_path, png_path):
            print(png_path)
        else:
            print("PNG skipped: install sips, rsvg-convert, or cairosvg")
    print(f"points={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

