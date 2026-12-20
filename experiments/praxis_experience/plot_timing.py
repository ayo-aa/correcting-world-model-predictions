"""Plot the frozen timing comparisons from the paired evaluation."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    mac = Path("/System/Library/Fonts/Supplemental") / name
    if mac.exists():
        return ImageFont.truetype(str(mac), size)
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def render(source, target):
    results = json.loads(source.read_text())
    sheet = Image.new("RGB", (1610, 840), "white")
    d = ImageDraw.Draw(sheet)
    ink, dim, gray, navy, teal, amber = "#152639", "#425B6D", "#8FA1AE", "#245985", "#007962", "#B45313"
    def text(x, y, value, size, color=ink, bold=False, anchor="lm"):
        f = font(size, bold)
        d.text((x, y), value, font=f, fill=color, anchor=anchor)
    text(58, 55, "What one earlier movement tells us about a new command", 43, ink, True)
    label = "Original H100 episodes" if results["target"] == "original" else "Second H100 run"
    text(59, 110, f"{label}   /   Transfer between two tasks   /   Delays of 1 and 3 ticks   /   Lower values are better", 27, dim)
    data = results["overall"]["unseen"]["means_mm"]
    spec = [("prior", "Fixed response", gray), ("original", "First MLP", navy),
            ("memory", "Shared MLP", teal), ("linear", "Shared linear rule", teal),
            ("full_match", "Simple delay estimate", navy), ("wrong", "MLP with wrong history", amber)]
    for x, title, subtitle, field, maxval, ticks in (
        (435, "Prediction error", "Mean hand endpoint error (mm)", 0, 10, (0,2,4,6,8,10)),
        (1045, "Cost of the chosen movement", "Extra distance to the goal (mm)", 3, 2.5, (0,.5,1,1.5,2,2.5))):
        text(x, 186, title, 32, ink, True)
        text(x, 229, subtitle, 24, dim)
        for t in ticks:
            xx = x + t/maxval*420
            d.line((xx, 274, xx, 678), "#E4EBEE", width=2)
            text(xx, 704, f"{t:g}", 23, dim, anchor="mm")
        for row, (key, legend, color) in enumerate(spec):
            val = data[key][field]
            y = 302 + 69*row
            if field == 0:
                text(60, y, legend, 28, color if key in ("wrong","memory","linear") else ink,
                     key in ("linear", "memory"))
            edge = x + val / maxval * 420
            d.rectangle((x, y-13, edge, y+13), color)
            text(edge+12, y, f"{val:.3f}", 25, ink, True)
    d.line((58, 742, 1550, 742), "#C3D1D9", width=2)
    text(58, 773, "Each rule chooses among eight simulated movements. Each goal comes from a commanded endpoint.", 24, dim)
    text(58, 807, "The wrong-history check pairs the same earlier command with a different delay. Four seed groups underlie the averages.", 24, dim)
    sheet.save(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("figure", type=Path)
    args = p.parse_args()
    render(args.comparison, args.figure)
