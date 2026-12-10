import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import PatchCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle
from matplotlib.path import Path

OUTPUT_FILE = "texas.gif"

CELL_SIZE = 0.35
GAP = 0.12

EDGE_COLOR = "#00FF00"
EDGE_WIDTH = 0.5

BASE_COLORS = ["#000000", "#00FF00"]
GREEN_FRACTION = 0.5
GOLD = "#FFD700"
GOLD_ROW = 14
LIGHT_UP_SECONDS = 3
TOTAL_SECONDS = 6

FPS = 12
FRAMES = int(TOTAL_SECONDS * FPS)
SEED = 420
FIG_WIDTH = 7
DPI = 100

TEXAS_LONLAT = [
    (-103.04, 36.50), (-100.00, 36.50), (-100.00, 34.56),
    # Red River (northern border)
    (-99.70, 34.38), (-99.20, 34.21), (-98.60, 34.15), (-98.10, 34.13),
    (-97.55, 33.90), (-97.10, 33.72), (-96.60, 33.85), (-96.00, 33.85),
    (-95.60, 33.93), (-95.20, 33.88), (-94.70, 33.68), (-94.04, 33.55),
    # Eastern border and Sabine River
    (-94.04, 33.02), (-94.04, 31.99), (-93.80, 31.60), (-93.55, 31.18),
    (-93.55, 30.60), (-93.72, 30.05), (-93.84, 29.70),
    # Gulf coast
    (-94.40, 29.55), (-94.75, 29.35), (-95.10, 29.10), (-95.60, 28.75),
    (-96.20, 28.50), (-96.80, 28.20), (-97.10, 27.85), (-97.30, 27.40),
    (-97.40, 26.80), (-97.15, 25.95),
    # Rio Grande
    (-97.50, 25.88), (-98.00, 26.05), (-98.60, 26.25), (-99.10, 26.45),
    (-99.30, 26.90), (-99.50, 27.50), (-99.90, 27.85), (-100.30, 28.30),
    (-100.60, 28.90), (-101.00, 29.35), (-101.40, 29.77), (-102.00, 29.80),
    (-102.40, 29.75), (-102.70, 29.40), (-102.90, 29.20), (-103.15, 28.97),
    (-103.50, 29.12), (-104.00, 29.35), (-104.50, 29.65), (-104.70, 30.10),
    (-105.00, 30.68), (-105.60, 31.10), (-106.20, 31.45), (-106.53, 31.78),
    # New Mexico border
    (-106.62, 32.00), (-103.06, 32.00), (-103.04, 36.50),
]


def build_grid():
    lonlat = np.array(TEXAS_LONLAT)
    lon_scale = np.cos(np.radians(lonlat[:, 1].mean()))
    outline = np.column_stack([lonlat[:, 0] * lon_scale, lonlat[:, 1]])
    path = Path(outline)

    xmin, ymin = outline.min(axis=0)
    xmax, ymax = outline.max(axis=0)
    xs = np.arange(xmin + CELL_SIZE / 2, xmax, CELL_SIZE)
    ys = np.arange(ymin + CELL_SIZE / 2, ymax, CELL_SIZE)
    gx, gy = np.meshgrid(xs, ys)
    centers = np.column_stack([gx.ravel(), gy.ravel()])

    inside = path.contains_points(centers)
    return centers[inside], (xmin, xmax, ymin, ymax)


def make_color_function(centers, bounds):
    xmin, xmax, ymin, ymax = bounds
    x = (centers[:, 0] - xmin) / (xmax - xmin)
    y = (centers[:, 1] - ymin) / (ymax - ymin)
    n = len(centers)

    dist = np.hypot(x - 0.5, y - 0.5)
    dist = dist / dist.max()

    rng = np.random.default_rng(SEED)
    black, green = (to_rgba(c) for c in BASE_COLORS)
    is_green = rng.random(n) < GREEN_FRACTION
    base = np.where(is_green[:, None], green, black)

    rows = np.floor((centers[:, 1] - ymin) / CELL_SIZE).astype(int)
    rows_from_top = rows.max() - rows
    in_gold_row = rows_from_top == GOLD_ROW
    gold = to_rgba(GOLD)
    light_up_frame = int(LIGHT_UP_SECONDS * FPS)

    def colors_for_frame(frame):
        colors = base.copy()
        if frame >= light_up_frame:
            colors[in_gold_row] = gold
        return colors

    return colors_for_frame


def main():
    centers, bounds = build_grid()
    colors_for_frame = make_color_function(centers, bounds)

    side = CELL_SIZE * (1 - GAP)
    squares = [Rectangle((cx - side / 2, cy - side / 2), side, side) for cx, cy in centers]
    collection = PatchCollection(squares, edgecolor=EDGE_COLOR, linewidth=EDGE_WIDTH)
    collection.set_facecolor(colors_for_frame(0))

    xmin, xmax, ymin, ymax = bounds
    margin = CELL_SIZE * 2
    aspect = (ymax - ymin + 2 * margin) / (xmax - xmin + 2 * margin)
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_WIDTH * aspect), dpi=DPI)

    ax.add_collection(collection)
    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_ylim(ymin - margin, ymax + margin)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    def update(frame):
        collection.set_facecolor(colors_for_frame(frame))
        return (collection,)

    anim = FuncAnimation(fig, update, frames=FRAMES, blit=True)
    anim.save(OUTPUT_FILE, writer=PillowWriter(fps=FPS),
              savefig_kwargs={"transparent": True, "facecolor": "none"})
    plt.close(fig)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()