"""Thesis diagrams: end-to-end pipeline flowchart and benchmark design.

Outputs:
  figures/pipeline_flowchart.png
  figures/benchmark_design.png

Usage: python scripts/thesis_diagrams.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

BLUE = "#4477AA"; GREEN = "#228833"; RED = "#EE6677"
GREY = "#666666"
FC_BLUE = "#D6E4F0"; FC_GREEN = "#DDEFE0"; FC_RED = "#F9DEDE"
FC_GREY = "#EDEDED"


def box(ax, cx, cy, w, h, text, fc=FC_BLUE, ec=BLUE, fs=9, bold=False):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.25",
        fc=fc, ec=ec, lw=1.3, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=3,
            fontweight="bold" if bold else "normal", color="#1a1a1a")


def arrow(ax, p1, p2, color=GREY, lw=1.2):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>",
                                 mutation_scale=15, lw=lw, color=color,
                                 zorder=1))


def pipeline_flowchart():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11.0, 7.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def lane(y0, y1, label):
        ax.add_patch(FancyBboxPatch(
            (2.0, y0), 96.0, y1 - y0,
            boxstyle="round,pad=0.25,rounding_size=0.5",
            fc="#F7F9FB", ec="#DDE2E7", lw=0.8, zorder=0))
        ax.text(5.5, (y0 + y1) / 2, label, rotation=90, ha="center",
                va="center", fontsize=7.2, color="#555555",
                fontweight="bold", zorder=3)

    # -- DATA ------------------------------------------------------------
    lane(82, 96, "DATA")
    box(ax, 29.5, 89, 39, 10,
        "CropHarvest benchmark\n90,480 raw → 37,004 mapped\n"
        "16 datasets · global + SEA (n = 126)",
        fc=FC_BLUE, fs=9.2, bold=True)
    box(ax, 70.5, 89, 39, 10,
        "18 channels × 12 months (216 features)\n"
        "S2 B2–B12 (11) · S1 VV/VH (2)\n"
        "NDVI · ERA5 (2) · SRTM (2)",
        fc=FC_BLUE, fs=9.2)
    arrow(ax, (50, 83.9), (50, 80.3))

    # -- PREPROCESSING ---------------------------------------------------
    lane(67.5, 80, "PREPROCESSING")
    box(ax, 50, 73.8, 80, 8.5,
        "Preprocessing (fitted on TRAIN only)\n"
        "cloud-gap interpolation · per-channel z-score · "
        "1° spatial-group split\n"
        "80/10/10 split; actual rows 74.7 / 17.1 / 8.2%",
        fc=FC_GREY, ec=GREY, fs=8.7)
    arrow(ax, (50, 69.4), (50, 66.0))

    # -- EXPERIMENT ------------------------------------------------------
    lane(27, 66, "EXPERIMENT")

    # group containers
    for x0, x1, title in [(9, 44, "FEATURE ENGINEERING (6)"),
                          (56, 91, "MODELS (6)")]:
        ax.add_patch(FancyBboxPatch(
            (x0, 35), x1 - x0, 24,
            boxstyle="round,pad=0.2,rounding_size=0.6",
            fc="white", ec="#CCD2D8", lw=0.8, zorder=1))
        ax.text((x0 + x1) / 2, 56.8, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold",
                color=GREEN if x0 < 50 else RED)

    fe_left = ["baseline\n216 features", "mdi9\n108 features",
               "variance9\n108 features"]
    fe_right = ["indices\n264 features", "sar\n248 features",
                "collapse\n72 features"]
    md_left = ["Random Forest\n400 trees", "Extra Trees\n400 trees",
               "XGBoost\n400 estimators"]
    md_right = ["LightGBM\n400 estimators", "CNN 1D\n$[B,C,12]$",
                "CNN 2D\n$[B,1,C,12]$"]
    rows = [50.5, 44.5, 38.5]
    for y, a, b in zip(rows, fe_left, fe_right):
        box(ax, 17.5, y, 16, 5.0, a, fc=FC_GREEN, ec=GREEN, fs=8.4)
        box(ax, 35.5, y, 16, 5.0, b, fc=FC_GREEN, ec=GREEN, fs=8.4)
    for y, a, b in zip(rows, md_left, md_right):
        box(ax, 64.5, y, 16, 5.0, a, fc=FC_RED, ec=RED, fs=8.4)
        box(ax, 82.5, y, 16, 5.0, b, fc=FC_RED, ec=RED, fs=8.4)

    # the experiment matrix: FE bank -> model bank
    arrow(ax, (44.5, 44.5), (55.5, 44.5), lw=1.5)
    ax.text(50, 45.8, "31 designed\n30 executed", ha="center",
            va="bottom", fontsize=6.8, color="#444444",
            linespacing=1.1)

    # model-bank output: leave from the bottom of the Models container,
    # then route to the centre line for the evaluation stage
    ax.plot([73.5, 73.5], [35.0, 31.5], color=GREY, lw=1.4, zorder=1)
    ax.plot([73.5, 50.0], [31.5, 31.5], color=GREY, lw=1.4, zorder=1)
    arrow(ax, (50.0, 31.5), (50.0, 20.8))

    # -- EVALUATION ------------------------------------------------------
    lane(10, 25, "EVALUATION")
    box(ax, 50, 16.8, 80, 9.5,
        "Evaluation\n"
        "spatial-group split (1° cells) · accuracy + active-class macro-F1\n"
        "global and per-region · error analysis",
        fc=FC_BLUE, fs=9.2, bold=True)

    fig.suptitle("Crop classification pipeline — multimodal remote sensing",
                 fontsize=12.0, y=0.98)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.015, top=0.945)
    out = os.path.join(ROOT, "figures",
                       "pipeline_flowchart.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08,
                facecolor="white")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(out, ROOT)}")

def benchmark_design():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 10,
    })

    fig, ax = plt.subplots(figsize=(9, 6.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(8, 100)
    ax.axis("off")

    blue, green, rose = "#3B6EA5", "#2E7D4F", "#B4535B"
    grey = "#555555"
    fc_blue, fc_green, fc_rose = "#E3EDF7", "#E6F2EA", "#F8E7E8"
    fc_grey = "#F2F2F2"

    def rbox(cx, cy, w, h, fc, ec, lw=1.2):
        ax.add_patch(FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.35,rounding_size=0.8",
            fc=fc, ec=ec, lw=lw, zorder=2))

    def label(cx, cy, s, fs=10, bold=False, color="#1A1A1A",
              style="normal"):
        ax.text(cx, cy, s, ha="center", va="center", fontsize=fs,
                color=color, fontweight="bold" if bold else "normal",
                style=style, linespacing=1.35, zorder=3)

    def down(x, y1, y2):
        ax.annotate("", xy=(x, y2), xytext=(x, y1),
                    arrowprops=dict(arrowstyle="-|>", color=grey, lw=1.2,
                                    shrinkA=0, shrinkB=0,
                                    mutation_scale=12), zorder=1)

    # data source
    rbox(50, 90.5, 76, 7.5, fc_grey, grey)
    label(50, 92.9, "CropHarvest — full mapped set", fs=10.5, bold=True)
    label(50, 88.8, "37,004 samples · 4 classes\n"
          "Rice 2,729 · Corn 3,474 · Sugarcane 747 · Other 30,054", fs=9.2)
    down(50, 86.4, 84.0)

    # spatial groups
    rbox(50, 81.2, 34, 4.8, fc_grey, grey)
    label(50, 81.2, "181 spatial groups (~1° lat/lon cells)", fs=9.5)
    down(50, 78.45, 76.1)

    # split
    rbox(50, 71.5, 52, 8.5, fc_blue, blue)
    label(50, 74.0, "Spatial-group split (seed 42)", fs=10, bold=True)
    label(50, 69.8, "144 train · 18 val · 19 test cells\n"
          "27,636 · 6,334 · 3,034 rows (no cell shared)", fs=9.2)
    down(50, 66.9, 62.85)

    # feature engineering panel
    rbox(50, 52.5, 82, 20, fc_green, green)
    label(50, 59.6, "6 FE approaches (train-only fits)", fs=10.5, bold=True)
    chips = [
        ("baseline · 216", 27, 54.8), ("mdi9 · 108", 50, 54.8),
        ("variance9 · 108", 73, 54.8),
        ("indices · 264", 27, 49.4), ("sar · 248", 50, 49.4),
        ("collapse · 72", 73, 49.4),
    ]
    for text, cx, cy in chips:
        rbox(cx, cy, 21, 4.6, "white", green, lw=1.0)
        label(cx, cy, text, fs=9.3)
    label(50, 44.7, "+ SHAP cross-check on the SEA subset (ρ = 0.979)",
          fs=9.0, color=grey, style="italic")

    # FE -> model bus
    ax.plot([50, 50], [42.15, 39.8], color=grey, lw=1.2, zorder=1)
    ax.plot([30, 72], [39.8, 39.8], color=grey, lw=1.2, zorder=1)
    down(30, 39.8, 36.1)
    down(72, 39.8, 36.1)

    # models
    rbox(30, 31.5, 46, 8.5, fc_rose, rose)
    label(30, 34.2, "4 tree models per FE", fs=10, bold=True)
    label(30, 29.8, "RandomForest · ExtraTrees · XGBoost · LightGBM\n"
          "+ TemporalCNN1D (where a temporal axis exists)", fs=8.5)

    rbox(72, 31.5, 32, 8.5, fc_rose, rose)
    label(72, 34.2, "SpectralTemporalCNN2D", fs=10, bold=True)
    label(72, 29.8, "on the complete\n216-feature stack", fs=9.0)

    # models -> runs (merge bus)
    ax.plot([30, 30], [26.9, 25.7], color=grey, lw=1.2, zorder=1)
    ax.plot([72, 72], [26.9, 25.7], color=grey, lw=1.2, zorder=1)
    ax.plot([30, 72], [25.7, 25.7], color=grey, lw=1.2, zorder=1)
    down(50, 25.7, 24.6)

    # runs
    rbox(50, 21, 72, 6.5, fc_blue, blue)
    label(50, 22.9, "31 designed runs: 6 FE × 5 models (30) + 1 dedicated CNN2D",
          fs=9.8, bold=True)
    label(50, 19.8, "30 executed · every learned quantity fitted on TRAIN only",
          fs=9.2)
    down(50, 17.4, 15.85)

    # metrics
    rbox(50, 12.5, 72, 6, fc_blue, blue)
    label(50, 13.8, "Metrics: accuracy + active-class macro-F1, global and per region",
          fs=9.5)
    label(50, 11.2, "Best: SpectralTemporalCNN2D — 92.78% accuracy / 73.36% macro-F1",
          fs=9.2)

    ax.text(50, 98.3, "Full-dataset benchmark — experimental design "
            "(feature engineering × model suite)", ha="center", va="center",
            fontsize=12.5, color="#1A1A1A", zorder=3)

    out = os.path.join(ROOT, "figures",
                       "benchmark_design.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.15,
                facecolor="white")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(out, ROOT)}")



def cnn_architecture():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    ax.text(25, 96, "Temporal CNN 1D", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1a1a1a")
    ax.text(75, 96, "Spectral–temporal CNN 2D", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1a1a1a")

    boxes_1d = [
        ("Input\n[B, C, 12] · C = 18 baseline / 9 mdi9", FC_BLUE, BLUE),
        ("Conv1D 64 · k=5\n[B,64,12] → pool [B,64,6]", FC_GREEN, GREEN),
        ("Conv1D 128 · k=5\n[B,128,6] → pool [B,128,3]", FC_GREEN, GREEN),
        ("Conv1D 256 · k=5\n[B,256,3] → pool [B,256,1]", FC_GREEN, GREEN),
        ("Global average pooling\n[B,256]", FC_GREY, GREY),
        ("FC 128 → 4 classes\n[B,4]", FC_RED, RED),
    ]
    boxes_2d = [
        ("Input\n[B, 1, 18, 12] · C = 18 baseline", FC_BLUE, BLUE),
        ("Conv2D 64 · k=5×5\n[B,64,18,12] → pool [B,64,9,6]", FC_GREEN, GREEN),
        ("Conv2D 128 · k=5×5\n[B,128,9,6] → pool [B,128,4,3]", FC_GREEN, GREEN),
        ("Conv2D 256 · k=5×5\n[B,256,4,3]", FC_GREEN, GREEN),
        ("Global average pooling\n[B,256]", FC_GREY, GREY),
        ("FC 128 → 4 classes\n[B,4]", FC_RED, RED),
    ]
    ys = [88, 76, 64, 52, 40, 28]
    for text, fc, ec in boxes_1d:
        box(ax, 25, ys[boxes_1d.index((text, fc, ec))], 44, 7.2,
            text, fc=fc, ec=ec, fs=6.7)
    for text, fc, ec in boxes_2d:
        box(ax, 75, ys[boxes_2d.index((text, fc, ec))], 44, 7.2,
            text, fc=fc, ec=ec, fs=6.7)
    for i in range(5):
        arrow(ax, (25, ys[i] - 3.6), (25, ys[i + 1] + 3.6), lw=1.0)
        arrow(ax, (75, ys[i] - 3.6), (75, ys[i + 1] + 3.6), lw=1.0)

    ax.text(25, 19.0,
            "kernel 1×5: time only; all C channels are mixed",
            ha="center", va="center", fontsize=7.0, color="#555555",
            style="italic")
    ax.text(75, 19.0,
            "kernel 5×5: local channel × month neighbourhood",
            ha="center", va="center", fontsize=7.0, color="#555555",
            style="italic")
    ax.text(25, 15.2, "BatchNorm + ReLU + dropout 0.2 after each conv block",
            ha="center", va="center", fontsize=6.7, color="#555555")
    ax.text(75, 15.2, "BatchNorm + ReLU + dropout 0.2 after each conv block",
            ha="center", va="center", fontsize=6.7, color="#555555")

    fig.suptitle("CNN architectures: 1D temporal versus 2D spectral–temporal",
                 fontsize=10.8, y=0.985)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.93)
    out = os.path.join(ROOT, "figures",
                       "fig_cnn1d_vs_cnn2d.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12,
                facecolor="white")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(out, ROOT)}")

if __name__ == "__main__":
    pipeline_flowchart()
    cnn_architecture()
    benchmark_design()
