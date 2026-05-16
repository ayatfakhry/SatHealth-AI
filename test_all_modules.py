"""
visualization.py
================
Dashboard and plot generation for SatHealth AI.

Produces:
  1. Telemetry overview dashboard   (telemetry_dashboard.png)
  2. Anomaly detection overlay      (anomaly_detection.png)
  3. Failure prediction timeline    (failure_prediction.png)
  4. Subsystem health score trends  (health_scores.png)
  5. Confusion matrix               (confusion_matrix.png)
  6. Feature importance bar chart   (feature_importance.png)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker
from typing import Dict, List, Optional
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger("Visualization")

# ──────────────────────────────────────────────
# Global style
# ──────────────────────────────────────────────

PALETTE = {
    "bg":        "#0d1117",
    "panel":     "#161b22",
    "border":    "#30363d",
    "text":      "#e6edf3",
    "text_dim":  "#8b949e",
    "green":     "#3fb950",
    "yellow":    "#d29922",
    "orange":    "#f0883e",
    "red":       "#f85149",
    "blue":      "#58a6ff",
    "purple":    "#bc8cff",
    "cyan":      "#39d353",
    "accent":    "#1f6feb",
}

SUBSYSTEM_COLORS = {
    "power":         "#58a6ff",
    "thermal":       "#f0883e",
    "adcs":          "#3fb950",
    "communication": "#bc8cff",
    "payload":       "#39d353",
    "propulsion":    "#ffa657",
}

LEVEL_COLORS = {
    "CRITICAL": "#f85149",
    "WARNING":  "#f0883e",
    "CAUTION":  "#d29922",
    "INFO":     "#3fb950",
    "Normal":   "#3fb950",
    "Degraded": "#d29922",
    "Critical": "#f85149",
}


def _apply_dark_style(fig, axes_list):
    """Apply dark theme styling to figure and axes."""
    fig.patch.set_facecolor(PALETTE["bg"])
    for ax in axes_list:
        ax.set_facecolor(PALETTE["panel"])
        ax.tick_params(colors=PALETTE["text_dim"], labelsize=8)
        ax.xaxis.label.set_color(PALETTE["text_dim"])
        ax.yaxis.label.set_color(PALETTE["text_dim"])
        ax.title.set_color(PALETTE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE["border"])
        ax.grid(True, color=PALETTE["border"], linewidth=0.5, alpha=0.6, linestyle="--")


def _savefig(fig, path: str):
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"], edgecolor="none")
    plt.close(fig)
    logger.info(f"Saved → {path}")


# ──────────────────────────────────────────────
# 1. Telemetry Dashboard
# ──────────────────────────────────────────────

def plot_telemetry_dashboard(
    df: pd.DataFrame,
    output_path: str = "results/telemetry_dashboard.png",
    max_points: int = 1000,
):
    """
    Multi-panel telemetry overview: one row per subsystem, up to 3 channels each.
    """
    subsystems = ["power", "thermal", "adcs", "communication", "payload", "propulsion"]
    n_sys = len(subsystems)

    # Downsample for performance
    step = max(1, len(df) // max_points)
    df_plot = df.iloc[::step].copy()
    x = np.arange(len(df_plot))

    fig = plt.figure(figsize=(20, 18))
    fig.suptitle(
        "🛰️  SatHealth AI — Telemetry Dashboard",
        fontsize=16, fontweight="bold", color=PALETTE["text"], y=0.98,
    )

    gs = gridspec.GridSpec(n_sys, 3, figure=fig, hspace=0.55, wspace=0.35)
    all_axes = []

    for row, sys in enumerate(subsystems):
        sys_cols = [c for c in df_plot.columns if c.startswith(f"{sys}__")
                    and not any(s in c for s in ["roll_", "lag", "roc", "zscore"])][:3]
        color = SUBSYSTEM_COLORS.get(sys, PALETTE["blue"])

        for col_idx, col in enumerate(sys_cols[:3]):
            ax = fig.add_subplot(gs[row, col_idx])
            all_axes.append(ax)
            channel_name = col.replace(f"{sys}__", "").replace("_", " ").title()

            ax.plot(x, df_plot[col].values, color=color, linewidth=0.8, alpha=0.9)

            # Highlight anomaly regions
            if "label" in df_plot.columns:
                labels = df_plot["label"].values
                for i in range(len(x) - 1):
                    if labels[i] >= 1:
                        ax.axvspan(x[i], x[i + 1],
                                   alpha=0.15,
                                   color=LEVEL_COLORS["CRITICAL"] if labels[i] == 2
                                   else LEVEL_COLORS["CAUTION"],
                                   linewidth=0)

            ax.set_title(f"{sys.capitalize()} · {channel_name}", fontsize=8, pad=4)
            ax.set_xlabel("Sample", fontsize=7)
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
            ax.tick_params(labelsize=7)

        # Fill empty panels
        for col_idx in range(len(sys_cols), 3):
            ax = fig.add_subplot(gs[row, col_idx])
            ax.set_visible(False)

    _apply_dark_style(fig, all_axes)

    legend_elements = [
        Patch(facecolor=LEVEL_COLORS["CAUTION"], alpha=0.4, label="Degraded"),
        Patch(facecolor=LEVEL_COLORS["CRITICAL"], alpha=0.4, label="Critical"),
    ]
    fig.legend(handles=legend_elements, loc="upper right",
               facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
               labelcolor=PALETTE["text"], fontsize=9, bbox_to_anchor=(0.98, 0.97))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    _savefig(fig, output_path)


# ──────────────────────────────────────────────
# 2. Anomaly Detection
# ──────────────────────────────────────────────

def plot_anomaly_detection(
    timestamps: pd.Series,
    anomaly_scores: np.ndarray,
    y_true: np.ndarray,
    binary_flags: np.ndarray,
    threshold: float = 0.5,
    output_path: str = "results/anomaly_detection.png",
    max_points: int = 1000,
):
    step = max(1, len(timestamps) // max_points)
    ts   = np.arange(len(timestamps))[::step]
    asc  = anomaly_scores[::step]
    yt   = y_true[::step]
    bf   = binary_flags[::step]

    fig, axes = plt.subplots(3, 1, figsize=(18, 10), sharex=True)
    fig.suptitle("🔍  Anomaly Detection Results",
                 fontsize=14, fontweight="bold", color=PALETTE["text"])

    # Panel 1: Anomaly score
    ax = axes[0]
    ax.fill_between(ts, asc, alpha=0.3, color=PALETTE["blue"])
    ax.plot(ts, asc, color=PALETTE["blue"], linewidth=0.8, label="Anomaly Score")
    ax.axhline(threshold, color=PALETTE["red"], linewidth=1.2, linestyle="--", label=f"Threshold ({threshold})")
    ax.fill_between(ts, asc, threshold, where=(asc > threshold), alpha=0.3, color=PALETTE["red"], label="Detected")
    ax.set_ylabel("Score", color=PALETTE["text_dim"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Combined Anomaly Score (IF + Z-Score)", fontsize=10)
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    # Panel 2: Ground truth vs predicted
    ax = axes[1]
    ax.fill_between(ts, yt, alpha=0.4, color=PALETTE["green"], label="Ground Truth Fault")
    ax.fill_between(ts, bf, alpha=0.4, color=PALETTE["red"], label="Predicted Anomaly")
    ax.set_ylabel("Flag", color=PALETTE["text_dim"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Normal", "Anomaly"], fontsize=8)
    ax.set_title("Ground Truth vs Predicted Anomaly", fontsize=10)
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    # Panel 3: TP / FP / FN shading
    ax = axes[2]
    yt_bin = (yt >= 1).astype(int)
    tp = (bf == 1) & (yt_bin == 1)
    fp = (bf == 1) & (yt_bin == 0)
    fn = (bf == 0) & (yt_bin == 1)

    for arr, color, label in [
        (tp, PALETTE["green"], "True Positive"),
        (fp, PALETTE["red"],   "False Positive"),
        (fn, PALETTE["yellow"], "False Negative"),
    ]:
        ax.fill_between(ts, arr.astype(float), alpha=0.6, color=color, label=label)

    ax.set_ylabel("Event", color=PALETTE["text_dim"])
    ax.set_xlabel("Sample Index", color=PALETTE["text_dim"])
    ax.set_yticks([0, 1])
    ax.set_title("Detection Outcome Breakdown", fontsize=10)
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    _apply_dark_style(fig, axes)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    _savefig(fig, output_path)


# ──────────────────────────────────────────────
# 3. Failure Prediction Timeline
# ──────────────────────────────────────────────

def plot_failure_prediction(
    timestamps: pd.Series,
    failure_probs: np.ndarray,
    y_true: np.ndarray,
    pred_labels: np.ndarray,
    output_path: str = "results/failure_prediction.png",
    max_points: int = 1000,
):
    step = max(1, len(timestamps) // max_points)
    ts   = np.arange(len(timestamps))[::step]
    fp   = failure_probs[::step]
    yt   = y_true[::step]
    pl   = pred_labels[::step]

    fig, axes = plt.subplots(2, 1, figsize=(18, 8), sharex=True)
    fig.suptitle("⚡  Failure Prediction Timeline",
                 fontsize=14, fontweight="bold", color=PALETTE["text"])

    # Panel 1: Failure probability
    ax = axes[0]
    ax.fill_between(ts, fp, alpha=0.2, color=PALETTE["orange"])
    ax.plot(ts, fp, color=PALETTE["orange"], linewidth=1.0, label="Failure Probability")
    ax.axhline(0.25, color=PALETTE["yellow"], linewidth=1.0, linestyle=":", label="Caution (0.25)")
    ax.axhline(0.45, color=PALETTE["orange"], linewidth=1.0, linestyle="--", label="Warning (0.45)")
    ax.axhline(0.70, color=PALETTE["red"],    linewidth=1.0, linestyle="-", label="Critical (0.70)")
    ax.set_ylabel("P(Failure)", color=PALETTE["text_dim"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Failure Probability (P(Degraded) + P(Critical))", fontsize=10)
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8, loc="upper left")

    # Panel 2: Predicted state vs true
    ax = axes[1]
    state_map  = {0: 0.0, 1: 0.5, 2: 1.0}
    pred_plot  = np.vectorize(state_map.get)(pl, 0.0)
    true_plot  = np.vectorize(lambda v: state_map.get(v, state_map.get(2, 1.0)))(yt)

    cmap_pred = LinearSegmentedColormap.from_list("pred", ["#3fb950", "#d29922", "#f85149"])
    for i in range(len(ts) - 1):
        ax.fill_between(ts[i:i + 2], [pred_plot[i]] * 2, alpha=0.7,
                        color=cmap_pred(pred_plot[i]))

    ax.step(ts, true_plot, where="post", color=PALETTE["text_dim"],
            linewidth=1.5, linestyle="--", label="True State", alpha=0.8)
    ax.set_ylabel("State", color=PALETTE["text_dim"])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["Normal", "Degraded", "Critical"], fontsize=8)
    ax.set_xlabel("Sample Index", color=PALETTE["text_dim"])
    ax.set_title("Predicted State vs Ground Truth", fontsize=10)

    legend_elements = [
        Patch(facecolor="#3fb950", label="Normal"),
        Patch(facecolor="#d29922", label="Degraded"),
        Patch(facecolor="#f85149", label="Critical"),
        Line2D([0], [0], color=PALETTE["text_dim"], linestyle="--", label="True State"),
    ]
    ax.legend(handles=legend_elements, facecolor=PALETTE["panel"],
              edgecolor=PALETTE["border"], labelcolor=PALETTE["text"],
              fontsize=8, loc="upper left")

    _apply_dark_style(fig, axes)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    _savefig(fig, output_path)


# ──────────────────────────────────────────────
# 4. Health Score Trends
# ──────────────────────────────────────────────

def plot_health_scores(
    health_df: pd.DataFrame,
    output_path: str = "results/health_scores.png",
    max_points: int = 1000,
):
    subsystems = ["power", "thermal", "adcs", "communication", "payload", "propulsion"]
    step = max(1, len(health_df) // max_points)
    df   = health_df.iloc[::step].copy()
    x    = np.arange(len(df))

    fig = plt.figure(figsize=(20, 14))
    fig.suptitle("💚  Subsystem Health Score Trends",
                 fontsize=14, fontweight="bold", color=PALETTE["text"])

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.3)
    axes_list = []

    for i, sys in enumerate(subsystems):
        row, col = divmod(i, 2)
        ax = fig.add_subplot(gs[row, col])
        axes_list.append(ax)
        col_name = f"health_{sys}"
        if col_name not in df.columns:
            continue

        scores = df[col_name].values
        color  = SUBSYSTEM_COLORS.get(sys, PALETTE["blue"])

        # Colour-coded fill
        ax.fill_between(x, scores, alpha=0.15, color=color)
        ax.plot(x, scores, color=color, linewidth=1.2, label=sys.capitalize())

        # Threshold bands
        for thr, clr, lbl in [
            (90, PALETTE["green"],  "Excellent"),
            (75, PALETTE["cyan"],   "Good"),
            (60, PALETTE["yellow"], "Caution"),
            (40, PALETTE["orange"], "Warning"),
        ]:
            ax.axhline(thr, color=clr, linewidth=0.7, linestyle=":", alpha=0.7)

        # Background zones
        ax.axhspan(0,  40,  alpha=0.05, color=PALETTE["red"])
        ax.axhspan(40, 60,  alpha=0.05, color=PALETTE["orange"])
        ax.axhspan(60, 75,  alpha=0.05, color=PALETTE["yellow"])
        ax.axhspan(75, 100, alpha=0.05, color=PALETTE["green"])

        ax.set_ylim(0, 105)
        ax.set_ylabel("Score", fontsize=8)
        ax.set_title(f"{sys.capitalize()} Health", fontsize=10)
        ax.tick_params(labelsize=7)

    _apply_dark_style(fig, axes_list)

    # Overall health as footer line
    if "health_overall" in df.columns:
        fig.text(
            0.5, 0.02,
            f"Overall Spacecraft Health (latest): {df['health_overall'].iloc[-1]:.1f}/100",
            ha="center", fontsize=11, color=PALETTE["text"],
            fontweight="bold",
        )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    _savefig(fig, output_path)


# ──────────────────────────────────────────────
# 5. Confusion Matrix
# ──────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: str = "results/confusion_matrix.png",
):
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])

    cmap = LinearSegmentedColormap.from_list(
        "sathealth", [PALETTE["panel"], PALETTE["accent"]]
    )
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color=PALETTE["text_dim"])
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=PALETTE["text_dim"])

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, fontsize=10, color=PALETTE["text"])
    ax.set_yticklabels(class_names, fontsize=10, color=PALETTE["text"])

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}",
                    ha="center", va="center", fontsize=13, fontweight="bold",
                    color=PALETTE["bg"] if cm[i, j] > thresh else PALETTE["text"])

    ax.set_ylabel("True Label", color=PALETTE["text_dim"], fontsize=11)
    ax.set_xlabel("Predicted Label", color=PALETTE["text_dim"], fontsize=11)
    ax.set_title("Failure Prediction — Confusion Matrix",
                 fontsize=12, color=PALETTE["text"], pad=12)

    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["border"])

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    _savefig(fig, output_path)


# ──────────────────────────────────────────────
# 6. Feature Importance
# ──────────────────────────────────────────────

def plot_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    top_n: int = 20,
    output_path: str = "results/feature_importance.png",
):
    idx   = np.argsort(importances)[-top_n:]
    names = [feature_names[i] for i in idx]
    vals  = importances[idx]

    # Colour by subsystem
    bar_colors = []
    for name in names:
        matched = False
        for sys, color in SUBSYSTEM_COLORS.items():
            if name.startswith(sys):
                bar_colors.append(color)
                matched = True
                break
        if not matched:
            bar_colors.append(PALETTE["blue"])

    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(range(top_n), vals, color=bar_colors, edgecolor=PALETTE["border"], height=0.7)

    ax.set_yticks(range(top_n))
    ax.set_yticklabels(
        [n.replace("__", " · ").replace("_", " ") for n in names],
        fontsize=8,
    )
    ax.set_xlabel("Feature Importance (MDI)", fontsize=10)
    ax.set_title(f"Top {top_n} Most Important Features — Random Forest",
                 fontsize=12, fontweight="bold")

    # Add value labels
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="left",
                fontsize=7, color=PALETTE["text_dim"])

    # Legend for subsystems
    legend_elements = [
        Patch(facecolor=SUBSYSTEM_COLORS[s], label=s.capitalize())
        for s in SUBSYSTEM_COLORS
    ]
    ax.legend(handles=legend_elements,
              facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8, loc="lower right")

    _apply_dark_style(fig, [ax])
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    _savefig(fig, output_path)


# ──────────────────────────────────────────────
# 7. Overall Score Timeline
# ──────────────────────────────────────────────

def plot_overall_health_timeline(
    health_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    output_path: str = "results/overall_health_timeline.png",
    max_points: int = 1000,
):
    step = max(1, len(health_df) // max_points)
    df   = health_df.iloc[::step].copy()
    x    = np.arange(len(df))

    if "health_overall" not in df.columns:
        logger.warning("No health_overall column found.")
        return

    scores = df["health_overall"].values

    fig, ax = plt.subplots(figsize=(18, 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])
    fig.suptitle("🛰️  Overall Spacecraft Health Timeline",
                 fontsize=14, fontweight="bold", color=PALETTE["text"])

    # Gradient fill zones
    ax.axhspan(0,  40,  alpha=0.07, color=PALETTE["red"])
    ax.axhspan(40, 60,  alpha=0.07, color=PALETTE["orange"])
    ax.axhspan(60, 75,  alpha=0.07, color=PALETTE["yellow"])
    ax.axhspan(75, 100, alpha=0.07, color=PALETTE["green"])

    ax.fill_between(x, scores, alpha=0.25, color=PALETTE["blue"])
    ax.plot(x, scores, color=PALETTE["blue"], linewidth=1.2)

    # Threshold lines
    for thr, clr, lbl in [
        (40, PALETTE["red"],    "Critical"),
        (60, PALETTE["orange"], "Warning"),
        (75, PALETTE["yellow"], "Caution"),
        (90, PALETTE["green"],  "Excellent"),
    ]:
        ax.axhline(thr, color=clr, linewidth=0.9, linestyle="--", alpha=0.8, label=f"{lbl} ({thr})")

    # Alert markers
    if not alerts_df.empty and "sample_idx" in alerts_df.columns:
        for _, row in alerts_df[alerts_df["level"] == "CRITICAL"].iterrows():
            idx_scaled = row["sample_idx"] // step
            if 0 <= idx_scaled < len(x):
                ax.axvline(x[idx_scaled], color=PALETTE["red"], linewidth=0.6, alpha=0.5)

    ax.set_ylim(0, 105)
    ax.set_xlabel("Sample Index", color=PALETTE["text_dim"])
    ax.set_ylabel("Health Score (0–100)", color=PALETTE["text_dim"])
    ax.tick_params(colors=PALETTE["text_dim"])
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["border"])
    ax.grid(True, color=PALETTE["border"], linewidth=0.5, alpha=0.5, linestyle="--")
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    _savefig(fig, output_path)
