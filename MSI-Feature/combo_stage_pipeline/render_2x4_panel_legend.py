#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


DEFAULT_OUTPUT = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/panel_2x4_legend.svg"
)
COMBO_TOKENS = ("278", "267", "249")


def _combo_label(combo_token: str) -> str:
    return "[" + ",".join(combo_token) + "]"


def render_legend(out_path: Path) -> Path:
    fig = plt.figure(figsize=(22, 9), dpi=180, constrained_layout=True)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 4)

    ax = fig.add_subplot(gs[:, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        Rectangle(
            (0.10, 0.22),
            0.80,
            0.52,
            fill=False,
            edgecolor="#475569",
            linewidth=2.0,
        )
    )
    ax.text(
        0.5,
        0.82,
        "Origin image",
        ha="center",
        va="center",
        fontsize=22,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.5,
        0.10,
        "3-channel input",
        ha="center",
        va="center",
        fontsize=19,
        fontweight="bold",
        color="#0f172a",
        wrap=True,
    )

    for col, combo_token in enumerate(COMBO_TOKENS, start=1):
        combo_label = _combo_label(combo_token)
        ax = fig.add_subplot(gs[0, col])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(
            Rectangle(
                (0.10, 0.22),
                0.80,
                0.52,
                fill=False,
                edgecolor="#475569",
                linewidth=2.0,
            )
        )
        ax.text(
            0.5,
            0.82,
            f"Stage1 | combo {combo_label}",
            ha="center",
            va="center",
            fontsize=22,
            fontweight="bold",
            color="#0f172a",
        )
        ax.text(
            0.5,
            0.10,
            "Stage1 selected patches",
            ha="center",
            va="center",
            fontsize=19,
            fontweight="bold",
            color="#0f172a",
            wrap=True,
        )

        ax = fig.add_subplot(gs[1, col])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(
            Rectangle(
                (0.10, 0.22),
                0.80,
                0.52,
                fill=False,
                edgecolor="#475569",
                linewidth=2.0,
            )
        )
        ax.text(
            0.5,
            0.82,
            f"Stage2 | combo {combo_label}",
            ha="center",
            va="center",
            fontsize=22,
            fontweight="bold",
            color="#0f172a",
        )
        ax.text(
            0.5,
            0.10,
            "Stage2 clustered patches",
            ha="center",
            va="center",
            fontsize=19,
            fontweight="bold",
            color="#0f172a",
            wrap=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render an empty 2x4 panel legend for the combo-stage visualization.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    out_path = render_legend(args.output)
    print(f"Saved legend to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
