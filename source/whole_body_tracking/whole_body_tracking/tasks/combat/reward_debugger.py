from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

from whole_body_tracking.tasks.combat.mdp.rewards import complete_punch_reward


class RewardDebuggerBase(ABC):
    """Base class for reward debugging and visualization on a single motion rollout.

    Typical usage:
        debugger = Subclass(T, fps, motion_file_path)
        for frame_idx in range(T):
            reward, debug = my_reward(env, return_debug=True)
            debugger.record_step(frame_idx, reward, debug)
        debugger.finalize()
    """

    def __init__(self, num_frames: int, fps: float, motion_file: str | None, out_root: str = "reward_debug") -> None:
        self.num_frames = int(num_frames)
        self.fps = float(fps)
        self.motion_file = motion_file

        base_name = os.path.splitext(os.path.basename(motion_file))[0] if motion_file else "motion"
        self.out_dir = os.path.join(out_root, base_name)
        os.makedirs(self.out_dir, exist_ok=True)

        self.trace: Dict[str, Any] = self._create_trace()

    @abstractmethod
    def _create_trace(self) -> Dict[str, Any]:
        """Create and return the trace dictionary used to store per-frame values."""

    @abstractmethod
    def evaluate_step(self, env) -> tuple:
        """Compute reward and debug info for a single step."""

    @abstractmethod
    def record_step(self, frame_idx: int, reward, debug_info: Dict[str, Any]) -> None:
        """Record reward/debug info for a single frame into self.trace."""

    @abstractmethod
    def _plot_matplotlib(self) -> None:
        """Generate matplotlib figures and save them into self.out_dir."""

    @abstractmethod
    def _plot_plotly(self) -> None:
        """Generate plotly figures and save them into self.out_dir."""

    def finalize(self) -> None:
        """Finalize debugging: generate all plots."""
        self._plot_matplotlib()
        self._plot_plotly()


class CompletePunchRewardDebugger(RewardDebuggerBase):
    """Debugger for ``complete_punch_reward``.

    It records and visualizes:
    - radial velocities (torso-relative, world XY)
    - radial distances (wrist-to-torso XY) for context
    - start / complete events over time (per hand)
    """

    # Keep these in sync with defaults in `complete_punch_reward`.
    V_START_THRESH: float = 0.75
    MAX_STEPS: int = 50
    RETRACT_THRESH: float = 0.3

    def _create_trace(self) -> Dict[str, Any]:
        T = self.num_frames
        t = np.arange(T, dtype=float) / self.fps
        trace: Dict[str, Any] = {
            "t": t,
            "l_radial_vel": np.zeros(T, dtype=float),
            "r_radial_vel": np.zeros(T, dtype=float),
            "l_dist": np.zeros(T, dtype=float),
            "r_dist": np.zeros(T, dtype=float),
            "l_start": np.zeros(T, dtype=bool),
            "r_start": np.zeros(T, dtype=bool),
            "l_complete": np.zeros(T, dtype=bool),
            "r_complete": np.zeros(T, dtype=bool),
        }
        return trace

    def evaluate_step(self, env) -> tuple:
        """Call the underlying complete_punch_reward with debug info."""
        with torch.no_grad():
            reward, debug = complete_punch_reward(env, return_debug=True, v_start_thresh=self.V_START_THRESH,
                                                 max_steps=self.MAX_STEPS, retract_ratio=self.RETRACT_THRESH)
        return reward, debug

    def record_step(self, frame_idx: int, reward, debug_info: Dict[str, Any]) -> None:
        """Record the torso-relative quantities used by the reward logic."""
        if frame_idx < 0 or frame_idx >= self.num_frames:
            return

        # Only env 0 is used for visualization in this script.
        l_radial = float(debug_info["l_radial_vel"][0].detach().cpu().item())
        r_radial = float(debug_info["r_radial_vel"][0].detach().cpu().item())
        l_dist = float(debug_info["l_dist"][0].detach().cpu().item())
        r_dist = float(debug_info["r_dist"][0].detach().cpu().item())
        l_start = bool(debug_info["l_start"][0].detach().cpu().item())
        r_start = bool(debug_info["r_start"][0].detach().cpu().item())
        l_complete = bool(debug_info["l_complete"][0].detach().cpu().item())
        r_complete = bool(debug_info["r_complete"][0].detach().cpu().item())

        self.trace["l_radial_vel"][frame_idx] = l_radial
        self.trace["r_radial_vel"][frame_idx] = r_radial
        self.trace["l_dist"][frame_idx] = l_dist
        self.trace["r_dist"][frame_idx] = r_dist
        self.trace["l_start"][frame_idx] = l_start
        self.trace["r_start"][frame_idx] = r_start
        self.trace["l_complete"][frame_idx] = l_complete
        self.trace["r_complete"][frame_idx] = r_complete

    def _plot_matplotlib(self) -> None:
        def pair_events(start_mask: np.ndarray, complete_mask: np.ndarray) -> list[tuple[float, float, bool]]:
            """Pair start/complete events into grouped segments.

            Returns a list of (t_start, t_end, is_complete).
            If a start has no complete within MAX_STEPS, we close it as a timeout segment.
            """
            segments: list[tuple[float, float, bool]] = []
            active_start: int | None = None
            for idx in range(self.num_frames):
                if start_mask[idx] and active_start is None:
                    active_start = idx
                elif start_mask[idx] and active_start is not None and idx != active_start:
                    # restart while active: close previous as timeout at this idx
                    segments.append((t[active_start], t[idx], False))
                    active_start = idx

                if active_start is not None:
                    if complete_mask[idx] and idx >= active_start:
                        segments.append((t[active_start], t[idx], True))
                        active_start = None
                    elif idx - active_start >= self.MAX_STEPS:
                        end_idx = min(active_start + self.MAX_STEPS, self.num_frames - 1)
                        segments.append((t[active_start], t[end_idx], False))
                        active_start = None

            # close if still active at the end
            if active_start is not None:
                segments.append((t[active_start], t[-1], False))
            return segments

        t = self.trace["t"]
        l_radial = self.trace["l_radial_vel"]
        r_radial = self.trace["r_radial_vel"]
        l_dist = self.trace["l_dist"]
        r_dist = self.trace["r_dist"]

        # Separate left/right for easier inspection: 2 rows (vel/dist) x 2 cols (L/R)
        fig, axes = plt.subplots(2, 2, sharex=True, figsize=(14, 6))
        ax_l_vel, ax_r_vel = axes[0, 0], axes[0, 1]
        ax_l_dist, ax_r_dist = axes[1, 0], axes[1, 1]

        # Left column
        ax_l_vel.plot(t, l_radial, label="L radial v")
        ax_l_vel.axhline(0.0, color="k", linestyle=":", alpha=0.3)
        ax_l_vel.axhline(
            self.V_START_THRESH,
            color="m",
            linestyle="--",
            alpha=0.7,
            label=f"v_start_thresh = {self.V_START_THRESH}",
        )
        ax_l_vel.set_title("Left")
        ax_l_vel.set_ylabel("Radial vel (m/s)\n(torso-relative, world axes)")
        ax_l_vel.legend(loc="best")

        ax_l_dist.plot(t, l_dist, label="L dist")
        ax_l_dist.set_ylabel("Radial dist (m)\n(wrist-to-torso XY)")
        ax_l_dist.set_xlabel("Time (s)")
        ax_l_dist.legend(loc="best")

        # Right column
        ax_r_vel.plot(t, r_radial, label="R radial v")
        ax_r_vel.axhline(0.0, color="k", linestyle=":", alpha=0.3)
        ax_r_vel.axhline(
            self.V_START_THRESH,
            color="m",
            linestyle="--",
            alpha=0.7,
            label=f"v_start_thresh = {self.V_START_THRESH}",
        )
        ax_r_vel.set_title("Right")
        ax_r_vel.legend(loc="best")

        ax_r_dist.plot(t, r_dist, label="R dist")
        ax_r_dist.set_xlabel("Time (s)")
        ax_r_dist.legend(loc="best")

        # Grouped start/complete segments (per hand)
        l_segments = pair_events(self.trace["l_start"], self.trace["l_complete"])
        r_segments = pair_events(self.trace["r_start"], self.trace["r_complete"])

        for t0, t1, is_complete in l_segments:
            fill_color = "green" if is_complete else "orange"
            end_color = "red" if is_complete else "orange"
            end_style = ":" if is_complete else "-."
            ax_l_vel.axvspan(t0, t1, color=fill_color, alpha=0.12)
            ax_l_dist.axvspan(t0, t1, color=fill_color, alpha=0.12)
            ax_l_vel.axvline(t0, color="green", linestyle="--", alpha=0.5)
            ax_l_dist.axvline(t0, color="green", linestyle="--", alpha=0.5)
            ax_l_vel.axvline(t1, color=end_color, linestyle=end_style, alpha=0.6)
            ax_l_dist.axvline(t1, color=end_color, linestyle=end_style, alpha=0.6)

        for t0, t1, is_complete in r_segments:
            fill_color = "green" if is_complete else "orange"
            end_color = "red" if is_complete else "orange"
            end_style = ":" if is_complete else "-."
            ax_r_vel.axvspan(t0, t1, color=fill_color, alpha=0.12)
            ax_r_dist.axvspan(t0, t1, color=fill_color, alpha=0.12)
            ax_r_vel.axvline(t0, color="green", linestyle="--", alpha=0.5)
            ax_r_dist.axvline(t0, color="green", linestyle="--", alpha=0.5)
            ax_r_vel.axvline(t1, color=end_color, linestyle=end_style, alpha=0.6)
            ax_r_dist.axvline(t1, color=end_color, linestyle=end_style, alpha=0.6)

        plt.tight_layout()
        png_path = os.path.join(self.out_dir, "complete_punch_reward_plot.png")
        plt.savefig(png_path)

    def _plot_plotly(self) -> None:
        def pair_events(start_mask: np.ndarray, complete_mask: np.ndarray) -> list[tuple[float, float, bool]]:
            segments: list[tuple[float, float, bool]] = []
            active_start: int | None = None
            for idx in range(self.num_frames):
                if start_mask[idx] and active_start is None:
                    active_start = idx
                elif start_mask[idx] and active_start is not None and idx != active_start:
                    segments.append((t[active_start], t[idx], False))
                    active_start = idx

                if active_start is not None:
                    if complete_mask[idx] and idx >= active_start:
                        segments.append((t[active_start], t[idx], True))
                        active_start = None
                    elif idx - active_start >= self.MAX_STEPS:
                        end_idx = min(active_start + self.MAX_STEPS, self.num_frames - 1)
                        segments.append((t[active_start], t[end_idx], False))
                        active_start = None

            if active_start is not None:
                segments.append((t[active_start], t[-1], False))
            return segments

        t = self.trace["t"]
        l_radial = self.trace["l_radial_vel"]
        r_radial = self.trace["r_radial_vel"]
        l_dist = self.trace["l_dist"]
        r_dist = self.trace["r_dist"]

        # Plotly's make_subplots API differs across versions:
        # - most versions: shared_xaxes
        # - some forks/older code: shared_x
        try:
            fig_pl = make_subplots(
                rows=2,
                cols=2,
                shared_xaxes=True,
                subplot_titles=(
                    "Left: Radial velocity",
                    "Right: Radial velocity",
                    "Left: Radial distance",
                    "Right: Radial distance",
                ),
            )
        except TypeError:
            fig_pl = make_subplots(
                rows=2,
                cols=2,
                shared_x=True,
                subplot_titles=(
                    "Left: Radial velocity",
                    "Right: Radial velocity",
                    "Left: Radial distance",
                    "Right: Radial distance",
                ),
            )

        # Row 1: radial velocities (separate L/R)
        fig_pl.add_trace(go.Scatter(x=t, y=l_radial, name="L radial v"), row=1, col=1)
        fig_pl.add_trace(go.Scatter(x=t, y=r_radial, name="R radial v"), row=1, col=2)
        fig_pl.add_hline(y=0.0, line=dict(color="black", dash="dot"), row=1, col=1)
        fig_pl.add_hline(y=0.0, line=dict(color="black", dash="dot"), row=1, col=2)
        fig_pl.add_hline(y=self.V_START_THRESH, line=dict(color="magenta", dash="dash"), row=1, col=1)
        fig_pl.add_hline(y=self.V_START_THRESH, line=dict(color="magenta", dash="dash"), row=1, col=2)

        # Row 2: radial distances (separate L/R). No positional thresholds are
        # used in the current reward, so we only plot the distance curves.
        fig_pl.add_trace(go.Scatter(x=t, y=l_dist, name="L dist"), row=2, col=1)
        fig_pl.add_trace(go.Scatter(x=t, y=r_dist, name="R dist"), row=2, col=2)

        # Grouped segments as shaded rectangles per hand, shown on both rows in that column.
        l_segments = pair_events(self.trace["l_start"], self.trace["l_complete"])
        r_segments = pair_events(self.trace["r_start"], self.trace["r_complete"])

        for t0, t1, is_complete in l_segments:
            fill = "rgba(0, 200, 0, 0.12)" if is_complete else "rgba(255, 165, 0, 0.12)"
            line = "rgba(0, 200, 0, 0.35)" if is_complete else "rgba(255, 165, 0, 0.35)"
            fig_pl.add_vrect(x0=t0, x1=t1, fillcolor=fill, line_width=1, line_color=line, row=1, col=1)
            fig_pl.add_vrect(x0=t0, x1=t1, fillcolor=fill, line_width=1, line_color=line, row=2, col=1)

        for t0, t1, is_complete in r_segments:
            fill = "rgba(0, 200, 0, 0.12)" if is_complete else "rgba(255, 165, 0, 0.12)"
            line = "rgba(0, 200, 0, 0.35)" if is_complete else "rgba(255, 165, 0, 0.35)"
            fig_pl.add_vrect(x0=t0, x1=t1, fillcolor=fill, line_width=1, line_color=line, row=1, col=2)
            fig_pl.add_vrect(x0=t0, x1=t1, fillcolor=fill, line_width=1, line_color=line, row=2, col=2)

        fig_pl.update_xaxes(title_text="Time (s)", row=2, col=1)
        fig_pl.update_xaxes(title_text="Time (s)", row=2, col=2)
        fig_pl.update_yaxes(title_text="Radial vel (m/s)", row=1, col=1)
        fig_pl.update_yaxes(title_text="Radial vel (m/s)", row=1, col=2)
        fig_pl.update_yaxes(title_text="Radial dist (m)", row=2, col=1)
        fig_pl.update_yaxes(title_text="Radial dist (m)", row=2, col=2)

        html_path = os.path.join(self.out_dir, "complete_punch_reward_plot.html")
        fig_pl.write_html(html_path)
