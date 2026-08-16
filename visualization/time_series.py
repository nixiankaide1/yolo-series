"""
Nature-quality time-series charts for sports biomechanics analysis.

Design principles (Nature / high-impact journal standard):
  - Minimalist spines (left + bottom only)
  - Semantic color palette (blue-green-red-neutral)
  - Tight Y-limits to data range (not 0-100)
  - Direct labeling over legends where spatially stable
  - Editable SVG text (svg.fonttype='none')
  - No grid lines; sparse ticks guide the eye

Coordinate systems supported: raw, flip_y, hip_relative, floor_relative
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import io

# ── MANDATORY: editable SVG text + font stack ──
# Priority: Chinese fonts first (CJK glyphs), Arial for Latin/numbers
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.unicode_minus'] = False

# ── Nature-style rcParams ──
plt.rcParams['font.size'] = 8
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.linewidth'] = 0.6
plt.rcParams['legend.frameon'] = False
plt.rcParams['xtick.major.width'] = 0.6
plt.rcParams['ytick.major.width'] = 0.6

# ── Semantic color palette ──
PALETTE = {
    "blue":   "#0F4D92",
    "green":  "#43A047",
    "red":    "#C62828",
    "orange": "#EF6C00",
    "teal":   "#00897B",
    "violet": "#6A1B9A",
    "grey":   "#757575",
}

# Color assignments: paired left/right with distinct hues per joint
# Design: each joint pair has its own hue family, left=darker, right=lighter
JOINT_COLORS = {
    # Elbows: purple family
    "left_elbow":       "#6A1B9A",   # dark purple
    "right_elbow":      "#AB47BC",   # light purple
    # Shoulders: blue family
    "left_shoulder":    "#0D47A1",   # dark blue
    "right_shoulder":   "#42A5F5",   # light blue
    # Hips: green family
    "left_hip":         "#1B5E20",   # dark green
    "right_hip":        "#66BB6A",   # light green
    # Knees: orange family
    "left_knee":        "#E65100",   # dark orange
    "right_knee":       "#FFA726",   # light orange
    # Ankles: red family
    "left_ankle":       "#B71C1C",   # dark red
    "right_ankle":      "#EF5350",   # light red
    # Trunk/neck: neutral
    "trunk_inclination": "#37474F",  # blue-grey
    "neck_angle":       "#00897B",   # teal
}

# Coordinate system labels
COORD_LABELS = {
    "raw":            ("X (像素)", "Y (像素 ↓)"),
    "flip_y":         ("X (像素)", "Y (像素 ↑)"),
    "hip_relative":   ("X 相对髋部 (像素)", "Y 相对髋部 (像素)"),
    "floor_relative": ("X (像素)", "距地面高度 (像素)"),
}


def _time_axis(n_frames, fps):
    return np.arange(n_frames) / fps


# ═══════════════════════════════════════════════════════════════
# Angle time-series — Nature-quality line chart
# ═══════════════════════════════════════════════════════════════

def generate_angle_time_series(kinematics_data, fps, group="upper"):
    """
    Generate Nature-quality joint angle time-series chart.

    Args:
        kinematics_data: dict from compute_joint_angular_kinematics()
        fps: frames per second
        group: "upper" | "lower" | "trunk"

    Returns:
        matplotlib Figure
    """
    groups = {
        "upper": ["left_elbow", "right_elbow", "left_shoulder", "right_shoulder"],
        "lower": ["left_hip", "right_hip", "left_knee", "right_knee",
                  "left_ankle", "right_ankle"],
        "trunk": ["trunk_inclination", "neck_angle"],
    }
    titles_cn = {"upper": "上肢关节角度", "lower": "下肢关节角度", "trunk": "躯干与颈部角度"}

    joint_names = groups.get(group, [])
    if not joint_names:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "无数据", ha='center', va='center', transform=ax.transAxes)
        return fig

    # Compute shared time axis
    first_key = next((jn for jn in joint_names if jn in kinematics_data), None)
    if first_key is None:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "无有效数据", ha='center', va='center', transform=ax.transAxes)
        return fig

    n_frames = len(kinematics_data[first_key]["angles"])
    t = _time_axis(n_frames, fps)

    fig, ax = plt.subplots(figsize=(6.5, 3.2))

    # Plot each joint
    for jn in joint_names:
        if jn not in kinematics_data:
            continue
        data = kinematics_data[jn]
        angles = np.array([a if a is not None else np.nan for a in data["angles"]])
        label = data["cn_name"]
        color = JOINT_COLORS.get(jn, PALETTE["grey"])

        ax.plot(t, angles, color=color, linewidth=1.5, label=label, alpha=0.9,
                markevery=max(1, n_frames // 15), marker='o', markersize=3,
                markerfacecolor=color, markeredgewidth=0)

    # Tight Y limits to data range
    all_vals = []
    for jn in joint_names:
        if jn in kinematics_data:
            all_vals.extend(
                [a for a in kinematics_data[jn]["angles"] if a is not None]
            )
    if all_vals:
        y_min = np.percentile(all_vals, 2)
        y_max = np.percentile(all_vals, 98)
        margin = (y_max - y_min) * 0.1
        ax.set_ylim(max(0, y_min - margin), min(190, y_max + margin))

    ax.set_xlabel("时间 (s)", fontsize=8)
    ax.set_ylabel("角度 (°)", fontsize=8)
    ax.set_title(titles_cn.get(group, ""), fontsize=9, fontweight='bold', pad=6)

    # Compact legend
    if len(joint_names) <= 6:
        ax.legend(loc='upper right', fontsize=6.5, ncol=1,
                  handlelength=1.2, handletextpad=0.4)

    fig.tight_layout(pad=1.2)
    return fig


# ═══════════════════════════════════════════════════════════════
# COM trajectory — coordinate-aware scatter
# ═══════════════════════════════════════════════════════════════

def generate_com_trajectory(com_positions, coord_system="raw"):
    """
    Generate COM trajectory scatter plot with coordinate system awareness.

    Args:
        com_positions: list of (com_x, com_y) tuples or None
        coord_system: "raw" | "flip_y" | "hip_relative" | "floor_relative"

    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(4.5, 4))

    valid = [(c[0], c[1], i) for i, c in enumerate(com_positions) if c is not None]
    if not valid:
        ax.text(0.5, 0.5, "无COM数据", ha='center', va='center',
                transform=ax.transAxes, fontsize=9)
        return fig

    xs = np.array([v[0] for v in valid])
    ys = np.array([v[1] for v in valid])
    frame_nums = np.array([v[2] for v in valid])

    # Color by time progression (dark → light)
    norm = plt.Normalize(frame_nums.min(), frame_nums.max())
    colors = plt.cm.viridis(norm(frame_nums))

    sc = ax.scatter(xs, ys, c=frame_nums, cmap='viridis',
                    s=12, alpha=0.75, edgecolors='none')

    # Colorbar
    cbar = plt.colorbar(sc, ax=ax, shrink=0.82)
    cbar.set_label("帧编号", fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    # Axis labels from coordinate system
    x_label, y_label = COORD_LABELS.get(coord_system, COORD_LABELS["raw"])
    ax.set_xlabel(x_label, fontsize=8)
    ax.set_ylabel(y_label, fontsize=8)
    ax.set_title("质心轨迹", fontsize=9, fontweight='bold', pad=6)

    # DON'T invert Y — caller has already transformed coordinates
    # Y direction is now consistent with the chosen coordinate system

    ax.set_aspect('equal', adjustable='datalim')
    ax.tick_params(labelsize=6.5)

    fig.tight_layout(pad=1.2)
    return fig


# ═══════════════════════════════════════════════════════════════
# Multi-panel composite — all charts in one figure
# ═══════════════════════════════════════════════════════════════

def generate_biomechanics_composite(kinematics_data, com_positions, fps,
                                     coord_system="raw"):
    """
    Nature-style composite figure: 2×2 grid with angle charts + COM trajectory.

    Returns a single figure suitable for publication or Gradio display.
    """
    fig = plt.figure(figsize=(11, 7.5))

    # Upper-left: upper body angles
    ax1 = fig.add_subplot(2, 2, 1)
    _plot_angle_panel(ax1, kinematics_data, fps, "upper", panel_label="a")

    # Upper-right: lower body angles
    ax2 = fig.add_subplot(2, 2, 2)
    _plot_angle_panel(ax2, kinematics_data, fps, "lower", panel_label="b")

    # Lower-left: trunk + neck angles
    ax3 = fig.add_subplot(2, 2, 3)
    _plot_angle_panel(ax3, kinematics_data, fps, "trunk", panel_label="c")

    # Lower-right: COM trajectory
    ax4 = fig.add_subplot(2, 2, 4)
    _plot_com_panel(ax4, com_positions, coord_system, panel_label="d")

    fig.tight_layout(pad=2.0, h_pad=2.5, w_pad=2.5)
    return fig


def _plot_angle_panel(ax, kinematics_data, fps, group, panel_label=""):
    """Internal: draw one angle panel with Nature styling."""
    groups = {
        "upper": ["left_elbow", "right_elbow", "left_shoulder", "right_shoulder"],
        "lower": ["left_hip", "right_hip", "left_knee", "right_knee",
                  "left_ankle", "right_ankle"],
        "trunk": ["trunk_inclination", "neck_angle"],
    }
    titles_cn = {"upper": "上肢关节角度", "lower": "下肢关节角度", "trunk": "躯干与颈部"}

    joint_names = groups.get(group, [])
    first_key = next((jn for jn in joint_names if jn in kinematics_data), None)
    if first_key is None:
        ax.text(0.5, 0.5, "无数据", ha='center', va='center', transform=ax.transAxes)
        return

    n_frames = len(kinematics_data[first_key]["angles"])
    t = _time_axis(n_frames, fps)

    for jn in joint_names:
        if jn not in kinematics_data:
            continue
        data = kinematics_data[jn]
        angles = np.array([a if a is not None else np.nan for a in data["angles"]])
        color = JOINT_COLORS.get(jn, PALETTE["grey"])
        ax.plot(t, angles, color=color, linewidth=1.3, label=data["cn_name"], alpha=0.9,
                markevery=max(1, n_frames // 12), marker='o', markersize=2.5,
                markerfacecolor=color, markeredgewidth=0)

    # Tight Y
    all_vals = []
    for jn in joint_names:
        if jn in kinematics_data:
            all_vals.extend([a for a in kinematics_data[jn]["angles"] if a is not None])
    if all_vals:
        y_min = np.percentile(all_vals, 2)
        y_max = np.percentile(all_vals, 98)
        margin = (y_max - y_min) * 0.12
        ax.set_ylim(max(0, y_min - margin), min(190, y_max + margin))

    ax.set_xlabel("时间 (s)", fontsize=7)
    ax.set_ylabel("角度 (°)", fontsize=7)
    ax.set_title(titles_cn.get(group, ""), fontsize=8, fontweight='bold')
    ax.legend(loc='upper right', fontsize=5.5, handlelength=1.0, handletextpad=0.3)
    ax.tick_params(labelsize=6)

    # Panel label
    if panel_label:
        ax.text(-0.10, 1.05, panel_label, transform=ax.transAxes,
                fontsize=9, fontweight='bold', va='bottom')


def _plot_com_panel(ax, com_positions, coord_system, panel_label=""):
    """Internal: draw one COM trajectory panel."""
    valid = [(c[0], c[1], i) for i, c in enumerate(com_positions) if c is not None]
    if not valid:
        ax.text(0.5, 0.5, "无COM数据", ha='center', va='center',
                transform=ax.transAxes, fontsize=8)
        return

    xs = np.array([v[0] for v in valid])
    ys = np.array([v[1] for v in valid])
    frame_nums = np.array([v[2] for v in valid])

    sc = ax.scatter(xs, ys, c=frame_nums, cmap='viridis',
                    s=10, alpha=0.75, edgecolors='none')
    cbar = plt.colorbar(sc, ax=ax, shrink=0.85)
    cbar.set_label("帧编号", fontsize=6)
    cbar.ax.tick_params(labelsize=5.5)

    x_label, y_label = COORD_LABELS.get(coord_system, COORD_LABELS["raw"])
    ax.set_xlabel(x_label, fontsize=7)
    ax.set_ylabel(y_label, fontsize=7)
    ax.set_title("质心轨迹", fontsize=8, fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.tick_params(labelsize=6)

    if panel_label:
        ax.text(-0.10, 1.05, panel_label, transform=ax.transAxes,
                fontsize=9, fontweight='bold', va='bottom')


# ═══════════════════════════════════════════════════════════════
# Preexisting helpers — kept for backward compatibility
# ═══════════════════════════════════════════════════════════════

def fig_to_bytes(fig):
    """Convert matplotlib Figure to PNG bytes for Gradio."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    plt.close(fig)
    return buf.read()


def generate_statistics_table(angles_over_time, fps):
    """Generate statistics summary table for all joint angles."""
    if not angles_over_time:
        return []

    joint_names = list(angles_over_time[0]["joint_angles"].keys())
    rows = []
    for jn in joint_names:
        values = []
        for frame in angles_over_time:
            v = frame["joint_angles"][jn]["value"]
            if v is not None:
                values.append(v)

        cn_name = angles_over_time[0]["joint_angles"][jn]["cn_name"]
        if values:
            arr = np.array(values)
            rows.append({
                "关节名称": cn_name,
                "平均值 (°)": round(float(np.mean(arr)), 1),
                "最大值 (°)": round(float(np.max(arr)), 1),
                "最小值 (°)": round(float(np.min(arr)), 1),
                "活动范围 ROM (°)": round(float(np.max(arr) - np.min(arr)), 1),
                "标准差 (°)": round(float(np.std(arr)), 1),
                "有效帧数": len(values),
            })
        else:
            rows.append({
                "关节名称": cn_name,
                "平均值 (°)": "N/A",
                "最大值 (°)": "N/A",
                "最小值 (°)": "N/A",
                "活动范围 ROM (°)": "N/A",
                "标准差 (°)": "N/A",
                "有效帧数": 0,
            })

    return rows
