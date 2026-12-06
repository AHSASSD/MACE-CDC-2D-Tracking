"""Six-panel truth, AA graph and fitted membership comparison."""

from collections import Counter

import numpy as np

from two_stage_core import fit_2d_circle


STAGE = {"coarse": "①", "recovery": "②", "parameter": "③"}
MAGENTA = "#c2185b"
GREEN = "#158044"


def fit_arc(fit, xy):
    center = np.asarray(fit[:2])
    angles = np.sort(np.mod(np.arctan2(*(xy - center).T[::-1]), 2 * np.pi))
    gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
    split = int(np.argmax(gaps))
    start = angles[(split + 1) % len(angles)]
    phase = np.linspace(start, start + 2 * np.pi - gaps[split], 180)
    return center + fit[2] * np.column_stack((np.cos(phase), np.sin(phase)))


def draw(
    path,
    event,
    geo,
    drift,
    truth,
    stereo,
    cells,
    pairs,
    scores,
    stages,
    metrics,
    eligible,
    focus,
    low,
    found2d,
):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    xy = geo[:, :2]
    axial = np.flatnonzero(~stereo)
    target = np.flatnonzero((truth == focus) & ~stereo)
    extent = max(384.0, float(np.abs(xy[axial]).max(initial=0)) + 22.0)
    field = xy[target if len(target) else axial if len(axial) else np.arange(len(xy))]
    lo, hi = field.min(0), field.max(0)
    mid = (lo + hi) / 2
    half = max(float((hi - lo).max()) / 2 + 23, 38.0)
    sizes = Counter(map(int, truth[axial]))
    tids = sorted(t for t in sizes if t >= 0)
    colors = {
        t: plt.get_cmap("turbo")((i + 0.5) / len(tids)) for i, t in enumerate(tids)
    }
    found = [{c["owner"] for c in s if c["status"] == "matched"} for s in stages]
    missed = eligible - found[-1]
    a, b = pairs
    same = (truth[a] == truth[b]) & (truth[a] >= 0)
    aa = ~stereo[a] & ~stereo[b]
    edge_styles = [
        (same & (scores >= 0.70), "#14834a", "solid", "真边 ≥ 0.70"),
        (
            same & (scores >= 0.575) & (scores < 0.70),
            "#bc7800",
            "dashed",
            "真边 0.575–0.70",
        ),
        (~same & (scores >= 0.575), "#d82c2c", "solid", "过线假边"),
        (same & (scores < 0.575), "#666666", "dotted", "真边 < 0.575"),
    ]
    focus_edges = (
        (truth[a] == focus) & (truth[b] == focus)
        if focus is not None
        else np.zeros(len(a), bool)
    )
    edges_near = (
        ((truth[a] == focus) | (truth[b] == focus))
        if focus is not None
        else np.zeros(len(a), bool)
    )
    fig, axes = plt.subplots(2, 3, figsize=(18, 11.4))
    fig.subplots_adjust(
        left=0.045, right=0.982, top=0.865, bottom=0.12, wspace=0.25, hspace=0.28
    )
    fit_groups = []
    for n, t in enumerate(stages[-1], 1):
        idx = np.asarray(t["indices"], dtype=int)
        idx = idx[~stereo[idx]]
        fit = t.get("fit")
        if fit is None and len(idx) >= 3:
            fit = fit_2d_circle(*xy[idx].T, drift[idx])
        if fit is not None and (not np.all(np.isfinite(fit)) or fit[2] <= 0):
            fit = None
        rms = None
        if fit is not None:
            e = np.abs(np.linalg.norm(xy[idx] - fit[:2], axis=1) - fit[2]) - drift[idx]
            rms = float(np.sqrt(np.mean(e**2)))
        owner, count = Counter(map(int, truth[idx])).most_common(1)[0]
        fit_groups.append((n, t, idx, fit, rms, owner, count))

    for r, (truth_ax, graph_ax, reco_ax) in enumerate(axes):
        for ax in axes[r]:
            ax.set_aspect("equal")
            ax.set_axisbelow(True)
            ax.grid(alpha=0.22, linewidth=0.65)
            ax.scatter(*xy[axial].T, s=8, c="#b2bac5", alpha=0.38, linewidths=0)
            ax.tick_params(labelsize=9)
            ax.set(xlabel="x / mm", ylabel="y / mm")
            if r:
                ax.set(
                    xlim=(mid[0] - half, mid[0] + half),
                    ylim=(mid[1] - half, mid[1] + half),
                )
            else:
                ax.set(xlim=(-extent, extent), ylim=(-extent, extent))

        visible = [focus] if r and focus is not None else tids if not r else []
        for t in visible:
            nodes = np.flatnonzero((truth == t) & ~stereo)
            truth_ax.scatter(
                *xy[nodes].T,
                s=29 if r else 23,
                c=[colors[t]],
                marker="x",
                linewidths=1.3,
            )
            if not r:
                anchor = nodes[np.argmin(np.linalg.norm(xy[nodes], axis=1))]
                truth_ax.annotate(
                    f"T{t}",
                    xy[anchor],
                    xytext=(4, 2),
                    textcoords="offset points",
                    fontsize=6,
                    color=colors[t],
                )
        if r and len(target):
            order = target[
                np.argsort(np.linalg.norm(xy[target], axis=1), kind="stable")
            ]
            unique = list(dict.fromkeys(map(int, cells[order])))
            for j, c in enumerate(unique[:26]):
                hit = order[cells[order] == c]
                i = hit[0]
                truth_ax.annotate(
                    f"Cell{c}" + (f" ×{len(hit)}" if len(hit) > 1 else ""),
                    xy[i],
                    xytext=(4, 3 if j % 2 == 0 else -6),
                    textcoords="offset points",
                    fontsize=6,
                )
            truth_ax.text(
                0.02,
                0.02,
                f"{len(target)} 个直丝击中 / {len(unique)} 根丝",
                transform=truth_ax.transAxes,
                fontsize=8,
                bbox=dict(fc="white", ec="none", alpha=0.86),
            )

        for i, (valid, color, style, label) in enumerate(edge_styles):
            chosen = valid & aa & (edges_near if r else focus_edges if i == 3 else True)
            graph_ax.add_collection(
                LineCollection(
                    xy[pairs[:, chosen].T],
                    colors=color,
                    linestyles=style,
                    linewidths=0.76 if r else 0.46,
                    alpha=0.70 if r else 0.30,
                    zorder=2,
                )
            )
        graph_ax.scatter(
            *xy[target if r else axial].T,
            s=14 if r else 11,
            c="#20252b",
            linewidths=0,
            zorder=3,
        )
        graph_ax.legend(
            handles=[
                Line2D([0], [0], color=c, ls=l, label=n, lw=1.1)
                for _, c, l, n in edge_styles
            ],
            fontsize=7,
            loc="upper right",
            framealpha=0.91,
        )

        used = set()
        focused = []
        for n, g, idx, fit, rms, owner, count in fit_groups:
            used.update(map(int, idx))
            touches = np.any(truth[idx] == focus) if focus is not None else False
            if r and not touches:
                continue
            status = g["status"]
            stage = STAGE[g["source"]]
            color = (
                colors[g["owner"]]
                if status == "matched"
                else "#d52c2c" if status == "fake" else "#9539b0"
            )
            style = {"matched": "-", "fake": "--", "clone": ":"}[status]
            if fit is not None:
                curve = fit_arc(fit, xy[idx])
                reco_ax.plot(
                    *curve.T,
                    ls=style,
                    color=color,
                    lw=(2.1 if r else 1.55) if stage != "①" else 1.05,
                    zorder=3,
                )
            reco_ax.scatter(
                *xy[idx].T,
                s=25 if r else 19,
                c=[color],
                marker={"matched": "o", "fake": "s", "clone": "D"}[status],
                zorder=4,
            )
            if stage != "①":
                reco_ax.scatter(
                    *xy[idx].T,
                    s=51 if r else 36,
                    facecolors="none",
                    edgecolors="#0b5aa0" if stage == "②" else "#136d45",
                    lw=0.9,
                    zorder=5,
                )
            anchor = idx[np.argmin(np.linalg.norm(xy[idx], axis=1))]
            reco_ax.annotate(
                f"{stage} C{n}/T{owner}" if owner >= 0 else f"{stage} C{n}",
                xy[anchor],
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7 if r else 6,
                color=color,
                zorder=6,
            )
            if r:
                complete = count / max(1, sizes[owner])
                measurement = f" · RMS {rms:.2f} mm" if rms is not None else ""
                title = {"matched": "匹配", "fake": "假轨", "clone": "克隆"}[status]
                focused.append(
                    Line2D(
                        [0],
                        [0],
                        color=color,
                        ls=style,
                        label=f"{stage} C{n} {title} · 纯度 {count/len(idx):.2f} · 完整度 {complete:.2f}{measurement}",
                    )
                )
        unused = sorted(set(map(int, target if r else axial)) - used)
        if unused:
            reco_ax.scatter(
                *xy[unused].T, s=26, c="#101318", marker="x", linewidths=1.15, zorder=5
            )
        if r and focused:
            reco_ax.legend(
                handles=focused[:6], fontsize=6.5, loc="upper right", framealpha=0.91
            )
        if not r:
            reco_ax.legend(
                handles=[
                    Line2D([0], [0], color=c, ls=ls, label=n, marker=m, markersize=4)
                    for c, ls, m, n in (
                        (GREEN, "-", "o", "匹配（与真值同色）"),
                        ("#d52c2c", "--", "s", "假轨"),
                        ("#9539b0", ":", "D", "克隆"),
                        ("#101318", "", "x", "未分配直丝"),
                    )
                ],
                loc="upper right",
                fontsize=7,
                framealpha=0.91,
            )
        for ax in axes[r]:
            marked = (
                ([focus] if focus is not None else [])
                if r
                else sorted(missed | ({focus} if focus is not None else set()))
            )
            for j, t in enumerate(marked):
                idx = np.flatnonzero((truth == t) & ~stereo)
                if not len(idx):
                    continue
                color = MAGENTA if t in missed else GREEN
                ax.scatter(
                    *xy[idx].T,
                    s=66 if t == focus else 38,
                    facecolors="none",
                    edgecolors=color,
                    lw=1.3 if t == focus else 0.9,
                    zorder=7,
                )
                if not r and (t == focus or ax is truth_ax or ax is reco_ax) and j < 8:
                    anchor = xy[idx].mean(0)
                    label = f"漏轨 T{t}" if t in missed else f"重点 T{t}"
                    ax.annotate(
                        label,
                        anchor,
                        xytext=(9, 10 + 11 * (j % 3)),
                        textcoords="offset points",
                        fontsize=7,
                        color=color,
                        bbox=dict(
                            fc="white", ec=color, alpha=0.90, boxstyle="round,pad=.16"
                        ),
                        arrowprops=dict(arrowstyle="->", color=color, lw=0.75),
                        zorder=8,
                    )

    stage_name = ("① 粗三维", "② 已有补轨", "③ 参数双头补轨")
    titles = (
        "真值分组 · 直丝中心",
        "模型 AA 连边 · 双向概率平均值",
        "重建分组与诊断拟合圆弧",
    )
    for j, title in enumerate(titles):
        axes[0, j].set_title(title, fontsize=12, pad=8)
        axes[1, j].set_title(
            f"{title} · 局部 T{focus}" if focus is not None else f"{title} · 局部",
            fontsize=10.5,
            pad=7,
        )
    step = next((stage_name[i] for i, x in enumerate(found) if focus in x), None)
    state = f"{step}找回" if step else "最终仍漏轨"
    if not step and focus in found2d:
        state = "二维已匹配，粗三维仍漏轨"
    fig.text(
        0.046,
        0.958,
        f'EvtID {event:05d}  |  T{focus if focus is not None else "—"}  |  '
        + ("低分断连  |  " if focus in low else "")
        + state,
        fontsize=19,
        weight="bold",
        color="#182a43",
    )
    for j, m in enumerate(metrics):
        fig.text(
            0.046 + j * 0.318,
            0.915,
            f"{stage_name[j]}：匹配 {m['matched_tracks']}/{m['truth_tracks']}  ·  假 {m['fake_candidates']}  ·  克隆 {m['clone_candidates']}",
            fontsize=10.4,
            color="#374b66",
        )
    final_miss = "、".join(f"T{t}" for t in sorted(missed)) or "无"
    fig.text(
        0.046,
        0.067,
        f"最终漏轨（紫红圈） {final_miss}    |    右列编号标候选首次入选的阶段：① 基础，② 已有补轨，③ 参数双头网络。",
        fontsize=9.5,
        color="#7f204c",
    )
    fig.text(
        0.046,
        0.042,
        "坐标为直丝中心，真值与边类型标色用于离线诊断。右列圆弧用于显示归属，三维匹配口径包含已确认斜丝。",
        fontsize=9,
        color="#45566b",
    )
    temporary = path.with_suffix(".tmp")
    fig.savefig(temporary, format="png", dpi=148)
    plt.close(fig)
    temporary.replace(path)
