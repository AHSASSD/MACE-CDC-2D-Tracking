"""Render the exact three frozen comparison stages for a random event sample."""

import argparse
import csv
import html
import json
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

from train_weak_bridge_seed_selector import choose, posterior
from validate_stereo_community_rescue import (
    RUNS,
    JointEventDataset,
    JointInteractionNetwork,
    base,
    matched_ids,
    protected,
    save_json,
    score,
    sha,
)


TITLES = ("① 二维寻迹＋粗三维确认", "② 加入已有补轨", "③ 再加参数空间双头网络")
KEYS = ("coarse", "recovery", "parameter")
COUNTS = (
    "truth_tracks",
    "matched_tracks",
    "fake_candidates",
    "clone_candidates",
    "output_candidates",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def initialize():
    base.budget.make_worker()
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    )


def tag(card, found, source):
    owner = card["owner"]
    status = "fake" if owner < 0 else "clone" if owner in found else "matched"
    if owner >= 0:
        found.add(owner)
    return dict(
        indices=list(map(int, card["indices"])),
        owner=int(owner),
        status=status,
        source=source,
    )


def memberships(row, parameter, packet, baseline, truth, stereo, cells, expected):
    confirmed = [t for t in baseline if t["coarse_3d"]["seed_ready"]]
    expected_hits = set(row["occupied"])
    assert {i for t in confirmed for i in t["indices"]} == expected_hits
    found = set()
    coarse = []
    for track in confirmed:
        owner = next(iter(matched_ids([track], truth, stereo, cells)), -1)
        entry = tag(dict(track, owner=owner), found, "coarse")
        entry["fit"] = track["fit"]
        coarse.append(entry)
    assert found == set(row["old"])
    params = parameter["network"]
    pool = row["candidates"] + params
    old_n = len(row["candidates"])
    augmented = dict(row, candidates=pool)
    scores = posterior(augmented, packet)
    order = sorted(
        range(len(pool)),
        key=lambda i: (0 if i < row["old_n"] else 1 if i < old_n else 2, -scores[i]),
    )
    above = scores >= packet["guarded"]
    taken = expected_hits.copy()
    additions, extra = [], []
    for i in order:
        card = pool[i]
        if above[i] and taken.isdisjoint(card["indices"]):
            taken.update(card["indices"])
            (additions if i < old_n else extra).append(
                tag(card, found, "recovery" if i < old_n else "parameter")
            )
    old_metrics = choose(augmented, order, above & (np.arange(len(pool)) < old_n))
    final_metrics = choose(augmented, order, above)
    assert (
        sorted(set(final_metrics["ids"]) - set(old_metrics["ids"]))
        == expected["gained"]
    )
    assert (
        final_metrics["counts"]["fake_candidates"]
        - old_metrics["counts"]["fake_candidates"]
        == expected["fake_delta"]
    )
    stages = [coarse, coarse + additions, coarse + additions + extra]
    metrics = []
    for tracks, known in zip(
        stages, (row["counts"], old_metrics["counts"], final_metrics["counts"])
    ):
        counts = Counter(t["status"] for t in tracks)
        measured = dict(
            truth_tracks=row["counts"]["truth_tracks"],
            matched_tracks=counts["matched"],
            fake_candidates=counts["fake"],
            clone_candidates=counts["clone"],
            output_candidates=len(tracks),
        )
        assert all(measured[k] == known.get(k, 0) for k in COUNTS)
        metrics.append(measured)
    return stages, metrics


def plot(
    path, event, geo, truth, stereo, stages, metrics, eligible, focus, low, found2d
):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    xy = geo[:, :2]
    ids = sorted(eligible)
    palette = plt.get_cmap("tab20")
    colors = {t: palette(k % 20) for k, t in enumerate(ids)}
    focal = truth == focus
    shown = xy[focal & ~stereo]
    if len(shown) == 0:
        shown = xy[~stereo]
    if len(shown) == 0:
        shown = xy
    xlo, ylo = shown.min(0)
    xhi, yhi = shown.max(0)
    cx, cy = (xlo + xhi) / 2, (ylo + yhi) / 2
    half = max(23.0, 0.61 * max(xhi - xlo, yhi - ylo) + 10.0)
    full = max(402.0, float(np.abs(xy).max()) + 12.0)
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 10.1), sharex=False, sharey=False)
    fig.subplots_adjust(
        left=0.056, right=0.976, bottom=0.105, top=0.875, wspace=0.24, hspace=0.32
    )
    fig.patch.set_facecolor("#f7f9fb")
    found = [
        {t["owner"] for t in tracks if t["status"] == "matched"} for tracks in stages
    ]
    for col, (tracks, stats, matched) in enumerate(zip(stages, metrics, found)):
        miss = set(eligible) - matched
        for level, ax in enumerate(axes[:, col]):
            ax.set_aspect("equal")
            ax.set_axisbelow(True)
            ax.set_facecolor("white")
            ax.grid(True, linewidth=0.45, color="#e0e5ed")
            ax.tick_params(labelsize=8, colors="#475569")
            ax.scatter(
                *xy[stereo].T, s=5, c="#c6cdd9", marker=".", alpha=0.52, linewidths=0
            )
            ax.scatter(
                *xy[~stereo].T,
                s=9,
                c="#8b97a7",
                marker="x",
                alpha=0.52,
                linewidths=0.75,
            )
            for t in tracks:
                i = np.asarray(t["indices"], dtype=int)
                if level:
                    i = i[
                        (np.abs(xy[i, 0] - cx) <= half)
                        & (np.abs(xy[i, 1] - cy) <= half)
                    ]
                if not len(i):
                    continue
                a, s = i[~stereo[i]], i[stereo[i]]
                status = t["status"]
                owner = t["owner"]
                color = (
                    "#bf2c29"
                    if status == "fake"
                    else "#7040b1" if status == "clone" else colors[owner]
                )
                marker = "s" if status == "fake" else "D" if status == "clone" else "o"
                ax.scatter(
                    *xy[a].T,
                    s=23 if level else 16,
                    color=color,
                    marker=marker,
                    alpha=0.86,
                    linewidths=0,
                )
                ax.scatter(
                    *xy[s].T,
                    s=14 if level else 9,
                    facecolors="none",
                    edgecolors=[color],
                    marker="^",
                    linewidths=0.7,
                    alpha=0.8,
                )
            lost = np.isin(truth, list(miss)) & ~stereo
            ax.scatter(
                *xy[lost].T,
                s=37 if level else 23,
                facecolors="none",
                edgecolors="#c3135b",
                linewidths=1.05,
                alpha=0.75,
            )
            if focus is not None:
                color = "#148052" if focus in matched else "#c3135b"
                ax.scatter(
                    *xy[focal & ~stereo].T,
                    s=95 if level else 58,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1.65,
                    zorder=5,
                )
                if level:
                    ax.scatter(
                        *xy[focal & stereo].T,
                        s=44,
                        facecolors="none",
                        edgecolors=color,
                        marker="^",
                        linewidths=1.0,
                        zorder=5,
                    )
            if level:
                ax.set_xlim(cx - half, cx + half)
                ax.set_ylim(cy - half, cy + half)
                progress = "粗三维已匹配" if focus in matched else "仍漏轨"
                if focus not in matched and focus in found2d:
                    progress = "二维已匹配，粗三维漏轨"
                if focus in matched and col and focus not in found[col - 1]:
                    progress = "本步新增匹配"
                ax.set_title(
                    (
                        f"局部放大 · T{focus} · {progress}"
                        if focus is not None
                        else "局部放大"
                    ),
                    fontsize=10.5,
                    pad=7,
                )
            else:
                ax.set_xlim(-full, full)
                ax.set_ylim(-full, full)
                ax.set_title(
                    f"{TITLES[col]}\n匹配 {stats['matched_tracks']}/{stats['truth_tracks']}  ·  漏 {len(miss)}  ·  假 {stats['fake_candidates']}  ·  克隆 {stats['clone_candidates']}",
                    fontsize=11,
                    pad=8,
                )
            ax.set_xlabel("x / mm", fontsize=8)
            if col == 0:
                ax.set_ylabel("y / mm", fontsize=8)
    focus_status = (
        f"重点 T{focus}" + (" · 低分断连" if focus in low else "")
        if focus is not None
        else "无可评真轨"
    )
    fig.text(
        0.055,
        0.955,
        f"事件 {event:05d}    /    三套寻迹流程的击中归属",
        fontsize=20,
        color="#12243b",
        weight="bold",
    )
    fig.text(
        0.056,
        0.918,
        f"{focus_status}    ·    上排全事件，下排同一区域放大    ·    坐标为丝参考点",
        fontsize=10.5,
        color="#4a5c73",
    )
    entries = [
        ("o", "#3c739e", "已归属直丝（按真轨着色）"),
        ("^", "#547599", "已归属斜丝（含待确认）"),
        ("o", "#c3135b", "漏轨的直丝"),
        ("o", "#148052", "重点真轨已匹配"),
        ("s", "#bf2c29", "假轨成员"),
        ("D", "#7040b1", "克隆成员"),
    ]
    handles = [
        Line2D(
            [0],
            [0],
            linestyle="",
            marker=m,
            markeredgecolor=c,
            markerfacecolor="none" if i in (1, 2, 3) else c,
            label=label,
            markersize=6,
        )
        for i, (m, c, label) in enumerate(entries)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    tmp = path.with_suffix(".tmp")
    fig.savefig(tmp, format="png", dpi=150)
    plt.close(fig)
    tmp.replace(path)


def process(
    event,
    folder,
    row,
    parameter,
    packet,
    f,
    geo,
    drift,
    truth,
    hits,
    p,
    expected,
    diagnostic,
):
    baseline, _ = protected(f, geo, drift, p)
    cells, stereo = f["cells"], f["stereo"]
    stages, metrics = memberships(
        row, parameter, packet, baseline, truth, stereo, cells, expected
    )
    counts = Counter(map(int, truth[(truth >= 0) & ~stereo]))
    eligible = {
        t
        for t, n in counts.items()
        if n >= 5 and len(np.unique(cells[(truth == t) & stereo])) >= 2
    }
    found = [{t["owner"] for t in s if t["status"] == "matched"} for s in stages]
    low = set(row["low"])
    remaining = eligible - found[-1]
    pool = (
        found[2] - found[1]
        or found[1] - found[0]
        or (remaining & low)
        or remaining
        or eligible
    )
    focus = max(pool, key=lambda t: (counts[t], -t)) if pool else None
    _, found2d = base.probe.score_tracks(
        baseline, truth, stereo, base.probe.DEFAULT_CONFIG
    )
    image = f"Evt{event:05d}.png"
    if diagnostic:
        from plot_parameter_diagnostic_panels import draw

        draw(
            folder / "images" / image,
            event,
            geo,
            drift,
            truth,
            stereo,
            cells,
            f["pairs"],
            p,
            stages,
            metrics,
            eligible,
            focus,
            low,
            set(found2d),
        )
    else:
        plot(
            folder / "images" / image,
            event,
            geo,
            truth,
            stereo,
            stages,
            metrics,
            eligible,
            focus,
            low,
            set(found2d),
        )
    packet = dict(
        event_id=event,
        image=image,
        focus_truth_id=focus,
        low_score_break_truth_ids=sorted(low),
        recovered_existing=sorted(found[1] - found[0]),
        recovered_parameter=sorted(found[2] - found[1]),
        stages={
            k: dict(
                counts=m,
                missed=sorted(eligible - v),
                candidates=[
                    dict(
                        status=t["status"],
                        truth_id=t["owner"] if t["owner"] >= 0 else None,
                        source=t["source"],
                        axial_hit_ids=[
                            int(hits[i]) for i in t["indices"] if not stereo[i]
                        ],
                        stereo_hit_ids=[
                            int(hits[i]) for i in t["indices"] if stereo[i]
                        ],
                    )
                    for t in s
                ],
            )
            for k, m, v, s in zip(KEYS, metrics, found, stages)
        },
    )
    save_json(folder / "events" / f"Evt{event:05d}.json", packet)
    return {k: v for k, v in packet.items() if k != "stages"} | {
        k: dict(counts=v["counts"], missed=v["missed"])
        for k, v in packet["stages"].items()
    }


def gallery(folder, rows, contract):
    totals = {k: Counter() for k in KEYS}
    stats = [f"{k}_{c}" for k in KEYS for c in COUNTS]
    columns = [
        "event_id",
        "focus_truth_id",
        "recovered_existing",
        "recovered_parameter",
        "image",
        *stats,
    ]
    with (folder / "事件索引.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in rows:
            record = {k: r[k] for k in columns if k in r}
            for k in KEYS:
                totals[k].update(r[k]["counts"])
                record.update({f"{k}_{n}": r[k]["counts"][n] for n in COUNTS})
            writer.writerow(record)
    summary = {
        k: {
            **v,
            "efficiency": v["matched_tracks"] / max(v["truth_tracks"], 1),
            "fake_rate": v["fake_candidates"] / max(v["output_candidates"], 1),
        }
        for k, v in totals.items()
    }
    save_json(folder / "summary.json", dict(**contract, results=summary))
    table = "".join(
        f"<tr><td>{title}</td><td>{s['matched_tracks']}/{s['truth_tracks']}</td><td>{s['efficiency']:.3%}</td><td>{s['fake_candidates']}</td><td>{s['clone_candidates']}</td></tr>"
        for title, s in zip(TITLES, summary.values())
    )
    cards = []
    for r in sorted(
        rows,
        key=lambda x: (
            not bool(x["recovered_parameter"]),
            not bool(x["recovered_existing"]),
            x["event_id"],
        ),
    ):
        e = r["event_id"]
        name = html.escape(r["image"])
        extra = r["recovered_parameter"]
        old = r["recovered_existing"]
        badges = (
            f"<b>参数网络新增 {html.escape(str(extra))}</b>"
            if extra
            else f"已有补轨新增 {html.escape(str(old))}" if old else ""
        )
        cards.append(
            f'<article><a href="images/{name}"><img loading="lazy" src="images/{name}" alt="事件 {e:05d} 六联图"></a><p><a href="images/{name}">事件 {e:05d} 原图</a>　{badges}　<a href="events/Evt{e:05d}.json">击中归属</a></p></article>'
        )
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AI6 三方案六联诊断</title>
<style>body{margin:2rem auto;max-width:1400px;padding:0 1rem;background:#f5f7fb;color:#182942;font:16px system-ui}a{color:#155682}table{border-collapse:collapse;background:#fff}td,th{padding:.5rem .85rem;text-align:left;border:1px solid #e1e6ee}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,400px),1fr));gap:1rem;margin-top:1.2rem}article{background:white;border:1px solid #e1e6ee;border-radius:.5rem;overflow:hidden}img{display:block;width:100%;aspect-ratio:1.54;object-fit:contain}article p{margin:.7rem;font-size:.9rem}b{color:#148052}</style>
<h1>AI6 三方案六联诊断</h1><p>从此前同批对照抽样。上排是全事件，下排是同一区域放大。优先展示参数网络新增匹配的事件。</p><p><a href="事件索引.csv">下载事件索引</a> · <a href="summary.json">核对统计与抽样记录</a></p>"""
    if contract.get("layout") == "truth_aa_arc":
        page += "<p>从左到右为真值分组、AA 连边、重建圆弧。右列候选编号的 ①、②、③ 表示它首次入选的阶段，可在同一坐标系中比较三步。</p>"
    (folder / "index.html").write_text(
        page
        + "<table><tr><th>流程</th><th>真轨匹配</th><th>效率</th><th>假轨</th><th>克隆</th></tr>"
        + table
        + '</table><div class="grid">'
        + "".join(cards)
        + "</div></html>",
        encoding="utf-8",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = base.probe.DATA_ROOT.parent
    training = root / "joint_training"
    out = args.out
    pairs = [
        (
            "residual_parameter_pair_integrated",
            "weak_bridge_single_fragment_fresh_20261206",
        ),
        ("residual_parameter_pair_replication", "weak_bridge_single_fragment_20261205"),
    ]
    sources = {}
    manifests = []
    for name, prior in pairs:
        a, b = training / name, training / prior
        info = read(a / "summary.json")
        manifests.append(info)
        for e in info["events"]["test"]:
            if e in sources:
                raise ValueError("Comparison events overlap")
            sources[e] = (a, b, info["changes"][str(e)]["network"])
    seed = 20261206
    events = sorted(
        map(
            int,
            np.random.default_rng(seed).choice(
                sorted(sources), args.count, replace=False
            ),
        )
    )
    w = training / RUNS["shared_after"] / "best_interaction_network_joint_no_time.pth"
    acceptance = (
        training / "weak_bridge_seed_selector_20261205" / "whole_seed_acceptance.npz"
    )
    if any(
        m["weights"][0] != sha(w) or m["selector"] != sha(acceptance) for m in manifests
    ):
        raise ValueError("Frozen edge or acceptance weights changed")
    contract = dict(
        events=events,
        population=len(sources),
        seed=seed,
        edge_weights=sha(w),
        selector=sha(acceptance),
        sources=[pair[0] for pair in pairs],
        script=sha(Path(__file__)),
    )
    if args.diagnostic:
        contract.update(
            layout="truth_aa_arc",
            renderer=sha(
                Path(__file__).with_name("plot_parameter_diagnostic_panels.py")
            ),
        )
    for d in (out / "images", out / "events"):
        d.mkdir(exist_ok=True, parents=True)
    path = out / "contract.json"
    if path.exists() and read(path) != contract:
        raise ValueError("Different visualization manifest at output path")
    save_json(path, contract)
    with np.load(acceptance) as raw:
        packet = dict(raw)
    ds = JointEventDataset(root / "joint_event_dataset_noise_20261203", "test")
    index = {e: i for i, e in enumerate(ds.ids)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = base.probe.init_model(JointInteractionNetwork(chunk_size=65536), w, device)
    rows, pending = {}, {}

    def drain():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for job in done:
            event = pending.pop(job)
            rows[event] = job.result()
            if len(rows) % 20 == 0:
                print(f"rendered {len(rows)}/{len(events)}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        for e in events:
            metadata = out / "events" / f"Evt{e:05d}.json"
            if metadata.exists() and (out / "images" / f"Evt{e:05d}.png").exists():
                cached = read(metadata)
                stages = cached.pop("stages")
                rows[e] = cached | {
                    k: dict(counts=v["counts"], missed=v["missed"])
                    for k, v in stages.items()
                }
                continue
            a, b, expected = sources[e]
            row = read(b / f"test_event_{e}.json")
            param = read(a / f"test_{e}.json")
            g = ds[index[e]]
            c, s, t = (v.numpy() for v in (g.cell_id, g.stereo, g.truth))
            with np.load(ds.root / "events" / f"event_{e:05d}.npz") as raw:
                d, h = raw["d"], raw["hit_id"]
            pair = g.edge_index[:, : g.num_edges // 2].numpy()
            if not np.array_equal(
                pair, g.edge_index[:, g.num_edges // 2 :].flip(0).numpy()
            ):
                raise ValueError("Unexpected candidate ordering")
            p = score(model, g.to(device), device)
            task = pool.submit(
                process,
                e,
                out,
                row,
                param,
                packet,
                dict(pairs=pair, cells=c, stereo=s),
                ds.geometry[c],
                d,
                t,
                h,
                p,
                expected,
                args.diagnostic,
            )
            pending[task] = e
            if len(pending) >= 2 * args.workers:
                drain()
        while pending:
            drain()
    print(gallery(out, [rows[e] for e in events], contract), flush=True)


if __name__ == "__main__":
    main()
