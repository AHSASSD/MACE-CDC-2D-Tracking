"""Reconstruct one CDC event and save the hit membership of each candidate."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from . import coarse, decoder
from .model import JointInteractionNetwork, build_graph


ASSETS = Path(__file__).resolve().parents[1] / "assets"


def read_event(path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as source:
            return tuple(source[key] for key in ("cell_id", "hit_id", "d"))
    if path.suffix.lower() != ".csv":
        raise ValueError("Expected a single-event .npz or .csv file")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"CellID", "HitID", "d"} <= set(reader.fieldnames or ()):
            raise ValueError("CSV requires CellID, HitID and d columns")
        rows = list(reader)
    if len({row.get("EvtID") for row in rows}) > 1:
        raise ValueError("Select one EvtID before reconstruction")
    return (
        np.array([int(row["CellID"]) for row in rows], dtype=np.int64),
        np.array([int(row["HitID"]) for row in rows], dtype=np.int64),
        np.array([float(row["d"]) for row in rows]),
    )


@torch.inference_mode()
def reconstruct(cells, hit_ids, drift, wires, weights, device):
    if cells.ndim != 1 or cells.shape != hit_ids.shape or cells.shape != drift.shape:
        raise ValueError("cell_id, hit_id and d must be 1D arrays of the same length")
    if cells.dtype.kind not in "iu" or hit_ids.dtype.kind not in "iu":
        raise ValueError("CellID and HitID must be integers")
    if wires.ndim != 2 or wires.shape[1] != 6:
        raise ValueError("Wire geometry must have columns x, y, u, v, w, length")
    if len(cells) == 0:
        return []
    if cells.min() < 0 or cells.max() >= len(wires):
        raise ValueError("CellID is outside the wire geometry")
    graph = build_graph(cells, drift, hit_ids, wires)
    model = JointInteractionNetwork(chunk_size=65536).to(device).eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        logits = model(
            graph.x.to(device), graph.edge_index.to(device), graph.edge_attr.to(device)
        )
        prob = logits.sigmoid().float().cpu().numpy()
    pairs, prob = decoder.undirected_predictions(graph.edge_index.numpy(), prob)
    geo = wires[cells]
    axial, _ = decoder.axial_two_pass(geo, drift, pairs, prob)
    joint, _ = decoder.attach_stereo(
        axial, geo, drift, cells, pairs, prob, decoder.DEFAULT_CONFIG
    )
    proposals = coarse.propose(joint, geo, drift, cells, pairs, prob, refine=False)
    tracks, _ = coarse.select(joint, proposals, geo, cells, "guarded_loose")
    stereo = graph.stereo.numpy()
    return [
        {
            "axial_hit_ids": hit_ids[
                [i for i in t["indices"] if not stereo[i]]
            ].tolist(),
            "confirmed_stereo_hit_ids": hit_ids[t["confirmed_stereo_indices"]].tolist(),
            "pending_stereo_hit_ids": hit_ids[t["pending_stereo_indices"]].tolist(),
            "seed_ready": t["coarse_3d"]["seed_ready"],
        }
        for t in tracks
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ASSETS / "example_event.npz")
    parser.add_argument("--output", type=Path, default=Path("result.json"))
    parser.add_argument("--geometry", type=Path, default=ASSETS / "wire_geometry.npy")
    parser.add_argument("--weights", type=Path, default=ASSETS / "epoch24.pth")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    torch.set_num_threads(2)
    cells, hit_ids, drift = read_event(args.input)
    wires = np.load(args.geometry, allow_pickle=False)
    tracks = reconstruct(
        cells, hit_ids, drift, wires, args.weights, torch.device(args.device)
    )
    ready = sum(t["seed_ready"] for t in tracks)
    args.output.write_text(
        json.dumps(
            {
                "schema": "mace-cdc-tracks-v1",
                "track_count": len(tracks),
                "seed_ready": ready,
                "tracks": tracks,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(tracks)} candidates, {ready} coarse-3D seeds -> {args.output}")


if __name__ == "__main__":
    main()
