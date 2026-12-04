"""Command-line entry point: ``python -m vdtrack <command>``."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from vdtrack.utils import load_config, pick_device, save_json

RESULTS = Path("outputs/results")
CACHE = Path("outputs/cache")


def cmd_download(args) -> None:
    from vdtrack.data.download import download

    download(args.subsets, args.data_dir)


def cmd_train_det(args) -> None:
    from vdtrack.detection.train import train

    print(f"Checkpoint written to {train(load_config(args.config, args.set), resume=not args.fresh)}")


def _detector(args):
    """Load a checkpoint; inference settings come from the current config."""
    from vdtrack.detection.inference import Detector
    from vdtrack.detection.model import load_detector

    config = load_config(args.config, args.set)
    device = pick_device(args.device)
    model, trained_config = load_detector(args.checkpoint, device)
    # Anchors and architecture must match training; filtering limits may be overridden here.
    for key in ("score_threshold", "detections_per_image"):
        target = "score_thresh" if key == "score_threshold" else "detections_per_img"
        setattr(model.roi_heads, target, config["model"][key])
    return Detector(model, config["inference"], device), config, trained_config


def cmd_eval_det(args) -> None:
    import torch
    from PIL import Image
    from tqdm import tqdm

    from vdtrack.analysis.detection import analyse
    from vdtrack.data.visdrone import load_det_split, split_train_dev
    from vdtrack.detection.evaluate import evaluate_detections, format_report

    detector, config, trained = _detector(args)
    if args.split == "dev":  # rebuild exactly the images held out when this checkpoint was trained
        if args.root:
            raise SystemExit("--root and --split dev cannot be combined")
        settings = trained["train"]
        _, samples = split_train_dev(load_det_split(config["data"]["det_train"]),
                                     settings["dev_fraction"], settings["split_seed"])
        if not samples:
            raise SystemExit("This checkpoint was trained with train.dev_fraction=0")
        samples = samples[: args.limit]
    else:
        samples = load_det_split(args.root or config["data"]["det_val"], args.limit)
    cuda = detector.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(detector.device)
    predictions, seconds = {}, 0.0
    for sample in tqdm(samples, desc="detecting"):
        image = Image.open(sample.image_path).convert("RGB")
        began = time.perf_counter()
        predictions[sample.image_path.name] = detector(image)  # returns CPU data, so GPU work is done
        seconds += time.perf_counter() - began
    result = evaluate_detections(samples, predictions)
    result["speed"] = {
        "device": torch.cuda.get_device_name(detector.device) if cuda else "cpu",
        "images_per_second": len(samples) / max(seconds, 1e-9),
        "peak_memory_gb": torch.cuda.max_memory_allocated(detector.device) / 1024**3 if cuda else None,
    }
    result["checkpoint"] = str(args.checkpoint)
    result["inference"] = config["inference"]
    print(format_report(result))
    print(f"\nSpeed on {result['speed']['device']}: {result['speed']['images_per_second']:.2f} images/s")
    out = Path(args.output or (f"{RESULTS}-dev" if args.split == "dev" else RESULTS))
    save_json(result, out / "detection.json")
    save_json(analyse(samples, predictions, result["best_f1_point"]["threshold"]),
              out / "detection_analysis.json")
    print(f"\nSaved to {out}/detection.json and detection_analysis.json")


def cmd_detect(args) -> None:
    from tqdm import tqdm

    from vdtrack.data.visdrone import load_mot_split
    from vdtrack.tracking.run import cache_detections

    detector, config, _ = _detector(args)
    tracker_config = load_config(args.tracker_config)
    sequences = load_mot_split(args.mot_root or tracker_config["data"]["mot_val"], args.sequences)
    directory = CACHE / "detections"
    checkpoint = Path(args.checkpoint)
    fingerprint = hashlib.sha256(json.dumps(
        [str(checkpoint.resolve()), checkpoint.stat().st_mtime_ns, checkpoint.stat().st_size,
         config["inference"], config["model"]], sort_keys=True).encode()).hexdigest()
    meta = directory / "meta.json"
    if directory.is_dir() and (not meta.is_file() or json.loads(meta.read_text())["id"] != fingerprint):
        print("Checkpoint or inference settings changed: clearing the old detection cache")
        for stale in [*directory.glob("*.npz"), *directory.glob("*.npy")]:
            stale.unlink()
    save_json({"id": fingerprint, "checkpoint": str(checkpoint)}, meta)
    for sequence in tqdm(sequences, desc="sequences"):
        cache_detections(sequence, detector, directory, force=args.force)
    print(f"Detections cached in {directory}")


def _run_preset(args, preset: str, sequences, tracker_yaml: dict, extractor) -> dict:
    from vdtrack.evaluation.mot import evaluate_tracking, format_report
    from vdtrack.tracking.presets import resolve_preset
    from vdtrack.tracking.run import load_detections, oracle_detections, track_sequence, write_results

    config = resolve_preset(tracker_yaml, preset)
    cache = CACHE / ("detections" if args.source == "model" else "oracle")
    predictions, seconds, frames = {}, 0.0, 0
    for sequence in sequences:
        detections = (load_detections(sequence, cache) if args.source == "model"
                      else oracle_detections(sequence))
        results, elapsed = track_sequence(sequence, detections, config, cache, extractor)
        predictions[sequence.name] = results
        seconds += elapsed
        frames += len(sequence)
        write_results(results, Path("outputs/tracks") / f"{args.source}-{preset}" / f"{sequence.name}.txt")
    report = evaluate_tracking(sequences, predictions)
    report.update(preset=preset, source=args.source, tracker=vars(config),
                  association_fps=frames / max(seconds, 1e-9))
    print(f"\n=== detections: {args.source} | preset: {preset} ===")
    print(format_report(report))
    save_json(report, Path(args.output) / "tracking" / f"{args.source}-{preset}.json")
    return report


def cmd_track(args) -> None:
    from vdtrack.data.visdrone import load_mot_split
    from vdtrack.tracking.presets import resolve_preset

    tracker_yaml = load_config(args.tracker_config, args.set)
    presets = args.presets or [tracker_yaml["default_preset"]]
    needs_reid = any(resolve_preset(tracker_yaml, p).appearance for p in presets)
    extractor = None
    if needs_reid:
        if not args.reid:
            raise SystemExit("A preset uses appearance: pass --reid outputs/reid/reid.pt")
        from vdtrack.reid.model import Extractor

        extractor = Extractor(args.reid, pick_device(args.device))
    sequences = load_mot_split(args.mot_root or tracker_yaml["data"]["mot_val"], args.sequences)
    reports = [_run_preset(args, p, sequences, tracker_yaml, extractor) for p in presets]
    if len(reports) > 1:
        print("\nComparison (pooled)")
        print(f"{'preset':<14}{'HOTA':>8}{'MOTA':>8}{'IDF1':>8}{'IDSW':>8}")
        for r in reports:
            p = r["pooled"]
            print(f"{r['preset']:<14}{100 * p['HOTA']:>8.2f}{100 * p['MOTA']:>8.2f}"
                  f"{100 * p['IDF1']:>8.2f}{p['IDSW']:>8}")


def cmd_visualize(args) -> None:
    from vdtrack.data.visdrone import load_mot_split, read_rows
    from vdtrack.visualize import render

    tracker_yaml = load_config(args.tracker_config)
    root = args.mot_root or tracker_yaml["data"]["mot_val"]
    sequence = load_mot_split(root, [args.sequence])[0]
    tracks = Path("outputs/tracks") / args.run / f"{sequence.name}.txt"
    results = read_rows(tracks, 8) if tracks.stat().st_size else np.zeros((0, 8))
    print(render(sequence, results, Path("outputs/videos") / f"{sequence.name}-{args.run}.mp4"))


def cmd_train_reid(args) -> None:
    from vdtrack.reid.train import train

    print(f"Checkpoint written to {train(load_config(args.config, args.set))}")


def cmd_report(args) -> None:
    from vdtrack.analysis.report import build_report

    print(f"Report written to {build_report(args.results, args.output)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vdtrack", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, handler, help_text):
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(handler=handler)
        return p

    def overrides(p):
        p.add_argument("--set", nargs="*", default=[], metavar="section.key=value")

    p = command("download", cmd_download, "fetch VisDrone subsets")
    p.add_argument("subsets", nargs="+",
                   choices=["det-train", "det-val", "mot-train", "mot-val", "mot-testdev"])
    p.add_argument("--data-dir", default="data")

    p = command("train-det", cmd_train_det, "fine-tune the detector")
    p.add_argument("--config", default="configs/detector.yaml")
    p.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    overrides(p)

    for name, handler, help_text in (("eval-det", cmd_eval_det, "detection metrics on DET val"),
                                     ("detect", cmd_detect, "cache detections for MOT sequences")):
        p = command(name, handler, help_text)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--config", default="configs/detector.yaml")
        p.add_argument("--device", default="auto")
        overrides(p)
        if name == "eval-det":
            p.add_argument("--root", help="DET split directory")
            p.add_argument("--limit", type=int, help="evaluate only the first N images")
            p.add_argument("--split", choices=["val", "dev"], default="val",
                           help="dev = images held out of DET train; use it for all tuning")
            p.add_argument("--output", help="default: outputs/results (val) or outputs/results-dev")
        else:
            p.add_argument("--tracker-config", default="configs/tracker.yaml")
            p.add_argument("--mot-root")
            p.add_argument("--sequences", nargs="*")
            p.add_argument("--force", action="store_true")

    p = command("track", cmd_track, "run and evaluate one or more tracker presets")
    p.add_argument("--presets", nargs="*")
    p.add_argument("--source", choices=["model", "oracle"], default="model",
                   help="oracle = ground-truth boxes, to measure the tracker alone")
    p.add_argument("--tracker-config", default="configs/tracker.yaml")
    p.add_argument("--mot-root")
    p.add_argument("--sequences", nargs="*")
    p.add_argument("--reid", help="ReID checkpoint")
    p.add_argument("--device", default="auto")
    p.add_argument("--output", default=str(RESULTS))
    overrides(p)

    p = command("visualize", cmd_visualize, "render tracks to MP4")
    p.add_argument("--sequence", required=True)
    p.add_argument("--run", default="model-full", help="folder name under outputs/tracks")
    p.add_argument("--tracker-config", default="configs/tracker.yaml")
    p.add_argument("--mot-root")

    p = command("train-reid", cmd_train_reid, "fine-tune the appearance model")
    p.add_argument("--config", default="configs/reid.yaml")
    overrides(p)

    p = command("report", cmd_report, "write docs/RESULTS.md from saved metrics")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--output", default="docs/RESULTS.md")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)
