"""Dataset preparation and bounded-memory causal loading. No writes to raw images."""
import csv
import json
from datetime import timedelta
import os
from pathlib import Path
import numpy as np
from PIL import Image
from .data import file_sha256, parse_timestamp, read_manifest

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def prepare_manifest(images, output, *, start_time, interval_seconds, region):
    """Explicit synthetic timestamp assignment by filename order, not original provenance.

    For real acquisition timestamps use a hand/export-created manifest instead.
    Does not resize, rewrite, or normalize any source image.
    """
    images, output = Path(images).resolve(), Path(output).resolve()
    if not images.is_dir() or not region or type(interval_seconds) is not int or interval_seconds < 1:
        raise ValueError("image directory, region, positive integer interval required")
    if output.is_relative_to(images):
        raise ValueError("manifest output must be outside the original image directory")
    protect_raw_output(output)
    if output.exists():
        raise ValueError("manifest already exists; use a new output filename")
    paths = sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if len(paths) < 3:
        raise ValueError("at least three image files required")
    timestamp = parse_timestamp(start_time)
    rows, shape = [], None
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            if image.mode not in ("RGB", "L"):
                raise ValueError(f"{path.name}: only 8-bit RGB or grayscale L is supported")
            if shape is not None and image.size != shape:
                raise ValueError("all image dimensions must match; no implicit resize")
            shape = image.size
        try:
            relative = os.path.relpath(path, output.parent)
        except ValueError:  # Windows paths on different drives.
            relative = str(path)
        rows.append(dict(image_id=path.name, path=relative,
            timestamp=(timestamp + timedelta(seconds=i*interval_seconds)).isoformat(),
            region=region, sha256=file_sha256(path), width=shape[0], height=shape[1]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(output.suffix+'.metadata.json').write_text(json.dumps({
        'timestamp_policy':'explicit_start_plus_interval_in_lexicographic_filename_order',
        'status':'assumed', 'acquisition_timestamps_verified':False,
        'start_time':timestamp.isoformat(),'interval_seconds':interval_seconds,
        'region':region,'image_count':len(rows),
        'note':'Use a metadata-derived manifest for real acquisition times; source images were not modified.'
    },indent=2),encoding='utf-8')
    return output


def load_frame(frame, *, color_policy):
    if file_sha256(frame.path) != frame.sha256:
        raise ValueError(f"checksum mismatch: {frame.image_id}")
    with Image.open(frame.path) as image:
        if image.size != (frame.width, frame.height):
            raise ValueError(f"dimension mismatch: {frame.image_id}")
        if image.mode == "RGB":
            array = np.asarray(image).copy()
        elif image.mode == "L" and color_policy == "rgb_or_gray":
            array = np.repeat(np.asarray(image)[..., None], 3, axis=2)
        else:
            raise ValueError(f"{frame.image_id}: unsupported mode {image.mode} for {color_policy}")
    if array.dtype != np.uint8:
        raise ValueError("8-bit input required")
    return frame, array


def iter_observed(frames, *, cutoff, color_policy):
    """Metadata filtering happens BEFORE opening/hashing any image path."""
    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ValueError("cutoff requires timezone")
    for frame in frames:
        if frame.timestamp <= cutoff:
            yield load_frame(frame, color_policy=color_policy)


def chronological_split(frames, train_ratio):
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be in (0,1)")
    count = int(len(frames)*train_ratio)
    if count < 3 or count >= len(frames):
        raise ValueError("split requires at least three training frames and one test frame; add images or adjust train_ratio")
    return frames[:count], frames[count:]


def protect_raw_output(path):
    """Artifacts never belong in the workspace data/raw tree."""
    if Path(path).resolve().is_relative_to((Path.cwd()/'data'/'raw').resolve()):
        raise ValueError('write artifacts outside data/raw; original images are read-only inputs')
