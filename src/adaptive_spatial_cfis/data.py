"""Manifest-driven RGB loading with integrity and temporal cutoffs; technical contract."""
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from PIL import Image
import numpy as np


def parse_timestamp(value):
    timestamp = datetime.fromisoformat(value.replace("Z","+00:00"))
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("manifest timestamps require an explicit timezone")
    return timestamp.astimezone(timezone.utc)


def file_sha256(path):
    digest = sha256()
    with open(path,"rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Frame:
    image_id: str
    path: Path
    timestamp: datetime
    region: str
    sha256: str
    width: int
    height: int


def read_manifest(path, *, expected_interval_seconds=None):
    path = Path(path)
    with path.open(encoding="utf-8-sig",newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image_id","path","timestamp","region","sha256","width","height"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"manifest requires {sorted(required)}")
        frames = [Frame(row["image_id"],(path.parent/row["path"]).resolve(),parse_timestamp(row["timestamp"]),
                        row["region"],row["sha256"],int(row["width"]),int(row["height"])) for row in reader]
    if not frames:
        raise ValueError("empty dataset manifest")
    if len({f.image_id for f in frames}) != len(frames):
        raise ValueError("duplicate image IDs")
    if len({f.region for f in frames}) != 1:
        raise ValueError("use one region per manifest; do not interleave sequences")
    if len({(f.width,f.height) for f in frames}) != 1:
        raise ValueError("image dimensions must stay constant")
    for f in frames:
        if not f.image_id or not f.region or min(f.width,f.height) <= 0 or len(f.sha256) != 64 or any(c not in "0123456789abcdef" for c in f.sha256):
            raise ValueError("invalid manifest ID, region, dimensions, or SHA256")
    for previous,current in zip(frames,frames[1:]):
        delta = (current.timestamp-previous.timestamp).total_seconds()
        if delta <= 0:
            raise ValueError("timestamps must be strictly increasing; no automatic sorting")
        if expected_interval_seconds is not None and delta != expected_interval_seconds:
            raise ValueError(f"missing/irregular frame between {previous.image_id} and {current.image_id}")
    return frames


def load_observed_rgb(frames, *, cutoff):
    """Never open, stat, hash or decode image paths after cutoff."""
    if cutoff.tzinfo is None:
        raise ValueError("cutoff requires timezone")
    observed = []
    for frame in frames:
        if frame.timestamp > cutoff:
            continue
        if file_sha256(frame.path) != frame.sha256:
            raise ValueError(f"checksum mismatch: {frame.image_id}")
        with Image.open(frame.path) as im:
            if im.mode != "RGB" or im.size != (frame.width,frame.height):
                raise ValueError(f"{frame.image_id}: expected RGB and declared dimensions, no implicit conversion")
            rgb = np.asarray(im).copy()
        if rgb.dtype != np.uint8:
            raise ValueError("only declared 8-bit RGB input is supported")
        observed.append((frame,rgb))
    if not observed:
        raise ValueError("no observed image at cutoff")
    return observed
