"""Full thesis Eq.(3.4), p.75, worked example p.86/PDF100."""
from dataclasses import dataclass
from fractions import Fraction
from .exceptions import UnresolvedSpecificationError


@dataclass(frozen=True)
class ThesisSampleWindow:
    training_indices: tuple[int, ...]
    validation_index: int
    testing_index: int
    validation_overlaps_training: bool = True
    policy: str = 'thesis_example_frame_count'
    source: str = 'Full thesis Eq.(3.4) p.75; worked example p.86/PDF100'


def thesis_example_windows(frame_count, window_size, overlap_ratio):
    """Zero-based indices; reproduce N=10,Z=4,dr=.5 example exactly.

    Z is the NUMBER of images as in p.86, conflicting with the endpoint
    difference printed on p.75. Only integral stride and exact tiling are
    specified. No silent rounding, dropping tail images, or validation split.
    This describes windows only, not the unresolved feature/target alignment.
    """
    if type(frame_count) is not int or type(window_size) is not int or not 2 <= window_size <= frame_count:
        raise ValueError('integer frame_count >= window_size >= 2 required')
    try:
        overlap = Fraction(str(overlap_ratio))
    except (ValueError,ZeroDivisionError) as exc:
        raise ValueError('finite overlap_ratio in [0,1) required') from exc
    if not 0 <= overlap < 1:
        raise ValueError('overlap_ratio must be in [0,1)')
    stride = window_size*(1-overlap)
    if stride.denominator != 1 or (frame_count-window_size) % int(stride) != 0:
        raise UnresolvedSpecificationError('fractional stride or incomplete sample tail',['B08'])
    return tuple(ThesisSampleWindow(tuple(range(start,start+window_size-1)),
        start+window_size-2,start+window_size-1)
        for start in range(0,frame_count-window_size+1,int(stride)))
