"""[27] Eqs.(2),(3),(19). Explicit kappa; singular definition is not repaired."""
import numpy as np
from ..validation import finite_array, same_shape


def representative_value(pixels, kappa):
    pixels,kappa = finite_array(pixels),finite_array(kappa)
    same_shape(pixels,kappa)
    if np.any(kappa < 0) or not np.isclose(kappa.sum(),1,atol=1e-12,rtol=1e-12):
        raise ValueError("kappa must be nonnegative and sum to one")
    return float(np.sum(pixels*kappa))


def literal_kappa(pixels, distances):
    """Eq.(3) inverse product. May violate the printed sum=1 constraint (B01)."""
    pixels,distances = finite_array(pixels),finite_array(distances)
    same_shape(pixels,distances)
    denominator = np.abs(pixels.mean()-pixels)*distances
    if np.any(denominator <= 0):
        raise ValueError("Eq.(3) singular: zero distance or pixel equal to mean (B01)")
    return 1/denominator


def reconstruct_neighbors(representative, kappa, distances):
    """Eq.(19): abs(1/(kappa_i*d_i)-O_[i/c²]); indexed block O supplied explicitly."""
    kappa,distances = finite_array(kappa),finite_array(distances)
    same_shape(kappa,distances)
    if not np.isfinite(representative) or np.any(kappa <= 0) or np.any(distances <= 0):
        raise ValueError("finite representative and positive kappa*distance required")
    return np.abs(1/(kappa*distances)-representative)


def block_view(image, block_width):
    """[27] section 4.2 Step 1: c*c blocks, preserving row/column positions.

    There is no padding/cropping/resizing convention in the source; require an
    exactly divisible shape. Output axes: block row, block col, row, col.
    """
    image = finite_array(image, 'image', 2)
    if type(block_width) is not int or block_width < 1:
        raise ValueError('block_width must be a positive integer')
    height, width = image.shape
    if height % block_width or width % block_width:
        raise ValueError('image dimensions must be divisible by block_width; no implicit crop/pad')
    return image.reshape(height//block_width,block_width,width//block_width,block_width).transpose(0,2,1,3)


def representative_image(image, kappa, *, block_width):
    """[27] Eq.(2), p.4528, applied to all blocks with EXPLICIT kappa.

    Does not guess or normalize the conflicting Eq.(3) weights (B01).
    """
    blocks = block_view(image, block_width)
    kappa = finite_array(kappa, 'block kappa', 4)
    same_shape(blocks, kappa)
    result = np.empty(blocks.shape[:2])
    for index in np.ndindex(result.shape):
        result[index] = representative_value(blocks[index], kappa[index])
    return result


def reconstruct_image(representatives, kappa, distances):
    """[27] Eq.(19), p.4530: reconstruct each block at its original position.

    Inputs kappa/distances [block_rows,block_cols,c,c] must be supplied and
    nonsingular. No division of the representative intensity by c*c; c*c
    identifies the corresponding block. No output clipping.
    """
    values = finite_array(representatives, 'representatives', 2)
    kappa = finite_array(kappa, 'kappa', 4)
    distances = finite_array(distances, 'distances', 4)
    same_shape(kappa, distances)
    if kappa.shape[:2] != values.shape or kappa.shape[2] != kappa.shape[3]:
        raise ValueError('representative/block shapes must agree with square blocks')
    blocks = np.empty(kappa.shape)
    for index in np.ndindex(values.shape):
        blocks[index] = reconstruct_neighbors(values[index], kappa[index], distances[index])
    nr,nc,c,_ = blocks.shape
    return blocks.transpose(0,2,1,3).reshape(nr*c,nc*c)


def require_odd_reference_block(block_width):
    """Full user thesis p.75/PDF89, step1: c is a positive odd block width.

    Generic block_view remains a coordinate utility; paper spatial pipelines
    must call this stricter source contract. No automatic rounding/cropping.
    """
    if type(block_width) is not int or block_width < 1 or block_width % 2 == 0:
        raise ValueError('paper block_width c must be a positive odd integer (full thesis p.75)')
    return block_width
