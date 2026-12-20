"""Adaptive Step 5.2 p.39340. Unspecified branches remain unresolved."""
import itertools
import numpy as np
from .validation import finite_array
from .types import ReviewDecision


def literal_parameter_sum(parameters):
    """a_p/a_p+c_p/c_p+a'_p/a'_p+c'_p/c'_p, exactly as printed."""
    p = finite_array(parameters,"parameters",1)
    if p.shape != (4,) or np.any(p == 0):
        raise ValueError("four nonzero parameters required for literal self ratios")
    return float(np.sum(p/p))


def arithmetic_boundary_merge(p, q):
    """Adaptive Step 5.2 p.39340 arithmetic, NOT support-weighted merge.

    c/c' output labels are corrected in the author's thesis p.117 (PDF131),
    equations directly below Step5.2. User thesis summary p.22/PDF24 confirms
    the same six labels/means. Return six boundaries ONLY: deciding to merge,
    source-coordinate ownership and coefficient inheritance remain
    A07/A09/B10. No implicit merge decision is made by this math function.
    """
    p,q = finite_array(p,'p boundaries',1),finite_array(q,'q boundaries',1)
    if p.shape != (6,) or q.shape != (6,):
        raise ValueError('six boundary parameters required for each rule')
    return p/2+q/2


def review_overlap(overlap, *, epsilon_v):
    if not np.isfinite(epsilon_v) or not 0 <= epsilon_v <= 1:
        raise ValueError("epsilon_v must be in [0,1]")
    if overlap.degenerate or overlap.r_p is None or overlap.r_q is None:
        return ReviewDecision("unresolved","zero volume or no sampled cells","Step 5.2",("A09",))
    if overlap.r_p < epsilon_v and overlap.r_q < epsilon_v:
        return ReviewDecision("keep_both","both overlap ratios strictly below epsilon_v","Adaptive p.39340 Step 5.2 final branch")
    return ReviewDecision("unresolved","parameter comparison or branch precedence unresolved","Adaptive p.39340 Step 5.2",("A07","A09"))


def branch_truth_table():
    """Compare two parses of unparenthesized AND/OR without choosing either."""
    result = []
    for high_p,high_q,real_ok,phase_ok in itertools.product([False,True],repeat=4):
        result.append(dict(high_p=high_p,high_q=high_q,real_ok=real_ok,phase_ok=phase_ok,
                           drop_q_grouped=high_q and not high_p and (real_ok or phase_ok),
                           drop_q_and_precedence=(high_q and not high_p and real_ok) or phase_ok,
                           drop_p_grouped=high_p and not high_q and (real_ok or phase_ok),
                           drop_p_and_precedence=(high_p and not high_q and real_ok) or phase_ok,
                           audited="keep_both" if not high_p and not high_q else "unresolved"))
    return result
