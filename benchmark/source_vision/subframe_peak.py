"""Conservative local peak refinement; never turns a rejected anchor into an accepted one."""
import math

def refine_peak(score, k, step=.02):
    if not math.isfinite(step) or step<=0 or k<=0 or k>=len(score)-1:
        return None
    a,b,c=map(float,score[k-1:k+2])
    if not all(map(math.isfinite,(a,b,c))) or b<a or b<c:
        return None
    curvature=2*b-a-c
    if curvature<=1e-6:
        return None
    shift=.5*(c-a)/curvature
    if not math.isfinite(shift) or abs(shift)>.5+1e-10:
        return None
    return max(-.5,min(.5,shift))*step
