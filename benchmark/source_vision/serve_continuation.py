"""Conservative follow-up of proposed serves, never a service certificate."""
import bisect,math
from continuous_match_understanding import tagged
from serve_incoming_guard import guard

def assess(e,ball,ts):
    t=e['t'];s=e['side'];a,b=e['interval']
    same=[p for p in ball[bisect.bisect_left(ts,t-.04):bisect.bisect_right(ts,t+1.4)] if p['track']==e['ballTrack']]
    post=[p for p in same if p['t']>=b-1e-8]
    if not same:return dict(status='missing_departure',crossing=None)
    origin=min(same,key=lambda p:abs(p['t']-t))
    displacement=max([-s*(p['xyz'][1]-origin['xyz'][1]) for p in post],default=0.)
    # An observed departure must move substantially beyond its uncertainty
    # and beyond the typical preparatory bounce area.
    if displacement>=1.5:
        return dict(status='departure_motion_supported',travel=displacement,crossing=None)
    far=[p for p in ball[bisect.bisect_right(ts,b):bisect.bisect_right(ts,t+1.4)] if s*(p['xyz'][1]-10)<-1]
    if far:
        q=far[0];later=[p for p in far if p['track']==q['track'] and p['t']-q['t']<=.25]
        last=same[-1]
        dt=q['t']-last['t']
        if len(later)>=3 and .02<=dt<=1.2 and math.dist(q['xyz'],last['xyz'])/dt<=35:
            # There is no measured continuous cross-net track; a later
            # opposite-side fragment is only a possible continuation.
            return dict(status='possible_cross_court_followup',travel=displacement,crossing=None,followup=[q['t'],later[-1]['t']],unobservedGap=dt)
    return dict(status='preparation_or_unresolved',travel=displacement,crossing=None)

def refine(serves,ball):
    ts=[p['t'] for p in ball]
    return [dict(e,continuation=assess(e,ball,ts),incomingGuard=guard(e,ball,ts)) for e in serves]
