"""Debounce decoded OCR states; never invent points across unresolved gaps."""
from .scoreboard_transitions import transition

def build(rows,min_samples=3,min_confidence=70,max_gap=2.5):
    stable=None; pending=None; count=0; first=None; last=None; events=[]; review=[]; blocked=False
    for row in rows:
        t=float(row['t'])
        if last is not None and t<=last:raise ValueError('timestamps must increase')
        if last is not None and t-last>max_gap:pending=None;count=0
        last=t
        if row.get('confidence',0)<min_confidence or row.get('state') is None:pending=None;count=0;continue
        state=tuple(tuple(v) for v in row['state'])
        if state!=pending:pending=state;count=1;first=t
        else:count+=1
        if count!=min_samples:continue
        if stable is None:stable=state;continue
        if state==stable:continue
        try:team=transition(stable,state)
        except (ValueError,IndexError):team=None
        if team is None:
            review.append(dict(t=first,before=stable,after=state,reason='unresolved_transition'));blocked=True
        elif not blocked:
            events.append(dict(t=first,confirmed_at=t,winner_team=team,before=stable,after=state))
        else:review.append(dict(t=first,before=stable,after=state,reason='after_unresolved_gap'))
        stable=state
    return dict(events=events,review=review,referenceVerified=False,complete=False)
