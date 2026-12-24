"""Conservative reference admission; never an input to the referee."""
def persistent_states(rows, limit=180, max_gap=2.5):
    flags=[]; start=last=None; previous=None
    for row in rows:
        t=row['t']; state=tuple(row['fields'].get(k) for k in ('games_top','games_bottom','points_top','points_bottom'))
        if state!=previous or last is None or t-last>max_gap or t<=last:
            if start is not None and last-start>=limit: flags.append(dict(start=start,end=last,state=previous))
            start=t if None not in state else None
        previous=state;last=t
    if start is not None and last-start>=limit: flags.append(dict(start=start,end=last,state=previous))
    return flags

def assess(review):
    samples=review.get('samples',0)
    decoded=review.get('decoded',0)
    events=review.get('events',[])
    reasons=[]
    if not samples or decoded/samples<.5: reasons.append('insufficient_complete_states')
    flags=persistent_states(review.get('partial',[]))
    if flags: reasons.append('persistent_state_requires_review')
    if not events: reasons.append('no_decoded_transitions')
    if review.get('review'): reasons.append('unresolved_transitions')
    if review.get('referenceVerified') is not True: reasons.append('independent_verification_required')
    return {'referenceEligible':not reasons,'reasons':reasons,'scoreEligible':False,'persistentStates':flags}
