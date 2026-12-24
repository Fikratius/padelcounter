"""Conservative reference admission; never an input to the referee."""
def assess(review):
    samples=review.get('samples',0)
    decoded=review.get('decoded',0)
    events=review.get('events',[])
    reasons=[]
    if not samples or decoded/samples<.5: reasons.append('insufficient_complete_states')
    if not events: reasons.append('no_decoded_transitions')
    if review.get('review'): reasons.append('unresolved_transitions')
    if review.get('referenceVerified') is not True: reasons.append('independent_verification_required')
    return {'referenceEligible':not reasons,'reasons':reasons,'scoreEligible':False}
