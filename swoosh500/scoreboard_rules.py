"""Explicit match format for independent scoreboard validation."""
from .scoreboard_transitions import next_point

def advance(state,team,*,golden=False,tiebreak_target=7):
    sets,games,points=map(list,state)
    if team not in (0,1) or tiebreak_target<7:raise ValueError('invalid format')
    other=1-team
    if games==[6,6]:
        p=list(map(int,points));p[team]+=1
        if p[team]>=tiebreak_target and p[team]-p[other]>=2:
            sets[team]+=1;games=[0,0];points=['0','0']
        else:points=list(map(str,p))
    else:
        if golden and points==['40','40']:points=['0','0'];won=True
        else:points,won=next_point(points,team);points=list(points)
        if won:
            games[team]+=1
            if games[team]>=6 and games[team]-games[other]>=2:
                sets[team]+=1;games=[0,0]
    return tuple(map(tuple,(sets,games,points)))

def winner(before,after,**rules):
    after=tuple(map(tuple,after));c=[t for t in (0,1) if advance(before,t,**rules)==after]
    return c[0] if len(c)==1 else None
