"""Conservative validation of decoded scoreboard states, not raw OCR."""
POINTS=('0','15','30','40','AD')
def next_point(points,team):
    p=list(points); other=1-team
    if len(p)!=2 or any(v not in POINTS for v in p) or p==['AD','AD'] or ('AD' in p and '40' not in p):raise ValueError('invalid points')
    if p[other]=='AD':p[other]='40'
    elif p[team]=='AD' or (p[team]=='40' and p[other]!='40'):return ('0','0'),True
    elif p[team]=='40':p[team]='AD'
    else:p[team]=POINTS[POINTS.index(p[team])+1]
    return tuple(p),False

def transition(before,after):
    """States: (games pair, points pair). Set resets and tiebreaks require review."""
    matches=[]
    for team in (0,1):
        points,game=next_point(before[1],team);games=list(before[0]);games[team]+=int(game)
        if (tuple(games),points)==(tuple(after[0]),tuple(after[1])):matches.append(team)
    return matches[0] if len(matches)==1 else None
