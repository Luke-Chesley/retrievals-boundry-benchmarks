"""Small-support beam with weakest-context cutoff margin as the score."""
from itertools import combinations


def beam_search(fit_margins, evaluate, max_weights=4, width=5):
    """Compare per-context leaders as well as the best single worst-case margin."""
    names=tuple(fit_margins)
    singles=set.intersection(*(set(fit_margins[k]) for k in names))
    if not singles:
        raise ValueError("No common legal scalar directions")
    worst=lambda x:min(fit_margins[k][x] for k in names)
    leaders=sorted(singles,key=lambda x:(-worst(x),abs(x[1]),x))[:10]
    for k in names:
        leaders.extend(sorted(singles,key=lambda x:(-fit_margins[k][x],abs(x[1]),x))[:5])
    pool=sorted(set(leaders))
    beam=[((c,d),) for c,d in sorted(pool,key=lambda x:(-worst(x),abs(x[1]),x))[:width]]
    stats=[]
    for count in range(2,max_weights+1):
        if count==2:
            choices={tuple(sorted(pair)) for pair in combinations(pool,2) if len({c for c,_ in pair})==2}
        else:
            choices=set()
            for recipe in beam:
                used={c for c,_ in recipe}
                choices.update(tuple(sorted((*recipe,(c,d)))) for c,d in pool if c not in used)
        if not choices:
            break
        scores=[]
        for recipe in sorted(choices):
            margins=evaluate(recipe)
            m=min(margins.values())
            l1=sum(abs(d) for _,d in recipe)
            scores.append((m,l1,recipe,margins))
        objective=lambda x:(x[0]<=0,x[1] if x[0]>0 else -x[0],-x[0],x[2])
        best=sorted(scores,key=objective)
        beam=[x[2] for x in best[:width]]
        m,l1,recipe,margins=best[0]
        stats.append({"weight_count":count,"proposals":len(choices),
                      "passing":sum(x[0]>0 for x in scores),"fit_minimum_margin":float(m),
                      "steps":recipe,"total_absolute_steps":l1,"fit_margins":margins})
    return {"shortlisted_signed_coordinates":len(pool),"width":width,"stages":stats}
