import sys, json, glob, math, pickle, cv2, numpy as np, itertools
sys.path.insert(0,'.')
from infer import Pipeline, softmax, group_sets, rack_filter
from models import crop_tile, CW, CH
from scipy.optimize import linear_sum_assignment
NE,RO,AZ,NA,AM,VE=range(6)
run=lambda c,a,b:('run',[(n,c) for n in range(a,b+1)])
grp=lambda n,cs:('grp',[(n,c) for c in cs])
J=('grp',None)
VIDEOS={
 'v1':dict(frames='/home/claude/vid/all/a_*.jpg', rack=[(3,RO),(4,AM),(11,VE)], neg=True,
   gt=[run(AZ,3,6),grp(8,[NA,RO,AM]),grp(9,[NA,RO,AZ]),run(RO,2,5),grp(10,[VE,AZ,AM]),run(RO,10,13),run(AM,11,13),
       grp(7,[NA,NE,AZ]),grp(5,[VE,RO,NA,AM]),('open12',None),('grp',[(0,-1),(13,NA),(13,NE)])]),
 'v2':dict(frames='/home/claude/vid2/all/b_*.jpg', rack=[(2,NE),(2,AZ),(3,RO),(6,NA),(10,VE),(11,AM),(12,NE)], neg=False, gt=[]),
 'v3':dict(frames='/home/claude/vid3/all/c_*.jpg', rack=[(12,NE),(11,AM)], neg=True,
   gt=[('grp',[(0,-1),(5,AM),(5,VE),(5,NA)]),run(NA,6,8),grp(1,[RO,NA,NE,AM]),grp(1,[NE,RO,VE,AZ]),grp(13,[NA,AZ,NE,VE,AM]),
       grp(8,[NA,NE,RO]),grp(7,[VE,NA,AZ]),grp(2,[NA,AM,RO,NE]),run(RO,9,13),grp(10,[NE,NA,VE]),grp(2,[NE,NA,AZ]),
       grp(3,[AZ,AM,RO]),grp(12,[AM,NE,RO]),run(NE,3,8),grp(9,[NA,NE,AM,AZ,VE]),run(RO,3,6),run(AZ,7,9),run(VE,11,13)]),
}
V=VIDEOS[sys.argv[1]]; GT=V['gt']; RACK=V['rack']
P=Pipeline(sys.argv[2],sys.argv[3])
def probs_all(img,dets):
    X=np.stack([crop_tile(img,d['cx'],d['cy'],d['ux'],d['uy'],d['w']) for d in dets]); x=(X.astype(np.float32)/255-0.5).transpose(0,3,1,2)
    n,c,f=P.cls.run(None,{'x':x}); return softmax(n),softmax(c),softmax(f)
def lp(pn,pc,lab):
    n,c=lab
    return math.log(pn[0]+1e-6) if n==0 else math.log(pn[n]+1e-6)+math.log(pc[c]+1e-6)
def match_cluster(ts, kind, members):
    """devuelve (score, labels) o None"""
    k=len(ts)
    if kind=='open12':
        labs=[]; used=set(); s=0
        cost=np.array([[-lp(t['pnum'],t['pcol'],(12,c)) for c in range(6)] for t in ts]); r,cidx=linear_sum_assignment(cost)
        if len(r)<k: return None
        return (-cost[r,cidx].sum(), [(12,int(cidx[list(r).index(i)])) for i in range(k)])
    m=len(members)
    if k>m: return None
    if kind=='run':
        best=None
        for o in range(m-k+1):
            for rev in (False,True):
                labs=[members[o+(k-1-i if rev else i)] for i in range(k)]
                s=sum(lp(t['pnum'],t['pcol'],l) for t,l in zip(ts,labs))
                if best is None or s>best[0]: best=(s,labs)
        return best
    cost=np.array([[-lp(t['pnum'],t['pcol'],l) for l in members] for t in ts]); r,cidx=linear_sum_assignment(cost)
    return (-cost[r,cidx].sum(), [members[cidx[list(r).index(i)]] for i in range(k)])
frames=sorted(glob.glob(V['frames']))
out={}; stat=dict(pos=0,neg=0,rack=0,frames=0,sets=0)
for fi,f in enumerate(frames[::2]):
    img=cv2.cvtColor(cv2.imread(f),cv2.COLOR_BGR2RGB); H,W=img.shape[:2]
    dets=P.detect(img,960)
    if not dets: continue
    pn,pc,pf=probs_all(img,dets)
    for i,d in enumerate(dets):
        if pf[i,1]>0.5: d['ux']*=-1; d['uy']*=-1
    pn,pc,pf=probs_all(img,dets)
    for i,d in enumerate(dets): d['pnum']=pn[i]; d['pcol']=pc[i]; d['pn']=float(pn[i][:14].max()); d['lab']=None; d['neg']=False
    # atril
    rk=rack_filter([d for d in dets if d['cy']>0.6*H])
    if rk:
        cost=np.array([[-lp(t['pnum'],t['pcol'],l) for l in RACK] for t in rk]); r,cidx=linear_sum_assignment(cost)
        for a,b in zip(r,cidx):
            if -cost[a,b]>math.log(0.02): rk[a]['lab']=RACK[b]; rk[a]['src']='rack'; stat['rack']+=1
    rest=[d for d in dets if d['lab'] is None and d not in rk]
    clusters=[g for g in group_sets(rest) if len(g)>=2]
    cands=[]
    for ci,g in enumerate(clusters):
        scores=[]
        for si,(kind,mem) in enumerate(GT):
            r=match_cluster(g,kind,mem)
            if r: scores.append((r[0]/len(g),r[0],si,r[1]))
        scores.sort(reverse=True)
        if not scores: continue
        best=scores[0]; second=scores[1][1] if len(scores)>1 else -1e9
        anchor=max(math.exp(lp(t['pnum'],t['pcol'],l)) for t,l in zip(g,best[3]))
        worst=min(math.exp(lp(t['pnum'],t['pcol'],l)) for t,l in zip(g,best[3]))
        if best[0]>math.log(0.02) and best[1]-second>=3 and anchor>=0.5 and worst>=0.002: cands.append((best[0],ci,best[2],best[3]))
    used=set()
    for sc,ci,si,labs in sorted(cands,reverse=True):
        if si in used and GT[si][0]!='open12': continue
        used.add(si); stat['sets']+=1
        for t,l in zip(clusters[ci],labs):
            # orientación: la que más probabilidad da a la etiqueta
            t['lab']=l
    pos=[d for d in dets if d['lab'] is not None]
    for d in dets:
        ALLL=[l for kind,mem in GT if mem for l in mem]+RACK
        looks_tile=max(math.exp(lp(d['pnum'],d['pcol'],l)) for l in ALLL)>=0.3 or d['pnum'][:14].max()>=0.8
        near_rack=any(math.hypot(d['cx']-t['cx'],d['cy']-t['cy'])<4*t['w'] for t in rk) or d['uy']<-0.85 and d['cy']>0.75*H
        if V['neg'] and d['lab'] is None and not looks_tile and not near_rack and d['cy']>0.5*H and d not in rk and all(math.hypot(d['cx']-p['cx'],d['cy']-p['cy'])>1.5*max(d['w'],p['w']) for p in pos):
            d['neg']=True
    stat['pos']+=len(pos); stat['neg']+=sum(d['neg'] for d in dets); stat['frames']+=1
    out[f]=[dict(cx=float(d['cx']),cy=float(d['cy']),ux=float(d['ux']),uy=float(d['uy']),w=float(d['w']),lab=d['lab'],neg=d['neg']) for d in dets]
    if fi%20==0: print(fi,stat,flush=True)
pickle.dump(out,open(f'labels_{sys.argv[1]}.pkl','wb')); print('fin',stat)
