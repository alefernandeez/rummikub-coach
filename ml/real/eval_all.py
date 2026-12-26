import sys, math, pickle, cv2
sys.path.insert(0,'.')
from infer import Pipeline
from eval_mine import evaluate, GT1, RACK1, GT2, RACK2
HOLD={'a':200,'b':110,'c':220}
fid=lambda k:(k.split('/')[-1][0], int(k[-7:-4]))
def holdout(P, f, step=2, negs_from=None):
    L=pickle.load(open(f,'rb')); ks=[k for k in sorted(L) if fid(k)[1]>=HOLD[fid(k)[0]]][::step]
    NEG=pickle.load(open(negs_from,'rb')) if negs_from else {}
    ok=tot=fp=nn=0
    for k in ks:
        img=cv2.cvtColor(cv2.imread(k),cv2.COLOR_BGR2RGB); dets=P.classify(img,P.detect(img,960))
        for d in L[k]:
            if not d['lab']: continue
            near=[x for x in dets if math.hypot(x['cx']-d['cx'],x['cy']-d['cy'])<0.5*d['w']]
            tot+=1; n,c=d['lab']
            ok+= bool(near) and near[0]['num']==n and (n==0 or near[0]['color']==c)
        for d in NEG.get(k,[]):
            if d['neg']: nn+=1; fp+=any(math.hypot(x['cx']-d['cx'],x['cy']-d['cy'])<0.5*d['w'] for x in dets)
    return ok,tot,fp,nn
P=Pipeline(sys.argv[1],sys.argv[2])
print('  foto 19-nov:',evaluate(P,'/mnt/user-data/uploads/767969e8-1795090835263_image.png',GT1,RACK1))
print('  foto hoy   :',evaluate(P,'/mnt/user-data/uploads/0f81bc78-image.jpg',GT2,RACK2))
for name,f,neg in [('vídeo 1','labels_v1.pkl','video_labels.pkl'),('vídeo 2','labels_v2.pkl',None),('vídeo 3','labels_v3_new.pkl',None)]:
    ok,tot,fp,nn=holdout(P,f,negs_from=neg)
    print(f'  {name} (apartado): {ok}/{tot} fichas bien ({ok/max(tot,1):.0%})'+(f' | mantel: {fp}/{nn} falsos positivos' if nn else ''))
