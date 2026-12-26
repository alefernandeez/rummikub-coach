import sys, cv2, copy, math, pickle, numpy as np
sys.path.insert(0,'.')
from infer import Pipeline, group_sets, rack_filter, apply_corrections, softmax
from models import crop_tile
N=['ne','ro','az','na','am','ve']
lab=lambda t:'J' if t['num']==0 else f"{t['num']}{N[t['color']]}"
def overlap(gt, pred):
    a=list(pred); m=0
    for x in gt:
        if x in a: a.remove(x); m+=1
    return m
GT1=[['7az','8az','9az'],['3az','4az','5az'],['6ve','6na','6ro','6am'],['4na','4ne','4ve'],['12ne','12ve','12az','12na','12am'],
 ['2am','2ne','2az','2ro','2ve'],['10na','10ro','10am'],['10ro','J','12ro','13ro'],['1am','1na','1az','1ne'],['10az','11az','12az'],
 ['6am','6na','6ne'],['12am','12ve','12ne'],['7ve','7am','7na'],['8ne','J','10ne','11ne'],['1ro','2ro','3ro']]
RACK1=['9ro']
GT2=[['8na','8ro','8am'],['9na','9ro','9az'],['10ve','10az','10ro']]
RACK2=['3ro','4az','4am','5ro','11ve','11ro','12ne','13ro']
def evaluate(P, path, GT, RACK):
    img=cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB)
    t=P.classify(img,P.detect(img,960)); rk=rack_filter(t); tb=[x for x in t if x not in rk]
    sets=[g for g in group_sets(tb) if not (len(g)==1 and g[0]['pn']<0.7)]; apply_corrections(sets)
    sig=[[lab(x) for x in g] for g in sets]
    ok_t=sum(max([overlap(s,q) for q in sig] or [0]) for s in GT); tot_t=sum(len(s) for s in GT)
    ok_r=overlap(RACK,[lab(x) for x in rk])
    fp=sum(len(q) for q in sig)-ok_t
    return f'mesa {ok_t}/{tot_t}, atril {ok_r}/{len(RACK)}, fichas sobrantes {fp}'
def eval_val(P):
    L=pickle.load(open('video_labels.pkl','rb')); ks=[k for k in sorted(L) if int(k[-7:-4])>=200]
    ok=tot=fpn=negs=0
    for k in ks:
        img=cv2.cvtColor(cv2.imread(k),cv2.COLOR_BGR2RGB); dets=P.classify(img,P.detect(img,960))
        for d in L[k]:
            near=[x for x in dets if math.hypot(x['cx']-d['cx'],x['cy']-d['cy'])<0.5*d['w']]
            if d['lab']:
                tot+=1
                if near: n,c=d['lab']; x=near[0]; ok+= x['num']==n and (n==0 or x['color']==c)
            elif d['neg']: negs+=1; fpn+= bool(near)
    return f'val vídeo: etiquetadas bien {ok}/{tot}, negativos aún detectados {fpn}/{negs}'
if __name__=='__main__':
    P=Pipeline(sys.argv[1],sys.argv[2])
    print('foto 19-nov :',evaluate(P,'/mnt/user-data/uploads/767969e8-1795090835263_image.png',GT1,RACK1))
    print('foto hoy    :',evaluate(P,'/mnt/user-data/uploads/0f81bc78-image.jpg',GT2,RACK2))
    print(eval_val(P))
