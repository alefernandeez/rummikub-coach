import sys, math, random, pickle, time, numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0,'.')
from fused import Det, Cls, load_from_onnx
from models import crop_tile, CW, CH
from train_det import targets, focal
torch.set_num_threads(2); random.seed(0); np.random.seed(0); torch.manual_seed(0)
to_t=lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().permute(0,3,1,2)/255.0-0.5
HOLD={'a':200,'b':110,'c':220}
VL={}
old=pickle.load(open('video_labels.pkl','rb'))
for v,f in [('v1','labels_v1.pkl'),('v2','labels_v2.pkl'),('v3','labels_v3_new.pkl')]:
    L=pickle.load(open(f,'rb'))
    for k,ds in L.items():
        for d in ds: d['neg']=False            # negativos del modelo nuevo: no fiables
        if v=='v1' and k in old:                # negativos revisados del primer etiquetado
            pos=[d for d in ds if d['lab']]
            for o in old[k]:
                if o['neg'] and all(((o['cx']-p['cx'])**2+(o['cy']-p['cy'])**2)**.5>1.5*max(o['w'],p['w']) for p in pos):
                    ds.append(dict(o,lab=None,neg=True))
        VL[k]=ds
fid=lambda k:(k.split('/')[-1][0], int(k[-7:-4]))
train_keys=[k for k in sorted(VL) if fid(k)[1]<HOLD[fid(k)[0]]]
det_keys=[k for k in train_keys if fid(k)[0] in 'ac']
print('fotogramas de entrenamiento',len(train_keys),'(detector',len(det_keys),')',flush=True)
SL=pickle.load(open('syn/labels.pkl','rb')); syn=sorted(SL)
cls=load_from_onnx(Cls(),'/home/claude/rummikub-coach/models/cls.onnx')
# ---------- recortes ----------
X=[];N=[];C=[];FL=[];W=[]
def jit_crop(img,d,a,flip=False,k=1.0):
    a2=a+random.gauss(0,0.1)+(math.pi if flip else 0); w=d['w']*math.exp(random.gauss(0,0.1))
    return crop_tile(img,d['cx']+random.gauss(0,.06*d['w']),d['cy']+random.gauss(0,.06*d['w']),math.cos(a2),math.sin(a2),w)
cls.eval()
for k in train_keys:
    img=cv2.cvtColor(cv2.imread(k),cv2.COLOR_BGR2RGB)
    for d in VL[k]:
        if d['lab']:
            n,c=d['lab']; a=math.atan2(d['uy'],d['ux'])
            # orientación: la que más probabilidad da a la etiqueta
            with torch.no_grad():
                pr=[torch.softmax(cls(to_t(crop_tile(img,d['cx'],d['cy'],math.cos(a+q),math.sin(a+q),d['w'])[None]))[0],1)[0,n].item() for q in (0,math.pi)]
            if pr[1]>pr[0]: a+=math.pi
            for r in range(4):
                fl=random.random()<0.2
                X.append(jit_crop(img,d,a,fl)); N.append(n); C.append(c if n!=0 else -1); FL.append(int(fl)); W.append(3.0)
        elif d['neg']:
            a=math.atan2(d['uy'],d['ux'])
            for r in range(3): X.append(jit_crop(img,d,a)); N.append(14); C.append(-1); FL.append(-1); W.append(2.0)
nreal=len(X); print('recortes reales',nreal,flush=True)
for k in random.sample(syn,500):
    img=cv2.cvtColor(cv2.imread('syn/'+k),cv2.COLOR_BGR2RGB)
    for cx,cy,ux,uy,w,num,col in SL[k]:
        d=dict(cx=cx,cy=cy,w=w); fl=random.random()<0.2
        X.append(jit_crop(img,d,math.atan2(uy,ux),fl)); N.append(int(num)); C.append(int(col)); FL.append(int(fl)); W.append(1.0)
    S=img.shape[0]
    for _ in range(3):   # negativos sintéticos
        cx,cy=random.uniform(0,S),random.uniform(0,S)
        if len(SL[k]) and np.min(np.hypot(SL[k][:,0]-cx,SL[k][:,1]-cy))<np.median(SL[k][:,4])*0.5: continue
        a=random.uniform(0,6.28); X.append(crop_tile(img,cx,cy,math.cos(a),math.sin(a),float(np.median(SL[k][:,4])) if len(SL[k]) else 40)); N.append(14); C.append(-1); FL.append(-1); W.append(1.0)
X=np.stack(X); N=np.array(N); C=np.array(C); FL=np.array(FL); Wt=torch.tensor(W)
print('recortes totales',len(X),flush=True)
opt=torch.optim.AdamW(cls.parameters(),3e-4,weight_decay=1e-4)
for ep in range(5):
    cls.train(); perm=np.random.permutation(len(X)); t0=time.time()
    for b in range(0,len(X)-127,128):
        idx=perm[b:b+128]; x=to_t(X[idx]); x=x*torch.empty(len(idx),1,1,1).uniform_(0.75,1.25)+torch.empty(len(idx),3,1,1).uniform_(-0.08,0.08)
        n,c,f=cls(x); w=Wt[idx]
        ln=(F.cross_entropy(n,torch.from_numpy(N[idx]),reduction='none')*w).sum()/w.sum()
        tc=torch.from_numpy(C[idx]); m=tc>=0; lc=(F.cross_entropy(c[m],tc[m],reduction='none')*w[m]).sum()/w[m].sum() if m.any() else 0
        l=ln+lc+0.5*F.cross_entropy(f,torch.from_numpy(FL[idx]),ignore_index=-1)
        opt.zero_grad(); l.backward(); opt.step()
    print('cls ep',ep,f'{time.time()-t0:.0f}s',flush=True)
torch.save(cls.state_dict(),'cls_all.pt'); del X
# ---------- detector ----------
det=load_from_onnx(Det(),'/home/claude/rummikub-coach/models/det.onnx')
R=[]
for k in det_keys:
    img=cv2.cvtColor(cv2.imread(k),cv2.COLOR_BGR2RGB); s=960/max(img.shape[:2]); img=cv2.resize(img,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    pos=[d for d in VL[k] if d['lab']]; unk=[d for d in VL[k] if not d['lab'] and not d['neg']]
    lab=np.array([[d['cx']*s,d['cy']*s,d['ux'],d['uy'],d['w']*s,0,0] for d in pos],np.float32).reshape(-1,7)
    R.append((img,lab,[(d['cx']*s,d['cy']*s,d['w']*s) for d in unk]))
def real_crop():
    img,lab,unk=random.choice(R); H,Wd=img.shape[:2]; S=512
    x0=random.randint(0,max(0,Wd-S)); y0=random.randint(int(H*0.45),max(int(H*0.45),H-S))   # zona cercana: todo conocido
    c=np.full((S,S,3),128,np.uint8); sub=img[y0:y0+S,x0:x0+S]; c[:sub.shape[0],:sub.shape[1]]=sub
    l=lab.copy(); l[:,0]-=x0; l[:,1]-=y0; l=l[(l[:,0]>=0)&(l[:,0]<S)&(l[:,1]>=0)&(l[:,1]<S)]
    mask=np.ones((S//4,S//4),np.float32)
    for cx,cy,w in unk:   # fichas desconocidas: no penalizar
        cx-=x0; cy-=y0
        if -w<cx<S+w and -w<cy<S+w: cv2.circle(mask,(int(cx/4),int(cy/4)),max(2,int(w/4)),0,-1)
    return c,l,mask
opt=torch.optim.AdamW(det.parameters(),3e-4,weight_decay=1e-4); t0=time.time()
for st in range(600):
    xs=[];hs=[];gs=[];ms=[];um=[];mk=[]
    for i in range(8):
        if i<4: im,lb,mask=real_crop(); real=1
        else:
            k=random.choice(syn); im=cv2.cvtColor(cv2.imread('syn/'+k),cv2.COLOR_BGR2RGB); lb=SL[k]; mask=np.ones((128,128),np.float32); real=0
        hm,reg,msk=targets(lb,512); xs.append(im); hs.append(hm); gs.append(reg); ms.append(msk); um.append(1.0); mk.append(mask)
    X_=to_t(np.stack(xs)); H_=torch.from_numpy(np.stack(hs)); G_=torch.from_numpy(np.stack(gs)); M_=torch.from_numpy(np.stack(ms)); K_=torch.from_numpy(np.stack(mk))
    out=det(X_)
    p=torch.sigmoid(out[:,0]).clamp(1e-4,1-1e-4); pos=H_.eq(1).float()
    lh=-((torch.log(p)*(1-p)**2*pos + torch.log(1-p)*p**2*(1-H_)**4*(1-pos))*K_).sum()/pos.sum().clamp(min=1)
    up=out[:,1:3]; up=up/(up.norm(dim=1,keepdim=True)+1e-6); m=M_.unsqueeze(1)
    lu=((up-G_[:,:2]).abs()*m).sum()/(m.sum()*2+1); lw=((out[:,3:4]-G_[:,2:3]).abs()*m).sum()/(m.sum()+1)
    l=lh+2*lu+lw; opt.zero_grad(); l.backward(); opt.step()
    if st%75==0: print('det',st,round(lh.item(),3),round(lu.item(),3),round(lw.item(),3),f'{time.time()-t0:.0f}s',flush=True)
torch.save(det.state_dict(),'det_all.pt')
for name,model,shape,ins,outs in [('det',det,(1,3,480,640),['x'],['y']),('cls',cls,(2,3,CH,CW),['x'],['num','col','flip'])]:
    model.eval(); dyn={'x':{0:'n'} if name=='cls' else {2:'h',3:'w'}}
    for o in outs: dyn[o]={0:'n'} if name=='cls' else {2:'h4',3:'w4'}
    torch.onnx.export(model,torch.zeros(*shape),f'{name}_all.onnx',input_names=ins,output_names=outs,dynamic_axes=dyn,opset_version=17,dynamo=False)
print('fin',flush=True)
