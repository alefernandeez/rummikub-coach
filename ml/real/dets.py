import sys, json, glob, cv2, numpy as np
sys.path.insert(0,'/home/claude/ft2')
from infer import Pipeline, rack_filter
size=int(sys.argv[1]); step=int(sys.argv[2]); out=sys.argv[3]
P=Pipeline('/home/claude/rummikub-coach/models/det.onnx','/home/claude/rummikub-coach/models/cls.onnx')
F=[]
for f in sorted(glob.glob('/home/claude/vid3/all/c_*.jpg'))[::step]:
    img=cv2.cvtColor(cv2.imread(f),cv2.COLOR_BGR2RGB); H,W=img.shape[:2]
    t=P.classify(img,P.detect(img,size)); rk=rack_filter(t,H,W,img); tb=[x for x in t if x not in rk]
    F.append([{k:(float(v) if isinstance(v,(float,np.floating)) else v) for k,v in d.items()} for d in tb])
json.dump(F,open(out,'w')); print(out,len(F),'fotogramas, media',round(np.mean([len(x) for x in F]),1),'detecciones')
