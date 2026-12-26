import numpy as np, onnx, torch, torch.nn as nn, torch.nn.functional as F
from onnx import numpy_helper
def cr(i,o,s=1,d=1): return nn.Sequential(nn.Conv2d(i,o,3,s,d,dilation=d,bias=True), nn.ReLU(inplace=True))
class Det(nn.Module):
    def __init__(s):
        super().__init__()
        s.e1=nn.Sequential(cr(3,16,2),cr(16,16)); s.e2=nn.Sequential(cr(16,32,2),cr(32,32)); s.e3=nn.Sequential(cr(32,64,2),cr(64,64))
        s.e4=nn.Sequential(cr(64,96,2),cr(96,96),cr(96,96,d=2)); s.e5=nn.Sequential(cr(96,128,2),cr(128,128,d=2))
        s.d4=cr(224,96); s.d3=cr(160,64); s.d2=cr(96,48); s.head=nn.Sequential(cr(48,48),nn.Conv2d(48,4,1))
    def forward(s,x):
        e1=s.e1(x);e2=s.e2(e1);e3=s.e3(e2);e4=s.e4(e3);e5=s.e5(e4)
        up=lambda a,b:F.interpolate(a,size=b.shape[-2:],mode='bilinear',align_corners=False)
        d4=s.d4(torch.cat([up(e5,e4),e4],1)); d3=s.d3(torch.cat([up(d4,e3),e3],1)); d2=s.d2(torch.cat([up(d3,e2),e2],1))
        return s.head(d2)
class Cls(nn.Module):
    def __init__(s):
        super().__init__()
        s.f=nn.Sequential(cr(3,32),nn.MaxPool2d(2),cr(32,48),nn.MaxPool2d(2),cr(48,64),nn.MaxPool2d(2),cr(64,96),nn.MaxPool2d(2),cr(96,96))
        s.fc=nn.Sequential(nn.Flatten(),nn.Linear(96*12,192),nn.ReLU(inplace=True),nn.Dropout(0.2))
        s.num=nn.Linear(192,15); s.col=nn.Linear(192,6); s.flip=nn.Linear(192,2)
    def forward(s,x):
        h=s.fc(s.f(x)); return s.num(h),s.col(h),s.flip(h)
def load_from_onnx(model, path):
    m=onnx.load(path); init={i.name:numpy_helper.to_array(i) for i in m.graph.initializer}
    convs=[n for n in m.graph.node if n.op_type=='Conv']; gemms=[n for n in m.graph.node if n.op_type=='Gemm']
    tconv=[l for l in model.modules() if isinstance(l,nn.Conv2d)]; tlin=[model.fc[1],model.num,model.col,model.flip] if isinstance(model,Cls) else []
    assert len(convs)==len(tconv), (len(convs),len(tconv))
    for n,l in zip(convs,tconv):
        l.weight.data=torch.from_numpy(init[n.input[1]].copy()); l.bias.data=torch.from_numpy(init[n.input[2]].copy())
    if tlin:
        byname={'fc.1':model.fc[1],'num':model.num,'col':model.col,'flip':model.flip}
        for n in gemms:
            w=n.input[1]; key=w.rsplit('.',1)[0]; lyr=byname[key]
            lyr.weight.data=torch.from_numpy(init[w].copy()); lyr.bias.data=torch.from_numpy(init[n.input[2]].copy())
    return model
