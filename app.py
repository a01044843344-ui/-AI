
import json
from pathlib import Path
from typing import Literal, List
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT=Path(__file__).resolve().parent
DB=ROOT/"data.json"
MODEL=ROOT/"models.pt"
BASELINE=json.loads((ROOT/"baseline.json").read_text(encoding="utf-8"))
app=FastAPI(title="바카라 트리플 AI 프로 모바일 클라우드")

def load_db():
    if DB.exists(): return json.loads(DB.read_text(encoding="utf-8"))
    return {"shoes":[],"live":[],"predictions":[],"bankroll":3000000,"bet":100000}
def save_db(x): DB.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf-8")
def clean(s): return [x for x in s if x in ("P","B")]
def encode(s): return [1 if x=="P" else 0 for x in clean(s)]

class GRU(nn.Module):
    def __init__(self):
        super().__init__(); self.e=nn.Embedding(2,8); self.r=nn.GRU(8,24,batch_first=True); self.f=nn.Linear(24,1)
    def forward(self,x):
        _,h=self.r(self.e(x)); return self.f(h[-1]).squeeze(-1)

class Transformer(nn.Module):
    def __init__(self):
        super().__init__(); self.e=nn.Embedding(2,16)
        layer=nn.TransformerEncoderLayer(16,2,32,batch_first=True)
        self.t=nn.TransformerEncoder(layer,2); self.f=nn.Linear(16,1)
    def forward(self,x): return self.f(self.t(self.e(x))[:,-1]).squeeze(-1)

gru=GRU(); trf=Transformer()

def make_xy(shoes,w=20):
    X=[];Y=[]
    for sh in shoes:
        s=encode(sh)
        for i in range(w,len(s)):
            X.append(s[i-w:i]);Y.append(s[i])
    if not X:return None,None
    return torch.tensor(X,dtype=torch.long),torch.tensor(Y,dtype=torch.float32)

def train_models():
    d=load_db(); X,Y=make_xy(d["shoes"])
    if X is None or len(X)<100:
        return {"trained":False,"samples":0 if X is None else len(X),"reason":"실제 순서 학습표본 100개 미만"}
    cut=max(1,int(len(X)*.8)); xt,yt=X[:cut],Y[:cut]; xv,yv=X[cut:],Y[cut:]
    opt=torch.optim.Adam(list(gru.parameters())+list(trf.parameters()),lr=.002)
    loss=nn.BCEWithLogitsLoss()
    gru.train();trf.train()
    for _ in range(40):
        opt.zero_grad(); l=loss(gru(xt),yt)+loss(trf(xt),yt); l.backward();opt.step()
    torch.save({"gru":gru.state_dict(),"trf":trf.state_dict()},MODEL)
    gru.eval();trf.eval()
    with torch.no_grad():
        ga=((torch.sigmoid(gru(xv))>=.5)==yv.bool()).float().mean().item() if len(xv) else 0
        ta=((torch.sigmoid(trf(xv))>=.5)==yv.bool()).float().mean().item() if len(xv) else 0
    return {"trained":True,"samples":len(X),"gru_validation":ga,"transformer_validation":ta}

def load_models():
    if not MODEL.exists(): return False
    z=torch.load(MODEL,map_location="cpu")
    gru.load_state_dict(z["gru"]);trf.load_state_dict(z["trf"])
    gru.eval();trf.eval();return True

def stat_prob(seq):
    s=clean(seq); hist=load_db()["shoes"]+[s]; vals=[]
    for k,w in [(1,1.0),(2,1.5),(3,2.0)]:
        if len(s)<k: continue
        ctx=tuple(s[-k:]);p=b=0
        for sh in hist:
            q=clean(sh)
            for i in range(k,len(q)):
                if tuple(q[i-k:i])==ctx:
                    if q[i]=="P":p+=1
                    else:b+=1
        vals.append(((p+1)/(p+b+2),w))
    return sum(v*w for v,w in vals)/sum(w for _,w in vals) if vals else .5

def predict(seq,min_hands=10,threshold=.54):
    s=clean(seq)
    if len(s)<min_hands:return {"status":"학습중","final":None,"need":min_hands-len(s)}
    sp=stat_prob(s); ready=load_models()
    if ready and len(s)>=20:
        x=torch.tensor([encode(s)[-20:]],dtype=torch.long)
        with torch.no_grad():
            gp=torch.sigmoid(gru(x)).item(); tp=torch.sigmoid(trf(x)).item()
    else:
        gp=tp=.5
    probs={"통계AI":sp,"GRU":gp,"Transformer":tp}
    dirs={k:"P" if v>=.5 else "B" for k,v in probs.items()}
    conf={k:max(v,1-v)>=threshold for k,v in probs.items()}
    unanimous=len(set(dirs.values()))==1
    final=next(iter(dirs.values())) if ready and unanimous and all(conf.values()) else None
    return {"status":"픽" if final else "보류","final":final,"probabilities":probs,"directions":dirs,
            "confidence_pass":conf,"unanimous":unanimous,"trained":ready,"threshold":threshold}

def current_stats():
    p=load_db()["predictions"]; wins=sum(1 for x in p if x["win"]); losses=len(p)-wins
    return {"picks":len(p),"wins":wins,"losses":losses,"accuracy":wins/len(p) if p else 0}

class R(BaseModel): result:Literal["P","B","T"]
class S(BaseModel): results:List[Literal["P","B","T"]]

@app.get("/",response_class=HTMLResponse)
def home(): return (ROOT/"index.html").read_text(encoding="utf-8")

@app.get("/state")
def state():
    d=load_db()
    return {"live":d["live"],"shoes":len(d["shoes"]),"prediction":predict(d["live"]),
            "stats":current_stats(),"baseline":BASELINE}

@app.post("/result")
def result(x:R):
    d=load_db(); before=predict(d["live"])
    if before.get("final") and x.result!="T":
        win=before["final"]==x.result
        d["predictions"].append({"pick":before["final"],"actual":x.result,"win":win})
        d["bankroll"] += (100000 if win and before["final"]=="P" else 95000 if win else -100000)
    d["live"].append(x.result); save_db(d)
    return state()

@app.post("/shoe/end")
def end_shoe():
    d=load_db()
    if d["live"]: d["shoes"].append(d["live"])
    d["live"]=[]; save_db(d)
    return {"training":train_models(),"state":state()}

@app.post("/shoe/import")
def import_shoe(x:S):
    d=load_db();d["shoes"].append(x.results);save_db(d)
    return {"shoes":len(d["shoes"])}

@app.post("/train")
def train(): return train_models()

@app.post("/reset")
def reset():
    save_db({"shoes":[],"live":[],"predictions":[],"bankroll":3000000,"bet":100000})
    if MODEL.exists(): MODEL.unlink()
    return {"ok":True}
