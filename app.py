import json
from pathlib import Path
from typing import Literal, List
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data.json"
MODEL = ROOT / "models.pt"
BASELINE = json.loads((ROOT / "baseline.json").read_text(encoding="utf-8"))

app = FastAPI(title="바카라 트리플 AI 프로 모바일 클라우드")

START_BANKROLL = 3_000_000
BET = 100_000

def default_db():
    return {
        "shoes": [],
        "live": [],
        "predictions": [],
        "bankroll": START_BANKROLL,
        "bet": BET,
        "history": [],
        "shoe_settlements": [],
        "current_shoe_start_bankroll": START_BANKROLL,
    }

def load_db():
    if DB.exists():
        d = json.loads(DB.read_text(encoding="utf-8"))
        defaults = default_db()
        for k, v in defaults.items():
            d.setdefault(k, v)
        if not isinstance(d.get("shoe_settlements"), list):
            d["shoe_settlements"] = []
        return d
    return default_db()

def save_db(x):
    DB.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf-8")

def clean(s):
    return [x for x in s if x in ("P", "B")]

def encode(s):
    return [1 if x == "P" else 0 for x in clean(s)]

class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = nn.Embedding(2, 8)
        self.r = nn.GRU(8, 24, batch_first=True)
        self.f = nn.Linear(24, 1)

    def forward(self, x):
        _, h = self.r(self.e(x))
        return self.f(h[-1]).squeeze(-1)

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = nn.Embedding(2, 16)
        layer = nn.TransformerEncoderLayer(16, 2, 32, batch_first=True)
        self.t = nn.TransformerEncoder(layer, 2)
        self.f = nn.Linear(16, 1)

    def forward(self, x):
        return self.f(self.t(self.e(x))[:, -1]).squeeze(-1)

gru = GRU()
trf = Transformer()

def make_xy(shoes, w=20):
    X, Y = [], []
    for sh in shoes:
        s = encode(sh)
        for i in range(w, len(s)):
            X.append(s[i-w:i])
            Y.append(s[i])
    if not X:
        return None, None
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.float32)

def train_models(min_samples=20):
    d = load_db()

    # 완료된 슈 + 현재 진행 중인 슈의 "이미 나온 결과"만 학습에 사용
    # 다음 판의 정답을 미리 보는 데이터 누수는 없음.
    training_shoes = list(d["shoes"])
    if len(clean(d.get("live", []))) >= 21:
        training_shoes.append(d["live"])

    X, Y = make_xy(training_shoes)
    samples = 0 if X is None else len(X)

    if X is None or samples < min_samples:
        return {
            "trained": False,
            "samples": samples,
            "reason": f"학습표본 {min_samples}개 미만",
        }

    # 데이터가 적을 때도 검증셋이 최소 1개는 남도록 분리
    if samples >= 10:
        cut = min(samples - 1, max(1, int(samples * 0.8)))
    else:
        cut = samples

    xt, yt = X[:cut], Y[:cut]
    xv, yv = X[cut:], Y[cut:]

    # 매 학습 때 모델을 새로 초기화해 이전 학습 찌꺼기 누적을 방지
    global gru, trf
    gru = GRU()
    trf = Transformer()

    opt = torch.optim.Adam(list(gru.parameters()) + list(trf.parameters()), lr=0.002)
    loss = nn.BCEWithLogitsLoss()

    gru.train()
    trf.train()
    for _ in range(30):
        opt.zero_grad()
        l = loss(gru(xt), yt) + loss(trf(xt), yt)
        l.backward()
        opt.step()

    gru.eval()
    trf.eval()

    with torch.no_grad():
        if len(xv):
            ga = ((torch.sigmoid(gru(xv)) >= 0.5) == yv.bool()).float().mean().item()
            ta = ((torch.sigmoid(trf(xv)) >= 0.5) == yv.bool()).float().mean().item()
        else:
            ga = ta = 0.0

    torch.save({
        "gru": gru.state_dict(),
        "trf": trf.state_dict(),
        "samples": samples,
        "gru_validation": ga,
        "transformer_validation": ta,
    }, MODEL)

    return {
        "trained": True,
        "samples": samples,
        "gru_validation": ga,
        "transformer_validation": ta,
    }

def load_models():
    global gru, trf
    if not MODEL.exists():
        return False
    try:
        z = torch.load(MODEL, map_location="cpu")
        gru.load_state_dict(z["gru"])
        trf.load_state_dict(z["trf"])
        gru.eval()
        trf.eval()
        return True
    except Exception:
        # 손상되었거나 코드 변경으로 호환되지 않는 모델 파일은 삭제 후 재학습 가능하게 처리
        try:
            MODEL.unlink()
        except Exception:
            pass
        return False

def ensure_models():
    """모델 파일이 없을 때 저장된 결과로 자동 재학습한다."""
    if load_models():
        return True
    result = train_models(min_samples=20)
    return bool(result.get("trained"))

def stat_prob(seq):
    s = clean(seq)
    hist = load_db()["shoes"] + [s]
    vals = []
    for k, w in [(1, 1.0), (2, 1.5), (3, 2.0)]:
        if len(s) < k:
            continue
        ctx = tuple(s[-k:])
        p = b = 0
        for sh in hist:
            q = clean(sh)
            for i in range(k, len(q)):
                if tuple(q[i-k:i]) == ctx:
                    if q[i] == "P":
                        p += 1
                    else:
                        b += 1
        vals.append(((p + 1) / (p + b + 2), w))
    return sum(v * w for v, w in vals) / sum(w for _, w in vals) if vals else 0.5

def predict(seq, min_hands=10, stat_threshold=0.58, model_threshold=0.54):
    s = clean(seq)

    if len(s) < min_hands:
        return {
            "status": "학습중",
            "final": None,
            "need": min_hands - len(s),
            "probabilities": {"통계AI": 0.5, "GRU": 0.5, "Transformer": 0.5},
            "directions": {"통계AI": "-", "GRU": "-", "Transformer": "-"},
            "confidence_pass": {"통계AI": False, "GRU": False, "Transformer": False},
            "all_agree": False,
            "trained": False,
            "threshold": model_threshold,
        }

    sp = stat_prob(s)
    stat_dir = "P" if sp >= 0.5 else "B"
    stat_conf = max(sp, 1 - sp)

    # 모델이 없으면 현재까지 저장된 결과로 자동 학습 시도
    ready = ensure_models()

    if ready and len(s) >= 20:
        x = torch.tensor([encode(s)[-20:]], dtype=torch.long)
        with torch.no_grad():
            gp = torch.sigmoid(gru(x)).item()
            tp = torch.sigmoid(trf(x)).item()

        probs = {"통계AI": sp, "GRU": gp, "Transformer": tp}
        dirs = {k: "P" if v >= 0.5 else "B" for k, v in probs.items()}
        conf = {k: max(v, 1-v) >= model_threshold for k, v in probs.items()}

        p_votes = sum(1 for v in dirs.values() if v == "P")
        majority = "P" if p_votes >= 2 else "B"
        all_agree = len(set(dirs.values())) == 1

        # 최종 픽은 반드시 3개 모델 방향이 모두 일치하고,
        # 세 모델 모두 신뢰도 기준을 통과한 경우에만 제공
        final = majority if (all_agree and all(conf.values())) else None

        return {
            "status": "3개 일치 픽" if final else "보류",
            "final": final,
            "probabilities": probs,
            "directions": dirs,
            "confidence_pass": conf,
            "all_agree": all_agree,
            "trained": True,
            "threshold": model_threshold,
        }

    # 아직 딥러닝 모델 학습표본이 부족한 동안에는 통계 AI만 사용
    final = stat_dir if stat_conf >= stat_threshold else None
    return {
        "status": "통계 AI 픽" if final else "보류",
        "final": final,
        "probabilities": {"통계AI": sp, "GRU": 0.5, "Transformer": 0.5},
        "directions": {"통계AI": stat_dir, "GRU": "-", "Transformer": "-"},
        "confidence_pass": {
            "통계AI": stat_conf >= stat_threshold,
            "GRU": False,
            "Transformer": False,
        },
        "all_agree": False,
        "trained": False,
        "threshold": stat_threshold,
    }

def current_stats(d=None):
    d = d or load_db()
    p = d["predictions"]
    wins = sum(1 for x in p if x["win"])
    losses = len(p) - wins
    return {
        "picks": len(p),
        "wins": wins,
        "losses": losses,
        "accuracy": wins / len(p) if p else 0,
    }

def current_shoe_stats(d):
    items = [x for x in d["history"] if x.get("shoe_no") == len(d["shoes"]) + 1]
    picks = [x for x in items if x.get("pick") and x.get("actual") != "T"]
    wins = sum(1 for x in picks if x.get("win") is True)
    losses = sum(1 for x in picks if x.get("win") is False)
    profit = sum(int(x.get("profit", 0)) for x in items)
    return {
        "rounds": len(d["live"]),
        "picks": len(picks),
        "wins": wins,
        "losses": losses,
        "profit": profit,
        "start_bankroll": d["current_shoe_start_bankroll"],
        "current_bankroll": d["bankroll"],
    }

def state_payload(d=None):
    d = d or load_db()
    return {
        "live": d["live"],
        "shoes": len(d["shoes"]),
        "prediction": predict(d["live"]),
        "stats": current_stats(d),
        "shoe_stats": current_shoe_stats(d),
        "baseline": BASELINE,
        "bankroll": d["bankroll"],
        "bet": d["bet"],
        "history": d["history"][-200:],
        "shoe_settlements": d["shoe_settlements"][-50:],
        "shoe_no": len(d["shoes"]) + 1,
    }

class R(BaseModel):
    result: Literal["P", "B", "T"]

class S(BaseModel):
    results: List[Literal["P", "B", "T"]]

@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "index.html").read_text(encoding="utf-8")

@app.get("/state")
def state():
    return state_payload()

@app.post("/result")
def add_result(x: R):
    d = load_db()
    result = x.result.upper()

    if result not in ["P", "B", "T"]:
        raise HTTPException(status_code=400, detail="결과는 P, B, T 중 하나여야 합니다.")

    # 1) 결과 저장은 AI 계산과 분리해서 반드시 먼저 처리
    try:
        before = predict(d["live"])
    except Exception:
        # 예측 엔진 오류가 나도 입력 저장은 막지 않음
        before = {
            "status": "보류",
            "final": None,
            "probabilities": {"통계AI": 0.5, "GRU": 0.5, "Transformer": 0.5},
            "directions": {"통계AI": "-", "GRU": "-", "Transformer": "-"},
            "confidence_pass": {"통계AI": False, "GRU": False, "Transformer": False},
            "all_agree": False,
            "trained": False,
        }

    d["live"].append(result)

    # 기존 히스토리/정산 기록은 최대한 유지
    try:
        record = {
            "hand": len(d["live"]),
            "pick": before.get("final"),
            "actual": result,
            "all_agree": before.get("all_agree", False),
        }
        d.setdefault("history", []).append(record)
    except Exception:
        pass

    # 가장 중요한 부분: 먼저 저장
    save_db(d)

    # 2) AI 재학습 실패는 입력 실패로 처리하지 않음
    try:
        pb_count = len(clean(d["live"]))
        if pb_count >= 25 and pb_count % 10 == 5:
            train_models(min_samples=20)
    except Exception:
        pass

    # 3) 응답 계산도 실패하면 저장된 현재 상태를 최소 형식으로 반환
    try:
        return state_payload(load_db())
    except Exception:
        return {
            "ok": True,
            "live": d["live"],
            "message": "결과는 정상 저장되었습니다. AI 상태 계산 중 오류가 발생했습니다.",
        }

@app.post("/undo")
def undo():
    d = load_db()
    if not d["live"]:
        raise HTTPException(status_code=400, detail="취소할 결과가 없습니다.")

    d["live"].pop()

    if d["history"]:
        rec = d["history"].pop()
        d["bankroll"] = rec.get("bankroll_before", d["bankroll"])
        if rec.get("pick") and rec.get("actual") != "T" and d["predictions"]:
            d["predictions"].pop()

    save_db(d)
    return state_payload(d)

@app.post("/shoe/end")
def end_shoe():
    d = load_db()
    if not d["live"]:
        raise HTTPException(status_code=400, detail="현재 슈에 입력된 결과가 없습니다.")

    shoe_no = len(d["shoes"]) + 1
    shoe_stats = current_shoe_stats(d)

    settlement = {
        "shoe_no": shoe_no,
        "rounds": len(d["live"]),
        "picks": shoe_stats["picks"],
        "wins": shoe_stats["wins"],
        "losses": shoe_stats["losses"],
        "profit": shoe_stats["profit"],
        "start_bankroll": d["current_shoe_start_bankroll"],
        "end_bankroll": d["bankroll"],
    }

    d["shoe_settlements"].append(settlement)
    d["shoes"].append(d["live"])
    d["live"] = []
    d["current_shoe_start_bankroll"] = d["bankroll"]
    save_db(d)

    training = train_models()
    return {"training": training, "state": state_payload(load_db())}

@app.post("/shoe/import")
def import_shoe(x: S):
    d = load_db()
    d["shoes"].append(x.results)
    save_db(d)
    training = train_models(min_samples=20)
    return {"shoes": len(d["shoes"]), "training": training}

@app.post("/train")
def train():
    return train_models()

@app.post("/reset")
def reset():
    save_db(default_db())
    if MODEL.exists():
        MODEL.unlink()
    return {"ok": True}
