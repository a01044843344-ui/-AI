import json
import os
import threading
from pathlib import Path
from typing import Literal, List

import torch
import torch.nn as nn

torch.set_num_threads(1)
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data.json"
MODEL = ROOT / "models.pt"
BASELINE_FILE = ROOT / "baseline.json"

try:
    BASELINE = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
except Exception:
    BASELINE = {}

app = FastAPI(title="바카라 트리플 AI 프로 모바일 클라우드")

START_BANKROLL = 3_000_000
BET = 100_000
WINDOW = 20
MIN_TRAIN_SAMPLES = 20
MODEL_THRESHOLD = 0.53
MIN_MODEL_CONFIDENCE = 0.505
AVERAGE_CONFIDENCE = 0.525

db_lock = threading.RLock()
model_lock = threading.RLock()
training_lock = threading.Lock()
training_state = {
    "running": False,
    "trained": False,
    "samples": 0,
    "gru_validation": None,
    "transformer_validation": None,
    "error": None,
}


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


def normalize_db(d):
    defaults = default_db()
    if not isinstance(d, dict):
        d = {}
    for key, value in defaults.items():
        if key not in d:
            d[key] = value.copy() if isinstance(value, list) else value

    for key in ("shoes", "live", "predictions", "history", "shoe_settlements"):
        if not isinstance(d.get(key), list):
            d[key] = []

    try:
        d["bankroll"] = int(d.get("bankroll", START_BANKROLL))
    except Exception:
        d["bankroll"] = START_BANKROLL

    try:
        d["bet"] = int(d.get("bet", BET))
    except Exception:
        d["bet"] = BET

    try:
        d["current_shoe_start_bankroll"] = int(
            d.get("current_shoe_start_bankroll", d["bankroll"])
        )
    except Exception:
        d["current_shoe_start_bankroll"] = d["bankroll"]

    return d


def load_db():
    with db_lock:
        if not DB.exists():
            return default_db()
        try:
            return normalize_db(json.loads(DB.read_text(encoding="utf-8")))
        except Exception:
            backup = ROOT / "data_backup.json"
            try:
                if backup.exists():
                    return normalize_db(
                        json.loads(backup.read_text(encoding="utf-8"))
                    )
            except Exception:
                pass

            try:
                broken = DB.with_suffix(".broken.json")
                DB.replace(broken)
            except Exception:
                pass
            return default_db()


def save_db(data):
    normalized = normalize_db(data)
    temp = DB.with_suffix(".tmp")
    with db_lock:
        payload = json.dumps(normalized, ensure_ascii=False, indent=2)
        temp.write_text(payload, encoding="utf-8")
        os.replace(temp, DB)

        try:
            backup = ROOT / "data_backup.json"
            backup_temp = ROOT / "data_backup.tmp"
            backup_temp.write_text(payload, encoding="utf-8")
            os.replace(backup_temp, backup)
        except Exception:
            pass


def clean(items):
    return [x for x in items if x in ("P", "B")]


def encode(items):
    return [1 if x == "P" else 0 for x in clean(items)]


class GRUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(2, 4)
        self.gru = nn.GRU(4, 8, batch_first=True)
        self.output = nn.Linear(8, 1)

    def forward(self, x):
        _, hidden = self.gru(self.embedding(x))
        return self.output(hidden[-1]).squeeze(-1)


class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(2, 8)
        layer = nn.TransformerEncoderLayer(
            d_model=8,
            nhead=1,
            dim_feedforward=16,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.output = nn.Linear(8, 1)

    def forward(self, x):
        encoded = self.encoder(self.embedding(x))
        return self.output(encoded[:, -1]).squeeze(-1)


gru = GRUModel()
transformer = TransformerModel()


def build_training_data(db, window=WINDOW):
    shoes = list(db.get("shoes", []))
    live = clean(db.get("live", []))
    if len(live) > window:
        shoes.append(live)

    x_values, y_values = [], []
    for shoe in shoes:
        seq = encode(shoe)
        for idx in range(window, len(seq)):
            x_values.append(seq[idx - window:idx])
            y_values.append(seq[idx])

    if not x_values:
        return None, None

    return (
        torch.tensor(x_values, dtype=torch.long),
        torch.tensor(y_values, dtype=torch.float32),
    )


def model_sample_count(db=None):
    db = db or load_db()
    x_values, _ = build_training_data(db)
    return 0 if x_values is None else len(x_values)


def load_models():
    global gru, transformer
    if not MODEL.exists():
        return False

    try:
        checkpoint = torch.load(MODEL, map_location="cpu")
        new_gru = GRUModel()
        new_transformer = TransformerModel()
        new_gru.load_state_dict(checkpoint["gru"])
        new_transformer.load_state_dict(checkpoint["transformer"])
        new_gru.eval()
        new_transformer.eval()

        with model_lock:
            gru = new_gru
            transformer = new_transformer

        training_state.update({
            "trained": True,
            "samples": int(checkpoint.get("samples", 0)),
            "gru_validation": checkpoint.get("gru_validation"),
            "transformer_validation": checkpoint.get("transformer_validation"),
            "error": None,
        })
        return True
    except Exception as exc:
        training_state["error"] = f"모델 로드 실패: {exc}"
        try:
            MODEL.unlink()
        except Exception:
            pass
        return False


def train_models():
    global gru, transformer

    # 중복 학습 방지
    if not training_lock.acquire(blocking=False):
        return {
            "trained": training_state["trained"],
            "running": True,
            "samples": training_state["samples"],
        }

    training_state["running"] = True
    training_state["error"] = None

    try:
        db = load_db()
        x_values, y_values = build_training_data(db)
        samples = 0 if x_values is None else len(x_values)
        training_state["samples"] = samples

        if x_values is None or samples < MIN_TRAIN_SAMPLES:
            training_state.update({
                "trained": False,
                "gru_validation": None,
                "transformer_validation": None,
            })
            return {
                "trained": False,
                "running": False,
                "samples": samples,
                "reason": f"학습표본 {MIN_TRAIN_SAMPLES}개 미만",
            }

        # 시간 순서 보존: 앞 80% 학습, 뒤 20% 검증
        split = max(1, int(samples * 0.8))
        if split >= samples:
            split = samples - 1

        train_x, train_y = x_values[:split], y_values[:split]
        valid_x, valid_y = x_values[split:], y_values[split:]

        new_gru = GRUModel()
        new_transformer = TransformerModel()
        optimizer = torch.optim.Adam(
            list(new_gru.parameters()) + list(new_transformer.parameters()),
            lr=0.002,
        )
        criterion = nn.BCEWithLogitsLoss()

        new_gru.train()
        new_transformer.train()

        # 무료 Render에서 입력이 멈추지 않도록 학습량 제한
        for _ in range(3):
            optimizer.zero_grad()
            loss = (
                criterion(new_gru(train_x), train_y)
                + criterion(new_transformer(train_x), train_y)
            )
            loss.backward()
            optimizer.step()

        new_gru.eval()
        new_transformer.eval()

        with torch.no_grad():
            if len(valid_x):
                gru_accuracy = (
                    (torch.sigmoid(new_gru(valid_x)) >= 0.5) == valid_y.bool()
                ).float().mean().item()
                transformer_accuracy = (
                    (torch.sigmoid(new_transformer(valid_x)) >= 0.5)
                    == valid_y.bool()
                ).float().mean().item()
            else:
                gru_accuracy = 0.0
                transformer_accuracy = 0.0

        checkpoint = {
            "gru": new_gru.state_dict(),
            "transformer": new_transformer.state_dict(),
            "samples": samples,
            "gru_validation": gru_accuracy,
            "transformer_validation": transformer_accuracy,
        }
        temp_model = MODEL.with_suffix(".tmp")
        torch.save(checkpoint, temp_model)
        os.replace(temp_model, MODEL)

        with model_lock:
            gru = new_gru
            transformer = new_transformer

        training_state.update({
            "trained": True,
            "samples": samples,
            "gru_validation": gru_accuracy,
            "transformer_validation": transformer_accuracy,
            "error": None,
        })

        return {
            "trained": True,
            "running": False,
            "samples": samples,
            "gru_validation": gru_accuracy,
            "transformer_validation": transformer_accuracy,
        }

    except Exception as exc:
        training_state["error"] = str(exc)
        return {
            "trained": False,
            "running": False,
            "samples": training_state["samples"],
            "error": str(exc),
        }
    finally:
        training_state["running"] = False
        training_lock.release()


def schedule_training():
    if training_state["running"]:
        return
    if model_sample_count() < MIN_TRAIN_SAMPLES:
        return
    thread = threading.Thread(target=train_models, daemon=True)
    thread.start()


def stat_prob(seq):
    current = clean(seq)
    historical = load_db().get("shoes", []) + [current]
    weighted = []

    for context_length, weight in ((1, 1.0), (2, 1.5), (3, 2.0)):
        if len(current) < context_length:
            continue

        context = tuple(current[-context_length:])
        player_count = banker_count = 0

        for shoe in historical:
            series = clean(shoe)
            for idx in range(context_length, len(series)):
                if tuple(series[idx - context_length:idx]) == context:
                    if series[idx] == "P":
                        player_count += 1
                    else:
                        banker_count += 1

        probability = (player_count + 1) / (
            player_count + banker_count + 2
        )
        weighted.append((probability, weight))

    if not weighted:
        return 0.5

    return sum(value * weight for value, weight in weighted) / sum(
        weight for _, weight in weighted
    )


def predict(seq):
    series = clean(seq)

    if len(series) < 10:
        return {
            "status": "학습중",
            "final": None,
            "need": 10 - len(series),
            "probabilities": {
                "통계AI": 0.5,
                "GRU": 0.5,
                "Transformer": 0.5,
            },
            "directions": {
                "통계AI": "-",
                "GRU": "-",
                "Transformer": "-",
            },
            "confidence_pass": {
                "통계AI": False,
                "GRU": False,
                "Transformer": False,
            },
            "all_agree": False,
            "trained": training_state["trained"],
            "threshold": MODEL_THRESHOLD,
            "training": dict(training_state),
        }

    statistical_probability = stat_prob(series)
    statistical_direction = "P" if statistical_probability >= 0.5 else "B"

    # 저장된 모델이 있으면 1회 로드
    if not training_state["trained"]:
        load_models()

    if training_state["trained"] and len(series) >= WINDOW:
        input_tensor = torch.tensor(
            [encode(series)[-WINDOW:]],
            dtype=torch.long,
        )
        try:
            with model_lock, torch.no_grad():
                gru_probability = torch.sigmoid(gru(input_tensor)).item()
                transformer_probability = torch.sigmoid(
                    transformer(input_tensor)
                ).item()
        except Exception as exc:
            training_state["trained"] = False
            training_state["error"] = f"예측 실패: {exc}"
            gru_probability = transformer_probability = 0.5
    else:
        gru_probability = transformer_probability = 0.5

    probabilities = {
        "통계AI": statistical_probability,
        "GRU": gru_probability,
        "Transformer": transformer_probability,
    }

    if training_state["trained"] and len(series) >= WINDOW:
        directions = {
            key: ("P" if value >= 0.5 else "B")
            for key, value in probabilities.items()
        }
        confidence_pass = {
            key: max(value, 1 - value) >= MODEL_THRESHOLD
            for key, value in probabilities.items()
        }
    else:
        directions = {
            "통계AI": statistical_direction,
            "GRU": "-",
            "Transformer": "-",
        }
        confidence_pass = {
            "통계AI": False,
            "GRU": False,
            "Transformer": False,
        }

    all_agree = (
        training_state["trained"]
        and len(series) >= WINDOW
        and len(set(directions.values())) == 1
    )

    # 3개 모델 중 다수결 방향(2개 이상 일치)을 계산
    p_votes = sum(1 for value in directions.values() if value == "P")
    b_votes = sum(1 for value in directions.values() if value == "B")
    majority_direction = "P" if p_votes >= 2 else ("B" if b_votes >= 2 else None)

    # 각 모델이 자신이 선택한 방향에 대해 가진 확률
    selected_confidences = {
        key: (value if directions.get(key) == "P" else 1 - value)
        for key, value in probabilities.items()
        if directions.get(key) in ("P", "B")
    }

    # 다수 방향을 지지하는 모델만 따로 검사
    supporting_models = [
        key for key, value in directions.items()
        if majority_direction and value == majority_direction
    ]
    supporting_confidences = [
        selected_confidences[key]
        for key in supporting_models
        if key in selected_confidences
    ]

    strong_supporters = sum(
        1 for value in supporting_confidences
        if value >= MODEL_THRESHOLD
    )
    supporter_average = (
        sum(supporting_confidences) / len(supporting_confidences)
        if supporting_confidences else 0.0
    )
    supporter_minimum = (
        min(supporting_confidences)
        if supporting_confidences else 0.0
    )

    # 최종 기준:
    # 1) 3개 중 2개 이상 같은 방향
    # 2) 같은 방향을 지지하는 모델 중 2개 이상이 53% 이상
    # 3) 지지 모델 평균 확률도 53% 이상
    pick_allowed = (
        training_state["trained"]
        and len(series) >= WINDOW
        and majority_direction is not None
        and len(supporting_models) >= 2
        and strong_supporters >= 2
        and supporter_average >= MODEL_THRESHOLD
    )
    final = majority_direction if pick_allowed else None

    return {
        "status": "2개 이상 일치 픽" if final else "보류",
        "final": final,
        "probabilities": probabilities,
        "directions": directions,
        "confidence_pass": confidence_pass,
        "selected_confidences": selected_confidences,
        "majority_direction": majority_direction,
        "supporting_models": supporting_models,
        "strong_models": strong_supporters,
        "minimum_confidence": supporter_minimum,
        "average_confidence": supporter_average,
        "all_agree": all_agree,
        "trained": training_state["trained"],
        "threshold": MODEL_THRESHOLD,
        "training": dict(training_state),
    }


def current_stats(db=None):
    db = db or load_db()
    predictions = db.get("predictions", [])
    wins = sum(1 for item in predictions if item.get("win") is True)
    losses = sum(1 for item in predictions if item.get("win") is False)
    total = wins + losses

    return {
        "picks": total,
        "wins": wins,
        "losses": losses,
        "accuracy": wins / total if total else 0,
    }


def current_shoe_stats(db):
    current_shoe_number = len(db.get("shoes", [])) + 1
    items = [
        item
        for item in db.get("history", [])
        if item.get("shoe_no") == current_shoe_number
    ]
    picks = [
        item
        for item in items
        if item.get("pick") in ("P", "B")
        and item.get("actual") != "T"
    ]

    wins = sum(1 for item in picks if item.get("win") is True)
    losses = sum(1 for item in picks if item.get("win") is False)
    profit = sum(int(item.get("profit", 0)) for item in items)

    return {
        "rounds": len(db.get("live", [])),
        "picks": len(picks),
        "wins": wins,
        "losses": losses,
        "profit": profit,
        "start_bankroll": db.get(
            "current_shoe_start_bankroll",
            START_BANKROLL,
        ),
        "current_bankroll": db.get("bankroll", START_BANKROLL),
    }


def state_payload(db=None):
    db = db or load_db()

    try:
        prediction = predict(db.get("live", []))
    except Exception as exc:
        training_state["error"] = f"상태 계산 실패: {exc}"
        prediction = {
            "status": "보류",
            "final": None,
            "probabilities": {
                "통계AI": 0.5,
                "GRU": 0.5,
                "Transformer": 0.5,
            },
            "directions": {
                "통계AI": "-",
                "GRU": "-",
                "Transformer": "-",
            },
            "confidence_pass": {
                "통계AI": False,
                "GRU": False,
                "Transformer": False,
            },
            "all_agree": False,
            "trained": False,
            "threshold": MODEL_THRESHOLD,
            "training": dict(training_state),
        }

    return {
        "live": db.get("live", []),
        "shoes": len(db.get("shoes", [])),
        "prediction": prediction,
        "stats": current_stats(db),
        "shoe_stats": current_shoe_stats(db),
        "baseline": BASELINE,
        "bankroll": db.get("bankroll", START_BANKROLL),
        "bet": db.get("bet", BET),
        "history": db.get("history", [])[-200:],
        "shoe_settlements": db.get("shoe_settlements", [])[-50:],
        "shoe_no": len(db.get("shoes", [])) + 1,
    }


class ResultInput(BaseModel):
    result: Literal["P", "B", "T"]


class ShoeInput(BaseModel):
    results: List[Literal["P", "B", "T"]]


@app.on_event("startup")
def startup():
    load_models()
    schedule_training()


@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "index.html").read_text(encoding="utf-8")


@app.get("/state")
def state():
    return state_payload()


@app.post("/result")
def add_result(data: ResultInput, background_tasks: BackgroundTasks):
    # 입력 처리 중에는 절대로 학습하지 않는다.
    # 저장과 정산만 수행하므로 버튼이 멈추지 않는다.
    with db_lock:
        db = load_db()

        try:
            before = predict(db.get("live", []))
        except Exception:
            before = {
                "final": None,
                "all_agree": False,
            }

        result = data.result
        shoe_number = len(db.get("shoes", [])) + 1
        round_number = len(db.get("live", [])) + 1
        bankroll_before = int(db.get("bankroll", START_BANKROLL))

        record = {
            "shoe_no": shoe_number,
            "round": round_number,
            "pick": before.get("final"),
            "all_agree": bool(before.get("all_agree", False)),
            "actual": result,
            "win": None,
            "profit": 0,
            "bankroll_before": bankroll_before,
            "bankroll_after": bankroll_before,
        }

        if record["pick"] in ("P", "B") and result != "T":
            win = record["pick"] == result
            if win:
                profit = BET if record["pick"] == "P" else 95_000
            else:
                profit = -BET

            record["win"] = win
            record["profit"] = profit
            db["bankroll"] = bankroll_before + profit
            db.setdefault("predictions", []).append({
                "pick": record["pick"],
                "actual": result,
                "win": win,
                "shoe_no": shoe_number,
                "round": round_number,
            })

        db.setdefault("live", []).append(result)
        record["bankroll_after"] = int(db.get("bankroll", bankroll_before))
        db.setdefault("history", []).append(record)
        save_db(db)

    # 응답을 먼저 보낸 뒤 백그라운드에서만 재학습
    if model_sample_count(db) >= MIN_TRAIN_SAMPLES:
        background_tasks.add_task(schedule_training)

    return state_payload(db)


@app.post("/undo")
def undo():
    with db_lock:
        db = load_db()
        if not db.get("live"):
            raise HTTPException(
                status_code=400,
                detail="취소할 결과가 없습니다.",
            )

        db["live"].pop()

        if db.get("history"):
            record = db["history"].pop()
            db["bankroll"] = int(
                record.get("bankroll_before", db.get("bankroll", START_BANKROLL))
            )

            if (
                record.get("pick") in ("P", "B")
                and record.get("actual") != "T"
                and db.get("predictions")
            ):
                db["predictions"].pop()

        save_db(db)

    return state_payload(db)


@app.post("/shoe/end")
def end_shoe(background_tasks: BackgroundTasks):
    with db_lock:
        db = load_db()
        if not db.get("live"):
            raise HTTPException(
                status_code=400,
                detail="현재 슈에 입력된 결과가 없습니다.",
            )

        shoe_number = len(db.get("shoes", [])) + 1
        shoe_stats = current_shoe_stats(db)

        settlement = {
            "shoe_no": shoe_number,
            "rounds": len(db["live"]),
            "picks": shoe_stats["picks"],
            "wins": shoe_stats["wins"],
            "losses": shoe_stats["losses"],
            "profit": shoe_stats["profit"],
            "start_bankroll": db.get(
                "current_shoe_start_bankroll",
                START_BANKROLL,
            ),
            "end_bankroll": db.get("bankroll", START_BANKROLL),
        }

        db.setdefault("shoe_settlements", []).append(settlement)
        db.setdefault("shoes", []).append(list(db["live"]))
        db["live"] = []
        db["current_shoe_start_bankroll"] = db.get(
            "bankroll",
            START_BANKROLL,
        )
        save_db(db)

    background_tasks.add_task(schedule_training)

    return {
        "training": dict(training_state),
        "state": state_payload(db),
    }


@app.post("/shoe/import")
def import_shoe(data: ShoeInput, background_tasks: BackgroundTasks):
    with db_lock:
        db = load_db()
        db.setdefault("shoes", []).append(list(data.results))
        save_db(db)

    background_tasks.add_task(schedule_training)

    return {
        "shoes": len(db["shoes"]),
        "training": dict(training_state),
    }


@app.post("/train")
def train():
    return train_models()


@app.post("/reset")
def reset():
    global gru, transformer

    with db_lock:
        save_db(default_db())

    with model_lock:
        gru = GRUModel()
        transformer = TransformerModel()

    if MODEL.exists():
        try:
            MODEL.unlink()
        except Exception:
            pass

    training_state.update({
        "running": False,
        "trained": False,
        "samples": 0,
        "gru_validation": None,
        "transformer_validation": None,
        "error": None,
    })

    return {"ok": True}
