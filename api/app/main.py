"""
RL Reward Lab API（FastAPI）。

只負責：接收提交、寫入 run 資料夾、查詢狀態/曲線/影片/排行榜。
真正的訓練由 scheduler 啟動 trainer 容器執行。
"""
import ast
import json
import os
import random
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from common import db
from common.catalog import ENVS, public_catalog

MAX_ACTIVE_PER_USER = int(os.environ.get("RLAB_MAX_ACTIVE_PER_USER", "2"))
MAX_CODE_BYTES = 20_000
USER_RE = re.compile(r"^[\w\-一-鿿 ]{1,24}$")

app = FastAPI(title="RL Reward Lab")
db.init()


# ------------------------------------------------------------------ helpers
def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _get_run(run_id):
    with db.connect() as c:
        r = db.row_to_dict(c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone())
    if not r:
        raise HTTPException(404, "找不到這次訓練")
    return r


def _check_code(code):
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        raise HTTPException(400, f"程式碼太長（上限 {MAX_CODE_BYTES // 1000} KB）")
    try:
        tree = ast.parse(code, filename="reward.py")
    except SyntaxError as e:
        raise HTTPException(400, f"語法錯誤（第 {e.lineno} 行）：{e.msg}")
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    if "reward_function" not in names:
        raise HTTPException(400, "找不到 def reward_function(params):")


# ------------------------------------------------------------------- models
class RunCreate(BaseModel):
    user: str
    env_id: str
    algo: str
    code: str
    timesteps: int | None = None
    seed: int | None = None
    parent_id: int | None = None
    note: str = Field(default="", max_length=200)


# ------------------------------------------------------------------- routes
@app.get("/api/catalog")
def catalog():
    return public_catalog()


@app.post("/api/runs")
def create_run(body: RunCreate):
    user = body.user.strip()
    if not USER_RE.match(user):
        raise HTTPException(400, "暱稱需為 1–24 個字（中英文、數字、底線、連字號）")
    spec = ENVS.get(body.env_id)
    if not spec:
        raise HTTPException(400, "未知的環境")
    if body.algo not in spec["algos"]:
        raise HTTPException(400, f"{spec['title']} 不支援 {body.algo}")
    algo_cfg = spec["algos"][body.algo]
    from common.catalog import MAX_TIMESTEPS_MULTIPLIER
    max_steps = algo_cfg["timesteps"] * MAX_TIMESTEPS_MULTIPLIER
    timesteps = body.timesteps or algo_cfg["timesteps"]
    if not (1_000 <= timesteps <= max_steps):
        raise HTTPException(400, f"訓練步數需介於 1,000 ~ {max_steps:,}")
    _check_code(body.code)

    if body.parent_id is not None:
        p = _get_run(body.parent_id)
        if p["status"] != "succeeded" or p["env_id"] != body.env_id or p["algo"] != body.algo:
            raise HTTPException(400, "只能接續「同環境、同演算法、已成功完成」的訓練")

    seed = body.seed if body.seed is not None else random.randint(0, 2**31 - 1)
    with db.connect() as c:
        active = c.execute(
            f"SELECT COUNT(*) FROM runs WHERE user=? AND status IN ({','.join('?' * len(db.ACTIVE))})",
            (user, *db.ACTIVE)).fetchone()[0]
        if active >= MAX_ACTIVE_PER_USER:
            raise HTTPException(429, f"每人最多同時 {MAX_ACTIVE_PER_USER} 個排隊或進行中的訓練")
        cur = c.execute(
            "INSERT INTO runs (user, env_id, algo, timesteps, seed, parent_id, note, status, created_at)"
            " VALUES (?,?,?,?,?,?,?, 'queued', ?)",
            (user, body.env_id, body.algo, timesteps, seed, body.parent_id, body.note, db.now()))
        run_id = cur.lastrowid

    d = db.run_dir(run_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / "reward.py").write_text(body.code, encoding="utf-8")
    (d / "config.json").write_text(json.dumps({
        "env_id": body.env_id, "algo": body.algo, "timesteps": timesteps,
        "seed": seed, "parent_run_id": body.parent_id}), encoding="utf-8")
    return {"id": run_id}


@app.get("/api/runs")
def list_runs(user: str | None = None, env_id: str | None = None, limit: int = 50):
    q, args = "SELECT * FROM runs WHERE 1=1", []
    if user:
        q += " AND user=?"
        args.append(user)
    if env_id:
        q += " AND env_id=?"
        args.append(env_id)
    q += " ORDER BY id DESC LIMIT ?"
    args.append(min(limit, 200))
    with db.connect() as c:
        rows = [db.row_to_dict(r) for r in c.execute(q, args)]
    for r in rows:
        if r["status"] in ("running", "cancel_requested"):
            r["live"] = _read_json(db.run_dir(r["id"]) / "status.json")
    return rows


@app.get("/api/runs/{run_id}")
def get_run(run_id: int):
    r = _get_run(run_id)
    d = db.run_dir(run_id)
    r["live"] = _read_json(d / "status.json")
    r["validation"] = _read_json(d / "validation.json")
    r["result"] = _read_json(d / "result.json")
    r["has_video"] = (d / "eval.mp4").exists()
    err = d / "error.txt"
    r["error_detail"] = err.read_text(encoding="utf-8") if err.exists() else None
    r["code"] = (d / "reward.py").read_text(encoding="utf-8") if (d / "reward.py").exists() else ""
    return r


@app.get("/api/runs/{run_id}/metrics")
def get_metrics(run_id: int, offset: int = 0):
    """回傳 offset（bytes）之後的新曲線資料，前端每次帶上回傳的 offset 輪詢。"""
    path = db.run_dir(run_id) / "metrics.jsonl"
    if not path.exists():
        return {"rows": [], "offset": 0}
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    # 只處理完整的行
    end = data.rfind(b"\n") + 1
    rows = [json.loads(line) for line in data[:end].splitlines() if line.strip()]
    return {"rows": rows, "offset": offset + end}


@app.get("/api/runs/{run_id}/log", response_class=PlainTextResponse)
def get_log(run_id: int, lines: int = 200):
    path = db.run_dir(run_id) / "train.log"
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


@app.get("/api/runs/{run_id}/video")
def get_video(run_id: int):
    path = db.run_dir(run_id) / "eval.mp4"
    if not path.exists():
        raise HTTPException(404, "還沒有評估影片")
    return FileResponse(path, media_type="video/mp4")


@app.post("/api/runs/{run_id}/cancel")
def cancel_run(run_id: int, user: str):
    r = _get_run(run_id)
    if r["user"] != user:
        raise HTTPException(403, "只能取消自己的訓練")
    with db.connect() as c:
        if r["status"] == "queued":
            c.execute("UPDATE runs SET status='cancelled', finished_at=? WHERE id=? AND status='queued'",
                      (db.now(), run_id))
        elif r["status"] == "running":
            c.execute("UPDATE runs SET status='cancel_requested' WHERE id=? AND status='running'", (run_id,))
    return {"ok": True}


@app.get("/api/leaderboard/{env_id}")
def leaderboard(env_id: str, limit: int = 20):
    """每個人在該環境的最佳分數（同分時較早的優先）。"""
    with db.connect() as c:
        rows = c.execute("""
            SELECT * FROM (
                SELECT id, user, algo, score, solved, finished_at,
                       ROW_NUMBER() OVER (PARTITION BY user ORDER BY score DESC, finished_at ASC) AS rn
                FROM runs WHERE env_id=? AND status='succeeded' AND score IS NOT NULL
            ) WHERE rn=1 ORDER BY score DESC, finished_at ASC LIMIT ?""", (env_id, limit)).fetchall()
    return [db.row_to_dict(r) for r in rows]


@app.get("/api/queue")
def queue_info():
    with db.connect() as c:
        counts = {s: n for s, n in c.execute("SELECT status, COUNT(*) FROM runs GROUP BY status")}
    return {"queued": counts.get("queued", 0), "running": counts.get("running", 0)}


# 前端靜態檔（放最後，才不會蓋掉 /api）
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
