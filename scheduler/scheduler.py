"""
排程器：從 SQLite 取出排隊中的訓練，依 CPU / GPU slot 開子程序執行 trainer。

- 每個訓練是一個獨立的 Python 子程序（python -m rlab.train --run-dir ...）
- GPU 任務（catalog 裡 device="cuda"）同時佔用 1 個 CPU slot 和 1 個 GPU slot，
  並用 CUDA_VISIBLE_DEVICES 指定 GPU
- 支援 Windows 與 Linux/macOS
"""
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

from common import db  # noqa: E402
from common.catalog import ENVS  # noqa: E402

log = logging.getLogger("scheduler")

IS_WINDOWS = os.name == "nt"
CPU_SLOTS = int(os.environ.get("RLAB_CPU_SLOTS", max(1, (os.cpu_count() or 4) // 4)))
CPUS_PER_JOB = int(os.environ.get("RLAB_CPUS_PER_JOB", "4"))
GPU_IDS = [g.strip() for g in os.environ.get("RLAB_GPU_IDS", "0").split(",") if g.strip()]
GPU_SLOTS_PER_GPU = int(os.environ.get("RLAB_GPU_SLOTS_PER_GPU", "2"))
MAX_RUNTIME_MIN = float(os.environ.get("RLAB_MAX_RUNTIME_MIN", "180"))
POLL_SEC = float(os.environ.get("RLAB_POLL_SEC", "2"))
PYTHON = os.environ.get("RLAB_PYTHON", sys.executable)


# ==================================================================== runner
class ProcessRunner:
    def __init__(self):
        self.pythonpath = os.pathsep.join([str(ROOT), str(ROOT / "trainer")])
        self.procs = {}

    def start(self, run, gpu_id):
        env = dict(os.environ,
                   PYTHONPATH=self.pythonpath,
                   PYTHONUNBUFFERED="1",
                   PYTHONIOENCODING="utf-8",
                   RLAB_CPUS=str(CPUS_PER_JOB),
                   SDL_VIDEODRIVER="dummy",
                   # 沒分到 GPU 的任務看不到 GPU，避免小任務去搶顯存
                   CUDA_VISIBLE_DEVICES=gpu_id if gpu_id is not None else "")
        rd = db.run_dir(run["id"])
        out = open(rd / "process.log", "w", encoding="utf-8")
        kwargs = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        else:
            kwargs["start_new_session"] = True
            kwargs["preexec_fn"] = lambda: os.nice(5)  # 訓練優先度低一點，電腦比較不會卡
        p = subprocess.Popen([PYTHON, "-m", "rlab.train", "--run-dir", str(rd)],
                             env=env, stdout=out, stderr=subprocess.STDOUT, cwd=str(ROOT), **kwargs)
        out.close()
        self.procs[str(p.pid)] = p
        return str(p.pid)

    def poll(self, ref):
        """回傳 None（還在跑）或 (exit_code, 額外錯誤訊息)。"""
        p = self.procs.get(ref)
        if p is None:
            return (-1, "排程器重新啟動，這次訓練的程序已經遺失，請重新送出")
        code = p.poll()
        if code is None:
            return None
        self.procs.pop(ref, None)
        return (code, None)

    def kill(self, ref):
        """結束訓練程序以及它開的子程序（SubprocVecEnv）。"""
        p = self.procs.get(ref)
        if not p or p.poll() is not None:
            return
        try:
            if IS_WINDOWS:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            else:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


# ================================================================ scheduler
class Scheduler:
    def __init__(self, runner):
        self.runner = runner
        self.gpu_free = {g: GPU_SLOTS_PER_GPU for g in GPU_IDS}
        self.running = {}  # run_id -> {"ref", "gpu", "started"}
        self.recover()

    def recover(self):
        """排程器重啟時，上次還在跑的訓練已經跟著結束，標記為失敗。"""
        with db.connect() as c:
            n = c.execute(
                "UPDATE runs SET status='failed', error=?, finished_at=? "
                "WHERE status IN ('running','cancel_requested')",
                ("排程器重新啟動，這次訓練被中斷，請重新送出", db.now())).rowcount
        if n:
            log.warning("把 %d 個中斷的訓練標記為失敗", n)

    def needs_gpu(self, run):
        return ENVS[run["env_id"]]["device"] == "cuda" and len(GPU_IDS) > 0

    def take_gpu(self):
        for g, n in self.gpu_free.items():
            if n > 0:
                self.gpu_free[g] -= 1
                return g
        return None

    def finish(self, run_id, status, error=None):
        info = self.running.pop(run_id, None)
        if info and info["gpu"] is not None:
            self.gpu_free[info["gpu"]] += 1
        result = None
        rp = db.run_dir(run_id) / "result.json"
        if rp.exists():
            result = json.loads(rp.read_text(encoding="utf-8"))
        if status == "succeeded" and not result:
            status, error = "failed", error or "沒有產生評估結果"
        ok = status == "succeeded"
        with db.connect() as c:
            c.execute("UPDATE runs SET status=?, error=?, score=?, solved=?, finished_at=? WHERE id=?",
                      (status, error,
                       result["score"] if ok else None,
                       int(result["solved"]) if ok else None,
                       db.now(), run_id))
        log.info("訓練 #%s 結束：%s %s", run_id, status, (error or "").splitlines()[0] if error else "")

    def _stop(self, run_id, info, status, error):
        self.runner.kill(info["ref"])
        self.runner.poll(info["ref"])
        self.finish(run_id, status, error)

    def tick(self):
        with db.connect() as c:
            statuses = {r["id"]: r["status"] for r in c.execute(
                "SELECT id, status FROM runs WHERE status IN ('running','cancel_requested')")}

        # 1. 檢查進行中的訓練
        for run_id, info in list(self.running.items()):
            if statuses.get(run_id) == "cancel_requested":
                self._stop(run_id, info, "cancelled", "使用者取消")
                continue
            if time.time() - info["started"] > MAX_RUNTIME_MIN * 60:
                self._stop(run_id, info, "failed", f"超過時間上限 {MAX_RUNTIME_MIN:.0f} 分鐘")
                continue
            res = self.runner.poll(info["ref"])
            if res is None:
                continue
            code, extra = res
            if code == 0:
                self.finish(run_id, "succeeded")
            else:
                err_file = db.run_dir(run_id) / "error.txt"
                msg = extra or (err_file.read_text(encoding="utf-8")[:2000] if err_file.exists()
                                else f"trainer 異常結束（代碼 {code}），詳見 process.log")
                self.finish(run_id, "failed", msg)

        # 2. 啟動排隊中的訓練（先到先做；GPU 任務等不到 GPU 時，讓後面的 CPU 任務先跑）
        if len(self.running) >= CPU_SLOTS:
            return
        with db.connect() as c:
            queued = [dict(r) for r in c.execute("SELECT * FROM runs WHERE status='queued' ORDER BY id")]
        for run in queued:
            if len(self.running) >= CPU_SLOTS:
                break
            gpu = None
            if self.needs_gpu(run):
                gpu = self.take_gpu()
                if gpu is None:
                    continue
            try:
                ref = self.runner.start(run, gpu)
            except Exception as e:  # noqa: BLE001
                log.exception("無法啟動訓練 #%s", run["id"])
                if gpu is not None:
                    self.gpu_free[gpu] += 1
                with db.connect() as c:
                    c.execute("UPDATE runs SET status='failed', error=?, finished_at=? WHERE id=?",
                              (f"無法啟動訓練：{e}", db.now(), run["id"]))
                continue
            started = db.now()
            device = "cuda" if gpu is not None else "cpu"
            with db.connect() as c:
                c.execute("UPDATE runs SET status='running', runner_ref=?, device=?, started_at=? WHERE id=?",
                          (ref, device, started, run["id"]))
            self.running[run["id"]] = {"ref": ref, "gpu": gpu, "started": started}
            log.info("啟動訓練 #%s %s/%s on %s（pid %s）", run["id"], run["env_id"], run["algo"],
                     device + (f":{gpu}" if gpu is not None else ""), ref)

    def shutdown(self):
        for run_id, info in list(self.running.items()):
            self._stop(run_id, info, "failed", "排程器關閉，訓練被中斷")

    def loop(self):
        log.info("排程器啟動：CPU slots=%d（每個 %d 核）GPU=%s × %d",
                 CPU_SLOTS, CPUS_PER_JOB, ",".join(GPU_IDS) or "無", GPU_SLOTS_PER_GPU)
        try:
            while True:
                try:
                    self.tick()
                except Exception:  # noqa: BLE001
                    log.exception("tick 失敗")
                time.sleep(POLL_SEC)
        except KeyboardInterrupt:
            log.info("收到中斷，結束所有訓練…")
            self.shutdown()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    db.init()
    Scheduler(ProcessRunner()).loop()


if __name__ == "__main__":
    main()
