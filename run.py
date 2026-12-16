"""
一鍵啟動：網頁 API + 排程器。

    python run.py

設定讀取自 settings.env（可選，格式見 settings.example.env）。按 Ctrl+C 結束。
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_settings():
    f = ROOT / "settings.env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    data = Path(os.environ.get("RLAB_DATA", "./data"))
    if not data.is_absolute():
        data = ROOT / data
    os.environ["RLAB_DATA"] = str(data.resolve())
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "api")])
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def main():
    load_settings()
    host = os.environ.get("RLAB_HOST", "0.0.0.0")
    port = os.environ.get("RLAB_PORT", "8000")
    procs = [
        subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", host, "--port", port],
                         cwd=ROOT / "api"),
        subprocess.Popen([sys.executable, str(ROOT / "scheduler" / "scheduler.py")], cwd=ROOT),
    ]
    print(f"\n  RL Reward Lab 已啟動：http://localhost:{port}\n  資料位置：{os.environ['RLAB_DATA']}\n  按 Ctrl+C 結束\n")
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(1)
        print("有程序意外結束，正在關閉…")
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                if os.name == "nt":
                    p.terminate()
                else:
                    p.send_signal(signal.SIGINT)
        for p in procs:
            try:
                p.wait(15)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
