# 🏁 RL Reward Lab

類似 AWS DeepRacer 的強化學習練習平台：使用者只需要寫**獎勵函數**，選好環境和演算法，
平台負責訓練、畫曲線、評估、錄影和排行榜。所有訓練都在你自己的電腦上執行（本機 GPU / CPU）。

- 環境：CartPole、LunarLander（離散 / 連續）、CarRacing（影像輸入，用 GPU）
- 演算法：PPO、A2C、DQN、SAC、TD3（依環境自動過濾，超參數已預先調好）
- 網頁：程式編輯器（含 `params["..."]` 自動完成）、即時訓練曲線、獎勵分量拆解、評估影片、排行榜、接續訓練

---

## 安裝

需要 Python 3.10–3.12。

```bash
# 1. 建立虛擬環境
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux / macOS: source .venv/bin/activate

# 2. 安裝 PyTorch（要用 GPU 的話，請到 https://pytorch.org 選擇對應你 CUDA 版本的指令）
#    例：CUDA 12.4
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 3. 安裝其他套件
pip install -r requirements.txt
```

> Windows 若 `box2d` 安裝失敗：先 `pip install swig`，再重新執行步驟 3；
> 仍失敗的話，需要安裝「Visual Studio Build Tools」（勾選 C++ 建置工具）。

確認 GPU 可用（可選）：
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## 啟動

```bash
cp settings.example.env settings.env   # Windows: copy settings.example.env settings.env
# 依你的電腦修改 settings.env（CPU 核心數、GPU 編號等）
python run.py
```

打開 <http://localhost:8000>，右上角輸入暱稱就可以開始。按 `Ctrl+C` 結束（會一併停止進行中的訓練）。

### 讓朋友連線

- **同一個區網**：朋友連 `http://你的區網IP:8000`（Windows 第一次會跳出防火牆詢問，請允許「私人網路」）
- **不在同一個地方**：建議用 [Tailscale](https://tailscale.com)，大家加入同一個 tailnet 後連 `http://你的Tailscale IP:8000`。
  **不要**在路由器上開 port 對外公開。

## ⚠️ 安全性說明

這個版本**沒有沙箱**：使用者的獎勵函數會以你的帳號權限在你的電腦上執行，
理論上可以讀寫你的檔案。所以只開放給信任的朋友使用。
若之後要開放給陌生人，需要把每次訓練放進隔離環境（例如容器、無網路、資源限制）。

---

## 怎麼寫獎勵函數

```python
def reward_function(params):
    angle = abs(params["pole_angle"]) / params["angle_limit"]
    reward = {
        "upright": 1.0 - angle,          # 回傳 dict：自動加總，並在圖表中分開顯示每一項
        "centered": 0.5 * (1.0 - abs(params["cart_position"]) / params["x_limit"]),
    }
    if params["terminated"]:
        reward["fail"] = -5.0
    return reward                         # 也可以直接回傳一個數字
```

- 每個環境可用的 `params` 欄位會列在網頁編輯器下方（點一下就能插入）
- 所有環境共用：`action`、`env_reward`（原始獎勵）、`terminated`、`truncated`、`step`、`prev`（上一步的狀態）
- 欄位名稱打錯時，錯誤訊息會提示正確名稱
- 送出後會先用隨機動作試跑 300 步，提早抓到錯誤或數值過大的問題

**評分方式**：訓練用你的獎勵，但排行榜分數一律用**環境原始回報**、固定的 10 個 seed 評估。
所以「獎勵寫很大」不會讓你贏，只有真的讓 agent 學會任務才會。

## 資源分配

| 設定 | 說明 |
|---|---|
| `RLAB_CPU_SLOTS` | 同時跑幾個訓練 |
| `RLAB_CPUS_PER_JOB` | 每個訓練用幾個核心 |
| `RLAB_GPU_IDS` | 可用的 GPU，留空 = 不用 GPU |
| `RLAB_GPU_SLOTS_PER_GPU` | 每張 GPU 同時跑幾個 GPU 任務 |

只有 **CarRacing**（影像輸入，CNN）會用 GPU。CartPole、LunarLander 的網路很小，CPU 反而比較快，
所以它們不會佔用 GPU。GPU 任務同時佔用 1 個 CPU slot 和 1 個 GPU slot。

訓練程序以較低優先度執行，你同時開 Unity 等程式時比較不會卡。

## 實測參考（2 核 CPU，範例獎勵函數）

| 環境 | 演算法 | 步數 | 訓練時間 | 評估分數 |
|---|---|---|---|---|
| CartPole | PPO | 100k | 22 秒 | 500（滿分） |

其他環境的預設步數較多（LunarLander 約 100 萬步），在多核心機器上大約數分鐘到數十分鐘；
CarRacing 需要數小時。

---

## 專案結構

```
run.py                  一鍵啟動（API + 排程器）
settings.example.env    設定範本
common/
  catalog.py            環境、演算法、超參數、params 說明、範例獎勵（純資料）
  db.py                 SQLite
api/app/
  main.py               FastAPI
  static/index.html     網頁前端（單一檔案）
scheduler/
  scheduler.py          依 CPU / GPU slot 開子程序執行訓練
trainer/rlab/
  adapters.py           把 observation 轉成有名字的 params
  reward.py             載入使用者獎勵函數、RewardWrapper
  train.py              驗證 → 訓練 → 存檔 → 評估 → 錄影
data/                   執行後產生
  rlab.db
  runs/<id>/            reward.py、config.json、metrics.jsonl、train.log、
                        model.zip、policy.pt、eval.mp4、result.json …
```

## 新增環境

1. 在 `common/catalog.py` 的 `ENVS` 加一筆：Gymnasium id、動作空間、可用演算法與超參數、
   params 說明、範例獎勵函數、評分門檻
2. 在 `trainer/rlab/adapters.py` 加一個 adapter：
   - `state(obs, env)`：狀態欄位（也會出現在 `params["prev"]`）
   - `step(action, s, prev, env, terminated, truncated, info)`：動作與事件欄位
3. 加到 `ADAPTERS`，重新啟動即可

超參數可以參考 [rl-baselines3-zoo](https://github.com/DLR-RM/rl-baselines3-zoo) 的 `hyperparams/` 資料夾。
觀測值數量級很小的環境，可在演算法設定加上 `"normalize_obs": True`。

## 其他說明

- **接續訓練**：在完成的訓練上按「🔁 接續訓練」，修改獎勵後送出，會從上一次的模型權重繼續學
  （必須同環境、同演算法）
- **重新啟動排程器**：進行中的訓練會被中斷並標記為失敗，需要重新送出
- 網頁的編輯器（Monaco）和圖表（ECharts）從 CDN 載入，瀏覽器需要能連網路
- `policy.pt` 只包含權重，可用 `torch.load(path, weights_only=True)` 安全載入；
  `model.zip` 是 Stable-Baselines3 的完整存檔（內含 pickle）
