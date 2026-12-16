"""
訓練容器的進入點。

用法：python -m rlab.train --run-dir /data/runs/<id>

run-dir 裡需要：
  config.json   {"env_id", "algo", "timesteps", "seed", "parent_run_id"(可選)}
  reward.py     使用者的獎勵函數

會產生：
  status.json   目前階段與進度（API 會讀）
  metrics.jsonl 訓練曲線，每行一筆
  train.log     訓練紀錄
  checkpoint.zip / model.zip / policy.pt
  eval.mp4      評估影片
  result.json   最終評估分數
  error.txt     失敗時的錯誤訊息
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

from common.catalog import ENVS
from .reward import RewardFunctionError, RewardWrapper, load_reward_fn

log = logging.getLogger("rlab")

EVAL_EPISODES = int(os.environ.get("RLAB_EVAL_EPISODES", "10"))
CHECKPOINT_MINUTES = float(os.environ.get("RLAB_CHECKPOINT_MINUTES", "5"))
METRICS_INTERVAL_SEC = float(os.environ.get("RLAB_METRICS_INTERVAL", "2"))
EVAL_SEED_BASE = 10_000  # 評估用固定 seed，所有人一樣才公平


# --------------------------------------------------------------------- utils
class RunFiles:
    def __init__(self, run_dir):
        self.dir = Path(run_dir)

    def p(self, name):
        return self.dir / name

    def write_json(self, name, data):
        tmp = self.p(name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.p(name))

    def status(self, phase, message="", progress=None):
        self.write_json("status.json", {
            "phase": phase, "message": message, "progress": progress, "updated": time.time()})


def setup_logging(files):
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    log.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(files.p("train.log"), encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)


def make_env_fn(env_key, reward_path, render_mode=None):
    """回傳建立「環境 + 使用者獎勵」的函數（SubprocVecEnv 會在子程序裡呼叫）。"""
    def _init():
        import gymnasium as gym
        spec = ENVS[env_key]
        env = gym.make(spec["gym_id"], render_mode=render_mode, **spec["make_kwargs"])
        return RewardWrapper(env, env_key, load_reward_fn(reward_path))
    return _init


# ---------------------------------------------------------------- validation
def validate_reward(env_key, reward_path, steps=300):
    """開始訓練前，用隨機動作試跑，提早抓到錯誤，並檢查獎勵的數量級。"""
    env = make_env_fn(env_key, reward_path)()
    env.reset(seed=0)
    rewards = []
    for _ in range(steps):
        _, r, term, trunc, _ = env.step(env.action_space.sample())
        rewards.append(r)
        if term or trunc:
            env.reset()
    env.close()
    rewards = np.asarray(rewards)
    stats = {"mean": float(rewards.mean()), "min": float(rewards.min()), "max": float(rewards.max())}
    warnings = []
    if np.abs(rewards).max() > 1000:
        warnings.append("單步獎勵超過 ±1000，數值太大可能讓訓練不穩定，建議縮小係數。")
    if rewards.std() == 0:
        warnings.append("隨機試跑時每一步的獎勵都一樣，agent 可能學不到東西。")
    return stats, warnings


# ------------------------------------------------------------------ callback
def make_callback(files, total_timesteps):
    from stable_baselines3.common.callbacks import BaseCallback

    class RlabCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.episodes = []
            self.total_episodes = 0
            self.t0 = time.time()
            self.last_write = 0.0
            self.last_ckpt = time.time()
            self.metrics_f = open(files.p("metrics.jsonl"), "a", encoding="utf-8")

        def _on_step(self):
            for info in self.locals.get("infos", []):
                ep = info.get("rlab_episode")
                if ep:
                    self.episodes.append(ep)
                    self.total_episodes += 1
            now = time.time()
            if now - self.last_write >= METRICS_INTERVAL_SEC and self.episodes:
                self.flush(now)
            if now - self.last_ckpt >= CHECKPOINT_MINUTES * 60:
                self.model.save(files.p("checkpoint.zip"))
                self.last_ckpt = now
                log.info("checkpoint saved at %d steps", self.num_timesteps)
            return True

        def flush(self, now=None):
            now = now or time.time()
            self.last_write = now
            if not self.episodes:
                return
            eps = self.episodes
            keys = sorted({k for e in eps for k in e["components"]})
            elapsed = now - self.t0
            row = {
                "t": int(self.num_timesteps),
                "time": round(elapsed, 1),
                "fps": int(self.num_timesteps / max(elapsed, 1e-6)),
                "episodes": self.total_episodes,
                "shaped_return": float(np.mean([e["shaped_return"] for e in eps])),
                "env_return": float(np.mean([e["env_return"] for e in eps])),
                "ep_len": float(np.mean([e["length"] for e in eps])),
                "components": {k: float(np.mean([e["components"].get(k, 0.0) for e in eps])) for k in keys},
            }
            self.metrics_f.write(json.dumps(row) + "\n")
            self.metrics_f.flush()
            self.episodes = []
            files.status("training", f"{self.num_timesteps:,} / {total_timesteps:,} steps",
                          min(self.num_timesteps / total_timesteps, 1.0))

        def _on_training_end(self):
            self.flush()
            self.metrics_f.close()

    return RlabCallback()


# ----------------------------------------------------------- normalization
def maybe_normalize(venv, cfg, algo_cfg, files):
    """
    algo 設定有 normalize_obs=True 時，把觀測值標準化（觀測值數量級很小或差異很大的環境，
    不標準化 PPO 很難學）。只標準化觀測，不動獎勵，使用者看到的獎勵就是他寫的值。
    """
    from stable_baselines3.common.vec_env import VecNormalize

    if not algo_cfg.get("normalize_obs"):
        return venv
    parent_id = cfg.get("parent_run_id")
    if parent_id:
        pstats = files.dir.parent / str(parent_id) / "vecnormalize.pkl"
        if pstats.exists():
            venv = VecNormalize.load(str(pstats), venv)
            venv.training = True
            return venv
    return VecNormalize(venv, norm_obs=True, norm_reward=False)


# ------------------------------------------------------------------- build
def build_model(cfg, spec, venv, device, files):
    """建立模型；有 parent_run_id 時，從同一層的 runs/<parent_run_id>/model.zip 接續。"""
    import stable_baselines3 as sb3
    from stable_baselines3.common.noise import NormalActionNoise

    algo = cfg["algo"]
    algo_cfg = spec["algos"][algo]
    Cls = getattr(sb3, algo)

    parent_id = cfg.get("parent_run_id")
    if parent_id:
        parent = files.dir.parent / str(parent_id)
        pcfg = json.loads((Path(parent) / "config.json").read_text(encoding="utf-8"))
        pmodel = Path(parent) / "model.zip"
        if pcfg["env_id"] == cfg["env_id"] and pcfg["algo"] == algo and pmodel.exists():
            log.info("從上一次訓練 %s 接續（clone）", Path(parent).name)
            return Cls.load(pmodel, env=venv, device=device), True
        log.warning("無法接續上一次訓練（環境或演算法不同，或沒有模型檔），改為從頭訓練")

    kwargs = dict(algo_cfg["kwargs"])
    if "action_noise_sigma" in algo_cfg:
        n = venv.action_space.shape[-1]
        kwargs["action_noise"] = NormalActionNoise(np.zeros(n), algo_cfg["action_noise_sigma"] * np.ones(n))
    return Cls(spec["policy"], venv, seed=cfg.get("seed"), device=device, verbose=0, **kwargs), False


# -------------------------------------------------------------------- eval
def evaluate(model, env_key, reward_path, files, episodes, obs_norm=None):
    """用固定 seed、原始環境獎勵評分；第一個回合錄影。"""
    import imageio.v2 as imageio

    env = make_env_fn(env_key, reward_path, render_mode="rgb_array")()
    fps = env.metadata.get("render_fps", 30)
    results = []
    writer = imageio.get_writer(files.p("eval.mp4.tmp.mp4"), fps=fps, codec="libx264",
                                quality=6, macro_block_size=8, pixelformat="yuv420p")
    try:
        for i in range(episodes):
            obs, _ = env.reset(seed=EVAL_SEED_BASE + i)
            done = False
            while not done:
                if i == 0:
                    writer.append_data(env.render())
                o = obs_norm.normalize_obs(obs) if obs_norm is not None else obs
                action, _ = model.predict(o, deterministic=True)
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
            if i == 0:
                writer.append_data(env.render())
            results.append(info["rlab_episode"])
            files.status("evaluating", f"評估回合 {i + 1} / {episodes}", (i + 1) / episodes)
    finally:
        writer.close()
        env.close()
    os.replace(files.p("eval.mp4.tmp.mp4"), files.p("eval.mp4"))
    env_returns = [r["env_return"] for r in results]
    return {
        "score": float(np.mean(env_returns)),
        "score_std": float(np.std(env_returns)),
        "shaped_return": float(np.mean([r["shaped_return"] for r in results])),
        "ep_len": float(np.mean([r["length"] for r in results])),
        "episodes": episodes,
        "episode_scores": env_returns,
    }


# -------------------------------------------------------------------- main
def run(run_dir):
    files = RunFiles(run_dir)
    setup_logging(files)
    cfg = json.loads(files.p("config.json").read_text(encoding="utf-8"))
    env_key, algo = cfg["env_id"], cfg["algo"]
    spec = ENVS[env_key]
    algo_cfg = spec["algos"][algo]
    timesteps = int(cfg.get("timesteps") or algo_cfg["timesteps"])
    reward_path = str(files.p("reward.py"))

    # 1. 驗證獎勵函數
    files.status("validating", "用隨機動作試跑獎勵函數")
    stats, warnings = validate_reward(env_key, reward_path)
    log.info("試跑獎勵：%s", stats)
    for w in warnings:
        log.warning(w)
    files.write_json("validation.json", {"stats": stats, "warnings": warnings})

    # 2. 建立環境與模型
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    cpus = int(os.environ.get("RLAB_CPUS", os.cpu_count() or 1))
    torch.set_num_threads(max(1, cpus))
    device = "cpu"
    if spec["device"] == "cuda":
        if torch.cuda.is_available():
            device = "cuda"
        else:
            log.warning("這個環境建議用 GPU，但容器裡偵測不到 CUDA，改用 CPU（會很慢）")
    log.info("env=%s algo=%s steps=%d device=%s cpus=%d", spec["gym_id"], algo, timesteps, device, cpus)

    n_envs = algo_cfg["n_envs"]
    fns = [make_env_fn(env_key, reward_path) for _ in range(n_envs)]
    use_subproc = spec["vec_env"] == "subproc" and n_envs > 1 and cpus >= 2
    venv = SubprocVecEnv(fns) if use_subproc else DummyVecEnv(fns)
    venv.seed(cfg.get("seed"))
    venv = maybe_normalize(venv, cfg, algo_cfg, files)

    model, cloned = build_model(cfg, spec, venv, device, files)

    # 3. 訓練
    files.status("training", "開始訓練", 0.0)
    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=make_callback(files, timesteps),
                reset_num_timesteps=True)
    log.info("訓練完成，耗時 %.1f 秒", time.time() - t0)
    model.save(files.p("model.zip"))
    obs_norm = None
    if isinstance(venv, VecNormalize):
        venv.save(str(files.p("vecnormalize.pkl")))
        obs_norm = venv
    # 只有權重的版本（torch.load(..., weights_only=True) 可以安全載入）
    torch.save(model.policy.state_dict(), files.p("policy.pt"))
    venv.close()

    # 4. 評估
    episodes = EVAL_EPISODES if env_key != "carracing" else min(EVAL_EPISODES, 5)
    files.status("evaluating", "評估中", 0.0)
    result = evaluate(model, env_key, reward_path, files, episodes, obs_norm)
    result.update({
        "solved": result["score"] >= spec["solved_score"],
        "solved_score": spec["solved_score"],
        "train_seconds": round(time.time() - t0, 1),
        "cloned": cloned,
        "device": device,
        "validation_warnings": warnings,
    })
    files.write_json("result.json", result)
    log.info("評估分數：%.2f ± %.2f", result["score"], result["score_std"])
    files.status("done", f"分數 {result['score']:.1f}", 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    files = RunFiles(args.run_dir)
    try:
        run(args.run_dir)
    except RewardFunctionError as e:
        files.p("error.txt").write_text(str(e), encoding="utf-8")
        files.status("failed", "獎勵函數錯誤")
        log.error("獎勵函數錯誤：\n%s", e)
        sys.exit(2)
    except Exception as e:  # noqa: BLE001
        import traceback
        files.p("error.txt").write_text("系統錯誤：\n" + traceback.format_exc(), encoding="utf-8")
        files.status("failed", f"系統錯誤：{type(e).__name__}")
        log.exception("訓練失敗")
        sys.exit(1)


if __name__ == "__main__":
    main()
