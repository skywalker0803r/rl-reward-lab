"""
環境與演算法目錄（純資料，API 與 trainer 共用）。

新增環境的步驟：
  1. 在 ENVS 加一筆設定（gym id、可用演算法、params 說明、預設獎勵函數）
  2. 在 trainer/rlab/adapters.py 加對應的 adapter（把 obs 轉成有名字的 params）
"""

ALGOS = {
    "PPO": {"name": "PPO", "action_spaces": ["discrete", "continuous"], "desc": "On-policy，穩定、通用，入門首選"},
    "A2C": {"name": "A2C", "action_spaces": ["discrete", "continuous"], "desc": "On-policy，簡單快速，但較不穩定"},
    "DQN": {"name": "DQN", "action_spaces": ["discrete"], "desc": "Off-policy，只支援離散動作"},
    "SAC": {"name": "SAC", "action_spaces": ["continuous"], "desc": "Off-policy，連續控制的強力選擇，樣本效率高"},
    "TD3": {"name": "TD3", "action_spaces": ["continuous"], "desc": "Off-policy，連續控制，比 DDPG 穩定"},
}

# 共用欄位，每個環境的 params 都有
COMMON_PARAMS = [
    ("action", "這一步採取的動作（離散為 int，連續為 list[float]）"),
    ("env_reward", "環境原始獎勵（可以參考，也可以完全不用）"),
    ("terminated", "這一步後回合是否結束（成功或失敗）"),
    ("truncated", "是否因為步數上限被截斷"),
    ("step", "目前是本回合的第幾步（從 1 開始）"),
    ("prev", "上一步的狀態欄位 dict（例如 params['prev']['position']），回合第一步時與目前狀態相同"),
]

ENVS = {
    # ------------------------------------------------------------------ CartPole
    "cartpole": {
        "title": "CartPole 平衡桿",
        "gym_id": "CartPole-v1",
        "make_kwargs": {},
        "action_space": "discrete",
        "difficulty": 1,
        "device": "cpu",
        "policy": "MlpPolicy",
        "vec_env": "dummy",
        "description": "左右推車，讓桿子保持直立。桿子傾斜超過約 12 度或車子出界就結束，最多 500 步。",
        "score_desc": "評估分數 = 原始環境回報（= 撐住的步數），滿分 500",
        "solved_score": 475,
        "params": [
            ("cart_position", "車子位置，-2.4 ~ 2.4 之外即出界"),
            ("cart_velocity", "車子速度"),
            ("pole_angle", "桿子角度（弧度），約 ±0.21 之外即倒下"),
            ("pole_angular_velocity", "桿子角速度"),
            ("x_limit", "常數 2.4"),
            ("angle_limit", "常數約 0.2095"),
        ],
        "action_desc": "0 = 往左推，1 = 往右推",
        "default_reward": '''def reward_function(params):
    # 桿子越直、車子越靠中間，獎勵越高
    angle = abs(params["pole_angle"]) / params["angle_limit"]   # 0 ~ 1
    pos = abs(params["cart_position"]) / params["x_limit"]      # 0 ~ 1

    reward = {
        "upright": 1.0 - angle,
        "centered": 0.5 * (1.0 - pos),
    }
    # 倒下或出界給懲罰（但撐滿 500 步被截斷不算）
    if params["terminated"]:
        reward["fail"] = -5.0
    return reward   # 回傳 dict 會自動加總，並分開畫曲線
''',
        "algos": {
            "PPO": {"timesteps": 100_000, "n_envs": 8, "kwargs": {
                "n_steps": 32, "batch_size": 256, "gae_lambda": 0.8, "gamma": 0.98,
                "n_epochs": 20, "ent_coef": 0.0, "learning_rate": 1e-3, "clip_range": 0.2}},
            "A2C": {"timesteps": 200_000, "n_envs": 8, "kwargs": {"ent_coef": 0.0}},
            "DQN": {"timesteps": 50_000, "n_envs": 1, "kwargs": {
                "learning_rate": 2.3e-3, "batch_size": 64, "buffer_size": 100_000,
                "learning_starts": 1000, "gamma": 0.99, "target_update_interval": 10,
                "train_freq": 256, "gradient_steps": 128, "exploration_fraction": 0.16,
                "exploration_final_eps": 0.04, "policy_kwargs": {"net_arch": [256, 256]}}},
        },
    },
    # --------------------------------------------------------------- LunarLander
    "lunarlander": {
        "title": "LunarLander 登月小艇（離散）",
        "gym_id": "LunarLander-v3",
        "make_kwargs": {},
        "action_space": "discrete",
        "difficulty": 3,
        "device": "cpu",
        "policy": "MlpPolicy",
        "vec_env": "subproc",
        "description": "控制主引擎和左右側引擎，讓小艇平穩降落在兩根旗子之間。"
                       "原始獎勵已經有不錯的 shaping，你可以試著從零設計自己的版本。",
        "score_desc": "評估分數 = 原始環境回報，>= 200 算解決",
        "solved_score": 200,
        "params": [
            ("x", "水平位置（0 = 停機坪中央，約 ±1 出界）"),
            ("y", "高度（0 = 地面）"),
            ("vx", "水平速度"),
            ("vy", "垂直速度（負 = 下降）"),
            ("angle", "機身角度（弧度，0 = 正立）"),
            ("angular_velocity", "角速度"),
            ("left_leg_contact", "左腳是否著地（bool）"),
            ("right_leg_contact", "右腳是否著地（bool）"),
            ("crashed", "這一步是否墜毀或飛出畫面"),
            ("landed", "是否已經安穩停住（成功降落）"),
            ("main_engine", "這一步是否點燃主引擎"),
            ("side_engine", "這一步是否點燃側引擎"),
        ],
        "action_desc": "0 = 不動，1 = 左側引擎，2 = 主引擎，3 = 右側引擎",
        "default_reward": '''import math

def reward_function(params):
    dist = math.hypot(params["x"], params["y"])
    speed = math.hypot(params["vx"], params["vy"])

    reward = {
        "distance": -1.0 * dist,
        "speed": -1.0 * speed,
        "tilt": -1.0 * abs(params["angle"]),
        "legs": 0.1 * (params["left_leg_contact"] + params["right_leg_contact"]),
        "fuel": -0.03 if params["main_engine"] else 0.0,
    }
    if params["crashed"]:
        reward["crash"] = -100.0
    if params["landed"]:
        reward["land"] = 100.0
    return reward
''',
        "algos": {
            "PPO": {"timesteps": 1_000_000, "n_envs": 16, "kwargs": {
                "n_steps": 1024, "batch_size": 64, "gae_lambda": 0.98, "gamma": 0.999,
                "n_epochs": 4, "ent_coef": 0.01}},
            "A2C": {"timesteps": 1_000_000, "n_envs": 8, "kwargs": {
                "gamma": 0.995, "n_steps": 5, "learning_rate": 8.3e-4, "ent_coef": 1e-5}},
            "DQN": {"timesteps": 200_000, "n_envs": 1, "kwargs": {
                "learning_rate": 6.3e-4, "batch_size": 128, "buffer_size": 50_000,
                "learning_starts": 0, "gamma": 0.99, "target_update_interval": 250,
                "train_freq": 4, "gradient_steps": -1, "exploration_fraction": 0.12,
                "exploration_final_eps": 0.1, "policy_kwargs": {"net_arch": [256, 256]}}},
        },
    },
    # ------------------------------------------------- LunarLanderContinuous
    "lunarlander_cont": {
        "title": "LunarLander 登月小艇（連續）",
        "gym_id": "LunarLander-v3",
        "make_kwargs": {"continuous": True},
        "action_space": "continuous",
        "difficulty": 3,
        "device": "cpu",
        "policy": "MlpPolicy",
        "vec_env": "subproc",
        "description": "和離散版相同，但主引擎與側引擎的推力是連續值，適合 SAC / TD3。",
        "score_desc": "評估分數 = 原始環境回報，>= 200 算解決",
        "solved_score": 200,
        "params": [
            ("x", "水平位置（0 = 停機坪中央）"),
            ("y", "高度"),
            ("vx", "水平速度"),
            ("vy", "垂直速度"),
            ("angle", "機身角度（弧度）"),
            ("angular_velocity", "角速度"),
            ("left_leg_contact", "左腳是否著地"),
            ("right_leg_contact", "右腳是否著地"),
            ("crashed", "是否墜毀或飛出畫面"),
            ("landed", "是否已經安穩停住"),
            ("main_throttle", "主引擎油門 action[0]（> 0 才點火）"),
            ("side_throttle", "側引擎 action[1]（< -0.5 左、> 0.5 右）"),
        ],
        "action_desc": "[main, side]，皆為 -1 ~ 1",
        "default_reward": '''import math

def reward_function(params):
    dist = math.hypot(params["x"], params["y"])
    speed = math.hypot(params["vx"], params["vy"])
    reward = {
        "distance": -1.0 * dist,
        "speed": -1.0 * speed,
        "tilt": -1.0 * abs(params["angle"]),
        "fuel": -0.03 * max(params["main_throttle"], 0.0),
    }
    if params["crashed"]:
        reward["crash"] = -100.0
    if params["landed"]:
        reward["land"] = 100.0
    return reward
''',
        "algos": {
            "SAC": {"timesteps": 300_000, "n_envs": 1, "kwargs": {
                "learning_rate": 7.3e-4, "buffer_size": 1_000_000, "batch_size": 256,
                "ent_coef": "auto", "gamma": 0.99, "tau": 0.01, "train_freq": 1,
                "gradient_steps": 1, "learning_starts": 10_000,
                "policy_kwargs": {"net_arch": [400, 300]}}},
            "TD3": {"timesteps": 300_000, "n_envs": 1, "action_noise_sigma": 0.1, "kwargs": {
                "gamma": 0.98, "buffer_size": 200_000, "learning_starts": 10_000,
                "gradient_steps": 1, "train_freq": 1, "learning_rate": 1e-3,
                "policy_kwargs": {"net_arch": [400, 300]}}},
            "PPO": {"timesteps": 1_000_000, "n_envs": 16, "kwargs": {
                "n_steps": 1024, "batch_size": 64, "gae_lambda": 0.98, "gamma": 0.999,
                "n_epochs": 4, "ent_coef": 0.01}},
        },
    },
    # ----------------------------------------------------------------- CarRacing
    "carracing": {
        "title": "CarRacing 賽車（影像輸入，GPU）",
        "gym_id": "CarRacing-v3",
        "make_kwargs": {},
        "action_space": "continuous",
        "difficulty": 5,
        "device": "cuda",
        "policy": "CnnPolicy",
        "vec_env": "subproc",
        "description": "最像 DeepRacer 的環境：俯視賽道，agent 只看得到 96x96 的畫面。"
                       "每次賽道隨機生成。訓練非常久（數小時），建議先在其他環境熟悉後再挑戰。",
        "score_desc": "評估分數 = 原始環境回報（走過的賽道格數比例，扣時間），>= 900 算解決",
        "solved_score": 900,
        "params": [
            ("speed", "車速（m/s）"),
            ("progress", "已經走過的賽道比例，0 ~ 1"),
            ("new_tiles", "這一步新走過的賽道格數"),
            ("wheels_on_track", "四個輪子中有幾個在賽道上（0 ~ 4）"),
            ("all_wheels_on_track", "四輪是否都在賽道上（bool）"),
            ("steering", "方向盤 action[0]，-1（左）~ 1（右）"),
            ("gas", "油門 action[1]，0 ~ 1"),
            ("brake", "煞車 action[2]，0 ~ 1"),
            ("lap_complete", "是否跑完一圈"),
            ("out_of_bounds", "是否開出地圖邊界"),
        ],
        "action_desc": "[steering, gas, brake]",
        "default_reward": '''def reward_function(params):
    reward = {
        "progress": 10.0 * params["new_tiles"],
        "time": -0.1,
    }
    if not params["all_wheels_on_track"]:
        reward["offtrack"] = -0.5 * (4 - params["wheels_on_track"])
    if params["out_of_bounds"]:
        reward["oob"] = -100.0
    return reward
''',
        "algos": {
            "PPO": {"timesteps": 1_000_000, "n_envs": 8, "kwargs": {
                "n_steps": 512, "batch_size": 128, "learning_rate": 1e-4, "gamma": 0.99,
                "gae_lambda": 0.95, "n_epochs": 10, "ent_coef": 0.0, "clip_range": 0.2,
                "use_sde": True, "sde_sample_freq": 4,
                "policy_kwargs": {"log_std_init": -2, "ortho_init": False}}},
        },
    },
}

# 每個環境允許的最大訓練步數 = 預設值 x 這個倍數
MAX_TIMESTEPS_MULTIPLIER = 3


def public_catalog():
    """給前端用的版本（去掉不必要的內部欄位）。"""
    envs = []
    for env_id, e in ENVS.items():
        envs.append({
            "id": env_id,
            "title": e["title"],
            "gym_id": e["gym_id"],
            "action_space": e["action_space"],
            "difficulty": e["difficulty"],
            "device": e["device"],
            "description": e["description"],
            "score_desc": e["score_desc"],
            "solved_score": e["solved_score"],
            "params": [{"name": n, "desc": d} for n, d in e["params"]]
                      + [{"name": n, "desc": d, "common": True} for n, d in COMMON_PARAMS],
            "action_desc": e["action_desc"],
            "default_reward": e["default_reward"],
            "algos": [
                {"id": a, "default_timesteps": cfg["timesteps"],
                 "max_timesteps": cfg["timesteps"] * MAX_TIMESTEPS_MULTIPLIER,
                 "desc": ALGOS[a]["desc"]}
                for a, cfg in e["algos"].items()
            ],
        })
    return {"envs": envs}
