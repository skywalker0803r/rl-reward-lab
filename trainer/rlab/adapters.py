"""
Adapter：把 Gymnasium 的 observation / 內部狀態轉成「有名字的 params」。

每個 adapter 提供兩個函數：
  state(obs, env)            -> dict   只跟「狀態」有關的欄位（會出現在 params 和 params["prev"]）
  step(action, s, prev, env, terminated, truncated, info) -> dict
                             -> 跟「這一步」有關的欄位（動作、事件）
"""
import math

import numpy as np


def _f(x):
    return float(x)


def _action_list(action):
    a = np.asarray(action).reshape(-1)
    return [float(v) for v in a]


# ---------------------------------------------------------------- CartPole
class CartPole:
    @staticmethod
    def state(obs, env):
        return {
            "cart_position": _f(obs[0]),
            "cart_velocity": _f(obs[1]),
            "pole_angle": _f(obs[2]),
            "pole_angular_velocity": _f(obs[3]),
            "x_limit": 2.4,
            "angle_limit": 12 * 2 * math.pi / 360,
        }

    @staticmethod
    def step(action, s, prev, env, terminated, truncated, info):
        return {"action": int(action)}


# ------------------------------------------------------------- LunarLander
class LunarLander:
    @staticmethod
    def state(obs, env):
        u = env.unwrapped
        return {
            "x": _f(obs[0]),
            "y": _f(obs[1]),
            "vx": _f(obs[2]),
            "vy": _f(obs[3]),
            "angle": _f(obs[4]),
            "angular_velocity": _f(obs[5]),
            "left_leg_contact": bool(obs[6] > 0.5),
            "right_leg_contact": bool(obs[7] > 0.5),
            "landed": bool(getattr(u, "lander", None) is not None and not u.lander.awake),
        }

    @staticmethod
    def _events(s, env, terminated):
        u = env.unwrapped
        crashed = bool(terminated and (getattr(u, "game_over", False) or abs(s["x"]) >= 1.0))
        return {"crashed": crashed, "landed": bool(s["landed"] and not crashed)}

    @classmethod
    def step(cls, action, s, prev, env, terminated, truncated, info):
        a = int(action)
        out = {"action": a, "main_engine": a == 2, "side_engine": a in (1, 3)}
        out.update(cls._events(s, env, terminated))
        return out


class LunarLanderContinuous(LunarLander):
    @classmethod
    def step(cls, action, s, prev, env, terminated, truncated, info):
        a = _action_list(action)
        out = {"action": a, "main_throttle": a[0], "side_throttle": a[1],
               "main_engine": a[0] > 0, "side_engine": abs(a[1]) > 0.5}
        out.update(cls._events(s, env, terminated))
        return out


# --------------------------------------------------------------- CarRacing
class CarRacing:
    PLAYFIELD = 2000 / 6.0  # 與 gymnasium car_racing.py 相同

    @staticmethod
    def state(obs, env):
        u = env.unwrapped
        car = getattr(u, "car", None)
        if car is None:
            return {"speed": 0.0, "tiles_visited": 0, "progress": 0.0,
                    "wheels_on_track": 4, "all_wheels_on_track": True}
        v = car.hull.linearVelocity
        on = sum(1 for w in car.wheels if len(w.tiles) > 0)
        total = max(len(getattr(u, "track", [])), 1)
        visited = int(getattr(u, "tile_visited_count", 0))
        return {
            "speed": float(math.hypot(v[0], v[1])),
            "tiles_visited": visited,
            "progress": visited / total,
            "wheels_on_track": on,
            "all_wheels_on_track": on == 4,
        }

    @classmethod
    def step(cls, action, s, prev, env, terminated, truncated, info):
        a = _action_list(action)
        lap = bool(info.get("lap_finished", False))
        return {
            "action": a,
            "steering": a[0], "gas": a[1], "brake": a[2],
            "new_tiles": max(0, s["tiles_visited"] - prev["tiles_visited"]),
            "lap_complete": lap,
            "out_of_bounds": bool(terminated and not lap),
        }


ADAPTERS = {
    "cartpole": CartPole,
    "lunarlander": LunarLander,
    "lunarlander_cont": LunarLanderContinuous,
    "carracing": CarRacing,
}
