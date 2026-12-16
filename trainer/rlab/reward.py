"""
載入使用者的獎勵函數，並包成 Gymnasium wrapper。
"""
import difflib
import linecache
import math
import traceback

import gymnasium as gym

from .adapters import ADAPTERS

USER_FILENAME = "reward.py"


class Params(dict):
    """params 打錯欄位名稱時，給出「你是不是要找…」的提示。"""

    def __missing__(self, key):
        close = difflib.get_close_matches(str(key), [str(k) for k in self.keys()], n=1)
        hint = f"，你是不是要找 {close[0]!r}？" if close else ""
        raise KeyError(f"params 裡沒有 {key!r}{hint}（可用欄位：{', '.join(sorted(self.keys()))}）")


class RewardFunctionError(Exception):
    """使用者獎勵函數出錯（語法錯誤、執行例外、回傳值不合法）。"""


def _user_traceback(exc):
    """只保留使用者程式碼那幾層 traceback，比較好讀。"""
    tb = traceback.extract_tb(exc.__traceback__)
    user = [f for f in tb if f.filename == USER_FILENAME]
    lines = traceback.format_list(user or tb[-1:])
    return "".join(lines) + f"{type(exc).__name__}: {exc}"


def load_reward_fn(path):
    with open(path, encoding="utf-8") as f:
        code = f.read()
    # 讓 traceback 能顯示使用者程式碼的原始行
    linecache.cache[USER_FILENAME] = (len(code), None, code.splitlines(True), USER_FILENAME)
    ns = {"__name__": "user_reward"}
    try:
        exec(compile(code, USER_FILENAME, "exec"), ns)
    except SyntaxError as e:
        raise RewardFunctionError(f"語法錯誤（第 {e.lineno} 行）：{e.msg}") from None
    except Exception as e:
        raise RewardFunctionError("載入獎勵函數時出錯：\n" + _user_traceback(e)) from None
    fn = ns.get("reward_function")
    if not callable(fn):
        raise RewardFunctionError("找不到 reward_function(params)，請確認函數名稱。")
    return fn


def _to_float(v, key):
    try:
        x = float(v)
    except Exception:
        raise RewardFunctionError(f"獎勵 {key!r} 必須是數字，收到 {type(v).__name__}：{v!r}") from None
    if not math.isfinite(x):
        raise RewardFunctionError(f"獎勵 {key!r} 是 {x}（NaN 或無限大），請檢查除以零之類的問題。")
    return x


def normalize_output(out):
    """reward_function 可以回傳數字，或 {分量名稱: 數字} 的 dict。"""
    if isinstance(out, dict):
        if not out:
            return 0.0, {}
        comps = {str(k): _to_float(v, k) for k, v in out.items()}
        return sum(comps.values()), comps
    return _to_float(out, "reward"), {}


class RewardWrapper(gym.Wrapper):
    """
    用使用者的 reward_function 取代環境獎勵。
    回合結束時在 info["rlab_episode"] 放這一回合的統計，給 callback 用。
    """

    def __init__(self, env, env_key, reward_fn):
        super().__init__(env)
        self.adapter = ADAPTERS[env_key]
        self.reward_fn = reward_fn
        self._state = None
        self._reset_stats()

    def _reset_stats(self):
        self._step = 0
        self._shaped = 0.0
        self._env_ret = 0.0
        self._comps = {}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._state = self.adapter.state(obs, self.env)
        self._reset_stats()
        return obs, info

    def step(self, action):
        obs, env_r, terminated, truncated, info = self.env.step(action)
        self._step += 1
        s = self.adapter.state(obs, self.env)
        params = Params(s)
        params.update(self.adapter.step(action, s, self._state, self.env, terminated, truncated, info))
        params.update({
            "env_reward": float(env_r),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "step": self._step,
            "prev": dict(self._state),
        })
        try:
            out = self.reward_fn(params)
        except RewardFunctionError:
            raise
        except Exception as e:
            raise RewardFunctionError("reward_function 執行時出錯：\n" + _user_traceback(e)) from None
        reward, comps = normalize_output(out)

        self._state = s
        self._shaped += reward
        self._env_ret += float(env_r)
        for k, v in comps.items():
            self._comps[k] = self._comps.get(k, 0.0) + v

        if terminated or truncated:
            info = dict(info)
            info["rlab_episode"] = {
                "shaped_return": self._shaped,
                "env_return": self._env_ret,
                "length": self._step,
                "components": dict(self._comps),
            }
        return obs, reward, terminated, truncated, info
