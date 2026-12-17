# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local LIBERO Goal simulation driven by a remote LeRobot PI05 policy."""

import base64
import http.server
import io
import json
import threading
import time

from absl import app
from absl import flags
from absl import logging
from etils import epath
import numpy as np
from PIL import Image
import requests

_MODEL = flags.DEFINE_string(
    "model_url", "http://127.0.0.1:18000", "PI05 server."
)
_PORT = flags.DEFINE_integer("libero_port", 8082, "Local LIBERO panel port.")
_TASKS = {
    "open_the_middle_drawer_of_the_cabinet": "打开中层抽屉",
    "put_the_bowl_on_the_plate": "把碗放到盘子上",
    "put_the_bowl_on_the_stove": "把碗放到炉灶上",
    "put_the_bowl_on_top_of_the_cabinet": "把碗放到柜顶",
    "put_the_cream_cheese_in_the_bowl": "把奶油奶酪放进碗里",
    "put_the_wine_bottle_on_the_rack": "把酒瓶放到架子上",
    "put_the_wine_bottle_on_top_of_the_cabinet": "把酒瓶放到柜顶",
    "push_the_plate_to_the_front_of_the_stove": "把盘子推到炉灶前",
    "turn_on_the_stove": "打开炉灶",
    "open_the_top_drawer_and_put_the_bowl_inside": "打开上层抽屉并放入碗",
}
_CAMERAS = {"overhead": "agentview", "wrist": "robot0_eye_in_hand"}
_LIMIT = 300
_CHUNK = 20


def _state(obs: dict) -> list[float]:
  """LeRobot LIBERO expects position, axis-angle and both finger positions."""
  quat = obs["robot0_eef_quat"]
  w = np.clip(quat[3], -1.0, 1.0)
  norm = np.sqrt(1 - w * w)
  rotation = quat[:3] * (2 * np.arccos(w) / norm if norm > 1e-10 else 0)
  return np.concatenate(
      [obs["robot0_eef_pos"], rotation, obs["robot0_gripper_qpos"]]
  ).tolist()


def _image(pixels: np.ndarray, fmt: str) -> str:
  # LIBERO training data has both image axes reversed relative to MuJoCo.
  buf = io.BytesIO()
  Image.fromarray(pixels[::-1, ::-1]).save(buf, fmt, quality=91)
  return base64.b64encode(buf.getvalue()).decode("ascii")


def _infer(task: str, obs: dict) -> tuple[np.ndarray, float]:
  response = requests.post(
      _MODEL.value + "/infer",
      json={
          "prompt": task.replace("_", " "),
          "state": _state(obs),
          "images": {
              name: _image(obs[cam + "_image"], "PNG")
              for name, cam in _CAMERAS.items()
          },
      },
      timeout=(3, 12),
  )
  response.raise_for_status()
  result = response.json()
  actions = np.asarray(result["actions"], dtype=float)
  if actions.shape != (50, 7) or not np.isfinite(actions).all():
    raise ValueError("Invalid PI05 action sequence")
  return np.clip(actions[:_CHUNK], -1, 1), float(result["inference_ms"])


def _load(task: str):
  from libero.libero import get_libero_path
  from libero.libero.envs import OffScreenRenderEnv

  path = epath.Path(get_libero_path("bddl_files")) / "libero_goal"
  env = OffScreenRenderEnv(
      bddl_file_name=str(path / (task + ".bddl")),
      camera_heights=256,
      camera_widths=256,
  )
  env.seed(0)
  env.reset()
  for _ in range(10):
    obs, _, _, _ = env.step([0] * 6 + [-1])
  return env, obs


class Session:
  """Only the simulation thread touches physics or the OpenGL context."""

  def __init__(self):
    self.lock = threading.Condition()
    self.revision = 0
    self.task = next(iter(_TASKS))
    self.phase = "loading"
    self.frame = {}
    self.steps = 0
    self.calls = 0
    self.latency = None

  def command(self, command: str) -> bool:
    with self.lock:
      if command in _TASKS or command == "reset":
        if command in _TASKS:
          self.task = command
        self.phase = "loading"
        self.steps = self.calls = 0
        self.latency = None
        self.frame = {}
      elif command == "enable" and self.phase in ("paused", "offline"):
        self.phase = "thinking"
      elif command == "pause" and self.phase in ("thinking", "moving"):
        self.phase = "paused"
      else:
        return False
      # Invalidate all commands predicted before a pause, including in-flight requests.
      self.revision += 1
      self.lock.notify()
      return True

  def snapshot(self, previous: str) -> dict:
    with self.lock:
      data = dict(
          tasks=_TASKS,
          task=self.task,
          phase=self.phase,
          steps=self.steps,
          limit=_LIMIT,
          calls=self.calls,
          latency=self.latency,
          **self.frame,
      )
      if data.get("id") == previous:
        data.pop("images")
      return data

  def _capture(self, env, obs: dict, task: str) -> None:
    images = {
        key: _image(
            env.sim.render(width=960, height=960, camera_name=cam), "JPEG"
        )
        for key, cam in _CAMERAS.items()
    }
    with self.lock:
      if self.task == task and self.phase != "loading":
        self.frame = dict(
            id=str(time.monotonic_ns()), images=images, state=_state(obs)
        )

  def run(self) -> None:
    env = None
    while True:
      with self.lock:
        self.lock.wait_for(lambda: self.phase in ("loading", "thinking"))
        revision, task, phase = self.revision, self.task, self.phase
      try:
        if phase == "loading":
          if env is not None:
            env.close()
            env = None
          env, obs = _load(task)
          with self.lock:
            if revision != self.revision:
              continue
            self.phase = "paused"
          self._capture(env, obs, task)
          continue
        actions, latency = _infer(task, obs)
        with self.lock:
          if revision != self.revision:
            continue
          self.phase = "moving"
          self.latency = round(latency)
          self.calls += 1
        for i, action in enumerate(actions):
          start = time.monotonic()
          with self.lock:
            if revision != self.revision:
              break
            obs, _, done, _ = env.step(action)
            self.steps += 1
            if env.check_success():
              self.phase = "success"
            elif done or self.steps >= _LIMIT:
              self.phase = "limit"
            finished = self.phase != "moving"
          if i % 2 == 0 or finished:
            self._capture(env, obs, task)
          if finished:
            break
          time.sleep(max(0, 0.05 - (time.monotonic() - start)))
        self._capture(env, obs, task)
        with self.lock:
          if revision == self.revision and self.phase == "moving":
            self.phase = "thinking"
      except Exception:
        logging.exception("LIBERO %s failed", phase)
        with self.lock:
          if revision == self.revision:
            self.phase = "offline" if self.phase == "thinking" else "error"


def main(argv: list[str]) -> None:
  del argv
  session = Session()
  page = epath.Path(__file__).with_name("libero_panel.html").read_bytes()

  class Handler(http.server.BaseHTTPRequestHandler):

    def log_message(self, format, *args):
      del format, args

    def _send(self, status: int, body: bytes, mime: str = "application/json"):
      self.send_response(status)
      self.send_header("Content-Type", mime)
      self.send_header("Content-Length", str(len(body)))
      self.send_header("Cache-Control", "no-store")
      self.end_headers()
      self.wfile.write(body)

    def do_GET(self):
      path, _, previous = self.path.partition("?")
      if path == "/":
        self._send(200, page, "text/html; charset=utf-8")
      elif path == "/health":
        try:
          reply = requests.get(_MODEL.value + "/health", timeout=2)
          reply.raise_for_status()
          health = reply.json()
          online = health.get("status") == "ready" and health.get(
              "action_shape"
          ) == [50, 7]
        except (requests.RequestException, ValueError):
          online = False
        self._send(200, json.dumps(dict(online=online)).encode())
      elif path == "/state":
        self._send(200, json.dumps(session.snapshot(previous)).encode())
      else:
        self.send_error(404)

    def do_POST(self):
      if self.path != "/control" or self.headers.get("Origin") not in (
          f"http://localhost:{_PORT.value}",
          f"http://127.0.0.1:{_PORT.value}",
      ):
        self.send_error(403)
        return
      command = self.rfile.read(
          int(self.headers.get("Content-Length", 0))
      ).decode()
      self._send(202 if session.command(command) else 409, b"{}")

  with http.server.ThreadingHTTPServer(
      ("127.0.0.1", _PORT.value), Handler
  ) as server:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    session.run()


if __name__ == "__main__":
  app.run(main)
