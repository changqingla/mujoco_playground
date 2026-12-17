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

"""Local scene selection and synchronized RGB observations for model control."""

import base64
from concurrent import futures
import io
import json
import math
import os
import shutil
import tempfile
import time
from typing import Any

from etils import epath
import mujoco
from mujoco_playground.tasks.agentic.tabletop_v0 import agent
from mujoco_playground.tasks.agentic.tabletop_v0 import embodiment
from mujoco_playground.tasks.agentic.tabletop_v0 import task
from PIL import Image

RESOLUTIONS = {
    "1280x960": (1280, 960),
    "960x720": (960, 720),
    "640x480": (640, 480),
}


def prepare_viewer(bridge_port: int) -> tempfile.TemporaryDirectory:
  """Serve the panel and the original Studio client on the same origin."""
  import mujoco_studio_wasm

  dist = os.environ.get("MUJOCO_WEB_VIEWER_DIST", mujoco_studio_wasm.DIST_DIR)
  tmp = tempfile.TemporaryDirectory(prefix="tabletop-")
  root = epath.Path(tmp.name)
  shutil.copytree(dist, root, dirs_exist_ok=True)
  page = root / "index.html"
  page.rename(root / "studio.html")
  panel = epath.Path(__file__).with_name("panel.html").read_text()
  page.write_text(panel.replace("__BRIDGE_PORT__", str(bridge_port)))
  os.environ["MUJOCO_WEB_VIEWER_DIST"] = tmp.name
  return tmp


def _png(rgb) -> str:
  buf = io.BytesIO()
  image = Image.fromarray(rgb)
  image.save(buf, format="PNG", compress_level=1)
  return base64.b64encode(buf.getvalue()).decode("ascii")


def _validate_action(action, arm: embodiment.Embodiment) -> None:
  if not isinstance(action, dict):
    raise ValueError("Expected an action object")
  op = action.get("op")
  required, optional = set(), set()
  if op in ("goto", "grasp", "place"):
    required = {"x", "y", "z"}
    optional = {"yaw_deg", "pitch_deg"}
    if op == "goto":
      optional.add("gripper")
  elif op == "move_by":
    optional = {"dx", "dy", "dz", "dyaw_deg", "dpitch_deg", "gripper"}
    if not optional.intersection(action):
      raise ValueError("Expected a movement or gripper command")
  elif op == "gripper":
    required = {"gripper"}
  elif op != "home":
    raise ValueError("Unknown operation")
  fields = action.keys() - {"op"}
  if not required <= fields <= required | optional:
    raise ValueError(f"Invalid parameters for {op}")
  for key, value in action.items():
    if key == "op":
      continue
    if type(value) not in (int, float) or not math.isfinite(value):
      raise ValueError(f"Expected a finite number for {key}")
    if key == "gripper" and not 0 <= value <= 1:
      raise ValueError("gripper must be between 0 and 1")
    if key.endswith("_deg") and abs(value) > 360:
      raise ValueError("Angle exceeds 360 degrees")
    if key in ("dx", "dy", "dz") and abs(value) > 0.5:
      raise ValueError("Offset exceeds 0.5 m")
  for axis, lo, hi in zip("xyz", arm.workspace_min, arm.workspace_max):
    if axis in action and not lo <= action[axis] <= hi:
      raise ValueError(f"{axis} outside workspace [{lo}, {hi}]")


class PanelBridge(agent.BridgeBackend):
  """Accepts one model action per observation and publishes paired frames."""

  def __init__(self, *, scene: str, viewer_port: int, **kwargs):
    self.scene = scene
    self.viewer_port = viewer_port
    self.state = "loading"
    self.request = ""
    self.resolution = "1280x960"
    self._renderer = None
    self._encoders = futures.ThreadPoolExecutor(max_workers=2)
    self._preview = None
    self._last_frame = 0.0
    super().__init__(**kwargs)

  def set_sim(self, sim):
    self._sim = sim
    self._configure_renderer(self.resolution)

  def _configure_renderer(self, resolution):
    width, height = RESOLUTIONS[resolution]
    model = self._sim.mj_model
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    if self._renderer:
      self._renderer.close()
    self._renderer = mujoco.Renderer(model, height=height, width=width)
    self.resolution = resolution

  def resize(self, resolution, obs):
    """Render the paused simulation at a new size without stepping physics."""
    self._configure_renderer(resolution)
    self.request = ""
    self._publish(obs, "ready", self._payload["result"])

  def _render(self, camera):
    self._renderer.update_scene(self._sim.mj_data, camera=camera)
    return self._renderer.render()

  def close(self):
    self._encoders.shutdown()
    if self._renderer:
      self._renderer.close()
    super().close()

  def _handler(self):
    bridge = self
    origins = {
        f"http://{host}:{self.viewer_port}"
        for host in ("127.0.0.1", "localhost")
    }

    class Handler(super()._handler()):

      def end_headers(self):
        origin = self.headers.get("Origin")
        if origin in origins:
          self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

      def do_GET(self):
        if self.path not in ("/panel", "/obs"):
          self._send(404, {"error": "Unknown endpoint"})
          return
        self._send(200, bridge.snapshot(images=self.path == "/obs"))

      def do_POST(self):
        origin = self.headers.get("Origin")
        if origin not in origins and (origin or self.path == "/panel"):
          self._send(403, {"error": "Open the local viewer"})
          return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
          if self.path == "/panel":
            accepted = bridge.submit(body.decode())
          elif self.path == "/action":
            if self.headers.get_content_type() != "application/json":
              self._send(415, {"error": "Expected application/json"})
              return
            accepted = bridge.submit_action(json.loads(body))
          else:
            self._send(404, {"error": "Unknown endpoint"})
            return
        except (ValueError, OverflowError) as exc:
          self._send(400, {"error": str(exc)})
          return
        self._send(202 if accepted else 409, bridge.snapshot())

    return Handler

  def snapshot(self, *, images: bool = False) -> dict[str, Any]:
    with self._lock:
      data = dict(scene=self.scene, robot=self._emb.name, state=self.state)
      if self.state in ("ready", "busy"):
        data.update(self._payload)
        if not images:
          data.pop("images")
      return data

  def submit(self, command: str) -> bool:
    with self._lock:
      if self.state not in ("ready", "error"):
        return False
      if (
          command != "reset"
          and command not in RESOLUTIONS
          and command not in task.TASKS
          and command not in embodiment.EMBODIMENTS
      ):
        raise ValueError("Unknown scene or robot")
      if command in RESOLUTIONS and self.state != "ready":
        return False
      self.state = "loading"
      self.request = command
      return True

  def submit_action(self, body) -> bool:
    if not isinstance(body, dict) or not isinstance(body.get("frame_id"), str):
      raise ValueError("Expected frame_id and action")
    with self._lock:
      if self.state != "ready" or body["frame_id"] != self._payload["frame_id"]:
        return False
      action = body.get("action")
      _validate_action(action, self._emb)
      self._pending = [action]
      self.state = "busy"
      self._payload.update(result=None, phase=action["op"])
      return True

  def plan(self, obs):
    del obs
    with self._lock:
      plan, self._pending = self._pending, None
      if plan:
        self._turn += 1
      return plan

  def _publish(self, obs, state, result=None):
    # Render on the simulation thread. Encode the two PNGs concurrently.
    images = {
        key: self._encoders.submit(_png, self._render(camera))
        for key, camera in (
            ("overhead", "overhead"),
            ("wrist", self._emb.wrist_cam_fullname),
        )
    }
    payload = dict(
        frame_id=str(time.monotonic_ns()),
        prompt=self._prompt,
        resolution=RESOLUTIONS[self.resolution],
        workspace=[self._emb.workspace_min, self._emb.workspace_max],
        phase=self._executor.phase,
        result=result,
        **{
            key: obs[key][0].tolist()
            for key in ("ee_pos", "ee_ori", "joint_pos", "gripper_state")
        },
    )
    self._last_frame = time.monotonic()
    if state == "busy":
      self._preview = (payload, images)
    else:
      self._commit_frame(payload, images, state)

  def _commit_frame(self, payload, images, state):
    payload["images"] = {key: image.result() for key, image in images.items()}
    with self._lock:
      self._payload = payload
      self.state = state

  def on_reset(self, obs):
    self._turn = 0
    self._publish(obs, "ready")

  def on_step(self, obs):
    if self._preview:
      payload, images = self._preview
      if not all(image.done() for image in images.values()):
        return
      self._commit_frame(payload, images, "busy")
      self._preview = None
    if (
        self._executor.busy
        and self.state == "busy"
        and time.monotonic() - self._last_frame >= 0.08
    ):
      self._publish(obs, "busy")

  def on_plan_done(self, obs, status, success):
    self._preview = None
    if status == "episode_end":
      with self._lock:
        self.state = "loading"
      return
    self._publish(obs, "ready", dict(status=status, success=bool(success)))
