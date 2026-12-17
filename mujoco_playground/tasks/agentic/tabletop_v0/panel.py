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

"""Local scene selection and built-in task execution for the simulation viewer."""

import os
import shutil
import tempfile
from typing import Any

from etils import epath
from mujoco_playground.tasks.agentic.tabletop_v0 import agent
from mujoco_playground.tasks.agentic.tabletop_v0 import embodiment
from mujoco_playground.tasks.agentic.tabletop_v0 import task


def prepare_viewer(bridge_port: int) -> tempfile.TemporaryDirectory:
  """Serve the panel and the original Studio client on the same origin."""
  import mujoco_studio_wasm

  dist = os.environ.get("MUJOCO_WEB_VIEWER_DIST", mujoco_studio_wasm.DIST_DIR)
  tmp = tempfile.TemporaryDirectory(prefix="tabletop-")
  root = epath.Path(tmp.name)
  shutil.copytree(dist, root, dirs_exist_ok=True)
  page = root / "index.html"
  # A rebuilt scene is usable only after the browser has parsed its model.
  studio = (
      page.read_text()
      .replace(
          "async function reloadModel(crc) {",
          "async function reloadModel(crc) {\n"
          "parent.postMessage({type:'studio-loading',loading:true},location.origin);",
      )
      .replace(
          "currentModelCrc = loadedCrc;",
          "currentModelCrc = loadedCrc;\n"
          "parent.postMessage({type:'studio-loading',loading:false},location.origin);",
      )
  )
  (root / "studio.html").write_text(studio)
  panel = epath.Path(__file__).with_name("panel.html").read_text()
  page.write_text(panel.replace("__BRIDGE_PORT__", str(bridge_port)))
  os.environ["MUJOCO_WEB_VIEWER_DIST"] = tmp.name
  return tmp


class PanelBridge(agent.BridgeBackend):
  """Queues UI requests for the simulation thread, retaining the HTTP bridge."""

  def __init__(self, *, scene: str, viewer_port: int, **kwargs):
    self.scene = scene
    self.viewer_port = viewer_port
    self.state = "loading"
    self.request = ""
    self.oracle: agent.OracleBackend | None = None
    self.attempt = 0
    super().__init__(**kwargs)

  def _handler(self):
    bridge = self
    origins = {
        f"http://{host}:{self.viewer_port}"
        for host in ("127.0.0.1", "localhost")
    }

    class Handler(super()._handler()):

      def end_headers(self):
        origin = self.headers.get("Origin")
        if self.path == "/panel" and origin in origins:
          self.send_header("Access-Control-Allow-Origin", origin)
          self.send_header("Cache-Control", "no-store")
        super().end_headers()

      def do_GET(self):
        if self.path != "/panel":
          return super().do_GET()
        self._send(200, bridge.snapshot())

      def do_POST(self):
        if self.path != "/panel":
          if bridge.oracle or bridge.request:
            self._send(409, {"error": "Task panel is busy"})
            return
          return super().do_POST()
        if self.headers.get("Origin") not in origins:
          self._send(403, {"error": "Open the local viewer"})
          return
        command = self.rfile.read(
            int(self.headers.get("Content-Length", 0))
        ).decode()
        accepted = bridge.submit(command)
        self._send(202 if accepted else 409, bridge.snapshot())

    return Handler

  def snapshot(self) -> dict[str, Any]:
    with self._lock:
      return dict(
          scene=self.scene,
          robot=self._emb.name,
          state=self.state,
          attempt=self.attempt,
          phase=self._executor.phase,
          pending=bool(self.request),
      )

  def submit(self, command: str) -> bool:
    with self._lock:
      if self.request:
        return False
      if command == "stop":
        if not self.oracle:
          return False
      elif (
          self._pending is not None
          or self.oracle
          or self.state in ("loading", "external")
          or self._reset_requested
      ):
        return False
      elif (
          command not in ("run", "reset")
          and command not in task.TASKS
          and command not in embodiment.EMBODIMENTS
      ):
        return False
      self.request = command
      return True

  def on_reset(self, obs):
    self.oracle = None
    super().on_reset(obs)
    self.attempt = 0
    self.state = "ready"

  def start(self, env) -> None:
    self.oracle = agent.OracleBackend(env, task.TASKS[self.scene])
    self.state = "running"
    self.attempt = 0

  def has_pending_plan(self) -> bool:
    return self.oracle is not None or super().has_pending_plan()

  def plan(self, obs):
    if self.oracle:
      next_plan = self.oracle.plan(obs)
      self.attempt = self.oracle.turn
      with self._lock:
        self._pending = next_plan
    plan = super().plan(obs)
    if plan and not self.oracle:
      self.state = "external"
    return plan

  def on_plan_done(self, obs, status, success):
    super().on_plan_done(obs, status, success)
    if not self.oracle:
      self.state = "ready"
      return
    self.oracle.on_plan_done(obs, status, success)
    if status in ("stopped", "episode_end") or self.oracle.exhausted:
      self.oracle = None
      self.state = (
          "stopped"
          if status == "stopped"
          else ("success" if success else "failed")
      )
