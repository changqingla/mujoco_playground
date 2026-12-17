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

"""Runs an agent on the tabletop pick-and-place tasks in sim or on a real arm.

The arm is chosen with `--robot` (see `embodiment.EMBODIMENTS`); tasks, the
agent harness and the bridge protocol are robot-agnostic.

Examples:
  # Oracle practice run in simulation.
  run --task=stack3 --agent=oracle --episodes=10
  # Same task on the i2rt YAM arm.
  run --robot=yam --task=stack3 --agent=oracle
  # Hand control to an external agent over HTTP (see ctl.py), with a viewer.
  run --task=stack3 --agent=bridge --viewer
  # Same agent, real robot.
  run --mode=real --agent=bridge --task_prompt="Stack the three cubes."
"""

import os
import time
from typing import Any

os.environ.setdefault("WARP_CACHE_PATH", "/tmp/wp_kernel_cache")

# pylint: disable=g-import-not-at-top
from absl import app
from absl import flags
from absl import logging
from etils import epath
import mujoco
from mujoco.studio import app as studio_app
from mujoco.studio import launch_web
from mujoco.studio import viewer_protocol
from mujoco.studio.dear_imgui import dear_imgui as imgui
from mujoco_playground.tasks.agentic.tabletop_v0 import agent
from mujoco_playground.tasks.agentic.tabletop_v0 import embodiment
from mujoco_playground.tasks.agentic.tabletop_v0 import env as agentic_env
from mujoco_playground.tasks.agentic.tabletop_v0 import panel
from mujoco_playground.tasks.agentic.tabletop_v0 import task as agentic_task
import numpy as np
from reaf.simulation.torch import flat_scene as build

# pylint: enable=g-import-not-at-top

_MODE = flags.DEFINE_enum("mode", "sim", ["sim", "real"], "Sim or real arm.")
_ROBOT = flags.DEFINE_enum(
    "robot", "so101", sorted(embodiment.EMBODIMENTS), "Arm embodiment."
)
_AGENT = flags.DEFINE_enum(
    "agent", "oracle", ["oracle", "bridge", "cli"], "Where plans come from."
)
_TASK = flags.DEFINE_enum(
    "task", "cube_in_bowl", sorted(agentic_task.TASKS), "Sim task to load."
)
_TASK_PROMPT = flags.DEFINE_string(
    "task_prompt", "", "Instruction for the agent (defaults to the task's)."
)
_EPISODES = flags.DEFINE_integer("episodes", 1, "Number of episodes.")
_MAX_TURNS = flags.DEFINE_integer(
    "max_turns",
    0,
    "Maximum model turns per episode (0 uses backend default: unlimited for"
    " bridge, 20 for cli, 3 for oracle).",
)
_EPISODE_LENGTH_SECS = flags.DEFINE_float(
    "episode_length_secs", 1800.0, "Maximum active episode duration in seconds."
)
_VIEWER = flags.DEFINE_bool("viewer", False, "Show the MuJoCo Studio viewer.")
_PANEL_PORT = flags.DEFINE_integer(
    "panel_port", 0, "Serve the local tabletop task panel on this viewer port."
)
_HTTP_PORT = flags.DEFINE_integer("http_port", 8081, "Bridge HTTP port.")
_BRIDGE_DIR = flags.DEFINE_string(
    "bridge_dir", "", "Bridge directory for obs.json and wrist_cam.png."
)
_CLI_CMD = flags.DEFINE_string(
    "cli_cmd", "gemini -p", "Command for --agent=cli."
)
_VIDEO = flags.DEFINE_string(
    "video", "", "Optional output path (.mp4 or .gif) to record the rollout."
)
_SPEED_SCALE = flags.DEFINE_float(
    "speed_scale",
    0.0,
    "Motion speed multiplier (0 uses mode default: 0.35 for real, 1.0 for"
    " sim).",
)

_PROMPT_FILE = epath.Path(__file__).parent / "AGENT_PROMPT.md"


class RobotApp(studio_app.App):
  """Collects a robot selection on the UI thread for the simulation loop."""

  def __init__(self, robot: str):
    super().__init__(
        studio_app.Config(
            show_options=not _PANEL_PORT.value,
            show_inspector=not _PANEL_PORT.value,
        )
    )
    self.robot = robot
    self.requested: str | None = None
    self.status = embodiment.get(robot).display_name

  def build_gui(self) -> None:
    super().build_gui()
    if imgui.BeginMainMenuBar():
      if imgui.BeginMenu("Robot"):
        for arm in (embodiment.YAM, embodiment.SO101):
          selected = arm.name == self.robot
          if imgui.MenuItem(arm.display_name, "", selected) and not selected:
            self.status = f"Switching to {arm.display_name}..."
            self.requested = arm.name
        imgui.EndMenu()
      imgui.EndMainMenuBar()


class Viewer:
  """Studio viewer mirroring the sim state or the measured real arm."""

  def __init__(self, env, is_real: bool, emb: embodiment.Embodiment):
    self._is_real = is_real
    self.menu = (
        RobotApp(emb.name)
        if not is_real and _AGENT.value == "bridge" and not _VIDEO.value
        else None
    )
    self._viewer = launch_web.launch(
        viewer_protocol.ViewerConfig(
            open_browser=True,
            private=bool(_PANEL_PORT.value),
            http_port=_PANEL_PORT.value,
        ),
        plugins=[self.menu or studio_app.App()],
    )
    self.set_robot(env, emb)

  def set_robot(self, env, emb: embodiment.Embodiment) -> None:
    """Publishes the new scene and its overview camera on the same viewer."""
    self._env = env
    self._emb = emb
    if self._is_real:
      cfg = agentic_task.env_config(robot=emb.name)
      deploy_cfg = build.make_deployment_config(
          cfg, observation_groups=tuple(cfg.observation_adapter)
      )
      self._model = build.build_scene(deploy_cfg).compile()
      self._data = mujoco.MjData(self._model)
      self._qpos_adr = np.array([
          self._model.joint(f"{embodiment.ATTACHMENT_PREFIX}{j}").qposadr[0]
          for j in emb.mj_joints
      ])
    else:
      sim = env.device_layer.sim
      self._model, self._data = sim.mj_model, sim.mj_data
    lookat, distance, azimuth, elevation = emb.overview_camera
    self._model.stat.center[:] = lookat
    self._model.stat.extent = (distance * 1.6) / 1.5
    self._model.vis.global_.azimuth = azimuth
    self._model.vis.global_.elevation = elevation
    # Studio preserves the previous camera on reloads of the same scene.
    self._viewer.set_model(
        self._model, path=emb.name if self.menu else "", data=self._data
    )
    if self.menu:
      self.menu.robot = emb.name
      self.menu.status = emb.display_name
      self.menu.requested = None

  @property
  def running(self) -> bool:
    return self._viewer.is_running()

  def sync(self, obs) -> None:
    if self._is_real:
      self._data.qpos[self._qpos_adr] = self._emb.follower_to_mj_qpos(
          obs["joint_pos"][0].cpu().numpy()
      )
    else:
      self._data.qpos[:] = self._env.device_layer.sim.data.qpos[0].cpu().numpy()
    mujoco.mj_forward(self._model, self._data)
    self._viewer.sync()

  def close(self) -> None:
    self._viewer.close()


def _reward(ts) -> float:
  if ts.reward is None:
    return 0.0
  val = ts.reward["reward"] if isinstance(ts.reward, dict) else ts.reward
  return float(np.asarray(val).reshape(-1)[0])


def main(argv):
  del argv
  is_real = _MODE.value == "real"
  if _PANEL_PORT.value and (
      is_real or _AGENT.value != "bridge" or not _VIEWER.value or _VIDEO.value
  ):
    raise app.UsageError(
        "The task panel requires a simulation bridge viewer without recording."
    )
  task: agentic_task.Task | None = (
      None if is_real else agentic_task.TASKS[_TASK.value]
  )
  if _TASK_PROMPT.value:
    prompt = _TASK_PROMPT.value
  elif not is_real and task is not None:
    prompt = task.prompt
  else:
    prompt = "Manipulate tabletop objects as requested."
  bridge_dir = _BRIDGE_DIR.value or agent.default_bridge_dir()
  emb = embodiment.get(_ROBOT.value)

  def make_sim(robot: str, scene: str):
    return agentic_env.create_sim_env(
        task=scene,
        panel_cameras=bool(_PANEL_PORT.value),
        robot=robot,
        episode_length_secs=_EPISODE_LENGTH_SECS.value,
    )

  if is_real:
    env = agentic_env.create_real_env(
        robot=emb.name, episode_length_secs=_EPISODE_LENGTH_SECS.value
    )
  else:
    env = make_sim(emb.name, _TASK.value)

  max_turns = _MAX_TURNS.value
  controls = None
  web_files = None
  backend: agent.OracleBackend | agent.BridgeBackend | agent.CLIBackend
  if _AGENT.value == "oracle":
    if is_real:
      raise ValueError(
          "--agent=oracle needs simulator state; use bridge or cli."
      )
    assert task is not None
    backend = agent.OracleBackend(env, task, max_turns=max_turns or 3)
  elif _PANEL_PORT.value:
    controls = panel.PanelBridge(
        scene=_TASK.value,
        viewer_port=_PANEL_PORT.value,
        task_prompt=prompt,
        bridge_dir=bridge_dir,
        http_port=_HTTP_PORT.value,
        emb=emb,
        max_turns=max_turns,
    )
    controls.set_sim(env.device_layer.sim)
    backend = controls
    web_files = panel.prepare_viewer(controls.http_port)
  elif _AGENT.value == "bridge":
    backend = agent.BridgeBackend(
        prompt, bridge_dir, _HTTP_PORT.value, emb, max_turns=max_turns
    )
    print(f"Bridge: http://127.0.0.1:{backend.http_port}  files: {bridge_dir}")
  else:
    backend = agent.CLIBackend(
        prompt,
        bridge_dir,
        _CLI_CMD.value,
        str(_PROMPT_FILE),
        emb,
        max_turns=max_turns or 20,
    )

  speed_scale = (
      _SPEED_SCALE.value
      if _SPEED_SCALE.value > 0
      else (0.35 if is_real else 1.0)
  )

  def make_policy(environment, arm: embodiment.Embodiment) -> agent.AgentPolicy:
    return agent.AgentPolicy(
        backend,
        arm,
        dt=environment.device_layer.control_timestep,
        speed_scale=speed_scale,
    )

  policy = make_policy(env, emb)
  viewer = Viewer(env, is_real, emb) if _VIEWER.value else None
  recorder = (
      agent.VideoRecorder(env, _VIDEO.value, emb, task_name=task.name)
      if _VIDEO.value and not is_real and task is not None
      else None
  )
  pace = viewer is not None and not is_real
  successes = 0
  try:
    for ep in range(1, _EPISODES.value + 1):
      if controls:
        controls.state = "loading"
      ts = env.reset()
      policy.reset(ts.observation)
      success, steps, idle_steps = False, 0, 0
      if recorder is not None:
        recorder.record(ts.observation, policy, steps, success)
      is_bridge = (
          isinstance(backend, agent.BridgeBackend)
          and not isinstance(backend, agent.CLIBackend)
          and backend.http_port > 0
      )
      while not ts.last() and (viewer is None or viewer.running):
        if is_bridge:
          assert isinstance(backend, agent.BridgeBackend)
          if backend.consume_reset_request():
            break
          scene = ""
          if controls and controls.request and policy.idle:
            command = controls.request
            if command in panel.RESOLUTIONS:
              controls.resize(command, ts.observation)
              continue
            if command == "reset":
              controls.state = "loading"
              controls.request = ""
              break
            if command in embodiment.EMBODIMENTS:
              viewer.menu.requested = command
              controls.request = ""
            elif command in agentic_task.TASKS:
              scene = command
          if policy.idle and not backend.has_pending_plan():
            if viewer and viewer.menu and (viewer.menu.requested or scene):
              target = embodiment.get(viewer.menu.requested or emb.name)
              next_task = agentic_task.TASKS[scene] if scene else task
              assert next_task is not None
              if controls:
                controls.state = "loading"
              try:
                new_env = make_sim(target.name, next_task.name)
              except Exception:
                logging.exception("Failed to load %s", target.name)
                viewer.menu.status = f"Failed to load {target.display_name}"
                viewer.menu.requested = None
                if controls:
                  controls.state = "error"
                  controls.request = ""
                continue
              # An HTTP plan may have arrived while compiling the model.
              if not backend.switch_robot(
                  target, _TASK_PROMPT.value or next_task.prompt
              ):
                new_env.close()
                continue
              env.close()
              env, emb = new_env, target
              task = next_task
              if controls:
                controls.set_sim(env.device_layer.sim)
                controls.scene = task.name
                controls.request = ""
              policy = make_policy(env, emb)
              ts = env.reset()
              policy.reset(ts.observation)
              success, steps, idle_steps = False, 0, 0
              viewer.set_robot(env, emb)
              continue
            if backend.exhausted:
              break
            if not is_real:
              if viewer is not None:
                viewer.sync(ts.observation)
              time.sleep(0.02)
              continue
        t0 = time.perf_counter()
        action = policy.step(ts.observation, success)
        if controls and policy.idle:
          # Keep the sim at the exact observation published for inference.
          continue
        ts = env.step({"action": action})
        steps += 1
        success = (
            _reward(ts) >= 1.0 if is_bridge else (success or _reward(ts) >= 1.0)
        )
        idle_steps = (
            idle_steps + 1 if (policy.idle and backend.exhausted) else 0
        )
        if (
            not is_bridge and not policy.executor.busy and success
        ) or idle_steps > 100:
          break
        # Full rate while a plan executes, ~1 fps while waiting on the agent.
        stride = 2 if policy.executor.busy else 50
        if recorder is not None and (steps % stride == 0 or ts.last()):
          recorder.record(ts.observation, policy, steps, success)
        if viewer is not None:
          viewer.sync(ts.observation)
        if pace:
          time.sleep(max(0.0, policy.executor.dt - (time.perf_counter() - t0)))
      policy.finish(ts.observation, success)
      successes += success
      print(
          f"episode {ep}: success={success} turns={backend.turn}"
          f" steps={steps} ({successes}/{ep})",
          flush=True,
      )
      if viewer is not None and not viewer.running:
        break
  finally:
    if recorder is not None:
      recorder.close()
    if isinstance(backend, agent.BridgeBackend):
      backend.close()
    if viewer is not None:
      viewer.close()
    if web_files:
      web_files.cleanup()
    env.close()


if __name__ == "__main__":
  app.run(main)
