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

"""Tests for the simulation task panel."""

import base64
import io
import json
import tempfile
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from mujoco_playground.tasks.agentic.tabletop_v0 import agent
from mujoco_playground.tasks.agentic.tabletop_v0 import embodiment
from mujoco_playground.tasks.agentic.tabletop_v0 import env
from mujoco_playground.tasks.agentic.tabletop_v0 import panel
from mujoco_playground.tasks.agentic.tabletop_v0 import task
import numpy as np
from PIL import Image
import torch


class PanelTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.bridge = panel.PanelBridge(
        scene="stack3",
        viewer_port=8080,
        task_prompt="stack",
        bridge_dir=self.enterContext(tempfile.TemporaryDirectory()),
        http_port=0,
        emb="yam",
    )
    self.addCleanup(self.bridge.close)
    self.url = f"http://127.0.0.1:{self.bridge.http_port}"
    self.camera = mock.patch.object(
        self.bridge,
        "_render",
        side_effect=lambda camera: np.full(
            (2, 3, 3), 80 if camera == "overhead" else 160, dtype=np.uint8
        ),
    )
    self.camera.start()
    self.addCleanup(self.camera.stop)
    self.obs = dict(
        ee_pos=torch.tensor([[0.25, 0.0, 0.1]]),
        ee_ori=torch.zeros((1, 3)),
        joint_pos=torch.zeros((1, 7)),
        gripper_state=torch.tensor([[0.5]]),
    )
    self.bridge.on_reset(self.obs)

  def _get(self):
    with urllib.request.urlopen(self.url + "/obs", timeout=2) as response:
      return json.load(response)

  def _post(self, path, data, headers, status):
    request = urllib.request.Request(
        self.url + path, data=data, headers=headers
    )
    try:
      response = urllib.request.urlopen(request, timeout=2)
    except urllib.error.HTTPError as error:
      response = error
    with response:
      self.assertEqual(response.code, status)
      return json.load(response)

  def _act(self, frame, action, status):
    return self._post(
        "/action",
        json.dumps(dict(frame_id=frame, action=action)).encode(),
        {"Content-Type": "application/json"},
        status,
    )

  def test_paired_observation_waits_for_action(self):
    data = self._get()
    self.assertEqual(data["state"], "ready")
    self.assertEqual(data["gripper_state"], [0.5])
    for name, value in (("overhead", 80), ("wrist", 160)):
      with Image.open(
          io.BytesIO(base64.b64decode(data["images"][name]))
      ) as img:
        self.assertEqual(img.size, (3, 2))
        self.assertEqual(img.getpixel((0, 0)), (value,) * 3)
    self.assertIsNone(self.bridge.plan(self.obs))
    self.assertEqual(self._get(), data)

  def test_scene_request_invalidates_observation(self):
    origin = {"Origin": "http://localhost:8080"}
    frame = self._get()["frame_id"]
    self._post("/panel", b"reset", {}, 403)
    self._post("/panel", b"run", origin, 400)
    self._post("/plan", b"{}", {}, 404)
    self._post("/panel", b"banana_in_bowl", origin, 202)
    self.assertEqual(self.bridge.request, "banana_in_bowl")
    self.assertNotIn("images", self._get())
    self._act(frame, {"op": "home"}, 409)
    self.bridge.request = ""
    self.bridge.on_reset(self.obs)
    self._act(frame, {"op": "home"}, 409)
    self.assertFalse(self.bridge.has_pending_plan())

  def test_registered_scenes(self):
    for scene in task.TASKS:
      self.assertTrue(self.bridge.submit(scene))
      self.bridge.request = ""
      self.bridge.on_reset(self.obs)

  def test_single_action_and_result(self):
    frame = self._get()["frame_id"]
    action = {"op": "move_by", "dy": 0.01}
    self.assertEqual(self._act(frame, action, 202)["state"], "busy")
    self._act(frame, action, 409)
    self.assertFalse(self.bridge.submit("reset"))
    self.assertEqual(self.bridge.plan(self.obs), [action])
    self.assertIsNone(self.bridge.plan(self.obs))
    self.bridge.on_plan_done(self.obs, "done", False)
    data = self._get()
    self.assertEqual(data["result"], dict(status="done", success=False))
    self.assertEqual(data["state"], "ready")
    self.assertNotEqual(frame, data["frame_id"])
    self._act(frame, action, 409)
    self._act(data["frame_id"], {"op": "gripper", "gripper": 0.5}, 202)

  def test_simulated_motion_updates_both_cameras(self):
    self.camera.stop()
    simulation = env.create_sim_env(
        robot="yam", task="stack3", panel_cameras=True
    )
    self.bridge.set_sim(simulation.device_layer.sim)
    self.addCleanup(simulation.close)
    policy = agent.AgentPolicy(self.bridge, "yam")
    ts = simulation.reset()
    policy.reset(ts.observation)
    for _ in range(150):
      action = policy.step(ts.observation)
      if policy.idle:
        break
      ts = simulation.step({"action": action})
    self.assertTrue(policy.idle)
    before = self._get()
    self._act(before["frame_id"], {"op": "move_by", "dy": 0.025}, 202)
    for _ in range(150):
      action = policy.step(ts.observation)
      if policy.idle:
        break
      ts = simulation.step({"action": action})
    after = self._get()
    self.assertEqual(after["state"], "ready")
    self.assertGreater(after["ee_pos"][1] - before["ee_pos"][1], 0.01)
    for camera in ("overhead", "wrist"):
      self.assertNotEqual(before["images"][camera], after["images"][camera])

  def test_resize_preserves_scene_and_invalidates_frame(self):
    self.camera.stop()
    simulation = env.create_sim_env(
        robot="so101", task="stack3", panel_cameras=True
    )
    self.addCleanup(simulation.close)
    sim = simulation.device_layer.sim
    self.bridge.switch_robot(embodiment.get("so101"), "stack")
    self.bridge.set_sim(sim)
    obs = simulation.reset().observation
    self.bridge.on_reset(obs)
    qpos = sim.mj_data.qpos.copy()
    data = self._get()
    self.assertEqual(data["resolution"], [1280, 960])
    for command, size in panel.RESOLUTIONS.items():
      old = data["frame_id"]
      self._post(
          "/panel", command.encode(), {"Origin": "http://localhost:8080"}, 202
      )
      self.bridge.resize(self.bridge.request, obs)
      data = self._get()
      self.assertEqual(data["resolution"], list(size))
      for image in data["images"].values():
        with Image.open(io.BytesIO(base64.b64decode(image))) as img:
          self.assertEqual(img.size, size)
      np.testing.assert_array_equal(qpos, sim.mj_data.qpos)
      self._act(old, {"op": "home"}, 409)

  def test_invalid_action_keeps_frame_available(self):
    frame = self._get()["frame_id"]
    for action in (
        {"op": "run"},
        {"op": "goto", "z": 0.1},
        {"op": "goto", "x": 1, "y": 0, "z": 0.1},
        {"op": "gripper", "gripper": 1.1},
        {"op": "move_by", "dx": float("nan")},
        {"op": "home", "speed": 0},
    ):
      self._act(frame, action, 400)
    self.assertFalse(self.bridge.has_pending_plan())
    self._act(frame, {"op": "home"}, 202)


if __name__ == "__main__":
  absltest.main()
