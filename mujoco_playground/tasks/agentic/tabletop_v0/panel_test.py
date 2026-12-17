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

import json
import tempfile
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from mujoco_playground.tasks.agentic.tabletop_v0 import agent
from mujoco_playground.tasks.agentic.tabletop_v0 import panel
from mujoco_playground.tasks.agentic.tabletop_v0 import task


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
    self.bridge.state = "ready"

  def test_scene_request(self):
    url = f"http://127.0.0.1:{self.bridge.http_port}/panel"
    with self.assertRaises(urllib.error.HTTPError) as error:
      urllib.request.urlopen(url, data=b"run", timeout=2)
    self.assertEqual(error.exception.code, 403)
    request = urllib.request.Request(
        url, data=b"banana_in_bowl", headers={"Origin": "http://localhost:8080"}
    )
    with urllib.request.urlopen(request, timeout=2) as response:
      self.assertEqual(response.status, 202)
      self.assertTrue(json.load(response)["pending"])
    self.assertEqual(self.bridge.request, "banana_in_bowl")
    self.assertFalse(self.bridge.submit("run"))

  def test_registered_scenes(self):
    for scene in task.TASKS:
      self.assertTrue(self.bridge.submit(scene))
      self.bridge.request = ""
    self.assertFalse(self.bridge.submit("unknown"))
    self.assertFalse(self.bridge.submit("stop"))

  @mock.patch.object(agent.BridgeBackend, "on_plan_done")
  def test_run_stop_and_retry(self, _):
    self.bridge.start(mock.Mock())
    self.assertFalse(self.bridge.submit("reset"))
    self.assertFalse(self.bridge.submit("so101"))
    self.assertTrue(self.bridge.submit("stop"))
    self.bridge.request = ""
    self.bridge.on_plan_done({}, "stopped", False)
    self.assertEqual(self.bridge.state, "stopped")
    self.assertFalse(self.bridge.has_pending_plan())
    self.bridge.start(mock.Mock())
    self.bridge.on_plan_done({}, "done", False)
    self.assertTrue(self.bridge.has_pending_plan())
    self.bridge.on_plan_done({}, "done", True)
    self.assertEqual(self.bridge.state, "success")
    self.assertFalse(self.bridge.has_pending_plan())


if __name__ == "__main__":
  absltest.main()
