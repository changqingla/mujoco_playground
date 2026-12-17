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

"""Checks observation and action conventions and cancellation of stale plans."""

from unittest import mock

from absl.testing import absltest
from mujoco_playground.tasks.agentic.tabletop_v0 import libero_panel
import numpy as np


def _observation() -> dict:
  image = np.zeros((4, 4, 3), dtype=np.uint8)
  return {
      "robot0_eef_pos": [0.1, 0.2, 0.3],
      "robot0_eef_quat": np.array([0, 0, 1, 0]),
      "robot0_gripper_qpos": [0.03, -0.03],
      "agentview_image": image,
      "robot0_eye_in_hand_image": image,
  }


class LiberoPanelTest(absltest.TestCase):

  @mock.patch.object(
      libero_panel, "_MODEL", mock.Mock(value="http://localhost")
  )
  @mock.patch.object(libero_panel.requests, "post")
  def test_policy_contract(self, post):
    reply = dict(actions=np.ones((50, 7)).tolist(), inference_ms=250)
    post.return_value.json.return_value = reply
    actions, latency = libero_panel._infer("open_drawer", _observation())
    sent = post.call_args.kwargs["json"]
    self.assertEqual(sent["prompt"], "open drawer")
    self.assertCountEqual(sent["images"], ["overhead", "wrist"])
    np.testing.assert_allclose(
        sent["state"], [0.1, 0.2, 0.3, 0, 0, np.pi, 0.03, -0.03]
    )
    self.assertEqual(actions.shape, (20, 7))
    self.assertEqual(latency, 250)
    reply["actions"][0][0] = float("nan")
    with self.assertRaises(ValueError):
      libero_panel._infer("open_drawer", _observation())

  def test_pause_invalidates_inflight_response(self):
    session = libero_panel.Session()
    session.phase = "paused"
    self.assertTrue(session.command("enable"))
    revision = session.revision
    self.assertTrue(session.command("pause"))
    self.assertTrue(session.command("enable"))
    self.assertNotEqual(session.revision, revision)
    self.assertTrue(session.command("reset"))
    self.assertFalse(session.command("enable"))
    self.assertEqual(session.phase, "loading")

  def test_switch_clears_previous_task(self):
    session = libero_panel.Session()
    session.frame = dict(id="1", images={"wrist": "abc"})
    session.steps = 34
    self.assertNotIn("images", session.snapshot("1"))
    self.assertTrue(session.command("put_the_bowl_on_the_plate"))
    self.assertNotIn("id", session.snapshot(""))
    self.assertEqual(session.steps, 0)


if __name__ == "__main__":
  absltest.main()
