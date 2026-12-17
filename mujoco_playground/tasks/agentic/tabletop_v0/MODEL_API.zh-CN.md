# 桌面仿真的双相机与动作接口

打开 [仿真页面](http://localhost:8080/) 选择机械臂和场景。机械臂回到初始观察姿态后，仿真会停在当前帧，等待本机的推理程序发送动作。页面和模型读取同一组画面。

在仓库根目录可用以下命令启动独立的仿真服务。已运行服务时直接使用接口即可。

```bash
MUJOCO_GL=egl uv run --group cpu python -m mujoco_playground.tasks.agentic.tabletop_v0.run \
  --mode=sim --agent=bridge --viewer --panel_port=8080 --http_port=8081 \
  --robot=so101 --task=stack3 --episodes=1000
```

## 读取观测

向 `http://127.0.0.1:8081/obs` 发送 GET 请求。服务只监听本机地址。

| 字段 | 含义 |
| --- | --- |
| `state` | `loading` 加载场景，`ready` 等待动作，`busy` 执行动作，`error` 加载失败。加载期间或失败时只返回状态、场景和机械臂名称。 |
| `robot`、`scene`、`prompt` | 机械臂名称、场景名称、任务指令 |
| `frame_id` | 这次观测的字符串编号。两幅图像和机械臂状态来自同一个仿真时刻。 |
| `resolution` | 两路相机的原生分辨率，按 [宽, 高] 返回，默认 [1280, 960]。网页可切换为 960×720 或 640×480。 |
| `images.overhead`、`images.wrist` | 桌面俯视图和腕部视图，均为 Base64 编码的 RGB PNG。俯视图上方为世界坐标 +X，右方为 −Y。 |
| `ee_pos`、`workspace` | 夹爪中心的世界坐标 [x, y, z] 和工作空间 [最小坐标, 最大坐标]，单位为米 |
| `ee_ori` | 夹爪闭合方向的偏航角、接近方向的下倾角、相对径向的方位偏移，单位为弧度 |
| `joint_pos`、`gripper_state` | 机械臂的原始关节读数和单元素数组形式的夹爪开度。开度 0 表示闭合，1 表示全开。 |
| `phase`、`result` | 当前动作阶段、动作结束后的结果。初始和执行期间结果为空。`result.status` 表示动作执行情况，`result.success` 表示整个场景是否达到目标。 |

在网页右上方选择「双相机分辨率」，两路画面会同时更新。切换时场景、机械臂姿态和任务结果保持不变，旧的帧编号失效。点击任一路画面可放大查看。模型接入时，请按模型要求在推理程序中缩放或裁剪图像。

## 发送动作

向 `http://127.0.0.1:8081/action` 发送 POST 请求，使用 `Content-Type: application/json`。每次提交一个动作，帧编号取自最近一次状态为 `ready` 的观测。例如，模型要求夹爪向世界坐标 +Y 移动 2 厘米时，请求体如下。

```json
{"frame_id":"19456846137789","action":{"op":"move_by","dy":0.02}}
```

| `action.op` | 参数 |
| --- | --- |
| `move_by` | 至少提供一个参数。可用 `dx`、`dy`、`dz`（米，每轴最多 0.5 米）、`dyaw_deg`、`dpitch_deg` 和 `gripper`。控制器会将目标位置限制在工作空间内。 |
| `goto` | 指定工作空间内的 `x`、`y`、`z`。可选 `yaw_deg`、`pitch_deg`、`gripper`。 |
| `grasp`、`place` | 模型给出抓取或放置位置 `x`、`y`、`z`。可选 `yaw_deg`、`pitch_deg`。仿真控制器负责接近、开合夹爪和撤回。 |
| `gripper` | 指定目标开度 `gripper`，范围为 0 到 1。 |
| `home` | 回到初始观察姿态，无需其他参数。 |

动作里带 `_deg` 的角度使用度数，绝对值上限为 360。`yaw_deg` 与夹爪闭合方向相差 90°，传入的角度加 90° 得到闭合方向。`pitch_deg` 表示从水平向下倾斜的角度。

- 收到 HTTP 202 后，等待下一次 `ready` 观测再决定下一步。动作执行完成时，物体可能仍未到达目标位置，需检查 `result.success`。
- 收到 HTTP 409 表示当前帧已失效或仿真正忙。重新读取观测并推理。切换场景、机械臂或重置后应清除模型保存的动作序列。
- 收到 HTTP 400 时，根据响应中的 `error` 修正动作参数。HTTP 415 表示请求类型错误。

## Python 接入示例

以下函数每次调用最多发送一个动作。`predict` 由模型端提供，接收两幅 RGB 图像和观测字典，返回上表中的一个动作字典。任务结束或模型决定等待时可以返回 `None`。

```python
import base64
import io

from PIL import Image
import requests


def step(predict):
    base = "http://127.0.0.1:8081"
    response = requests.get(base + "/obs", timeout=3)
    response.raise_for_status()
    obs = response.json()
    if obs["state"] != "ready" or (obs["result"] or {}).get("success"):
        return obs["state"], obs.get("result")
    images = {
        key: Image.open(io.BytesIO(base64.b64decode(value))).convert("RGB")
        for key, value in obs.pop("images").items()
    }
    action = predict(images["overhead"], images["wrist"], obs)
    if action is None:
        return "ready", obs["result"]
    response = requests.post(
        base + "/action",
        json={"frame_id": obs["frame_id"], "action": action},
        timeout=3,
    )
    if response.status_code == 409:
        return "retry", None
    response.raise_for_status()
    return "busy", None
```

## 使用 π0.5 控制 LIBERO

从桌面仿真右上角进入「π0.5 模型控制」，也可直接打开 [LIBERO 页面](http://localhost:8082/)。选择「打开中层抽屉」，确认模型已连接后开启「模型控制」。关闭开关会暂停，重新开启后会根据当前位置重新推理。关闭网页后，本地仿真服务会继续执行当前任务。切换场景和重置都会停止控制并丢弃剩余动作。

该页面使用 LIBERO Goal 的 Franka Panda 和 10 个任务。模型输入包括场景对应的英文指令、外部和腕部两张 256 × 256 图像，以及末端位置、轴角和双指位置组成的 8 维状态。网页单独渲染同视角的 960 × 960 画面。控制器每次从 50 个动作中最多执行前 20 步，然后重新读取观测。LIBERO 判定任务完成、达到 300 步或推理出错时都会停止。SO-101 和 YAM 继续使用 8080 页面和上文的动作接口。

### 本机部署

LIBERO 独立运行在 Python 3.12 环境，主要依赖为 hf-libero 0.1.6、robosuite 1.4.0、MuJoCo 3.3.7 和 NumPy 1.26。模型服务通过本机 18000 端口访问。GET /health 检查模型状态，POST /infer 接收 prompt、state 和 images，返回 actions 及 inference_ms。images.overhead 对应 LIBERO 的 agentview 外部视角，images.wrist 对应 robot0_eye_in_hand。图像使用 Base64 PNG 编码。

已部署的本机服务可通过以下命令检查。

```bash
systemctl --user status pi05-libero mujoco-playground
curl -fsS http://127.0.0.1:18000/health
```

如远程模型通过 SSH 转发且本地隧道已断开，重新建立从本机 127.0.0.1:18000 到推理服务器 127.0.0.1:8000 的转发，等待页面显示「模型已连接」后再开启模型控制。
