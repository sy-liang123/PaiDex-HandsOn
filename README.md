# Paidex for HandsOn

Run the **Paidex 65k** policy from three RGB views, a measured 52-dimensional end-effector state and an instruction. **World-frame states also require the head camera extrinsics for the current episode.** The model predicts 32 actions with 10 flow integration steps. The local controller executes the first 16 actions before requesting a new prediction.

[Model and evaluation files on Hugging Face](https://huggingface.co/lsy2021/Paidex-HandsOn-Eval/) · [Run 41 tasks](#run-the-41-task-handson-evaluation) · [Task settings](paidex/tasks.json) · [Episode adapter](paidex/adapter.py)

This repository contains inference code for the 41-task local evaluation. The evaluation launcher connects to a separate HandsOn installation. The repository excludes videos, training code and historical simulator patches. The 28k pretraining snapshot uses a different output head and cannot replace the 65k policy.

## Install

Use Python 3.11 on Linux. The CUDA path uses BF16, PyTorch 2.8 and Flash Linear Attention. The CPU path is useful for functional checks on a machine with enough RAM for the model. From the repository root, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[cuda,test]'
```

For CPU checks, install `python -m pip install -e '.[test]'` instead and pass `--device cpu` to the inference commands. Run `python -m pytest -q` for tests that use no model weights.

## Model files

Download the [Paidex 65k weights, configuration and normalization statistics](https://huggingface.co/lsy2021/Paidex-HandsOn-Eval/tree/main/weights/checkpoint-0065000) from [Paidex-HandsOn-Eval on Hugging Face](https://huggingface.co/lsy2021/Paidex-HandsOn-Eval/).

With a local copy of the evaluation repository, point `--checkpoint` at its `weights/checkpoint-0065000` folder. Set `--qwen-dir` to a local [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) configuration and processor directory. The policy loads the full model state from `model.pt` and only needs the Qwen configuration, chat template, tokenizer and image processor assets.

The default layout is

```text
assets/
├── qwen/
│   ├── config.json
│   ├── chat_template.jinja
│   ├── tokenizer.json
│   └── ... processor and tokenizer files
└── weights/checkpoint-0065000/
    ├── config.yaml
    ├── normalization.json
    └── model.pt
```

Run `python -m paidex download` to populate this layout without downloading the evaluation archives. Use `--revision` to select a revision of the Paidex repository. To verify the three local files against the release SHA-256 digests, run

```bash
python -m paidex verify
```

## Predict one chunk

The example generates deterministic synthetic data for an interface check. Use fresh output filenames on subsequent runs.

```bash
python examples/make_packet.py
python -m paidex predict sample.npz --output actions.npy
python -m paidex predict sample.npz --full --output chunk.npy
```

The default output is a float32 NumPy array of shape `[16, 52]`. The full chunk has shape `[32, 52]`. The demo has no physical meaning and should only be used for software checks.

| NPZ key | Type and meaning |
|---|---|
| `front`, `wrist_left`, `wrist_right` | Three H×W×3 uint8 RGB arrays. Map the simulator's `main` view to `front`. Each is resized to 256×256 with bicubic interpolation. |
| `state` | Finite array of shape `[52]`, right hand first, then left. Each hand uses XYZ in metres, a rotation vector in radians, and 20 joint angles in radians. |
| `prompt` | Scalar string containing the task instruction. |
| `task` | Full task key from [tasks.json](paidex/tasks.json), for example `t03_cover_box`. |
| `seed` | Integer request seed. The local rollout uses the policy seed plus the zero-based request index. |
| `initial_state` | First measured world-frame state of this episode, required for `--camera`. |

## Coordinates and action representation

### From EEF52 to 58 dimensions

The public input and output use **EEF52, right hand first**. Each hand has 3 position values, a 3D rotation vector and 20 finger joint angles. Internally, the policy puts the **left hand first** and represents each wrist rotation with six values. This gives **2 × (3 + 6 + 20) = 58** values per step. The measured state conditions both the vision-language prefix and the action expert.

The table uses zero-based Python slices. It shows the state before normalization and the predicted action after denormalization, before converting wrist deltas back to absolute poses.

| Component | Left hand | Right hand | Observed state | Predicted action at step t |
|---|---|---|---|---|
| Wrist position (m) | `[0:3]` | `[29:32]` | `p₀` | `pₜ − p₀` |
| Wrist rotation (6D) | `[3:9]` | `[32:38]` | `six(R₀)` | `six(R₀ᵀ Rₜ) − six(I)` |
| Finger joints (rad) | `[9:29]` | `[38:58]` | 20 absolute angles | 20 absolute target angles |

Wrist poses use the head camera optical frame (x right, y down, z forward). `six(R)` concatenates the first two **columns** of the rotation matrix, so `six(I) = [1, 0, 0, 0, 1, 0]`. All 32 predictions share the current observation `(p₀, R₀)` as their reference. Wrist deltas do not accumulate across steps. Finger angles keep their original order within each hand.

### Required camera extrinsics

For world-frame EEF52, provide the **4×4 head optical camera-to-world transform** `world_T_head_optical` for the same episode. It maps camera points into world coordinates, with translation in metres. Invert a world-to-camera matrix before using it. The adapter needs only the main camera extrinsics.

For the CLI, include the current world-frame `state` and the first measured world-frame `initial_state` in `episode.npz`, alongside the images, instruction, task and seed. Pass the episode camera file separately.

```bash
python -m paidex predict episode.npz --camera camera_initial_000.json --output world_actions.npy
```

[`read_camera`](paidex/adapter.py) validates the main camera readback and computes `world_T_head_optical = actual_opengl @ diag(1, -1, -1, 1)`. If you already have the optical transform, pass it directly to `Policy.predict_world(packet, initial_state, world_T_head_optical)` without applying the axis conversion again.

Without `--camera`, the CLI assumes the state is already in the checkpoint’s nominal frame. The HTTP service makes the same assumption. For world-frame data, use the client-side adapter below to transform the state before sending it and the actions after receiving them.

The local simulator adapter reads this file at the first policy request of each episode. The official leaderboard restricts evaluator file access, so this local adapter requires changes before a leaderboard run.

## Local HTTP inference

Start one service per GPU and select the GPU with `CUDA_VISIBLE_DEVICES`. The service binds to loopback and accepts trusted local clients. It groups up to four requests over a 4 ms window, with one random generator per request.

```bash
CUDA_VISIBLE_DEVICES=0 python -m paidex serve --port 8000
```

In another terminal in the same environment, use the sample packet above.

```bash
python examples/http_client.py sample.npz --port 8000
```

`GET /` returns the policy metadata. `POST /` accepts an NPZ body and returns JSON containing `actions`, `request_seed`, `batch_id`, `batch_size` and `row`. The client writes `http_actions.npy`. The server is stateless across episodes. For simulator integration, create one adapter per episode and retain its initial state across requests.

```python
from paidex.adapter import EpisodeAdapter, read_camera
from paidex.policy import read_config

config = read_config("assets/weights/checkpoint-0065000")
nominal = config["data"]["public_nominal_world_T_head_optical"]
adapter = EpisodeAdapter(task, initial_state, nominal, read_camera(camera_file))

# At each replan, place this state in the NPZ request.
request_state = adapter.state(current_world_state)
# After receiving the response, map the 16 actions to the simulator.
world_actions = adapter.actions(response["actions"])
```

## Run the 41-task HandsOn evaluation

The archived Paidex 65k run has **2,268 successes in 4,100 scored episodes**. Each of 41 Core tasks contributes 100 episodes. The other 9 Core tasks and all 16 Transfer tasks were unmeasured and have no videos. Counting those 25 tasks as zero gives a **local Overall of 34.36%** across 66 equally weighted tasks.

### Recompute the archived result

From the Paidex root, use the local evaluation repository or fetch only its results index from Hugging Face. Pick one of these commands.

```bash
python -m paidex.evaluate score /path/to/Paidex-HandsOn-Eval/HandsOn_eval_v1/Paidex_65k/results.jsonl --json reference.json
python -m paidex.evaluate score --json reference.json
```

This uses no GPU or model weights. The scorer checks [the 4,100 task, candidate and seed combinations](paidex/seeds.csv), rejects duplicate or missing scored episodes and reports whether the index SHA-256 matches the reference. It excludes 204 rejected resets. Inspect the per-task counts in `reference.json`. For the full plan the arithmetic is `100 × (2268 / 100) / 66 = 34.36%`.

### Set up the official simulator

Use separate Python environments for inference and simulation. The launcher targets the [HandsOn PhysX evaluator](https://github.com/TsinghuaC3I/HandsOn/tree/7d1d93fdc201f7aab8eb40d81e2667b43b00651b). Follow its [installation and asset instructions](https://github.com/TsinghuaC3I/HandsOn/blob/7d1d93fdc201f7aab8eb40d81e2667b43b00651b/docs/installation.md) for Linux x86_64, Python 3.11, Isaac Sim 5.1.0.0 and Isaac Lab v2.3.2. Put `ffmpeg` on PATH. Run the commands below in the **Paidex environment**, with `SIM_PY` pointing to the separately prepared simulator interpreter.

```bash
export HANDSON="$PWD/../HandsOn"
export SIM_PY="/absolute/path/to/simulator-venv/bin/python"
git clone https://github.com/TsinghuaC3I/HandsOn.git "$HANDSON"
git -C "$HANDSON" checkout --detach 7d1d93fdc201f7aab8eb40d81e2667b43b00651b
(
  cd "$HANDSON"
  "$SIM_PY" -m pip install -c requirements/simulator-constraints.txt -e ./handson
  "$SIM_PY" -m handson.robots --check
  "$SIM_PY" -m handson.sim.isaaclab.render_assets --packaged-only
)
python -m paidex.evaluate plan
python -m paidex.evaluate check --handson "$HANDSON" --sim-python "$SIM_PY"
```

The check validates the checkout, matches all fixed seeds against the simulator's public seed function and constructs CPU task factories. GPU physics and rendering start only with the run command.

### Start a new evaluation

Prepare the model files above. Both examples assume the default asset layout. To use another location, add `--checkpoint /path/to/checkpoint-0065000 --qwen-dir /path/to/qwen` to each run. The launcher checks the three model files, starts one policy per GPU, and creates an isolated loopback HTTP endpoint and a fresh PhysX process for each episode. The simulator supplies the three RGB views, measured state and instruction. The bridge reads that episode’s camera calibration, retains its initial state, and returns 16 world-frame actions per request. The action horizon and render stride are both 16. No separate `serve` process is needed.

First run a single full T03 episode. Its output directory is separate from the full run.

```bash
bash scripts/eval41.sh --handson "$HANDSON" --sim-python "$SIM_PY" --gpus 0 --task t03_cover_box --limit 1 --output runs/check-t03
```

For all 41 tasks and 100 episodes per task, use the GPU indices available on your machine. The example uses eight GPUs and one simulator slot per GPU. Use `--gpus 0` for one GPU. Increase `--slots` up to 5 only after checking GPU memory and simulator placement.

```bash
bash scripts/eval41.sh --handson "$HANDSON" --sim-python "$SIM_PY" --gpus 0,1,2,3,4,5,6,7 --slots 1 --mode fixed --output runs/core41
python -m paidex.evaluate report --output runs/core41
```

- **Fixed seeds** use exactly the archived candidates. A rejected reset leaves a gap. The launcher withholds Overall until all 4,100 episodes have valid results.
- **Ordered candidates** use `--mode ordered` with a new output directory. Each task starts at candidate 0 and takes the first 100 accepted candidates from at most 200. Only a native reset rejection before the recording origin advances the candidate without a score. The resulting seed set can differ from the archive.
- **One attempt per candidate.** In a given output directory the launcher runs only candidates that have no existing attempt. It keeps successes, failures and native reset decisions. An incomplete or invalid attempt stops that task for inspection.
- **Inspect** `trials/<task>/<candidate>/attempt_0000/` for the local launch record, command log and native `episode/` folder. The latter contains `RESULT.json` or `ERROR.json`, plus `policy_000/steps.jsonl` and three MP4s for completed runs. The launcher writes `results.jsonl` and `summary.json` when it stops. Use `report` to rebuild them from a stopped run.

### Interpretation

The historical run used a local Isaac Sim 6 compatibility setup, task-specific environment fixes and optimized rendering, including 8 SPP and synchronized views with wrist exposure compensation on part of the run. The original evaluator revision was not recorded. This launcher uses the pinned public simulator and its native rendering and reset behavior. A fresh run may produce different observations, accepted resets and scores.

The 41-task comparison uses task-dependent hand settings, seeded policy noise and episode camera calibration. These local results are **not an official leaderboard submission**. The [leaderboard rules](https://github.com/TsinghuaC3I/HandsOn/blob/main/leaderboard/README.md) restrict the use of task IDs and seeds for actions and require a separate full-suite submission procedure.
