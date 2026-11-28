# Running MouseArmImitationLearning on macOS (Apple Silicon)

The project targets Linux and CUDA. This folder holds what it takes to run it on a Mac, CPU only.
No Python source file was changed for macOS.

## Tested on

| | |
|---|---|
| Base commit | `a414e99` |
| Machine | Apple Silicon (arm64), 12 cores, 32 GB RAM |
| macOS | 27.0.1 |
| Python | 3.10 (installed with uv) |
| Packages | torch 2.10.0, mujoco 3.5.0, skrl 2.1.0, gymnasium 1.2.3, numpy 2.2.6, scipy 1.14.1 |
| Device | CPU (the Apple GPU is not used) |

## Quick start

```bash
git clone https://github.com/Al-Borno-Lab/MouseArmImitationLearning.git
cd MouseArmImitationLearning
macos/setup_mac.sh          # uv, Python 3.10 .venv, packages, public model and data, headers
```

Scale the arm to one reach (example: reachset 1, reach 1):

```bash
macos/run.sh imitation_learning/scale_model.py models/mujoco_model_torque.xml \
  data_headered/reachset_1/adjusted_kinematics_1.csv models/scaled_mujoco_model_torque_r1k1.xml
```

Edit `imitation_learning/config.yml` to use the public data (see fix 4), then:

```bash
macos/run.sh imitation_learning/train_test_record.py             # train or record
macos/run.sh --viewer imitation_learning/train_test_record.py    # test mode with the live viewer
```

Everything that setup makes (`.venv/`, `.tools/`, `.cache/`) is inside the repo and ignored by git.
The downloaded `models/`, `MouseArmKinematics/`, `data_headered/` and the `runs/` output are not ignored, so do not use `git add .`.

## Problems and fixes

### 1. The pinned scipy does not load on recent macOS

With `scipy==1.15.3`, `import scipy.optimize` fails (and `imitation_env.py` imports it):

```
ImportError: dlopen(.../scipy/sparse/linalg/_propack/_spropack.cpython-310-darwin.so, 0x0002):
tried: '...' (section '__DATA/__thread_bss' has a zero-fill section type, but offset field is not zero)
```

Fix: `requirements.txt` now pins `scipy==1.14.1` on macOS only (environment marker). Linux keeps 1.15.3.
Training and record mode work with 1.14.1. The scripts in `analysis/` were not run with it.

### 2. The public kinematics files have no header row

The files in `AlBornoLab/MouseArmKinematics` have 13 unnamed columns, but `scale_model.py` and `imitation_env.py` look columns up by name:

```
ValueError: Missing kinematic columns: ['shoulder_x', 'shoulder_y', 'shoulder_z', 'elbow_x', ...]
```

Fix: `setup_mac.sh` writes copies with this header into `data_headered/`:

```
time,paw_x,paw_y,paw_z,marker_x,marker_y,marker_z,shoulder_x,shoulder_y,shoulder_z,elbow_x,elbow_y,elbow_z
```

**This column mapping is inferred, not documented. Please confirm it.** It comes from two checks:
shoulder–elbow and elbow–paw keep a constant distance across frames (rigid bones) and the shoulder barely moves;
and it matches the slices in `imitation_env.py` (paw 1–3, shoulder 7–9, elbow 10–12).
Columns 4–6 are not used by the code; the name `marker` is a placeholder.

This affects Linux too, not only macOS.

### 3. `checkpoint_interval` in the shipped config was invalid

`config.yml` had `checkpoint_interval: 10000`, but `build_checkpoint_percentages` raises `ValueError` unless the value is a percentage from 1 to 99.
Fix: the default is now `10`. This affects all platforms.

### 4. The shipped config points to restricted data

`config.yml` uses the Welle dataset, which needs authorization. For public data, set (paths relative to the repo root):

```yaml
general:
  name: my_run            # a new name for each new experiment
  folder: ./runs/main
environment:
  model: models/scaled_mujoco_model_torque_r1k1.xml
  kinematics: data_headered/reachset_1/adjusted_kinematics_1.csv   # one file, or a folder for several reaches
  path_steps: 0           # 0 for one reach, 3 for a folder of reaches
```

Bone lengths are constant within a reachset but differ between reachsets (upper arm 7.4–14.5 mm), so scale one arm per reachset.

### 5. Fork safety

The code uses `fork` multiprocessing, so `run.sh` sets `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES` as a precaution.
It was never run without it, so it is not proven to be required.

### 6. The live viewer

On macOS the MuJoCo viewer must run under `mjpython`, not `python`. `run.sh --viewer` does this.
Test mode waits for a key press before each episode; pipe `yes ""` into it to skip that.

### 7. The README TensorBoard command is Linux-only

It uses `shuf` and `xdg-open`. On a Mac:

```bash
.venv/bin/tensorboard --logdir ./runs --port 6006
open http://localhost:6006
```

### 8. Offscreen line markers crash

Drawing an `mjGEOM_LINE` marker with `mujoco.Renderer` crashes with SIGBUS. Sphere markers are fine.
The repo's train and record modes do not render offscreen, so this only matters for custom video scripts.

## Speed on this Mac

With 8 parallel environments, an LSTM 256 policy (10 epochs) ran about 160–190 steps/s while sharing the CPU with other runs, and a small LSTM 64 ran about 460 steps/s alone.
The lab default (LSTM 512, 30 epochs) ran about 37 steps/s, about 7.5 hours per 1M steps.

## Not tested

- The neural comparison scripts in `analysis/` (they need the restricted Welle data).
- The `cloud/` scripts.
- Other Mac models or macOS versions.
