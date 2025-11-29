# set_pose_pybullet.py
"""
Final pose loader for simple_humanoid.urdf.

Usage:
    python set_pose_pybullet.py

Requirements:
    pip install pybullet numpy
Files expected in working dir:
    - simple_humanoid.urdf
    - theta_init.json   (preferred)  OR theta_init.npy (fallback)

theta_init.json format (example):
{
  "joint_names": ["left_shoulder","left_elbow", ...],
  "angles_deg": [12.3, 45.0, ...]
}
"""
import time
import math
import json
from pathlib import Path

import pybullet as p
import pybullet_data
import numpy as np

# ---------- CONFIG ----------
URDF_PATH = "simple_humanoid.urdf"  # file in the same folder
THETA_JSON = "theta_init.json"
THETA_NPY = "theta_init.npy"

# interpolation & PD gains
INTERP_DURATION = 1.0  # seconds to interpolate from current -> target
SIM_DT = 1.0 / 240.0
POSITION_CONTROL_MAX_FORCE = 500.0
POSITION_CONTROL_KP = 0.8
POSITION_CONTROL_KD = 0.05

# Per-joint optional sign flips and offsets (degrees).
# If a joint moves the wrong way, set sign = -1 for that joint.
# If it needs an offset (e.g., neutral pose differs), set 'offset_deg' accordingly.
#
# Example:
# JOINT_ADJUST = {
#   "left_knee": {"sign": -1, "offset_deg": 10.0},
#   "right_shoulder": {"sign": -1}
# }
JOINT_ADJUST = {}


# ---------- Helpers ----------
def load_theta_file():
    """Load theta data. Prefer JSON (with names). Fallback to npy vector."""
    if Path(THETA_JSON).exists():
        with open(THETA_JSON, "r") as f:
            data = json.load(f)
        jnames = data.get("joint_names")
        angles = data.get("angles_deg")
        if jnames is None or angles is None:
            raise RuntimeError(
                f"{THETA_JSON} must contain 'joint_names' and 'angles_deg'"
            )
        return list(jnames), [float(x) for x in angles]
    if Path(THETA_NPY).exists():
        arr = np.load(THETA_NPY, allow_pickle=True)
        # if it's a dict saved inside .npy:
        if isinstance(arr, np.ndarray) and arr.dtype == object and arr.shape == ():
            d = arr.item()
            if isinstance(d, dict) and "joint_names" in d and "angles_deg" in d:
                return list(d["joint_names"]), [float(x) for x in d["angles_deg"]]
        # otherwise plain vector: we will return None for names and vector for angles
        vec = np.asarray(arr, dtype=float).tolist()
        return None, [float(x) for x in vec]
    raise FileNotFoundError("No theta_init.json or theta_init.npy found in folder.")


def name_index_map(body_id):
    n = p.getNumJoints(body_id)
    m = {}
    for i in range(n):
        info = p.getJointInfo(body_id, i)
        # info[1] is the joint name as bytes or str
        name = info[1].decode("utf-8") if isinstance(info[1], bytes) else str(info[1])
        m[name] = i
    return m


def build_targets_from_file(name_index, file_joint_names, file_angles_deg):
    """
    Return dict mapping joint_index -> target_angle_rad.
    If file_joint_names is None (only vector), we attempt a fallback mapping:
      fallback_order = hips/knees/ankles + pelvis (the pose_to_theta.py uses a named order)
    """
    targets = {}
    if file_joint_names:
        for jname, deg in zip(file_joint_names, file_angles_deg):
            if jname in name_index:
                adj = JOINT_ADJUST.get(jname, {})
                sign = adj.get("sign", 1)
                offset = adj.get("offset_deg", 0.0)
                rad = math.radians(sign * float(deg + offset))
                targets[name_index[jname]] = rad
            else:
                print(
                    f"[INFO] Joint '{jname}' from theta file not found in URDF -> skipping"
                )
    else:
        # Fallback order (if you used the fallback .npy saving from pose_to_theta)
        FALLBACK_ORDER = [
            "left_hip",
            "left_knee",
            "left_ankle",
            "right_hip",
            "right_knee",
            "right_ankle",
            "pelvis_to_torso",
        ]
        L = min(len(file_angles_deg), len(FALLBACK_ORDER))
        for i in range(L):
            jn = FALLBACK_ORDER[i]
            if jn in name_index:
                adj = JOINT_ADJUST.get(jn, {})
                sign = adj.get("sign", 1)
                offset = adj.get("offset_deg", 0.0)
                rad = math.radians(sign * float(file_angles_deg[i] + offset))
                targets[name_index[jn]] = rad
            else:
                print(f"[INFO] fallback joint '{jn}' not found in URDF -> skipping")
    return targets


def get_joint_current_positions(body_id, joint_indices):
    pos = {}
    for j in joint_indices:
        st = p.getJointState(body_id, j)
        pos[j] = st[0] if st is not None else 0.0
    return pos


def smooth_interpolate(
    body_id, targets, duration=1.0, kp=0.8, kd=0.05, max_force=500.0
):
    """
    Interpolate from current joint positions to targets over `duration` seconds.
    """
    if not targets:
        print("[WARN] No targets to move to.")
        return

    dt = SIM_DT
    steps = max(1, int(duration / dt))

    jidxs = list(targets.keys())
    current_map = get_joint_current_positions(body_id, jidxs)
    current_vals = np.array([current_map[j] for j in jidxs], dtype=float)
    target_vals = np.array([targets[j] for j in jidxs], dtype=float)

    for s in range(steps + 1):
        alpha = s / steps
        desired = (1.0 - alpha) * current_vals + alpha * target_vals
        # position control with gains
        p.setJointMotorControlArray(
            bodyIndex=body_id,
            jointIndices=jidxs,
            controlMode=p.POSITION_CONTROL,
            targetPositions=desired.tolist(),
            positionGains=[kp] * len(jidxs),
            velocityGains=[kd] * len(jidxs),
            forces=[max_force] * len(jidxs),
        )
        p.stepSimulation()
        time.sleep(dt)


def reset_stubborn_joints(body_id, targets, threshold=1e-2):
    """If a joint did not reach target (within threshold), reset it directly."""
    for jidx, targ in targets.items():
        st = p.getJointState(body_id, jidx)
        cur = st[0] if st is not None else None
        if cur is None or abs(cur - targ) > threshold:
            try:
                p.resetJointState(body_id, jidx, targ)
            except Exception as e:
                print(f"[WARN] resetJointState failed for joint {jidx}: {e}")


# ---------- Main ----------
def main():
    # Make sure URDF exists
    if not Path(URDF_PATH).exists():
        raise FileNotFoundError(f"URDF not found at {URDF_PATH}")

    # Connect GUI
    physics_client = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)

    # Load plane and robot
    p.loadURDF("plane.urdf")
    robot = p.loadURDF(
        URDF_PATH,
        basePosition=[0, 0, 1.0],
        useFixedBase=False,
        flags=p.URDF_USE_INERTIA_FROM_FILE,
    )

    if p.getConnectionInfo()["isConnected"] == 0:
        raise RuntimeError("PyBullet not connected after load")

    name_map = name_index_map(robot)
    print("Joint name -> index map:", name_map)

    # Load theta file
    file_joint_names, file_angles_deg = load_theta_file()
    print("Loaded theta file. Named joints present:", file_joint_names is not None)

    # Build targets mapping
    targets = build_targets_from_file(name_map, file_joint_names, file_angles_deg)
    if not targets:
        print(
            "[WARN] No valid joint targets found after mapping. Keeping scene open for inspection."
        )
    else:
        # Let simulation settle a bit
        for _ in range(240):
            p.stepSimulation()
            time.sleep(SIM_DT)

        # Smoothly move to the pose
        smooth_interpolate(
            robot,
            targets,
            duration=INTERP_DURATION,
            kp=POSITION_CONTROL_KP,
            kd=POSITION_CONTROL_KD,
            max_force=POSITION_CONTROL_MAX_FORCE,
        )

        # Fallback: reset any joint that did not reach target
        reset_stubborn_joints(robot, targets)

    print("Pose applied. GUI will remain open. Close window to quit.")

    # Keep GUI alive until closed or Ctrl+C
    try:
        while p.isConnected():
            p.stepSimulation()
            time.sleep(SIM_DT)
    except KeyboardInterrupt:
        pass
    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
