# set_pose_pybullet.py
import pybullet as p
import pybullet_data
import time
import numpy as np
import json
import os
import math
from pathlib import Path

# ---------- Config ----------
# Path to your URDF (change if needed)
URDF_PATH = "simple_humanoid.urdf"
BASE_POS = [0, 0, 1.0]

# Filenames to look for (prefer npy then json)
THETA_NPY = "theta_init.npy"
THETA_JSON = "theta_init.json"

# Position control PD-ish gains
POSITION_CONTROL_MAX_FORCE = 500.0
POSITION_CONTROL_KP = 0.8
POSITION_CONTROL_KD = 0.05

# Duration over which to interpolate to new pose (seconds)
INTERP_DURATION = 1.0


# ---------- Helpers ----------
def name_to_index_map(body_id):
    n = p.getNumJoints(body_id)
    mapping = {}
    for i in range(n):
        info = p.getJointInfo(body_id, i)
        name = info[1].decode("utf-8")
        mapping[name] = i
    return mapping


def load_theta():
    """Try loading theta_init from npy or json. Returns (joint_names, angles_deg)."""
    if os.path.exists(THETA_NPY):
        arr = np.load(THETA_NPY, allow_pickle=True)
        # we allow either: plain vector, or dict {'joint_names':..., 'angles_deg':...}
        if isinstance(arr, np.ndarray) and arr.dtype == object and arr.shape == ():
            # saved dict case
            d = arr.item()
            if isinstance(d, dict) and "joint_names" in d and "angles_deg" in d:
                return list(d["joint_names"]), list(d["angles_deg"])
        # otherwise plain vector (assume fixed order: see fallback JOINT_NAME_ORDER below)
        return None, np.asarray(arr, dtype=float).tolist()
    if os.path.exists(THETA_JSON):
        with open(THETA_JSON, "r") as f:
            d = json.load(f)
        return d.get("joint_names"), d.get("angles_deg")
    raise FileNotFoundError(
        f"Neither {THETA_NPY} nor {THETA_JSON} found. Save theta_init from task1."
    )


def match_and_build_target(name_index_map, file_joint_names, file_angles_deg):
    """
    Build target dict mapping joint_index -> target_rad.
    If the file provides joint_names, use that mapping.
    If the file provides only a vector, we attempt a sensible fallback mapping (hips/knees/ankles).
    """
    targets = {}
    if file_joint_names:
        # map by name
        for jname, ang_deg in zip(file_joint_names, file_angles_deg):
            if jname in name_index_map:
                targets[name_index_map[jname]] = math.radians(float(ang_deg))
            else:
                print(
                    f"[INFO] joint '{jname}' from theta file not found in URDF -> skipping"
                )
    else:
        # fallback: assume vector order corresponds to this default list (edit if you used another order)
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
            if jn in name_index_map:
                targets[name_index_map[jn]] = math.radians(float(file_angles_deg[i]))
            else:
                print(f"[INFO] fallback joint '{jn}' not found in URDF -> skipping")
    return targets


def get_current_joint_positions(body_id, joint_indices):
    pos = {}
    for j in joint_indices:
        st = p.getJointState(body_id, j)
        pos[j] = st[0]
    return pos


def smooth_move_to_targets(
    body_id, targets, duration=1.0, kp=0.8, kd=0.05, max_force=500.0
):
    """
    targets: dict {joint_index: target_pos_rad}
    Interpolates linearly in joint-space from current -> target over `duration` seconds,
    applying position control each simulation step.
    """
    if not targets:
        print("[WARN] No targets to move to.")
        return

    dt = 1.0 / 240.0
    steps = max(1, int(duration / dt))

    current = get_current_joint_positions(body_id, list(targets.keys()))
    # create arrays
    jidxs = list(targets.keys())
    current_vals = np.array([current[j] for j in jidxs], dtype=float)
    target_vals = np.array([targets[j] for j in jidxs], dtype=float)
    for s in range(steps + 1):
        alpha = s / steps
        desired = (1.0 - alpha) * current_vals + alpha * target_vals
        # set position control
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


def reset_unmoved_targets(body_id, targets):
    """If motors are disabled or constraints prevent moving, fallback to resetJointState for any joint still far."""
    for jidx, targ in targets.items():
        st = p.getJointState(body_id, jidx)
        if abs(st[0] - targ) > 1e-2:
            try:
                p.resetJointState(body_id, jidx, targ)
            except Exception as e:
                print(f"[WARN] resetJointState failed for joint {jidx}: {e}")


# ---------- Main ----------
if __name__ == "__main__":
    # Connect
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)

    plane = p.loadURDF("plane.urdf")

    # Load robot
    robot_path = Path(URDF_PATH)
    if not robot_path.exists():
        raise FileNotFoundError(f"URDF not found at {URDF_PATH}")
    robot = p.loadURDF(str(robot_path), basePosition=BASE_POS, useFixedBase=False)

    # Safety: ensure connected
    if p.getConnectionInfo()["isConnected"] == 0:
        raise RuntimeError("PyBullet failed to connect.")

    name_index = name_to_index_map(robot)
    print("Joint name->index:", name_index)

    # Load theta_init file
    file_joint_names, file_angles_deg = load_theta()
    print("Loaded theta from file. Provided joint names:", file_joint_names is not None)

    # Map to existing joints
    targets = match_and_build_target(name_index, file_joint_names, file_angles_deg)
    if not targets:
        print(
            "[WARN] No valid joint targets found after mapping. Exiting but keeping GUI open."
        )
    else:
        # Let model settle
        for _ in range(240):
            p.stepSimulation()
            time.sleep(1.0 / 240.0)

        # Smooth move
        smooth_move_to_targets(
            robot,
            targets,
            duration=INTERP_DURATION,
            kp=POSITION_CONTROL_KP,
            kd=POSITION_CONTROL_KD,
            max_force=POSITION_CONTROL_MAX_FORCE,
        )

        # Fallback reset for any joint that didn't reach target
        reset_unmoved_targets(robot, targets)

    print("Done setting pose. GUI will remain open. Close window to exit script.")

    # keep GUI alive
    try:
        while p.isConnected():
            p.stepSimulation()
            time.sleep(1.0 / 240.0)
    except KeyboardInterrupt:
        pass
    finally:
        p.disconnect()
