# pose_to_theta.py
import cv2
import numpy as np
import mediapipe as mp
from math import acos, degrees
import json

mp_pose = mp.solutions.pose

# ---------- CONFIG ----------
SELECTED_LANDMARKS = [
    "NOSE",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_INDEX",
    "RIGHT_INDEX",
    "LEFT_PINKY",
    "RIGHT_PINKY",
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX",
    "MIDHIP",
]

# Order MUST match URDF joint names
JOINT_NAME_ORDER = [
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_hip",
    "left_knee",
    "left_ankle",
    "right_hip",
    "right_knee",
    "right_ankle",
    "pelvis_to_torso",
]

# Angle triplets in the same order as JOINT_NAME_ORDER
ANGLE_TRIPLETS = [
    ("MIDHIP", "LEFT_SHOULDER", "LEFT_ELBOW"),  # left_shoulder
    ("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"),  # left_elbow
    ("LEFT_ELBOW", "LEFT_WRIST", "LEFT_INDEX"),  # left_wrist
    ("MIDHIP", "RIGHT_SHOULDER", "RIGHT_ELBOW"),
    ("RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"),
    ("RIGHT_ELBOW", "RIGHT_WRIST", "RIGHT_INDEX"),
    ("LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"),  # left hip
    ("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"),  # left knee
    ("LEFT_KNEE", "LEFT_ANKLE", "LEFT_FOOT_INDEX"),  # left ankle
    ("RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE"),
    ("RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"),
    ("RIGHT_KNEE", "RIGHT_ANKLE", "RIGHT_FOOT_INDEX"),
    ("NOSE", "MIDHIP", "LEFT_HIP"),  # pelvis-to-torso approx
]


# ---------- Helpers ----------
def landmark_name_to_index(name):
    try:
        return mp_pose.PoseLandmark[name].value
    except Exception:
        return None


def angle_between_points(a, b, c):
    """
    Computes angle ABC (at B) using 2D pixel coordinates.
    """
    a = np.array(a[:2], dtype=float)
    b = np.array(b[:2], dtype=float)
    c = np.array(c[:2], dtype=float)

    ba = a - b
    bc = c - b
    if np.linalg.norm(ba) < 1e-6 or np.linalg.norm(bc) < 1e-6:
        return 0.0

    cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    cosang = float(np.clip(cosang, -1.0, 1.0))

    return degrees(acos(cosang))


# ---------- Main Extraction ----------
def extract_pose_and_angles(image_path, annotated_out="annotated.png"):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    H, W = img.shape[:2]

    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=2,
        enable_segmentation=False,
        min_detection_confidence=0.5,
    ) as pose:

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if not results.pose_landmarks:
            raise RuntimeError("No pose detected in image")

        landmarks = results.pose_landmarks.landmark

        # Build name → coordinate dict
        lm_dict = {}
        for name in SELECTED_LANDMARKS:
            idx = landmark_name_to_index(name)

            if idx is None:
                if name == "MIDHIP":
                    li = landmark_name_to_index("LEFT_HIP")
                    ri = landmark_name_to_index("RIGHT_HIP")

                    if li is not None and ri is not None:
                        lml = landmarks[li]
                        lmr = landmarks[ri]
                        x = (lml.x + lmr.x) / 2 * W
                        y = (lml.y + lmr.y) / 2 * H
                        vis = (lml.visibility + lmr.visibility) / 2
                        lm_dict[name] = (x, y, vis)
                    else:
                        lm_dict[name] = (0, 0, 0)
                else:
                    lm_dict[name] = (0, 0, 0)

            else:
                l = landmarks[idx]
                lm_dict[name] = (l.x * W, l.y * H, l.visibility)

        skeleton_matrix = np.array(
            [lm_dict[name] for name in SELECTED_LANDMARKS], dtype=float
        )

        # Draw annotated skeleton
        annotated = img.copy()
        for name, (x, y, v) in lm_dict.items():
            if v > 0.2:
                cv2.circle(annotated, (int(x), int(y)), 4, (0, 255, 0), -1)

        # Simple skeleton edges
        EDGES = [
            ("LEFT_SHOULDER", "RIGHT_SHOULDER"),
            ("LEFT_SHOULDER", "LEFT_ELBOW"),
            ("LEFT_ELBOW", "LEFT_WRIST"),
            ("RIGHT_SHOULDER", "RIGHT_ELBOW"),
            ("RIGHT_ELBOW", "RIGHT_WRIST"),
            ("LEFT_HIP", "RIGHT_HIP"),
            ("LEFT_HIP", "LEFT_KNEE"),
            ("LEFT_KNEE", "LEFT_ANKLE"),
            ("RIGHT_HIP", "RIGHT_KNEE"),
            ("RIGHT_KNEE", "RIGHT_ANKLE"),
            ("NOSE", "MIDHIP"),
        ]

        for a, b in EDGES:
            ax, ay, _ = lm_dict.get(a, (0, 0, 0))
            bx, by, _ = lm_dict.get(b, (0, 0, 0))
            if ax > 0 and bx > 0:
                cv2.line(
                    annotated, (int(ax), int(ay)), (int(bx), int(by)), (0, 200, 255), 2
                )

        cv2.imwrite(annotated_out, annotated)

        # Compute angles in the correct order
        angles = []
        for pa, joint, ch in ANGLE_TRIPLETS:
            pa_c = lm_dict.get(pa, (0, 0, 0))
            j_c = lm_dict.get(joint, (0, 0, 0))
            ch_c = lm_dict.get(ch, (0, 0, 0))
            ang = angle_between_points(pa_c, j_c, ch_c)
            angles.append(ang)

        theta_init = np.array(angles, dtype=float)

        # Save ***named*** JSON mapping (preferred)
        out_json = {"joint_names": JOINT_NAME_ORDER, "angles_deg": theta_init.tolist()}
        with open("theta_init.json", "w") as f:
            json.dump(out_json, f, indent=2)

        # Save fallback .npy vector
        np.save("theta_init.npy", theta_init)

        return {
            "skeleton_matrix": skeleton_matrix,
            "landmark_names": SELECTED_LANDMARKS,
            "theta_init": theta_init,
            "annotated_path": annotated_out,
        }


# ---------- CLI ----------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="input image path")
    parser.add_argument("--out", default="annotated.png")
    args = parser.parse_args()

    res = extract_pose_and_angles(args.image, annotated_out=args.out)

    print("Annotated image saved to:", res["annotated_path"])
    print("theta_init.json and theta_init.npy saved successfully.")
