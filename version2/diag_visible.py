"PY"

import pybullet as p, pybullet_data, time
from pathlib import Path

URDF = "simple_humanoid.urdf"
print("cwd:", Path(".").resolve(), "exists:", Path(URDF).exists())
cid = p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.resetSimulation()
p.setGravity(0, 0, -9.81)
plane = p.loadURDF("plane.urdf")

robot = p.loadURDF(
    URDF,
    basePosition=[0, 0, 1.0],
    useFixedBase=False,
    flags=p.URDF_USE_INERTIA_FROM_FILE,
)
print("Loaded body id:", robot)
print("Base pos:", p.getBasePositionAndOrientation(robot)[0])
print("AABB before stepping:", p.getAABB(robot))

n = p.getNumJoints(robot)
print("Num joints:", n)
for i in range(n):
    info = p.getJointInfo(robot, i)
    name = info[1].decode("utf-8") if isinstance(info[1], bytes) else str(info[1])
    parent_idx = info[16]
    print(i, name, "type", info[2], "parent_idx", parent_idx)

# step to settle
for _ in range(240):
    p.stepSimulation()
    time.sleep(1.0 / 240.0)

print("AABB after stepping:", p.getAABB(robot))
aabb = p.getAABB(robot)
center = [(aabb[0][i] + aabb[1][i]) / 2.0 for i in range(3)]
dist = max(
    1.0,
    (
        (aabb[1][0] - aabb[0][0]) ** 2
        + (aabb[1][1] - aabb[0][1]) ** 2
        + (aabb[1][2] - aabb[0][2]) ** 2
    )
    ** 0.5,
)
p.resetDebugVisualizerCamera(
    cameraDistance=dist * 1.2,
    cameraYaw=120,
    cameraPitch=-25,
    cameraTargetPosition=center,
)
print("Camera targeted to:", center, "dist:", dist * 1.2)

# draw crosses at COMs
for i in range(n):
    ls = p.getLinkState(robot, i, computeForwardKinematics=True)
    pos = ls[0]
    s = 0.04
    p.addUserDebugLine(
        [pos[0] - s, pos[1], pos[2]], [pos[0] + s, pos[1], pos[2]], [1, 0, 0], 2, 0
    )
    p.addUserDebugLine(
        [pos[0], pos[1] - s, pos[2]], [pos[0], pos[1] + s, pos[2]], [0, 1, 0], 2, 0
    )
    p.addUserDebugLine(
        [pos[0], pos[1], pos[2] - s], [pos[0], pos[1], pos[2] + s], [0, 0, 1], 2, 0
    )

print("Debug markers added. You should now see the humanoid and crosses.")
try:
    while p.isConnected():
        p.stepSimulation()
        time.sleep(1.0 / 240.0)
except KeyboardInterrupt:
    pass
finally:
    p.disconnect()
PY
