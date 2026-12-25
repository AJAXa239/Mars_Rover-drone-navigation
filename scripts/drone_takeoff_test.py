#!/usr/bin/env python3
import mujoco
import numpy as np

MODEL = "models/course_martian_hills_028_drone.xml"
TARGET_Z = 5.0
DURATION = 10.0

model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)

body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "scout_drone")
joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "drone_root")

rotors = [
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, f"drone_rotor_{i}"
    )
    for i in range(1, 5)
]

if body < 0 or joint < 0 or any(site < 0 for site in rotors):
    raise RuntimeError("Drone body, joint, or rotor site missing.")

mass = model.body_mass[body]
gravity = abs(model.opt.gravity[2])
dof = model.jnt_dofadr[joint]

mujoco.mj_forward(model, data)

print("GROUND TAKEOFF TEST")
print("Launch position:", np.round(data.xpos[body], 3))
print("Target altitude:", TARGET_Z, "m")
print("Mass:", mass, "kg")

kp = 3.0
kd = 2.5
steps = int(DURATION / model.opt.timestep)

for step in range(steps):
    data.qfrc_applied[:] = 0.0

    z = data.xpos[body][2]
    vz = data.qvel[dof + 2]

    correction = kp * (TARGET_Z - z) - kd * vz
    total_thrust = np.clip(
        mass * gravity + correction,
        0.0,
        2.0 * mass * gravity
    )

    for site in rotors:
        force = np.array([0.0, 0.0, total_thrust / 4.0])
        mujoco.mj_applyFT(
            model, data, force, np.zeros(3),
            data.site_xpos[site], body, data.qfrc_applied
        )

    mujoco.mj_step(model, data)

    if step % 500 == 0:
        print(
            f"t={data.time:5.2f}s  "
            f"z={data.xpos[body][2]:.3f}m  "
            f"vz={data.qvel[dof + 2]:+.3f}m/s"
        )

print("\nTAKEOFF TEST COMPLETE")
print("Final position:", np.round(data.xpos[body], 3))
print("Final altitude:", round(float(data.xpos[body][2]), 3), "m")
print("Final vertical velocity:", round(float(data.qvel[dof + 2]), 3), "m/s")
