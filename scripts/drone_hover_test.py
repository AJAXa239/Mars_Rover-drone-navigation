#!/usr/bin/env python3
import mujoco
import numpy as np

MODEL = "models/course_martian_hills_028_drone.xml"
TARGET_Z = 5.0

model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)

body = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "scout_drone"
)
joint = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT, "drone_root"
)
rotors = [
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, f"drone_rotor_{i}"
    )
    for i in range(1, 5)
]

mass = model.body_mass[body]
gravity = abs(model.opt.gravity[2])
hover_force = mass * gravity / 4.0

mujoco.mj_forward(model, data)

print("Starting altitude:", data.xpos[body][2])
print("Target altitude:", TARGET_Z)
print("Nominal thrust per rotor:", round(hover_force, 4), "N")

# Conservative altitude-only feedback test.
kp = 3.0
kd = 2.5
dof = model.jnt_dofadr[joint]

for step in range(5000):
    data.qfrc_applied[:] = 0.0
    z = data.xpos[body][2]
    vz = data.qvel[dof + 2]

    correction = kp * (TARGET_Z - z) - kd * vz
    total_thrust = mass * gravity + correction
    total_thrust = np.clip(total_thrust, 0.0, 2.0 * mass * gravity)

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

print("Final altitude:", round(float(data.xpos[body][2]), 3), "m")
print("Hover test complete.")
