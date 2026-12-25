#!/usr/bin/env python3
import time
import mujoco
import mujoco.viewer
import numpy as np

MODEL = "models/course_martian_hills_028_drone.xml"
TARGET_Z = 5.0
DURATION = 12.0

model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)

body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "scout_drone")
joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "drone_root")
rotors = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"drone_rotor_{i}")
    for i in range(1, 5)
]

mass = model.body_mass[body]
gravity = abs(model.opt.gravity[2])
dof = model.jnt_dofadr[joint]

kp = 3.0
kd = 2.5
steps = int(DURATION / model.opt.timestep)

print("Opening MuJoCo viewer...")
print("Watch the drone take off from beside the rover.")

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0.0, 0.0, 2.5]
    viewer.cam.distance = 9.0
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -20

    viewer.sync()

    for step in range(steps):
        if not viewer.is_running():
            break

        start = time.perf_counter()

        data.qfrc_applied[:] = 0.0

        z = data.xpos[body][2]
        vz = data.qvel[dof + 2]

        correction = kp * (TARGET_Z - z) - kd * vz
        thrust = np.clip(
            mass * gravity + correction,
            0.0, 2.0 * mass * gravity
        )

        for site in rotors:
            force = np.array([0.0, 0.0, thrust / 4.0])
            mujoco.mj_applyFT(
                model, data, force, np.zeros(3),
                data.site_xpos[site], body, data.qfrc_applied
            )

        mujoco.mj_step(model, data)
        viewer.sync()

        if step % 500 == 0:
            print(f"Time: {data.time:.1f}s | Altitude: {data.xpos[body][2]:.2f}m")

        remaining = model.opt.timestep - (time.perf_counter() - start)
        if remaining > 0:
            time.sleep(remaining)

print("Visual takeoff simulation finished.")
