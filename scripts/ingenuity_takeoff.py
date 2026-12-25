#!/usr/bin/env python3
import time
import numpy as np
import mujoco
import mujoco.viewer
import glfw

MODEL = "models/course_martian_hills_028_ingenuity_rotors.xml"

GROUND_Z = 0.896
TARGET_ALTITUDE = 2.0
SPOOL_TIME = 1.5
ROTOR_RAMP_TIME = 6.0

KP = 1.8
KD = 2.5

HORIZONTAL_KP = 1.2
HORIZONTAL_KD = 1.8
MAX_HORIZONTAL_ACCEL = 1.5
MOVE_STEP = 0.75
ALTITUDE_STEP = 0.5

model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)

body = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "scout_drone_preview"
)
free_joint = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT, "ingenuity_free"
)
upper_motor = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_ACTUATOR, "upper_rotor_motor"
)
lower_motor = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_ACTUATOR, "lower_rotor_motor"
)

qadr = model.jnt_qposadr[free_joint]
dadr = model.jnt_dofadr[free_joint]

mass = model.body_subtreemass[body]
gravity = abs(model.opt.gravity[2])
max_thrust = 2.0 * mass * gravity

mujoco.mj_forward(model, data)

level_quat = data.qpos[qadr + 3:qadr + 7].copy()

target = {
    "x": float(data.xpos[body, 0]),
    "y": float(data.xpos[body, 1]),
    "z": GROUND_Z + TARGET_ALTITUDE,
}

def quaternion_error(target, current):
    # Rotation error in world coordinates (MuJoCo w,x,y,z order)
    conjugate = current.copy()
    conjugate[1:] *= -1

    w1, x1, y1, z1 = target
    w2, x2, y2, z2 = conjugate

    error = np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

    if error[0] < 0:
        error *= -1

    vector = error[1:]
    length = np.linalg.norm(vector)

    if length < 1e-9:
        return np.zeros(3)

    angle = 2.0 * np.arctan2(length, error[0])
    return angle * vector / length


def key_callback(key):
    # Current drone orientation: local forward and sideways directions
    quat = data.qpos[qadr + 3:qadr + 7]
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat)
    rotation = rotation.reshape(3, 3)

    forward = rotation[:, 0]
    sideways = rotation[:, 1]

    if key == glfw.KEY_UP:
        target["x"] += MOVE_STEP * forward[0]
        target["y"] += MOVE_STEP * forward[1]
        print("Forward target")

    elif key == glfw.KEY_DOWN:
        target["x"] -= MOVE_STEP * forward[0]
        target["y"] -= MOVE_STEP * forward[1]
        print("Backward target")

    elif key == glfw.KEY_LEFT:
        target["x"] += MOVE_STEP * sideways[0]
        target["y"] += MOVE_STEP * sideways[1]
        print("Left target")

    elif key == glfw.KEY_RIGHT:
        target["x"] -= MOVE_STEP * sideways[0]
        target["y"] -= MOVE_STEP * sideways[1]
        print("Right target")

    elif key == glfw.KEY_8:
        target["z"] += ALTITUDE_STEP
        print(f"Climb target: {target['z'] - GROUND_Z:.2f} m")

    elif key == glfw.KEY_2:
        target["z"] = max(
            GROUND_Z + 0.15,
            target["z"] - ALTITUDE_STEP
        )
        print(f"Descent target: {target['z'] - GROUND_Z:.2f} m")

    elif key == glfw.KEY_SPACE:
        target["x"] = float(data.xpos[body, 0])
        target["y"] = float(data.xpos[body, 1])
        print("Horizontal hover target set")

print("INGENUITY CONTROLLED FLIGHT")
print("UP/DOWN: forward/backward")
print("LEFT/RIGHT: strafe")
print("8/2: climb/descend")
print("SPACE: stop horizontal movement")
print("Close the viewer to exit.")

start = time.time()
last_report = -1

with mujoco.viewer.launch_passive(
    model, data, key_callback=key_callback
) as viewer:

    viewer.cam.lookat[:] = [0, 2, 1.8]
    viewer.cam.distance = 5
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -20

    while viewer.is_running():
        elapsed = time.time() - start

        rotor_ramp = min(elapsed / ROTOR_RAMP_TIME, 1.0)
        rotor_power = 0.15 + 0.85 * rotor_ramp

        data.ctrl[upper_motor] = rotor_power
        data.ctrl[lower_motor] = -rotor_power

        position = data.xpos[body]
        velocity = data.qvel[dadr:dadr + 3]

        # Vertical altitude controller
        vz = velocity[2]
        desired_acceleration = (
            KP * (target["z"] - position[2]) - KD * vz
        )

        thrust = mass * (gravity + desired_acceleration)
        thrust = max(0.0, min(thrust, max_thrust))

        spool = min(elapsed / SPOOL_TIME, 1.0)
        thrust *= spool

        # Horizontal position controller
        horizontal_error = np.array([
            target["x"] - position[0],
            target["y"] - position[1]
        ])

        horizontal_velocity = velocity[:2]

        horizontal_acceleration = (
            HORIZONTAL_KP * horizontal_error
            - HORIZONTAL_KD * horizontal_velocity
        )

        acceleration_size = np.linalg.norm(horizontal_acceleration)
        if acceleration_size > MAX_HORIZONTAL_ACCEL:
            horizontal_acceleration *= (
                MAX_HORIZONTAL_ACCEL / acceleration_size
            )

        data.xfrc_applied[body, :] = 0
        data.xfrc_applied[body, 0] = (
            mass * horizontal_acceleration[0]
        )
        data.xfrc_applied[body, 1] = (
            mass * horizontal_acceleration[1]
        )
        data.xfrc_applied[body, 2] = thrust

        # Keep the helicopter level and prevent unwanted body rotation
        current_quat = data.qpos[qadr + 3:qadr + 7].copy()
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, current_quat)
        rotation = rotation.reshape(3, 3)

        rotation_error = quaternion_error(level_quat, current_quat)
        angular_velocity_local = data.qvel[dadr + 3:dadr + 6]
        angular_velocity_world = rotation @ angular_velocity_local

        attitude_torque = (
            8.0 * rotation_error
            - 2.5 * angular_velocity_world
        )

        torque_size = np.linalg.norm(attitude_torque)
        if torque_size > 2.5:
            attitude_torque *= 2.5 / torque_size

        data.xfrc_applied[body, 3:6] = attitude_torque

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)

        second = int(elapsed)
        if second != last_report:
            last_report = second
            altitude = position[2] - GROUND_Z
            print(
                f"Time: {elapsed:5.1f}s | "
                f"Altitude: {altitude:5.2f}m | "
                f"Target: {target['z'] - GROUND_Z:5.2f}m"
            )

print("Flight ended.")
