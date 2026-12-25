import time
import mujoco
import mujoco.viewer

MODEL = "models/course_martian_hills_028_ingenuity_rotors.xml"

model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)

upper = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_ACTUATOR, "upper_rotor_motor"
)
lower = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_ACTUATOR, "lower_rotor_motor"
)

# Opposite motor directions
data.ctrl[upper] = 1.0
data.ctrl[lower] = -1.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0, 2, 1.8]
    viewer.cam.distance = 4
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -20

    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
