#!/usr/bin/env python3
"""Combined autonomous Mars rover and Ingenuity surveillance mission."""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import mujoco
import numpy as np
import mujoco.viewer
import rclpy
from std_msgs.msg import Header
from geometry_msgs.msg import Pose, PoseArray

# Allow imports from neighbouring scripts.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from terrain_probe import TerrainProbe
from autonav import (
    Costmap,
    WaypointDriver,
    RockContactTracker,
    hold_pose,
    tilt_of,
    draw_route,
)

MODEL = "course_martian_hills_028_ingenuity_rotors.xml"

# Mission configuration
SURVEY_AGL = 4.0
SURVEY_SPEED = 1.0
SURVEY_WAYPOINT_TOL = 0.6
LANDING_CLEARANCE = 0.5

# Ingenuity simplified flight controller
SPOOL_TIME = 1.5
ROTOR_SPEED = 25.0  # Fixed visualization-friendly angular speed (rad/s)
KP = 1.8
KD = 2.5
HORIZONTAL_KP = 1.2
HORIZONTAL_KD = 1.8
MAX_HORIZONTAL_ACCEL = 1.5

# Mission outputs (separate from autonav.py outputs)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")


def out_path(name):
    os.makedirs(OUT, exist_ok=True)
    return os.path.join(OUT, name)


def quaternion_error(target, current):
    """Rotation error in world coordinates; MuJoCo quaternion order w,x,y,z."""
    conjugate = current.copy()
    conjugate[1:] *= -1

    w1, x1, y1, z1 = target
    w2, x2, y2, z2 = conjugate

    error = np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

    if error[0] < 0:
        error *= -1

    length = np.linalg.norm(error[1:])
    if length < 1e-9:
        return np.zeros(3)

    angle = 2.0 * np.arctan2(length, error[0])
    return angle * error[1:] / length


class IngenuityController:
    """Simplified position-controlled flight in a shared MuJoCo simulation."""

    def __init__(self, model, data, probe):
        self.m = model
        self.d = data
        self.probe = probe

        self.body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "scout_drone_preview"
        )
        self.free_joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "ingenuity_free"
        )
        self.upper_motor = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "upper_rotor_motor"
        )
        self.lower_motor = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "lower_rotor_motor"
        )

        if min(self.body, self.free_joint,
               self.upper_motor, self.lower_motor) < 0:
            raise RuntimeError("Required Ingenuity model elements not found")

        self.qadr = model.jnt_qposadr[self.free_joint]
        self.dadr = model.jnt_dofadr[self.free_joint]
        self.mass = model.body_subtreemass[self.body]
        self.gravity = abs(model.opt.gravity[2])
        self.max_thrust = 2.0 * self.mass * self.gravity

        self.level_quat = data.qpos[
            self.qadr + 3:self.qadr + 7
        ].copy()

        self.target = np.array([
            data.xpos[self.body, 0],
            data.xpos[self.body, 1],
            data.xpos[self.body, 2],
        ], dtype=float)

        self.start_time = data.time

    def set_target(self, x, y, z):
        self.target[:] = [x, y, z]

    def update(self):
        """Update forces and rotor controls; does not advance physics."""
        elapsed = self.d.time - self.start_time

        # Velocity actuators hold a constant, counter-rotating speed.
        self.d.ctrl[self.upper_motor] = ROTOR_SPEED
        self.d.ctrl[self.lower_motor] = -ROTOR_SPEED

        position = self.d.xpos[self.body]
        velocity = self.d.qvel[self.dadr:self.dadr + 3]

        desired_acceleration = (
            KP * (self.target[2] - position[2]) - KD * velocity[2]
        )
        thrust = self.mass * (self.gravity + desired_acceleration)
        thrust = max(0.0, min(thrust, self.max_thrust))
        thrust *= min(elapsed / SPOOL_TIME, 1.0)

        horizontal_error = self.target[:2] - position[:2]
        horizontal_acceleration = (
            HORIZONTAL_KP * horizontal_error
            - HORIZONTAL_KD * velocity[:2]
        )

        size = np.linalg.norm(horizontal_acceleration)
        if size > MAX_HORIZONTAL_ACCEL:
            horizontal_acceleration *= MAX_HORIZONTAL_ACCEL / size

        self.d.xfrc_applied[self.body, :] = 0
        self.d.xfrc_applied[self.body, 0:2] = (
            self.mass * horizontal_acceleration
        )
        self.d.xfrc_applied[self.body, 2] = thrust

        current_quat = self.d.qpos[
            self.qadr + 3:self.qadr + 7
        ].copy()

        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, current_quat)
        rotation = rotation.reshape(3, 3)

        rotation_error = quaternion_error(
            self.level_quat, current_quat
        )
        angular_velocity = (
            rotation @ self.d.qvel[self.dadr + 3:self.dadr + 6]
        )

        torque = 8.0 * rotation_error - 2.5 * angular_velocity
        torque_size = np.linalg.norm(torque)
        if torque_size > 2.5:
            torque *= 2.5 / torque_size

        self.d.xfrc_applied[self.body, 3:6] = torque



def run_shared_viewer(probe, path, flight, survey_sectors, survey_distance, point_b,
                      max_seconds=1200.0, realtime=50.0, survey_agl=SURVEY_AGL):
    """Run rover and Ingenuity together using exactly one physics step."""
    model, data = probe.model, probe.data
    range_sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "ingenuity_terrain_range")
    range_sensor_adr = model.sensor_adr[range_sensor_id]
    range_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ingenuity_range_site")
    driver = WaypointDriver(model, data)
    tracker = RockContactTracker(model)
    log = []
    track = []
    waypoint = 1
    control_count = 0
    rover_started = False
    survey_index = 0
    rover_done = False
    rover_done_time = None
    start_time = data.time
    dt = model.opt.timestep

    print("Starting shared rover + Ingenuity simulation...")
    print("Rover held stationary until all three survey sectors are complete.")

    if not rclpy.ok():
        rclpy.init(args=None)
    live_node = rclpy.create_node("mujoco_live_state_publisher")
    live_pub = live_node.create_publisher(
        PoseArray, "/mars/mission/live_positions", 10
    )

    layout_path = os.path.expanduser(
        "~/mars_rover_ws/src/mars_rover_visualization/mesh_layout.json"
    )
    with open(layout_path, "r", encoding="utf-8") as stream:
        mesh_layout = json.load(stream)

    articulated_geoms = {
        "wheel_left_rear_vis", "wheel_left_middle_vis", "wheel_left_front_vis",
        "wheel_right_rear_vis", "wheel_right_middle_vis", "wheel_right_front_vis",
        "steer_left_rear_vis", "steer_left_front_vis",
        "steer_right_rear_vis", "steer_right_front_vis",
        "upper_rotor_visual", "lower_rotor_visual",
    }

    mesh_pose_refs = []
    for item in mesh_layout:
        if item["vehicle"] == "drone":
            body_name = (
                "upper_rotor_spin" if item["geom"] == "upper_rotor_visual"
                else "lower_rotor_spin" if item["geom"] == "lower_rotor_visual"
                else "scout_drone_preview"
            )
            body_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, body_name
            )
        elif item["geom"] in articulated_geoms:
            geom_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_GEOM, item["geom"]
            )
            body_id = int(model.geom_bodyid[geom_id])
        else:
            body_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, "chassis"
            )

        mesh_pose_refs.append({
            "body_id": int(body_id),
            "reference_position": data.xpos[body_id].copy(),
            "reference_rotation": data.xmat[body_id].reshape(3, 3).copy(),
            "layout_position": np.asarray(item["position"], dtype=float),
            "layout_quaternion": np.asarray(item["rotation_wxyz"], dtype=float),
        })

    start_xy = data.xpos[flight.body, :2].copy()

    # Direction-relative reconnaissance targets.
    directions = {
        "N": ((0, 1), (1, 1), (-1, 1)),
        "S": ((0, -1), (-1, -1), (1, -1)),
        "E": ((1, 0), (1, -1), (1, 1)),
        "W": ((-1, 0), (-1, 1), (-1, -1)),
    }

    heading, diagonal_a, diagonal_b = directions[survey_sectors[0]]

    def unit(vector):
        v = np.asarray(vector, dtype=float)
        return v / np.linalg.norm(v)

    forward = unit(heading)
    forward_point = start_xy + forward * survey_distance

    # Perpendicular direction used for the alternating survey lanes.
    side = np.array([forward[1], -forward[0]], dtype=float)

    survey_points = []
    survey_names = []

    if survey_sectors[0] == "S":
        # Curved, rock-focused lawnmower survey following the rover route.
        model, data = probe.model, probe.data
        mujoco.mj_forward(model, data)

        route_xy = np.asarray(path, dtype=float)
        keep = np.concatenate((
            [True],
            np.linalg.norm(np.diff(route_xy, axis=0), axis=1) > 1e-6
        ))
        route_xy = route_xy[keep]

        if len(route_xy) < 2:
            raise RuntimeError("South route needs at least two distinct points.")

        segment_vectors = np.diff(route_xy, axis=0)
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        route_length = float(cumulative[-1])

        def route_at(distance):
            distance = float(np.clip(distance, 0.0, route_length))
            return np.array([
                np.interp(distance, cumulative, route_xy[:, 0]),
                np.interp(distance, cumulative, route_xy[:, 1]),
            ])

        def route_frame(distance):
            before = route_at(max(0.0, distance - 0.15))
            after = route_at(min(route_length, distance + 0.15))
            tangent = unit(after - before)
            normal = np.array([-tangent[1], tangent[0]])
            return tangent, normal

        # Find real rock footprints and project them onto the curved route.
        rocks = []
        for gid in range(model.ngeom):
            name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, gid
            ) or ""
            if not (name.startswith("rock") and name[4:].isdigit()):
                continue

            center = data.geom_xpos[gid][:2].copy()
            R = data.geom_xmat[gid].reshape(3, 3)
            size = model.geom_size[gid]

            best = None
            for i, vector in enumerate(segment_vectors):
                length_sq = float(np.dot(vector, vector))
                if length_sq < 1e-12:
                    continue
                fraction = float(np.clip(
                    np.dot(center - route_xy[i], vector) / length_sq,
                    0.0, 1.0
                ))
                closest = route_xy[i] + fraction * vector
                delta = center - closest
                distance = float(np.linalg.norm(delta))
                if best is None or distance < best[0]:
                    tangent = unit(vector)
                    normal = np.array([-tangent[1], tangent[0]])

                    # MuJoCo geom rotations are 3D; extend horizontal
                    # route directions with a zero vertical component.
                    tangent_3d = np.array([tangent[0], tangent[1], 0.0])
                    normal_3d = np.array([normal[0], normal[1], 0.0])

                    along_extent = float(np.sqrt(np.sum(
                        ((R.T @ tangent_3d) * size) ** 2
                    )))
                    side_extent = float(np.sqrt(np.sum(
                        ((R.T @ normal_3d) * size) ** 2
                    )))
                    signed_side = float(
                        tangent[0] * delta[1] - tangent[1] * delta[0]
                    )
                    along = float(cumulative[i] +
                                  fraction * segment_lengths[i])
                    best = (
                        distance, along, signed_side,
                        along_extent, side_extent
                    )

            if best is None:
                continue

            distance, along, side, along_extent, side_extent = best

            # Only rocks close to the rover's route are survey targets.
            if abs(side) > 6.0 + side_extent:
                continue

            rocks.append({
                "s": along,
                "side": side,
                "along_radius": max(along_extent, 0.25),
                "side_radius": max(side_extent, 0.25),
            })

        if not rocks:
            raise RuntimeError(
                "No MuJoCo rocks found within 6 m of the South rover route. "
                "No full-route fallback survey was generated."
            )

        # Expand each rock into a small survey interval, then merge nearby
        # rocks into rocky patches along the curved route.
        intervals = []
        for rock in rocks:
            lo = max(0.0, rock["s"] - rock["along_radius"] - 1.5)
            hi = min(
                route_length,
                rock["s"] + rock["along_radius"] + 1.5
            )
            intervals.append([lo, hi, [rock]])

        intervals.sort(key=lambda item: item[0])
        patches = []
        for lo, hi, members in intervals:
            if patches and lo <= patches[-1][1] + 2.5:
                patches[-1][1] = max(patches[-1][1], hi)
                patches[-1][2].extend(members)
            else:
                patches.append([lo, hi, list(members)])

        print(
            f"South curved rock survey: {len(rocks)} route-near rocks "
            f"clustered into {len(patches)} rocky patches."
        )

        # Dense diagonal zigzag covering the actual rover A* route.
        # North remains untouched. Every South segment moves to lower Y.
        corridor_half_width = 3.0
        south_step = 3.0
        sample_spacing = 0.5

        route_y = route_xy[:, 1]
        if route_y[-1] >= route_y[0] - 1e-6:
            raise RuntimeError("South A* route does not progress southward.")
        if np.any(np.diff(route_y) > 1e-6):
            raise RuntimeError(
                "South A* route contains a northward section. "
                "Survey generation stopped rather than misrepresenting "
                "the rover route."
            )

        # Each endpoint alternates sides of the actual route centreline.
        # The final endpoint returns to the exact rover destination.
        sweep_y = list(np.arange(
            route_y[0] - 1.5, route_y[-1], -south_step
        ))
        if not sweep_y or abs(sweep_y[-1] - route_y[-1]) > 0.25:
            sweep_y.append(float(route_y[-1]))
        else:
            sweep_y[-1] = float(route_y[-1])

        previous = start_xy.copy()
        for i, y in enumerate(sweep_y):
            center_x = float(np.interp(
                y, route_y[::-1], route_xy[::-1, 0]
            ))

            if i == len(sweep_y) - 1:
                offset = 0.0
                pass_name = "South rover route finish"
            elif i % 2 == 0:
                offset = corridor_half_width
                pass_name = "South-east diagonal"
            else:
                offset = -corridor_half_width
                pass_name = "South-west diagonal"

            endpoint = np.array([center_x + offset, y], dtype=float)

            # Sample every diagonal segment densely so the range sensor
            # observes the corridor instead of jumping between endpoints.
            segment_length = float(np.linalg.norm(endpoint - previous))
            sample_count = max(
                1, int(np.ceil(segment_length / sample_spacing))
            )
            for fraction in np.linspace(1.0 / sample_count, 1.0, sample_count):
                point = previous + fraction * (endpoint - previous)
                if (not survey_points or
                        np.linalg.norm(point - survey_points[-1]) > 0.15):
                    survey_points.append(point.copy())
                    survey_names.append(pass_name)

            previous = endpoint

        # Check the complete flight polyline before allowing takeoff.
        check_path = np.vstack((start_xy, np.asarray(survey_points)))
        segment_deltas = np.diff(check_path, axis=0)
        if np.any(segment_deltas[:, 1] >= -1e-6):
            raise RuntimeError(
                "South survey has a non-southward segment. Flight cancelled."
            )

        print(
            f"South A* corridor zigzag: {len(rocks)} nearby rocks, "
            f"{len(patches)} rocky patches, {len(survey_points)} "
            f"flight samples, corridor +/-{corridor_half_width:.1f} m."
        )
        print(
            "South direction check passed: all flight segments "
            "progress toward decreasing Y."
        )

        # Leave the last rocky patch and proceed to Point B.
        point_b_xy = np.asarray(point_b, dtype=float)
        if (not survey_points or
                np.linalg.norm(point_b_xy - survey_points[-1]) > 0.15):
            survey_points.append(point_b_xy)
            survey_names.append("South Point B")

    elif survey_sectors[0] == "N":
        # Contracting sinusoidal radio-wave survey, aligned with
        # the selected forward direction.
        direction = survey_sectors[0]
        survey_origin = start_xy + forward * 10.0
        wave_length = survey_distance
        wave_cycles = 2.0
        max_amplitude = 3.0
        sample_spacing = 0.25

        sample_count = max(
            2, int(np.ceil(wave_length / sample_spacing))
        )

        survey_points.append(survey_origin)
        survey_names.append(f"{direction} transit to rocky survey area")

        for i in range(1, sample_count + 1):
            progress = i / sample_count
            distance = wave_length * progress

            # The wave envelope contracts progressively along the heading.
            amplitude = max_amplitude * (1.0 - progress)
            lateral_offset = amplitude * np.sin(
                2.0 * np.pi * wave_cycles * progress
            )

            point = (
                survey_origin
                + forward * distance
                + side * lateral_offset
            )

            survey_points.append(point)
            survey_names.append(
                f"{direction} contracting radio-wave sample {i:02d}"
            )

        survey_points.append(np.asarray(point_b, dtype=float))
        survey_names.append(f"{direction} Point B")

    else:
        # Preserve the existing survey geometry for North, East and West.
        depth_max = survey_distance / np.sqrt(2.0)

        for lane_index in range(1, 9):
            depth = depth_max * lane_index / 8.0
            lane = [
                start_xy + forward * depth - side * depth,
                start_xy + forward * depth + side * depth,
            ]

            if lane_index % 2 == 0:
                lane.reverse()

            survey_points.extend(lane)
            survey_names.extend([
                f"Fan lane {lane_index} endpoint A",
                f"Fan lane {lane_index} endpoint B",
            ])

        survey_points.extend([
            forward_point.copy(),
            forward_point + forward * 2.0,
            np.asarray(point_b, dtype=float),
        ])
        survey_names.extend([
            "Forward sector endpoint",
            "Forward extension",
            "Point B",
        ])

    # Build a continuous path for North/South wave tracking.
    wave_path = None
    wave_cumulative = None
    wave_progress = 0.0
    if survey_sectors[0] in ("N", "S"):
        wave_path = np.vstack((start_xy, np.asarray(survey_points, dtype=float)))
        segment_lengths = np.linalg.norm(np.diff(wave_path, axis=0), axis=1)
        wave_cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))

    terrain_heights = []
    previous_xy = start_xy.copy()

    for point in survey_points:
        count = max(2, int(np.linalg.norm(point - previous_xy) / 0.5) + 1)
        for fraction in np.linspace(0.0, 1.0, count):
            sample = previous_xy + fraction * (point - previous_xy)
            height = probe.ground(float(sample[0]), float(sample[1]))
            if height is None:
                raise RuntimeError(
                    f"Flight route leaves terrain at ({sample[0]:.2f}, "
                    f"{sample[1]:.2f}). Adjust survey distance or Point B."
                )
            terrain_heights.append(height)
        previous_xy = point

    target_z = max(terrain_heights) + survey_agl
    flight.set_target(float(start_xy[0]), float(start_xy[1]), target_z)
    driver.mob.stop(data.ctrl)

    flight_phase = "TAKEOFF"
    survey_index = 0

    print(f"TAKEOFF: climbing to z={target_z:.2f} m.")
    print("Ingenuity mission sequence:")
    for name, point in zip(survey_names, survey_points):
        print(f"  {name}: ({point[0]:.2f}, {point[1]:.2f})")
    print("Rover remains stationary until Ingenuity reaches Point B.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.geomgroup[5] = 1
        viewer.cam.distance = 22.0
        viewer.cam.elevation = -22
        viewer.cam.azimuth = 130
        viewer.cam.lookat[:] = data.qpos[:3]

        while viewer.is_running():
            elapsed = data.time - start_time
            if elapsed >= max_seconds:
                print("Maximum simulation time reached.")
                break

            drone_position = data.xpos[flight.body]
            drone_velocity = data.qvel[flight.dadr:flight.dadr + 3]
            altitude_error = abs(float(drone_position[2]) - target_z)
            vertical_speed = abs(float(drone_velocity[2]))

            if flight_phase == "TAKEOFF":
                if altitude_error <= 0.20 and vertical_speed <= 0.20:
                    flight_phase = "TRANSIT"
                    target = survey_points[survey_index]
                    flight.set_target(float(target[0]), float(target[1]), target_z)
                    print(f"Takeoff complete; flying to {survey_names[survey_index]}.")

            elif flight_phase == "TRANSIT" and not rover_started:
                horizontal_speed = float(np.linalg.norm(drone_velocity[:2]))

                if wave_path is not None:
                    # Project onto a limited forward section of the path.
                    first_segment = max(0, int(wave_progress) - 1)
                    last_segment = min(
                        len(wave_path) - 2, int(wave_progress) + 2
                    )
                    best_progress = wave_progress
                    best_distance = float("inf")

                    for segment_index in range(first_segment, last_segment + 1):
                        a = wave_path[segment_index]
                        b = wave_path[segment_index + 1]
                        segment = b - a
                        denominator = float(np.dot(segment, segment))
                        fraction = 0.0 if denominator <= 1e-12 else float(
                            np.clip(
                                np.dot(drone_position[:2] - a, segment) / denominator,
                                0.0, 1.0,
                            )
                        )
                        projected = a + fraction * segment
                        distance = float(np.linalg.norm(
                            drone_position[:2] - projected
                        ))
                        if distance < best_distance:
                            best_distance = distance
                            best_progress = segment_index + fraction

                    # Progress is monotonic: never track backwards.
                    wave_progress = max(wave_progress, best_progress)

                    along_path = float(np.interp(
                        wave_progress,
                        np.arange(len(wave_cumulative)),
                        wave_cumulative,
                    ))
                    lookahead_distance = min(
                        float(wave_cumulative[-1]),
                        along_path + 0.5,
                    )
                    target_segment = int(np.searchsorted(
                        wave_cumulative, lookahead_distance, side="right"
                    ))
                    target_segment = min(
                        max(1, target_segment), len(wave_path) - 1
                    )
                    segment_start = wave_cumulative[target_segment - 1]
                    segment_length = (
                        wave_cumulative[target_segment] - segment_start
                    )
                    fraction = 0.0 if segment_length <= 1e-12 else (
                        lookahead_distance - segment_start
                    ) / segment_length
                    lookahead_target = (
                        wave_path[target_segment - 1]
                        + fraction * (
                            wave_path[target_segment] - wave_path[target_segment - 1]
                        )
                    )

                    # Update the flight target continuously, not once per sample.
                    flight.set_target(
                        float(lookahead_target[0]),
                        float(lookahead_target[1]),
                        target_z,
                    )

                    distance_to_point_b = float(np.linalg.norm(
                        drone_position[:2] - np.asarray(point_b, dtype=float)
                    ))
                    survey_path_complete = (
                        wave_progress >= len(wave_path) - 1.05
                    )

                    if (survey_path_complete
                            and distance_to_point_b <= SURVEY_WAYPOINT_TOL
                            and altitude_error <= 0.35
                            and vertical_speed <= 0.20
                            and horizontal_speed <= 0.35):
                        flight_phase = "HOLD_AT_B"
                        rover_started = True
                        print(
                            "Ingenuity completed the curved rocky-patch survey "
                            "and stabilized at Point B."
                        )
                        draw_route(
                            viewer.user_scn, probe, path,
                            track=None, goal=None, reset=True
                        )
                        print("Orange rover route now visible in MuJoCo.")
                        print("Starting rover navigation.")

                else:
                    target = survey_points[survey_index]
                    distance_to_target = float(np.linalg.norm(
                        drone_position[:2] - target
                    ))
                    final_survey_target = (
                        survey_index == len(survey_points) - 1
                    )

                    if (distance_to_target <= SURVEY_WAYPOINT_TOL
                            and altitude_error <= 0.35
                            and vertical_speed <= 0.20
                            and (not final_survey_target
                                 or horizontal_speed <= 0.35)):
                        print(f"Reached {survey_names[survey_index]}.")
                        survey_index += 1

                        if survey_index < len(survey_points):
                            target = survey_points[survey_index]
                            flight.set_target(
                                float(target[0]), float(target[1]), target_z
                            )
                            print(f"Proceeding to {survey_names[survey_index]}.")
                        else:
                            flight_phase = "HOLD_AT_B"
                            rover_started = True
                            print("Ingenuity stationed at Point B.")
                            draw_route(
                                viewer.user_scn, probe, path,
                                track=None, goal=None, reset=True
                            )
                            print("Orange rover route now visible in MuJoCo.")
                            print("Starting rover navigation.")

            if rover_started and not rover_done and control_count % 10 == 0:
                wx, wy = path[waypoint]
                if driver.step_toward(wx, wy):
                    print(
                        f"Rover reached waypoint {waypoint}/{len(path)-1}: "
                        f"({wx:.2f}, {wy:.2f})"
                    )
                    waypoint += 1
                    driver.mode = "turn"
                    if waypoint >= len(path):
                        rover_done = True
                        rover_done_time = elapsed
                        driver.mob.stop(data.ctrl)
                        print("Rover route completed.")

            flight.update()
            mujoco.mj_step(model, data)
            tracker.update(data)
            control_count += 1

            if control_count % 10 == 0:
                x, y, z = data.qpos[0:3]
                drone = data.xpos[flight.body].copy()
                terrain_range = float(data.sensordata[range_sensor_adr])
                sensor_origin = data.site_xpos[range_site_id].copy()
                sensor_direction = data.site_xmat[range_site_id].reshape(3, 3)[:, 2].copy()

                if np.isfinite(terrain_range) and terrain_range > 0:
                    terrain_hit = sensor_origin + sensor_direction * terrain_range
                else:
                    terrain_hit = np.full(3, np.nan)

                track.append((data.time, x, y, z))
                phase_code = {
                    "TAKEOFF": 0,
                    "TRANSIT": 1,
                    "HOLD_AT_B": 2
                }[flight_phase]

                log.append((
                    data.time - start_time, x, y, z,
                    drone[0], drone[1], drone[2], terrain_range,
                    terrain_hit[0], terrain_hit[1], terrain_hit[2],
                    phase_code
                ))

                live_msg = PoseArray()
                live_msg.header.stamp = live_node.get_clock().now().to_msg()
                live_msg.header.frame_id = "map"

                rover_pose = Pose()
                rover_pose.position.x = float(x)
                rover_pose.position.y = float(y)
                rover_pose.position.z = float(z)
                rover_pose.orientation.w = 1.0

                drone_pose = Pose()
                drone_pose.position.x = float(drone[0])
                drone_pose.position.y = float(drone[1])
                drone_pose.position.z = float(drone[2])
                drone_pose.orientation.w = 1.0

                live_msg.poses = [rover_pose, drone_pose]

                for ref in mesh_pose_refs:
                    body_id = ref["body_id"]
                    current_position = data.xpos[body_id]
                    current_rotation = data.xmat[body_id].reshape(3, 3)
                    delta_rotation = (
                        current_rotation @ ref["reference_rotation"].T
                    )
                    mesh_position = current_position + delta_rotation @ (
                        ref["layout_position"] - ref["reference_position"]
                    )

                    delta_quaternion = np.empty(4, dtype=float)
                    mujoco.mju_mat2Quat(
                        delta_quaternion,
                        delta_rotation.reshape(-1).tolist()
                    )
                    mesh_quaternion = np.empty(4, dtype=float)
                    mujoco.mju_mulQuat(
                        mesh_quaternion,
                        delta_quaternion,
                        ref["layout_quaternion"]
                    )

                    mesh_pose = Pose()
                    mesh_pose.position.x = float(mesh_position[0])
                    mesh_pose.position.y = float(mesh_position[1])
                    mesh_pose.position.z = float(mesh_position[2])
                    mesh_pose.orientation.w = float(mesh_quaternion[0])
                    mesh_pose.orientation.x = float(mesh_quaternion[1])
                    mesh_pose.orientation.y = float(mesh_quaternion[2])
                    mesh_pose.orientation.z = float(mesh_quaternion[3])
                    live_msg.poses.append(mesh_pose)

                live_pub.publish(live_msg)

                viewer.cam.lookat[:] = [
                    0.65*x + 0.35*drone[0],
                    0.65*y + 0.35*drone[1],
                    max(z, drone[2]) * 0.5
                ]
                viewer.sync()

                if control_count % 500 == 0:
                    print(
                        f"t={elapsed:.1f}s | rover=({x:.2f},{y:.2f}) "
                        f"| Ingenuity=({drone[0]:.2f},{drone[1]:.2f},"
                        f"{drone[2]:.2f})"
                    )

            if rover_done and elapsed - rover_done_time >= 10.0:
                print("First combined simulation test completed.")
                break

            time.sleep(max(0.0, dt / max(realtime, 0.1)))

    live_node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

    if log:
        np.savez(
            out_path("ingenuity_shared_test.npz"),
            log=np.asarray(log),
            columns=np.asarray([
                "time", "rover_x", "rover_y", "rover_z",
                "ingenuity_x", "ingenuity_y", "ingenuity_z",
                "terrain_range", "terrain_hit_x", "terrain_hit_y", "terrain_hit_z",
                "phase_code"
            ])
        )
        print(f"Saved shared simulation log: {out_path('ingenuity_shared_test.npz')}")

    return rover_done, log

def main():
    parser = argparse.ArgumentParser(
        description="Combined Mars rover and Ingenuity survey mission"
    )
    parser.add_argument("--start", type=float, nargs=2, default=[0.0, 0.0])
    parser.add_argument("--goal", type=float, nargs=2, default=[8.0, 20.0])
    parser.add_argument("--direction", choices=["N", "S", "E", "W"], default="N")
    parser.add_argument("--survey-distance", type=float, default=8.0)
    parser.add_argument("--span", type=float, default=40.0)
    parser.add_argument("--res", type=float, default=0.25)
    parser.add_argument("--survey-agl", type=float, default=SURVEY_AGL)
    parser.add_argument("--max-minutes", type=float, default=240.0)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    planner = os.path.join(ROOT, "cpp", "survey_directions")
    result = subprocess.run([planner, args.direction], check=True, capture_output=True, text=True)
    survey_sectors = result.stdout.splitlines()
    print(f"Ingenuity survey sectors ({args.direction}): {survey_sectors}")

    print("Loading combined Martian Hills model...")
    probe = TerrainProbe(MODEL)
    model, data = probe.model, probe.data
    range_sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "ingenuity_terrain_range")
    range_sensor_adr = model.sensor_adr[range_sensor_id]
    range_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ingenuity_range_site")

    print("Building rover costmap and planning route...")
    cm = Costmap(
        probe, centre=tuple(args.start),
        span=args.span, res=args.res
    )
    point_b = np.asarray(args.goal, dtype=float)

    if args.direction == "S":
        # Search far South first, but require a 1.5 m clear zone
        # around Point B beyond the costmap's existing obstacle inflation.
        south = np.array([0.0, -1.0])
        side = np.array([-1.0, 0.0])
        path = None
        clearance = 1.5
        radius_cells = int(np.ceil(clearance / cm.res))

        def has_landing_clearance(point):
            i, j = cm.to_idx(*point)
            if not cm.inside(i, j):
                return False

            for di in range(-radius_cells, radius_cells + 1):
                for dj in range(-radius_cells, radius_cells + 1):
                    if np.hypot(di * cm.res, dj * cm.res) > clearance:
                        continue
                    ni, nj = i + di, j + dj
                    if not cm.inside(ni, nj) or cm.blocked[ni, nj]:
                        return False
            return True

        # Search from the southern edge inward, testing the full width
        # of the map. Prefer destinations closest to the South axis.
        distances = np.arange(21.0, 16.9, -0.5)
        laterals = sorted(
            np.arange(-15.0, 15.01, 0.5),
            key=lambda value: (abs(value), value)
        )

        for distance in distances:
            for lateral in laterals:
                candidate = (
                    np.asarray(args.start, dtype=float)
                    + south * distance
                    + side * lateral
                )

                if not has_landing_clearance(candidate):
                    continue

                try:
                    candidate_path = cm.plan(
                        tuple(args.start), tuple(candidate)
                    )
                except (SystemExit, ValueError):
                    continue

                point_b = candidate
                path = candidate_path
                print(
                    "Selected rock-clear South Point B: "
                    f"({point_b[0]:.2f}, {point_b[1]:.2f}); "
                    f"extra clearance {clearance:.1f} m"
                )
                break

            if path is not None:
                break

        if path is None:
            raise RuntimeError(
                "No reachable South Point B has the required 1.5 m "
                "additional clearance. Try a larger --span."
            )
    else:
        path = cm.plan(tuple(args.start), tuple(point_b))

    length = sum(
        math.dist(a, b) for a, b in zip(path[:-1], path[1:])
    )

    print(f"Route: {len(path)} waypoints, {length:.2f} m")
    for i, point in enumerate(path):
        print(f"  wp{i:02d}: ({point[0]:.2f}, {point[1]:.2f})")

    if args.plan_only:
        with open(out_path("ingenuity_rover_plan.json"), "w") as f:
            json.dump(
                {
                    "path": [list(p) for p in path],
                    "length_m": length,
                    "goal": point_b.tolist(),
                    "direction": args.direction,
                },
                f, indent=2
            )
        print("Planning-only check complete; no simulation movement.")
        return

    print("Initialising both vehicles from the stowed keyframe...")
    mujoco.mj_resetDataKeyframe(model, data, 1)
    mujoco.mj_forward(model, data)

    boxes = probe.wheel_boxes(
        args.start[0], args.start[1], 0.0, pad=0.22
    )
    top = max(b["hi"] for b in boxes.values())
    data.qpos[0:3] = [args.start[0], args.start[1], top + 0.12]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    data.xfrc_applied[:] = 0.0
    hold_pose(model, data)
    mujoco.mj_forward(model, data)

    flight = IngenuityController(model, data, probe)
    assert flight.m is model and flight.d is data

    print(f"Rover start: ({data.qpos[0]:.2f}, {data.qpos[1]:.2f}, {data.qpos[2]:.2f})")
    print(
        "Ingenuity start: "
        f"({data.xpos[flight.body, 0]:.2f}, "
        f"{data.xpos[flight.body, 1]:.2f}, "
        f"{data.xpos[flight.body, 2]:.2f})"
    )
    print("Shared simulation initialisation verified.")
    print(f"Survey target AGL: {args.survey_agl:.1f} m")
    rover_done, log = run_shared_viewer(
        probe, path, flight, survey_sectors, args.survey_distance,
        point_b=point_b,
        max_seconds=args.max_minutes * 60.0,
        survey_agl=args.survey_agl
    )
    print(f"Rover route completed: {rover_done}")
    print(f"Simulation samples recorded: {len(log)}")


if __name__ == "__main__":
    main()
