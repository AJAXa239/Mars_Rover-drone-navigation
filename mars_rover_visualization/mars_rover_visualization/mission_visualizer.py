import json
import os
import struct

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import Header
from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray


DATA_DIR = os.path.expanduser(
    "~/mars_rover_ws/src/perseverance_mujoco/out"
)


def make_cloud(points, frame="map"):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    msg = PointCloud2()
    msg.header.frame_id = frame
    msg.height = 1
    msg.width = len(points)
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = bool(np.isfinite(points).all())
    msg.data = points.tobytes()
    return msg


class MissionVisualizer(Node):

    def __init__(self):
        super().__init__("mission_visualizer")

        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.grid_publishers = {
            name: self.create_publisher(OccupancyGrid, topic, map_qos)
            for name, topic in {
                "hazards": "/mars/terrain/hazards",
                "slope": "/mars/terrain/slope",
                "roughness": "/mars/terrain/roughness",
                "step": "/mars/terrain/step",
                "cost": "/mars/terrain/cost",
                "validation": "/mars/terrain/validation",
            }.items()
        }

        self.cloud_publishers = {
            name: self.create_publisher(PointCloud2, topic, map_qos)
            for name, topic in {
                "elevation": "/mars/terrain/elevation",
                "drone": "/mars/terrain/drone_observations",
            }.items()
        }

        self.path_publishers = {
            name: self.create_publisher(Path, topic, map_qos)
            for name, topic in {
                "survey": "/mars/mission/drone_survey_path",
                "planned": "/mars/mission/rover_planned_path",
                "actual": "/mars/mission/rover_actual_path",
            }.items()
        }

        self.marker_pub = self.create_publisher(
            MarkerArray, "/mars/mission/positions", 10
        )

        self.live_positions = None
        self.live_mesh_poses = None
        self.live_position_sub = self.create_subscription(
            PoseArray,
            "/mars/mission/live_positions",
            self.live_position_callback,
            10,
        )

        layout_file = os.path.expanduser(
            "~/mars_rover_ws/src/mars_rover_visualization/mesh_layout.json"
        )
        with open(layout_file, "r", encoding="utf-8") as f:
            self.mesh_layout = json.load(f)

        self.marker_array = self.build_marker_template()

        # Terrain and planned paths are published once at startup.
        # Live robot poses are handled independently below.
        self.live_marker_timer = self.create_timer(
            0.05, self.publish_live_positions
        )
        self.publish_data()

    def live_position_callback(self, msg):
        if len(msg.poses) < 2:
            return

        rover = msg.poses[0].position
        drone = msg.poses[1].position
        self.live_positions = {
            "rover": np.array([rover.x, rover.y, rover.z], dtype=float),
            "drone": np.array([drone.x, drone.y, drone.z], dtype=float),
        }

        if len(msg.poses) == 2 + len(self.mesh_layout):
            self.live_mesh_poses = msg.poses[2:]

    def stamp(self):
        return self.get_clock().now().to_msg()

    def make_grid(self, array, axis, resolution, mode="scale", origin=None):
        array = np.asarray(array, dtype=float)
        msg = OccupancyGrid()
        msg.header = Header(stamp=self.stamp(), frame_id="map")
        msg.info.resolution = float(resolution)
        msg.info.width = int(array.shape[0])
        msg.info.height = int(array.shape[1])

        if origin is None:
            origin_x = float(axis[0] - resolution / 2)
            origin_y = float(axis[0] - resolution / 2)
        else:
            origin_x = float(origin[0] - resolution / 2)
            origin_y = float(origin[1] - resolution / 2)

        msg.info.origin.position.x = origin_x
        msg.info.origin.position.y = origin_y
        msg.info.origin.orientation.w = 1.0

        # MuJoCo arrays are indexed [x, y]; ROS grids are row-major [y, x].
        values = array.T.copy()
        valid = np.isfinite(values)

        if mode == "blocked":
            converted = np.where(values > 0, 100, 0)
        elif mode == "validation":
            converted = np.where(values == 1, 35,
                                 np.where(values == 2, 100, 0))
            valid &= values > 0
        elif mode == "scale":
            converted = np.clip(values, 0, 100)
        else:
            converted = np.zeros(values.shape)

        data = np.full(values.shape, -1, dtype=np.int8)
        data[valid] = converted[valid].astype(np.int8)
        msg.data = data.flatten(order="C").tolist()
        return msg

    def make_path(self, points):
        msg = Path()
        msg.header = Header(stamp=self.stamp(), frame_id="map")
        for x, y, z in points:
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.position.z = float(z)
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)
        return msg

    def publish_data(self):
        try:
            hazard_file = os.path.join(DATA_DIR, "hazard_map.npz")
            log_file = os.path.join(DATA_DIR, "ingenuity_shared_test.npz")
            plan_file = os.path.join(DATA_DIR, "ingenuity_rover_plan.json")

            with np.load(hazard_file) as data:
                z = data["Z"]
                axis = data["axis"]
                resolution = float(data["res"])

                def normalize_layer(values):
                    values = np.asarray(values, dtype=float)
                    finite = np.isfinite(values)
                    result = np.full(values.shape, np.nan)
                    if np.any(finite):
                        maximum = float(np.max(values[finite]))
                        if maximum > 0:
                            result[finite] = np.clip(
                                values[finite] / maximum * 100, 0, 100
                            )
                        else:
                            result[finite] = 0
                    return result

                layers = {
                    "hazards": (data["blocked"], "blocked"),
                    "slope": (normalize_layer(data["slope"]), "scale"),
                    "roughness": (normalize_layer(data["rough"]), "scale"),
                    "step": (normalize_layer(data["step"]), "scale"),
                    "cost": (normalize_layer(data["cost"]), "scale"),
                }

                for name, (layer, mode) in layers.items():
                    self.grid_publishers[name].publish(
                        self.make_grid(layer, axis, resolution, mode)
                    )

                # Terrain cloud is decimated to reduce RViz rendering load.
                ix, iy = np.indices(z.shape)
                mask = (
                    np.isfinite(z)
                    & (ix % 2 == 0)
                    & (iy % 2 == 0)
                )
                xx, yy = np.meshgrid(axis, axis, indexing="ij")
                terrain_points = np.column_stack(
                    (xx[mask], yy[mask], z[mask])
                )
                cloud = make_cloud(terrain_points)
                cloud.header.stamp = self.stamp()
                self.cloud_publishers["elevation"].publish(cloud)

                drone_elevation = data["drone_elevation"]
                drone_origin = data["drone_origin"]
                drone_res = float(data["drone_resolution"])
                counts = data["drone_counts"]
                dx = drone_origin[0] + np.arange(
                    drone_elevation.shape[0]
                ) * drone_res
                dy = drone_origin[1] + np.arange(
                    drone_elevation.shape[1]
                ) * drone_res
                dxx, dyy = np.meshgrid(dx, dy, indexing="ij")
                dm = np.isfinite(drone_elevation) & (counts > 0)
                drone_points = np.column_stack((
                    dxx[dm], dyy[dm], drone_elevation[dm]
                ))
                drone_cloud = make_cloud(drone_points)
                drone_cloud.header.stamp = self.stamp()
                self.cloud_publishers["drone"].publish(drone_cloud)

                if "drone_validation_status" in data:
                    validation = data["drone_validation_status"]
                    validation_grid = self.make_grid(
                        validation, None, drone_res, "validation",
                        origin=drone_origin
                    )
                    self.grid_publishers["validation"].publish(validation_grid)

            with np.load(log_file) as data:
                log = data["log"]
                columns = data["columns"].tolist()
                col = {name: columns.index(name) for name in columns}
                phase = log[:, col["phase_code"]]

                survey = log[phase == 1]
                survey_points = survey[:, [
                    col["ingenuity_x"],
                    col["ingenuity_y"],
                    col["ingenuity_z"],
                ]]
                survey_points = survey_points[::3]
                survey_path = self.make_path(survey_points)
                self.path_publishers["survey"].publish(survey_path)

                rover = log[phase == 2]
                rover_points = rover[:, [
                    col["rover_x"], col["rover_y"], col["rover_z"]
                ]]
                rover_points = rover_points[::10]
                actual_path = self.make_path(rover_points)
                self.path_publishers["actual"].publish(actual_path)

                latest = log[-1]
                drone_position = [
                    latest[col["ingenuity_x"]],
                    latest[col["ingenuity_y"]],
                    latest[col["ingenuity_z"]],
                ]
                rover_position = [
                    latest[col["rover_x"]],
                    latest[col["rover_y"]],
                    latest[col["rover_z"]],
                ]

                # Prefer live MuJoCo positions; retain NPZ as startup fallback.
                if self.live_positions is not None:
                    rover_position = self.live_positions["rover"]
                    drone_position = self.live_positions["drone"]

            with open(plan_file, "r", encoding="utf-8") as f:
                plan = json.load(f)

            planned_points = [
                (point[0], point[1], 0.0)
                for point in plan["path"]
            ]
            self.path_publishers["planned"].publish(
                self.make_path(planned_points)
            )

            self.get_logger().info(
                "Published terrain layers, drone survey path, "
                "rover paths and robot positions."
            )

        except Exception as exc:
            self.get_logger().error(f"Visualization publish failed: {exc}")



    def publish_live_positions(self):
        if self.live_positions is None:
            return
        self.publish_positions(
            self.live_positions["rover"],
            self.live_positions["drone"],
            self.live_mesh_poses,
        )

    def build_marker_template(self):
        markers = MarkerArray()

        for marker_id, item in enumerate(self.mesh_layout):
            marker = Marker()
            marker.header.frame_id = "map"
            marker.ns = "robot_meshes"
            marker.id = marker_id
            marker.type = Marker.MESH_RESOURCE
            marker.action = Marker.ADD
            marker.mesh_resource = "file://" + item["file"]
            marker.mesh_use_embedded_materials = False

            geom = item.get("geom", "")
            vehicle = item.get("vehicle", "")

            if vehicle == "drone":
                if geom == "solar_panel_visual":
                    color = (0.88, 0.65, 0.20)
                elif geom == "main_body_visual":
                    color = (0.78, 0.49, 0.24)
                elif geom.startswith("landing_leg"):
                    color = (0.68, 0.70, 0.72)
                elif geom in ("upper_rotor_visual", "lower_rotor_visual"):
                    color = (0.13, 0.14, 0.16)
                elif geom in ("structure_24_visual", "structure_25_visual"):
                    color = (0.68, 0.70, 0.72)
                elif geom in ("structure_26_visual", "structure_27_visual"):
                    color = (0.55, 0.34, 0.13)
                else:
                    color = (0.78, 0.49, 0.24)
            elif geom.startswith("wheel_"):
                color = (0.12, 0.13, 0.14)
            elif any(part in geom for part in
                     ("rocker", "bogie", "steer", "differential")):
                color = (0.29, 0.30, 0.32)
            elif any(part in geom for part in
                     ("ra_link", "rsm", "hga", "stabilizer",
                      "corer", "watson", "sherloc")):
                color = (0.66, 0.68, 0.70)
            else:
                color = (0.80, 0.32, 0.12)

            marker.scale.x = float(item["scale"][0])
            marker.scale.y = float(item["scale"][1])
            marker.scale.z = float(item["scale"][2])
            marker.color.r = color[0]
            marker.color.g = color[1]
            marker.color.b = color[2]
            marker.color.a = 1.0

            q = item["rotation_wxyz"]
            marker.pose.position.x = float(item["position"][0])
            marker.pose.position.y = float(item["position"][1])
            marker.pose.position.z = float(item["position"][2])
            marker.pose.orientation.w = float(q[0])
            marker.pose.orientation.x = float(q[1])
            marker.pose.orientation.y = float(q[2])
            marker.pose.orientation.z = float(q[3])

            markers.markers.append(marker)

        return markers

    def publish_positions(self, rover_position, drone_position, mesh_poses=None):
        vehicle_positions = {
            "drone": np.asarray(drone_position, dtype=float),
            "rover": np.asarray(rover_position, dtype=float),
        }

        use_live_poses = (
            mesh_poses is not None
            and len(mesh_poses) == len(self.mesh_layout)
        )

        stamp = self.stamp()

        for marker_id, item in enumerate(self.mesh_layout):
            marker = self.marker_array.markers[marker_id]
            marker.header.stamp = stamp

            if use_live_poses:
                marker.pose = mesh_poses[marker_id]
            else:
                reference = np.asarray(item["vehicle_origin"], dtype=float)
                current = vehicle_positions[item["vehicle"]]
                position = (
                    np.asarray(item["position"], dtype=float)
                    + current - reference
                )

                marker.pose.position.x = float(position[0])
                marker.pose.position.y = float(position[1])
                marker.pose.position.z = float(position[2])

                q = item["rotation_wxyz"]
                marker.pose.orientation.w = float(q[0])
                marker.pose.orientation.x = float(q[1])
                marker.pose.orientation.y = float(q[2])
                marker.pose.orientation.z = float(q[3])

        self.marker_pub.publish(self.marker_array)

def main(args=None):
    rclpy.init(args=args)
    node = MissionVisualizer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
