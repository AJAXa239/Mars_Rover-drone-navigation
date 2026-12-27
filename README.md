# Mars Perseverance Rover & Ingenuity — Autonomous Exploration in MuJoCo

**A physics-based Mars rover simulation with autonomous terrain-aware navigation, aerial terrain surveying, and ROS 2 visualization.**

![MuJoCo](https://img.shields.io/badge/Simulation-MuJoCo-blue)
![ROS 2](https://img.shields.io/badge/ROS-2%20Jazzy-22314E)
![Python](https://img.shields.io/badge/Python-3.12-yellow)
![Platform](https://img.shields.io/badge/Platform-Linux%20Mint-green)

---

## Project Overview

This project develops a simulated Mars exploration system inspired by NASA's Mars Perseverance rover and Ingenuity helicopter.

The environment is simulated in **MuJoCo**, which acts as the physics authority for the rover, aerial vehicle, terrain, and their interactions.

The system combines:

- A six-wheeled Perseverance-inspired rover.
- An Ingenuity-inspired aerial scout.
- Procedurally generated Martian-style terrain with hills and rocks.
- Terrain-aware rover path planning.
- Aerial terrain surveying using a downward-facing range sensor.
- ROS 2 Jazzy integration.
- RViz2 visualization of terrain, survey paths, and rover navigation.

The main objective is to demonstrate how an aerial scout can survey terrain before a ground rover begins autonomous navigation through a rocky environment.

## Project Screenshots

### MuJoCo Simulation

<!-- Replace with your own MuJoCo screenshot -->
## Survey – Ingenuity Terrain Reconnaissance
The Ingenuity helicopter performs an aerial survey of the simulated Martian terrain, exploring the surrounding environment and collecting terrain elevation data. 
This information is used to build a terrain representation that helps identify obstacles and assess the traversability of the rover's planned route.
![MuJoCo Simulation](images/Rover2.gif)

*Perseverance rover and Ingenuity operating in the simulated Martian environment.*

## Rover Navigation – Autonomous Path Planning
After the aerial survey is completed, the Perseverance rover autonomously navigates through the simulated Martian environment. 
Using the terrain data collected by Ingenuity, the navigation system plans a safe route while considering obstacles, terrain roughness, slope and elevation changes.
<p align="left">
  <img src="images/Rover1.gif" width="800" alt="rover"/>
</p>


### ROS 2 RViz2 Visualization

<!-- Replace with your own RViz2 screenshot -->
![RViz2 Visualization](images/Rvizrover.gif)

*ROS 2 visualization of terrain information, aerial survey paths, and rover navigation.*

---

## System Architecture

The project separates physical simulation, autonomy, and visualization.

| Component | Responsibility |
|---|---|
| MuJoCo | Physics simulation and environment |
| Perseverance rover | Ground exploration and autonomous movement |
| Ingenuity scout | Aerial terrain surveying |
| Terrain survey | Collecting elevation observations |
| Rover planner | Terrain evaluation and A* path planning |
| ROS 2 Jazzy | Communication and visualization integration |
| RViz2 | Displaying terrain, paths, and robot positions |

### Simulation and Visualization Philosophy

MuJoCo remains the source of physical truth.

ROS 2 and RViz2 provide a visualization and communication layer rather than replacing MuJoCo physics.

This keeps the simulation architecture separated from the visualization system.

---

## Engineering Implementation

### 1. Procedural Martian Terrain

The simulation uses procedurally generated terrain containing:

- Rolling hills.
- Uneven ground.
- Distributed environmental rocks.
- Terrain elevation variations.
- Navigable corridors between obstacles.

The terrain is designed to provide a challenging but manageable environment for rover navigation.

The current documented terrain scenario contains **140 environmental rocks**.

### 2. Autonomous Rover Navigation

The rover uses a terrain-aware A* path planner.

Instead of treating the environment as a simple obstacle-avoidance problem, the planner evaluates terrain characteristics when selecting a route.

The navigation system considers:

- Terrain slope.
- Surface roughness.
- Elevation discontinuities.
- Rock collision clearance.
- Rover footprint and obstacle inflation.

The costmap separates traversable and blocked cells, allowing the planner to search for routes through available gaps between rocks.

The system also includes geometry-based route validation and rover-level safety checks.

### 3. Ingenuity Aerial Terrain Survey

The aerial scout operates before the rover begins its autonomous journey.

The current survey architecture uses a downward-facing range sensor to collect terrain elevation observations.

The aerial survey generates a terrain observation grid that can be compared against the rover planner's terrain representation.

The intended mission sequence is:

1. Ingenuity takes off.
2. It travels toward the selected survey region.
3. It performs a terrain survey.
4. It reaches and stabilizes at Point B.
5. The rover is allowed to begin its planned journey.

The rover remains stationary during the aerial survey phase.

### 4. Survey Path Planning

The project supports directional survey missions.

**North mission**

The northern survey uses a lawnmower-like wave pattern to cover the selected survey region.

**South mission**

The southern survey uses a diagonal alternating zigzag pattern intended to progress southward while covering the rover's planned route corridor.

These paths are designed to provide aerial terrain observations ahead of rover movement.

### 5. Rover Path Execution

Once Ingenuity reaches Point B, the rover can begin following its planned route.

The visualization distinguishes between:

- Planned rover path.
- Actual rover movement.
- Ingenuity survey path.
- Live robot positions.

The orange rover route is displayed after the aerial scout reaches Point B, keeping the mission sequence visually understandable.

---

## Terrain Mapping and Scientific Visualization

The following visualizations are generated from the project's own simulation output. They are not external terrain datasets or AI-generated terrain illustrations.

### 1. Rover Hazard and Traversability Map

![Rover Hazard Map](docs/images/rover_hazard_map.png)

The rover hazard map represents the terrain costmap used by the autonomous navigation system.

It distinguishes traversable regions from blocked regions identified through terrain evaluation and obstacle-clearance checks.

- Traversable cells represent regions available to the planner.
- Blocked cells represent regions excluded from the traversable search space.
- Grid resolution: 0.25 m per cell in the documented planning scenario.

This visualization demonstrates how the rover planner searches for safe corridors through rocky terrain.

### 2. 3D Isometric Terrain Elevation Map

![3D Terrain Elevation](docs/images/rover_terrain_isometric.png)

The isometric visualization represents the rover planner's terrain elevation grid as a three-dimensional surface.

- X and Y axes represent terrain coordinates in metres.
- Z axis represents terrain elevation.
- Surface colour represents elevation variation.
- Data source: `hazard_map.npz`, field `Z`.

This visualization provides a spatial representation of the simulated terrain and its elevation changes.

### 3. 2D Terrain Elevation Heatmap

![Terrain Elevation Heatmap](docs/images/rover_elevation_heatmap.png)

The 2D elevation heatmap presents the same terrain elevation data from a top-down perspective.

- Each grid cell represents an elevation sample.
- Colour represents elevation in metres.
- Coordinate axes preserve the terrain's spatial reference.

This representation makes it easier to compare elevation patterns across the complete planning region.

### Visualization Data Sources

| File | Purpose |
|---|---|
| `out/hazard_map.npz` | Rover terrain elevation and hazard information |
| `out/ingenuity_terrain_grid.npz` | Ingenuity terrain observations |
| `scripts/plot_rover_elevation.py` | Generates the 3D and 2D elevation plots |
| `docs/images/rover_hazard_map.png` | Rover traversability visualization |
| `docs/images/rover_terrain_isometric.png` | 3D elevation visualization |
| `docs/images/rover_elevation_heatmap.png` | 2D elevation visualization |

The 3D and 2D elevation plots use the rover planner's `Z` grid. They are visualizations of the planner's terrain representation, not direct screenshots or independently extracted meshes of the MuJoCo heightfield.

---

## Recorded Simulation Results

The following figures are from recorded project runs. They describe specific tested scenarios rather than guaranteed performance across every terrain configuration.

| Metric | Recorded result |
|---|---:|
| MuJoCo model bodies | 36 |
| MuJoCo model geoms | 495 |
| MuJoCo actuators | 26 |
| Environmental rocks | 140 |
| Rover planning area | 80 m span |
| Costmap resolution | 0.25 m |
| Costmap dimensions | 321 × 321 |
| Total costmap cells | 103,041 |
| Traversable cells | 87,072 |
| Traversable percentage | 84.5% |

### Aerial and Rover Terrain Comparison

In a recorded terrain comparison:

| Metric | Result |
|---|---:|
| Overlapping observation cells | 334 |
| Mean signed elevation difference | +0.005814 m |
| Mean absolute elevation difference | 0.006037 m |
| Validation threshold | 0.10 m |
| Disagreements above threshold | 0 |

These results indicate close agreement between the overlapping aerial observations and rover terrain representation in that particular test.

They should not be interpreted as a guarantee of sensor accuracy across the entire environment.

### Recorded Navigation Results

- A previous successful North mission reached all 7 of its 7 rover waypoints.
- The recorded North rover route was approximately 18.75 m.
- A previously tested South A* route contained 6 waypoints and was approximately 23.18 m long.

The latest South diagonal survey pattern is still undergoing validation.

---

## Software and Dependencies

The project was developed and tested using:

| Software | Version / Environment |
|---|---|
| Operating system | Linux Mint 22.3 |
| Python | 3.12.3 |
| MuJoCo | 4.2.0 in project virtual environment |
| ROS 2 | Jazzy |
| Visualization | RViz2 |
| Numerical processing | NumPy |
| Plotting | Matplotlib |

### Workspace Structure

```text
mars_rover_ws/
│
├── src/
│   │
│   ├── perseverance_mujoco/
│   │   ├── models/
│   │   ├── scripts/
│   │   │   ├── autonav.py
│   │   │   ├── ingenuity_survey.py
│   │   │   └── plot_rover_elevation.py
│   │   │
│   │   ├── out/
│   │   │   ├── hazard_map.npz
│   │   │   └── ingenuity_terrain_grid.npz
│   │   │
│   │   └── docs/
│   │       └── images/
│   │           ├── mujoco_simulation.png
│   │           ├── rviz_visualization.png
│   │           ├── rover_hazard_map.png
│   │           ├── rover_terrain_isometric.png
│   │           └── rover_elevation_heatmap.png
│   │
│   └── mars_rover_visualization/
│       ├── config/
│       │   └── mars_rover.rviz
│       └── ...
│
└── install/
```

---

## Running the Project

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
```

The following commands assume the project is located in:

```text
~/mars_rover_ws/src/perseverance_mujoco
```

### 2. Build the ROS 2 Visualization Package

```bash
cd ~/mars_rover_ws

source /opt/ros/jazzy/setup.bash

colcon build --packages-select mars_rover_visualization --symlink-install
```

### 3. Launch the ROS 2 Mission Visualizer

```bash
cd ~/mars_rover_ws

source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 run mars_rover_visualization mission_visualizer
```

### 4. Launch RViz2

Open another terminal:

```bash
source /opt/ros/jazzy/setup.bash

rviz2 -d ~/mars_rover_ws/src/mars_rover_visualization/config/mars_rover.rviz
```

If the fixed frame `map` has no available transform in a standalone visualization session, a temporary identity transform can be published:

```bash
source /opt/ros/jazzy/setup.bash

ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 \
  --roll 0 --pitch 0 --yaw 0 \
  --frame-id world \
  --child-frame-id map
```

This is a visualization workaround, not a replacement for a complete robot TF tree.

### 5. Launch the North Survey Mission

```bash
cd ~/mars_rover_ws/src/perseverance_mujoco

source /opt/ros/jazzy/setup.bash

PYTHONPATH=/usr/lib/python3/dist-packages:$PYTHONPATH \
.venv/bin/python scripts/ingenuity_survey.py \
  --direction N \
  --survey-distance 8 \
  --goal 8 20 \
  --max-minutes 240
```

### 6. Launch the South Survey Mission

```bash
cd ~/mars_rover_ws/src/perseverance_mujoco && source /opt/ros/jazzy/setup.bash && PYTHONPATH=/usr/lib/python3/dist-packages:$PYTHONPATH .venv/bin/python scripts/ingenuity_survey.py --direction S --survey-distance 8 --max-minutes 240
```

The South mission uses the configured southern survey direction and the rover goal selected by the mission planner.

### 7. Generate Terrain Visualizations

```bash
cd ~/mars_rover_ws/src/perseverance_mujoco

.venv/bin/python scripts/plot_rover_elevation.py
```

Generated images are saved under:

```text
docs/images/
```

---

## Engineering Challenges and Solutions

| Engineering challenge | Implemented approach |
|---|---|
| Rocky terrain navigation | Terrain-aware A* costmap |
| Rover-obstacle clearance | Collision geometry inflation |
| Uneven terrain | Slope, roughness and step evaluation |
| Unsafe planned routes | Geometry-based route validation |
| Aerial terrain observation | Downward-facing range sensor |
| Coordinating rover and drone | Survey-first mission sequencing |
| Visualizing autonomous paths | ROS 2 path visualization in RViz2 |
| Comparing terrain representations | Aerial and rover elevation comparison |

---

## Project Goals

The project aims to demonstrate:

1. Physics-based simulation of a Mars exploration rover.
2. Autonomous path planning in rocky terrain.
3. Aerial terrain surveying before rover movement.
4. Coordination between aerial and ground robotic systems.
5. Terrain-aware navigation and safety validation.
6. ROS 2 integration for robotic visualization.

## Future Improvements

Potential future development includes:

- Improving the accuracy and coverage of aerial terrain observations.
- Further validating the southern survey pattern.
- Improving the physical correspondence between terrain visualizations and the MuJoCo heightfield.
- Expanding mission scenarios and survey coverage.
- Improving ROS 2 robot transforms and live visualization.
- Testing navigation across additional terrain configurations.

---

## Acknowledgements

This project is inspired by NASA's Mars 2020 Perseverance rover and Ingenuity Mars helicopter missions.

The simulation uses MuJoCo and ROS 2 to explore physics-based robotic simulation, autonomous navigation, aerial surveying, and multi-robot mission coordination.

**Note:** This is an independent simulation and research project. It is not an official NASA software project or a NASA-certified replica.
