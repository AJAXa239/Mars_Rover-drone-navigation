import numpy as np
from drone_terrain_validation import validate_drone_terrain

rover = np.full((5, 5), 1.0)
axis = np.arange(5, dtype=float)

# Test 1: Matching terrain
drone = np.full((2, 2), 1.0)
result = validate_drone_terrain(
    drone, [1.0, 1.0], 1.0, rover, axis,
    rover_resolution=1.0, threshold=0.10
)
assert result["validated_count"] == 4
assert result["disagreement_count"] == 0
print("PASS: matching elevations")

# Test 2: Deliberate disagreement
drone[0, 0] = 1.25
result = validate_drone_terrain(
    drone, [1.0, 1.0], 1.0, rover, axis,
    rover_resolution=1.0, threshold=0.10
)
assert result["disagreement_count"] == 1
assert result["validated_count"] == 3
print("PASS: elevation disagreement")

# Test 3: Unknown cells remain unknown
drone = np.full((2, 2), np.nan)
result = validate_drone_terrain(
    drone, [1.0, 1.0], 1.0, rover, axis,
    rover_resolution=1.0
)
assert result["unknown_count"] == 4
assert result["overlap_count"] == 0
print("PASS: unknown observations")

# Test 4: Empty observation grid
drone = np.empty((0, 0))
result = validate_drone_terrain(
    drone, [np.nan, np.nan], 0.25, rover, axis
)
assert result["overlap_count"] == 0
assert result["unknown_count"] == 0
print("PASS: empty observation grid")

print("All terrain validation tests passed.")
