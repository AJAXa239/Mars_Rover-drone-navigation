#!/usr/bin/env python3
"""
make_course.py -- build a Jezero-flavoured driving course for the M2020 model.

Generates a procedural heightfield (fractal noise, gentle Mars-like relief),
scatters rocks and a crater rim, and writes a scene XML that swaps the flat
terrain plane of the rover model for that terrain.

    python scripts/make_course.py                 # default course
    python scripts/make_course.py --flat          # flat ground + rocks only
    python scripts/make_course.py --seed 7 --relief 0.9
"""

import argparse
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")   # MJCF + assets
OUT = os.path.join(ROOT, "out")         # generated results
HERE = MODELS


def fractal_noise(n, seed, octaves=6, persistence=0.52):
    """Value-noise fractal heightfield in [0, 1]."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n))
    amp, total = 1.0, 0.0
    for o in range(octaves):
        res = 2 ** (o + 2)
        if res > n:
            break
        grid = rng.random((res + 1, res + 1))
        # bilinear upsample to n x n
        yi = np.linspace(0, res, n)
        xi = np.linspace(0, res, n)
        y0 = np.clip(np.floor(yi).astype(int), 0, res - 1)
        x0 = np.clip(np.floor(xi).astype(int), 0, res - 1)
        fy = (yi - y0)[:, None]
        fx = (xi - x0)[None, :]
        g00 = grid[np.ix_(y0, x0)]
        g10 = grid[np.ix_(y0 + 1, x0)]
        g01 = grid[np.ix_(y0, x0 + 1)]
        g11 = grid[np.ix_(y0 + 1, x0 + 1)]
        # smoothstep for C1 continuity -- avoids faceted terrain
        sy, sx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        out += amp * ((g00 * (1 - sy) + g10 * sy) * (1 - sx)
                      + (g01 * (1 - sy) + g11 * sy) * sx)
        total += amp
        amp *= persistence
    out /= total
    return (out - out.min()) / (np.ptp(out) + 1e-9)   # np.ptp: numpy 2 removed the method





def build_heightfield(n, seed, half_extent, relief):
    """Three independently randomized square zones of Martian hills."""
    rng = np.random.default_rng(seed + 24024)

    ax = np.linspace(-half_extent, half_extent, n)
    X, Y = np.meshgrid(ax, ax)
    R = np.hypot(X, Y)
    S = np.maximum(np.abs(X), np.abs(Y))

    broad = fractal_noise(n, seed + 401, octaves=2, persistence=0.62) - 0.5
    medium = fractal_noise(n, seed + 809, octaves=3, persistence=0.56) - 0.5
    fine = fractal_noise(n, seed + 1301, octaves=5, persistence=0.48) - 0.5

    terrain = 0.12 + 0.10*broad + 0.045*medium + 0.015*fine

    categories = {
        "flat":       (0.00, 0.00, 0.00),
        "small":      (0.09, 4.5, 6.0),
        "medium":     (0.15, 6.0, 8.0),
        "large":      (0.24, 7.5, 10.0),
        "very_large": (0.34, 10.0, 13.0),
        "enormous":   (0.58, 15.0, 19.0),
    }

    zones = [
        (8.0, 20.0),
        (20.0, 32.0),
        (32.0, min(half_extent, 44.0)),
    ]

    sides = ["north", "south", "west", "east"]

    for zone_index, (inner, outer) in enumerate(zones):
        # Every square gets a different independent side assignment.
        assigned = rng.choice(
            ["flat", "small", "medium", "large", "very_large", "enormous"],
            size=4,
            replace=False
        )

        for side, category in zip(sides, assigned):
            height, rmin, rmax = categories[category]

            if category == "flat":
                continue

            # One or two randomly positioned formations on each side.
            count = int(rng.integers(1, 3))

            for _ in range(count):
                for attempt in range(150):
                    # Randomly sample the full area of this square layer.
                    cx = rng.uniform(-outer, outer)
                    cy = rng.uniform(-outer, outer)

                    square_distance = max(abs(cx), abs(cy))

                    if not (inner <= square_distance <= outer):
                        continue

                    # Keep each formation inside its assigned direction.
                    if side == "north" and not (cy >= abs(cx)):
                        continue
                    elif side == "south" and not (-cy >= abs(cx)):
                        continue
                    elif side == "west" and not (-cx >= abs(cy)):
                        continue
                    elif side == "east" and not (cx >= abs(cy)):
                        continue

                    if np.hypot(cx, cy) < 9.0:
                        continue

                    break

                angle = rng.uniform(0.0, 2.0*np.pi)
                rx = rng.uniform(rmin, rmax)
                ry = rng.uniform(rmin, rmax)

                dx = X - cx
                dy = Y - cy
                u = (np.cos(angle)*dx + np.sin(angle)*dy) / rx
                v = (-np.sin(angle)*dx + np.cos(angle)*dy) / ry
                q = u*u + v*v

                terrain += height * np.exp(-0.5*q)

    terrain = np.clip(terrain, 0.035, 0.82)

    # Keep the rover's central spawn flat and blend smoothly outward.
    t = np.clip((R - 8.0) / 14.0, 0.0, 1.0)
    blend = t*t*(3.0 - 2.0*t)

    Z = terrain * blend
    h = 0.28 + 0.72*Z

    return h, relief*0.72

def rocks_xml(seed, half_extent, n_rocks, ground=None):
    """Scatter ellipsoid rocks, optionally resting on measured terrain."""
    rng = np.random.default_rng(seed + 991)
    parts = []
    placed = []
    tries = 0

    while len(placed) < n_rocks and tries < n_rocks * 60:
        tries += 1
        x = rng.uniform(-half_extent * 0.55, half_extent * 0.55)
        y = rng.uniform(-half_extent * 0.55, half_extent * 0.55)

        if np.hypot(x, y) < 4.5:
            continue
        if any(np.hypot(x - px, y - py) < 1.4 for px, py in placed):
            continue

        ground_z = ground(x, y) if ground is not None else 0.0
        if ground_z is None:
            continue

        placed.append((x, y))
        i = len(placed)

        big = rng.random() < 0.18
        sx = rng.uniform(0.28, 0.55) if big else rng.uniform(0.10, 0.26)
        sy = sx * rng.uniform(0.7, 1.3)
        sz = sx * rng.uniform(0.45, 0.85)

        rock_z = ground_z + sz * 0.20

        parts.append(
            f'    <geom name="rock{i:03d}" type="ellipsoid" '
            f'size="{sx:.3f} {sy:.3f} {sz:.3f}" '
            f'pos="{x:.2f} {y:.2f} {rock_z:.3f}" '
            f'euler="0 0 {rng.uniform(0, 3.14):.2f}" '
            f'contype="2" conaffinity="1" condim="4" '
            f'friction="1.2 0.02 0.001" '
            f'rgba="{rng.uniform(0.34, 0.46):.2f} {rng.uniform(0.25, 0.33):.2f} '
            f'{rng.uniform(0.19, 0.26):.2f} 1"/>')

    return "\\n".join(parts)


def build_jezero(src, args):
    """Swap the flat plane for the real HiRISE Jezero heightfield.

    Terrain heights are found by ray-casting against the *compiled* model
    rather than by indexing the PNG. MuJoCo stores hfield rows flipped
    relative to the image and re-normalises the data, so index arithmetic on
    the PNG is a good way to drop the rover several metres underground.
    A ray cast is ground truth and matches exactly what collision will do.
    """
    import json
    import mujoco

    meta_path = os.path.join(HERE, "assets", "jezero.json")
    png = os.path.join(HERE, "assets", "jezero.png")
    if not (os.path.exists(png) and os.path.exists(meta_path)):
        raise SystemExit("assets/jezero.png not found -- run:  "
                         "python scripts/fetch_jezero.py")
    meta = json.load(open(meta_path))
    rx, ry, zt, zb = meta["hfield_size"]

    hf = (f'    <hfield name="jezero" file="jezero.png" '
          f'size="{rx} {ry} {zt:.4f} {zb}"/>')
    old_plane = ('<geom name="terrain" type="plane" size="60 60 0.5" material="regolith"\n'
                 '          contype="2" conaffinity="1" condim="4" friction="0.9 0.02 0.001"/>')
    if old_plane not in src:
        raise SystemExit("terrain plane not found in the model XML")
    new_terrain = (
        '<geom name="terrain" type="hfield" hfield="jezero" material="regolith"\n'
        '          pos="0 0 0" contype="2" conaffinity="1" condim="4"\n'
        '          friction="0.9 0.02 0.001"/>')

    base = src.replace("  </asset>", hf + "\n  </asset>").replace(old_plane, new_terrain)

    # --- pass 1: compile terrain only, then probe it -------------------
    probe_path = os.path.join(HERE, "_probe.xml")
    open(probe_path, "w").write(base)
    pm = mujoco.MjModel.from_xml_path(probe_path)
    pd = mujoco.MjData(pm)
    mujoco.mj_forward(pm, pd)
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)   # terrain is group 0
    top = zt + 50.0

    def ground(x, y):
        pnt = np.array([float(x), float(y), top])
        vec = np.array([0.0, 0.0, -1.0])
        gid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(pm, pd, pnt, vec, group, 1, -1, gid)
        if dist < 0:
            return None
        return top - dist

    # --- rocks, sitting on the measured surface ------------------------
    rng = np.random.default_rng(args.seed + 17)
    parts, placed = [], []
    reach = min(rx, ry) * 0.8
    tries = 0
    while len(placed) < args.rocks and tries < args.rocks * 80:
        tries += 1
        x = rng.uniform(-reach, reach)
        y = rng.uniform(-reach, reach)
        if math.hypot(x, y) < 6.0:                     # keep the spawn clear
            continue
        if any(math.hypot(x - px, y - py) < 2.0 for px, py in placed):
            continue
        g = ground(x, y)
        if g is None:
            continue
        placed.append((x, y))
        i = len(placed)
        big = rng.random() < 0.15
        sx = rng.uniform(0.30, 0.55) if big else rng.uniform(0.10, 0.26)
        sy = sx * rng.uniform(0.7, 1.3)
        sz = sx * rng.uniform(0.45, 0.85)
        parts.append(
            f'    <geom name="rock{i:03d}" type="ellipsoid" '
            f'size="{sx:.3f} {sy:.3f} {sz:.3f}" '
            f'pos="{x:.2f} {y:.2f} {g + sz * 0.55:.3f}" '
            f'euler="0 0 {rng.uniform(0, 3.14):.2f}" '
            f'contype="2" conaffinity="1" condim="4" '
            f'friction="1.2 0.02 0.001" '
            f'rgba="{rng.uniform(0.34,0.46):.2f} {rng.uniform(0.25,0.33):.2f} '
            f'{rng.uniform(0.19,0.26):.2f} 1"/>')

    # Spawn height must clear the HIGHEST terrain under the wheel footprint,
    # not the height at the origin. On real terrain the ground under the six
    # wheels varies by ~0.15 m, and a wheel spawned even a few cm inside the
    # hfield gets resolved with a mega-newton impulse that launches the rover.
    WHEELS = [(1.185, 1.0625), (0.0, 1.1845), (-1.075, 1.0625),
              (1.185, -1.0625), (0.0, -1.1845), (-1.075, -1.0625)]
    hits = []
    for wx, wy in WHEELS:
        for dx in (-0.2, 0.0, 0.2):                  # sample across the tread
            for dy in (-0.16, 0.0, 0.16):
                g = ground(wx + dx, wy + dy)
                if g is not None:
                    hits.append(g)
    if not hits:
        raise SystemExit("could not probe the terrain under the rover")
    spawn = max(hits) + 0.12                          # clear the highest wheel
    centre = ground(0.0, 0.0)
    print(f"  terrain under the wheels: {min(hits):.2f} to {max(hits):.2f} m"
          + (f" (origin {centre:.2f} m)" if centre is not None else ""))
    os.remove(probe_path)

    scene = base.replace(new_terrain, new_terrain + "\n" + "\n".join(parts))
    scene = scene.replace('<body name="chassis" pos="0 0 0"',
                          f'<body name="chassis" pos="0 0 {spawn:.3f}"')
    # The keyframes pin the free joint explicitly, so they override the body
    # pos on reset -- they have to be lifted onto the terrain too, otherwise
    # mj_resetDataKeyframe drops the rover back to the datum, several metres
    # underground.
    scene = scene.replace('qpos="0 0 0 1 0 0 0',
                          f'qpos="0 0 {spawn:.3f} 1 0 0 0')
    # the free-camera default should look at the rover, not the datum
    scene = scene.replace('<statistic center="0 0 0.8" extent="3.5"/>',
                          f'<statistic center="0 0 {spawn + 0.8:.2f}" extent="3.5"/>')

    site = meta.get("site_name") or f'{meta["site_lat"]:.4f}N {meta["site_lon"]:.4f}E'
    banner = (f'\n  <!-- TERRAIN: real HiRISE DTM of Jezero Crater.\n'
              f'       site      {site} ({meta["site_lat"]:.4f} N, {meta["site_lon"]:.4f} E)\n'
              f'       patch     {meta["patch_m"]:.0f} x {meta["patch_m"]:.0f} m at '
              f'{meta["post_m"]:.2f} m/post (DTM native {meta["dtm_post_m"]:.4f} m)\n'
              f'       elevation {meta["elev_min_m"]:.1f} to {meta["elev_max_m"]:.1f} m '
              f'(Mars 2000 datum), relief {meta["relief_m"]:.2f} m\n'
              f'       slope     mean {meta["slope_mean_deg"]:.1f} deg, '
              f'p95 {meta["slope_p95_deg"]:.1f} deg, max {meta["slope_max_deg"]:.1f} deg\n'
              f'       source    {meta["source"]}\n'
              f'                 {meta["product_page"]}\n'
              f'       The relief is measured Mars. Rocks are added\n'
              f'       statistically -- a 1 m/post DTM cannot resolve them. -->\n')
    scene = scene.replace('<mujoco model="M2020 Perseverance">',
                          '<mujoco model="M2020 Perseverance">' + banner, 1)
    print(f"wrote {args.out}  [real Jezero DTM: {site}]")
    print(f"  {meta['patch_m']:.0f} m patch, {meta['relief_m']:.2f} m relief, "
          f"{len(parts)} rocks, spawn z={spawn:.2f} m")
    return scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="m2020_perseverance.xml")
    ap.add_argument("--out", default=None,
                    help="default: course_jezero.xml with --jezero, "
                         "course_procedural.xml otherwise")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--relief", type=float, default=1.1,
                    help="vertical scale of the heightfield, metres")
    ap.add_argument("--extent", type=float, default=45.0,
                    help="half-width of the terrain, metres")
    ap.add_argument("--res", type=int, default=257)
    ap.add_argument("--rocks", type=int, default=90)
    ap.add_argument("--flat", action="store_true",
                    help="keep the flat plane, just add rocks")
    ap.add_argument("--jezero", action="store_true",
                    help="use the real HiRISE Jezero DTM patch built by "
                         "fetch_jezero.py (assets/jezero.png)")
    args = ap.parse_args()
    if args.out is None:
        args.out = "course_jezero.xml" if args.jezero else "course_procedural.xml"

    src = open(os.path.join(HERE, args.model)).read()

    if args.jezero:
        scene = build_jezero(src, args)
        open(os.path.join(HERE, args.out), "w").write(scene)
        return

    if args.flat:
        rocks = rocks_xml(args.seed, args.extent, args.rocks)
        scene = src.replace('<geom name="terrain"', rocks + '\n    <geom name="terrain"')
    else:
        try:
            from PIL import Image
            h, relief = build_heightfield(args.res, args.seed, args.extent, args.relief)
            img = (h * 65535).astype(np.uint16)
            stem = os.path.splitext(os.path.basename(args.out))[0]
            terrain_name = f"terrain_{stem}.png"
            path = os.path.join(HERE, "assets", terrain_name)
            Image.fromarray(img).save(path)
            hf_asset = (f'    <hfield name="mars" file="{terrain_name}" '
                        f'size="{args.extent} {args.extent} {relief} 0.5"/>')
        except ImportError:
            print("Pillow not installed -- falling back to a flat course "
                  "(pip install pillow for terrain)")
            scene = src.replace('<geom name="terrain"', rocks + '\n    <geom name="terrain"')
            open(os.path.join(HERE, args.out), "w").write(scene)
            print(f"wrote {args.out} (flat)")
            return

        # add the hfield asset, then swap the plane for an hfield geom
        scene = src.replace("  </asset>", hf_asset + "\n  </asset>")
        old_plane = ('<geom name="terrain" type="plane" size="60 60 0.5" material="regolith"\n'
                     '          contype="2" conaffinity="1" condim="4" friction="0.9 0.02 0.001"/>')
        terrain_offset = 0.28 * args.relief
        new_terrain = (
            f'<geom name="terrain" type="hfield" hfield="mars" material="regolith"\n'
            f'          pos="0 0 {terrain_offset:.4f}" contype="2" conaffinity="1" condim="4"\n'
            f'          friction="0.9 0.02 0.001"/>')
        if old_plane not in scene:
            raise SystemExit("terrain plane not found in the model XML -- "
                             "did the model change?")
        scene = scene.replace(old_plane, new_terrain)

        # Compile terrain only and measure its actual surface with ray casts.
        import mujoco

        stem = os.path.splitext(os.path.basename(args.out))[0]
        probe_path = os.path.join(HERE, f"_probe_{stem}.xml")
        with open(probe_path, "w") as probe_file:
            probe_file.write(scene)

        try:
            probe_model = mujoco.MjModel.from_xml_path(probe_path)
            probe_data = mujoco.MjData(probe_model)
            mujoco.mj_forward(probe_model, probe_data)

            ray_group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
            ray_top = args.relief + 10.0

            def ground(x, y):
                point = np.array([float(x), float(y), ray_top])
                direction = np.array([0.0, 0.0, -1.0])
                geom_id = np.zeros(1, dtype=np.int32)
                distance = mujoco.mj_ray(
                    probe_model, probe_data, point, direction,
                    ray_group, 1, -1, geom_id
                )
                return None if distance < 0 else ray_top - distance

            rocks = rocks_xml(
                args.seed, args.extent, args.rocks, ground=ground
            )
        finally:
            if os.path.exists(probe_path):
                os.remove(probe_path)

        # Add rocks at their measured terrain heights.
        scene = scene.replace(
            new_terrain, new_terrain + "\\n" + rocks
        )

        # Measure the terrain under all six wheels before setting spawn height.
        spawn_probe = os.path.join(HERE, f"_spawn_probe_{stem}.xml")
        with open(spawn_probe, "w") as f:
            f.write(scene)

        try:
            sm = mujoco.MjModel.from_xml_path(spawn_probe)
            sd = mujoco.MjData(sm)
            mujoco.mj_forward(sm, sd)

            wheel_positions = [
                (1.185, 1.0625), (0.0, 1.1845), (-1.075, 1.0625),
                (1.185, -1.0625), (0.0, -1.1845), (-1.075, -1.0625)
            ]

            ray_group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
            ray_top = args.relief + 10.0
            hits = []

            for wx, wy in wheel_positions:
                for dx in (-0.2, 0.0, 0.2):
                    for dy in (-0.16, 0.0, 0.16):
                        point = np.array([wx+dx, wy+dy, ray_top])
                        direction = np.array([0.0, 0.0, -1.0])
                        gid = np.zeros(1, dtype=np.int32)
                        dist = mujoco.mj_ray(
                            sm, sd, point, direction,
                            ray_group, 1, -1, gid
                        )
                        if dist >= 0:
                            hits.append(ray_top-dist)

            if not hits:
                raise SystemExit("Could not measure terrain under rover wheels")

            spawn = max(hits) + 0.15
            print(
                f"  wheel terrain: {min(hits):.2f} to {max(hits):.2f} m; "
                f"rover spawn z: {spawn:.2f} m"
            )
        finally:
            if os.path.exists(spawn_probe):
                os.remove(spawn_probe)

        scene = scene.replace(
            '<body name="chassis" pos="0 0 0"',
            f'<body name="chassis" pos="0 0 {spawn:.3f}"'
        )
        scene = scene.replace(
            'qpos="0 0 0 1 0 0 0',
            f'qpos="0 0 {spawn:.3f} 1 0 0 0'
        )

    open(os.path.join(HERE, args.out), "w").write(scene)
    if args.flat:
        print(f"wrote {args.out} (flat + rocks)")
    else:
        print(f"wrote {args.out} + assets/{terrain_name} "
              f"({args.res}x{args.res}, {args.relief} m relief)")


if __name__ == "__main__":
    main()
