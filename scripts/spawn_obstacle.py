"""Demo scenario: place a stopped car (or a crossing pedestrian) ahead of the ego vehicle in CARLA.

    python scripts/spawn_obstacle.py --distance 35 --kind car
    python scripts/spawn_obstacle.py --distance 30 --kind walker

Run after `ros2 launch avp_ros avp.launch.py`; the ego (role_name=hero) should brake.
For background traffic use CARLA's PythonAPI/examples/generate_traffic.py.
"""
from __future__ import annotations

import argparse
import random
import time

import carla


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--distance", type=float, default=35.0)
    ap.add_argument("--kind", choices=["car", "walker"], default="car")
    ap.add_argument("--lifetime", type=float, default=60.0)
    a = ap.parse_args()

    client = carla.Client(a.host, a.port)
    client.set_timeout(10.0)
    world = client.get_world()
    hero = next(v for v in world.get_actors().filter("vehicle.*") if v.attributes.get("role_name") == "hero")
    wp = world.get_map().get_waypoint(hero.get_location()).next(a.distance)[0]
    bp_lib = world.get_blueprint_library()
    actors = []
    if a.kind == "car":
        tf = wp.transform
        tf.location.z += 0.5
        car = world.spawn_actor(random.choice(bp_lib.filter("vehicle.audi.*")), tf)
        car.apply_control(carla.VehicleControl(hand_brake=True))
        actors.append(car)
    else:
        right = wp.transform.get_right_vector()
        start = wp.transform.location + carla.Location(x=right.x * 4, y=right.y * 4, z=1.0)
        walker = world.spawn_actor(random.choice(bp_lib.filter("walker.pedestrian.*")), carla.Transform(start))
        walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(-right.x, -right.y, 0), speed=1.4))
        actors.append(walker)
    print(f"spawned {a.kind} {a.distance:.0f} m ahead of hero; removing in {a.lifetime:.0f} s")
    try:
        time.sleep(a.lifetime)
    finally:
        for act in actors:
            act.destroy()


if __name__ == "__main__":
    main()
