from glob import glob

from setuptools import setup

package_name = "avp_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "carla_camera = avp_ros.carla_camera_node:main",
            "perception = avp_ros.perception_node:main",
            "control = avp_ros.control_node:main",
        ],
    },
)
