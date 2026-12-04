from glob import glob
from setuptools import setup

package_name = "unified_map_ros2"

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
    maintainer="labros",
    maintainer_email="labros@todo.todo",
    description="Peta semantik v2 Subsistem 1 lewat ROS 2",
    license="[isi]",
    entry_points={"console_scripts": ["peta_node = unified_map_ros2.peta_node:main"]},
)
