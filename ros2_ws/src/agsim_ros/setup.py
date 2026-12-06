from glob import glob

from setuptools import setup

package_name = "agsim_ros"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="AgSim ROS team",
    maintainer_email="ros@agsim.local",
    description="AgSim ROS 2 nodes",
    license="Apache-2.0",
    entry_points={"console_scripts": [
        "sim_node = agsim_ros.sim_node:main",
        "brain_node = agsim_ros.brain_node:main",
    ]},
)
