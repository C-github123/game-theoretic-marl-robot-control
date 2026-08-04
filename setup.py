from setuptools import find_namespace_packages, setup


setup(
    name="game-theoretic-marl-robot-control",
    version="0.1.0",
    description="Role-specific MAPPO for game-theoretic reward allocation on Unitree Go2",
    license="BSD-3-Clause",
    python_requires=">=3.8,<3.11",
    packages=find_namespace_packages(include=["legged_gym*", "rsl_rl_marl*"]),
    include_package_data=True,
    package_data={"legged_gym": ["LICENSE"]},
    install_requires=[
        "matplotlib>=3.5,<4",
        "numpy>=1.21,<2",
        "scipy>=1.8,<2",
        "tensorboard>=2.10,<3",
        "PyYAML>=6,<7",
    ],
)
