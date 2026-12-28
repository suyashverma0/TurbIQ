from setuptools import find_packages, setup

setup(
    name="nasa-predictive-maintenance",
    version="0.1.0",
    author="ML Engineering Team",
    description="End-to-end NASA C-MAPSS Turbofan Engine Remaining Useful Life (RUL) prediction system",
    packages=find_packages(where="."),
    python_requires=">=3.10",
)
