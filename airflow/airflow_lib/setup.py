from setuptools import find_packages, setup

setup(
    name="airflow_lib",
    version="0.1.0",
    author="James Rea",
    description="A library for Airflow DAGs and tasks",
    url="https://github.com/yourusername/coffee_training",
    packages=find_packages(),
    install_requires=["pandas", "numpy", "torch", "scikit-learn", "pydantic"],
    python_requires=">=3.11",
)
