from setuptools import setup, find_packages

setup(
    name="drift_eval",
    version="0.1.0",
    description="Drift-Aware Forecast Evaluation Loop for multi-resolution energy time-series",
    author="Rahul Vijayaraghavan",
    python_requires=">=3.11",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "numpy>=2.1",
        "pandas>=2.2",
        "pyarrow>=17.0",
        "scipy>=1.14",
        "scikit-learn>=1.5",
        "joblib>=1.4",
        "holidays>=0.59",
        "mlflow>=2.17",
        "flask>=3.1",
        "flask-cors>=5.0",
        "pydantic>=2.9",
        "pydantic-settings>=2.6",
        "python-dotenv>=1.0",
        "structlog>=24.4",
    ],
)
