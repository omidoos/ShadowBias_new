from setuptools import setup, find_packages

setup(
    name="shadowbias",
    version="0.1.0",
    description="Quantum-inspired gender bias measurement for language models",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.38.0",
        "huggingface_hub>=0.21.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "pandas>=2.0.0",
    ],
)
