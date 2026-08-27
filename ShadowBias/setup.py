from setuptools import find_packages, setup

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="shadowbias",
    version="0.2.0",
    description=(
        "Quantum-inspired gender bias measurement for language models, "
        "at three levels of semantic abstraction"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=("tests", "experiments")),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.38.0",
        "huggingface_hub>=0.21.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "pandas>=2.0.0",
    ],
    extras_require={
        # Exact optimal transport via POT's network simplex. Without it the
        # package falls back to an equivalent scipy linear program.
        "ot": ["POT>=0.9.0"],
        "test": ["pytest>=7.0.0"],
        "all": ["POT>=0.9.0", "pytest>=7.0.0"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
