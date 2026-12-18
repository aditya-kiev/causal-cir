from pathlib import Path
from setuptools import setup

requirements = [line.strip() for line in Path(__file__).with_name("requirements.txt").read_text(
    encoding="utf-8-sig").splitlines() if line.strip() and not line.startswith("#")]
setup(name="causal-cir", version="0.1.0", python_requires=">=3.10",
      packages=["baselines", "data", "diagnostics", "losses", "models", "experiments"],
      install_requires=requirements,
      extras_require={"waterbirds": ["wilds>=2,<3"], "dev": ["pytest>=7,<10", "pyflakes>=3,<5"]})

