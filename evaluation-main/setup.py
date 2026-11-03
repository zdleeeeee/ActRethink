from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent


def read_requirements():
    requirements = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        requirements.append(line)
    return requirements


setup(
    name="gameagent-evaluation",
    version="0.1.0",
    packages=find_packages(
        include=("env", "env.*", "eval", "eval.*")
    ),
    install_requires=read_requirements(),
)
