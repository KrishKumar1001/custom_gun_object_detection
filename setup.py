from setuptools import setup,find_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="Guns_Object_Detection",
    version="0.1",
    author="Krish",
    packages=find_packages(),
    install_requires = requirements,
)