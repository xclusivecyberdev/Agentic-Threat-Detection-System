from setuptools import setup, find_packages

setup(
    name="agentic-threat-detection",
    version="0.1.0",
    author="Awodola Olusola Ebenezer",
    author_email="oluebenawodola@gmail.com",
    description="Autonomous cyber defense via deep learning and agentic AI",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/xclusivecyberdev/agentic-threat-detection",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=open("requirements.txt").read().splitlines(),
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Security",
    ],
)
