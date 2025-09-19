from setuptools import setup, find_packages
import os
import glob

# Get all data files
data_files = []
if os.path.exists('data'):
    json_files = glob.glob('data/*.json')
    data_files.append(('data', json_files))
    
    # Include arc-dataset-collection if it exists
    if os.path.exists('data/arc-dataset-collection'):
        for root, dirs, files in os.walk('data/arc-dataset-collection'):
            if files:
                rel_root = os.path.relpath(root, '.')
                data_files.append((rel_root, [os.path.join(root, f) for f in files]))

setup(
    name="re_arc",
    version="0.1.0",
    description="Reverse-Engineering the Abstraction and Reasoning Corpus 2",
    packages=find_packages(),
    data_files=data_files,
    include_package_data=True,
    install_requires=[
        "numpy==2.2.4",
        "matplotlib==3.10.3",
    ],
    python_requires=">=3.7",
)