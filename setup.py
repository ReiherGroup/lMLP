#!/usr/bin/python3

'''
Setup of lmlp Module
'''

import sys
from os import path
from setuptools import setup, find_packages


# check Python version
min_version = (3, 8)
if sys.version_info < min_version:
    error = '''
lmlp does not support Python {0}.{1}.
Python {2}.{3} and above is required.
Check your Python version like so:

python3 --version

This may be due to an out-of-date pip.
Make sure you have pip >= 9.0.1.
Upgrade pip like so:

pip install --upgrade pip
'''.format(*(sys.version_info[:2] + min_version))
    sys.exit(error)

# read README.rst
here = path.abspath(path.dirname(__file__))
with open(path.join(here, 'README.rst'), encoding='utf-8') as readme_file:
    readme = readme_file.read()

# read requirements.txt ignoring any commented-out lines
with open(path.join(here, 'requirements.txt'), encoding='utf-8') as requirements_file:
    requirements = [line for line in requirements_file.read().splitlines() if not line.startswith('#')]

# read version
with open('lmlp/_version_.py', encoding='utf-8') as f:
    exec(f.read())

# define setup
setup(
    name = 'lmlp',
    version = __version__,
    description = 'Lifelong Machine Learning Potentials (lMLP)',
    long_description = readme,
    author = 'Marco Eckhoff, Markus Reiher',
    author_email = 'lifelong_ml@phys.chem.ethz.ch',
    url = 'https://github.com/ReiherGroup/lMLP',
    python_requires = '>={}'.format('.'.join(str(n) for n in min_version)),
    packages = find_packages(include=['lmlp']),
    include_package_data = True,
    package_data = {'examples': ['input_lmlp.py', 'descriptor/*', 'episodic_memory/*', 'supplemental_potential/*'],
                    'tests': ['resources/*'], 'tools':['*.py']},
    install_requires = requirements,
    license = 'BSD 3-Clause',
    classifiers = [
        'Programming Language :: Python',
        'Development Status :: 5 - Production/Stable',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: BSD License',
        'Natural Language :: English']
)
