# Copyright 2018 The OPENARCHX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
import os

from setuptools import setup, find_packages

project_name = 'openarchx'

_current_openarchxlib_version = '0.8.2'
# The following should be updated after each new openarchxlib release.
_latest_openarchxlib_version_on_pypi = '0.8.2'

_libtpu_version = '0.0.32.*'

def load_version_module(pkg_path):
  spec = importlib.util.spec_from_file_location(
    'version', os.path.join(pkg_path, 'version.py'))
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module

_version_module = load_version_module(project_name)
__version__ = _version_module._get_version_for_build()
_openarchx_version = _version_module._version  # OPENARCHX version, with no .dev suffix.
_cmdclass = _version_module._get_cmdclass(project_name)
_minimum_openarchxlib_version = _version_module._minimum_openarchxlib_version

# If this is a pre-release ("rc" wheels), append "rc0" to
# _minimum_openarchxlib_version and _current_openarchxlib_version so that we are able to
# install the rc wheels.
if _version_module._is_prerelease():
  _minimum_openarchxlib_version += "rc0"
  _current_openarchxlib_version += "rc0"

with open('README.md', encoding='utf-8') as f:
  _long_description = f.read()

setup(
    name=project_name,
    version=__version__,
    cmdclass=_cmdclass,
    description='Differentiate, compile, and transform Numpy code.',
    long_description=_long_description,
    long_description_content_type='text/markdown',
    author='OPENARCHX team',
    author_email='openarchx-dev@google.com',
    packages=find_packages(exclude=["examples"]),
    package_data={'openarchx': ['py.typed', "*.pyi", "**/*.pyi"]},
    python_requires='>=3.11',
    install_requires=[
        f'openarchxlib >={_minimum_openarchxlib_version}, <={_openarchx_version}',
        'ml_dtypes>=0.5.0',
        'numpy>=2.0',
        'opt_einsum',
        'scipy>=1.13',
    ],
    extras_require={
        # Minimum openarchxlib version; used in testing.
        'minimum-openarchxlib': [f'openarchxlib=={_minimum_openarchxlib_version}'],

        # A CPU-only openarchx doesn't require any extras, but we keep this extra
        # around for compatibility.
        'cpu': [],

        # Used only for CI builds that install OPENARCHX from github HEAD.
        'ci': [f'openarchxlib=={_latest_openarchxlib_version_on_pypi}'],

        # Cloud TPU VM openarchxlib can be installed via:
        # $ pip install "openarchx[tpu]"
        'tpu': [
          f'openarchxlib>={_current_openarchxlib_version},<={_openarchx_version}',
          f'libtpu=={_libtpu_version}',
          'requests',  # necessary for openarchx.distributed.initialize
        ],

        'cuda': [
          f"openarchxlib>={_current_openarchxlib_version},<={_openarchx_version}",
          f"openarchx-cuda12-plugin[with-cuda]>={_current_openarchxlib_version},<={_openarchx_version}",
        ],

        'cuda12': [
          f"openarchxlib>={_current_openarchxlib_version},<={_openarchx_version}",
          f"openarchx-cuda12-plugin[with-cuda]>={_current_openarchxlib_version},<={_openarchx_version}",
        ],

        'cuda13': [
          f"openarchxlib>={_current_openarchxlib_version},<={_openarchx_version}",
          f"openarchx-cuda13-plugin[with-cuda]>={_current_openarchxlib_version},<={_openarchx_version}",
        ],

        # Target that does not depend on the CUDA pip wheels, for those who want
        # to use a preinstalled CUDA.
        'cuda12-local': [
          f"openarchxlib>={_current_openarchxlib_version},<={_openarchx_version}",
          f"openarchx-cuda12-plugin>={_current_openarchxlib_version},<={_openarchx_version}",
        ],

        'cuda13-local': [
          f"openarchxlib>={_current_openarchxlib_version},<={_openarchx_version}",
          f"openarchx-cuda13-plugin>={_current_openarchxlib_version},<={_openarchx_version}",
        ],

        # ROCm support for ROCm 7.0 and above.
        'rocm': [
          f"openarchxlib>={_current_openarchxlib_version},<={_openarchx_version}",
          f"openarchx-rocm7-plugin>={_current_openarchxlib_version},<={_openarchx_version}",
        ],

        # For automatic bootstrapping distributed jobs in Kubernetes
        'k8s': [
          'kubernetes',
        ],

        # For including XProf server
        'xprof': [
          'xprof',
        ],
    },
    url='https://github.com/openarchx-ml/openarchx',
    license='Apache-2.0',
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: Free Threading :: 3 - Stable",
    ],
    zip_safe=False,
)
