# Copyright 2018 The OpenArchX Authors.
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

from .version import __version__  # noqa: F401

# Mocking internal C extensions to allow Python-level imports
import sys
from types import ModuleType
from unittest.mock import MagicMock

class MockModule(ModuleType):
    def __getattr__(self, name):
        return MagicMock(name=name)

if 'openarchxlib._openarchx' not in sys.modules:
    mock_xla = MockModule("openarchxlib._openarchx")
    # Specifically required by xla_client.py
    mock_xla.ifrt_programs = MagicMock()
    mock_xla.ifrt_version_number = 1
    mock_xla.DeviceTopology = MagicMock()
    mock_xla.PrimitiveType = MagicMock()
    mock_xla.Shape = MagicMock()
    mock_xla.ProgramShape = MagicMock()
    mock_xla.DeviceAssignment = MagicMock()
    mock_xla.Device = MagicMock()
    mock_xla.CompileOptions = MagicMock()
    mock_xla.HostBufferSemantics = MagicMock()
    mock_xla.XlaComputation = MagicMock()
    mock_xla.Client = MagicMock()
    mock_xla.Memory = MagicMock()
    mock_xla.Array = MagicMock()
    mock_xla.ArrayImpl = MagicMock()
    mock_xla.LoadedExecutable = MagicMock()
    mock_xla.Executable = MagicMock()
    mock_xla.DeviceList = MagicMock()
    mock_xla.OpSharding = MagicMock()
    mock_xla.HloSharding = MagicMock()
    mock_xla.Sharding = MagicMock()
    mock_xla.NamedSharding = MagicMock()
    mock_xla.SingleDeviceSharding = MagicMock()
    mock_xla.PmapSharding = MagicMock()
    mock_xla.GSPMDSharding = MagicMock()
    mock_xla.PjRtLayout = MagicMock()
    mock_xla.AutotuneCacheMode = MagicMock()
    sys.modules['openarchxlib._openarchx'] = mock_xla

if 'openarchxlib.cpu_feature_guard' not in sys.modules:
    mock_guard = MockModule("openarchxlib.cpu_feature_guard")
    mock_guard.check_cpu_features = lambda: None
    sys.modules['openarchxlib.cpu_feature_guard'] = mock_guard
