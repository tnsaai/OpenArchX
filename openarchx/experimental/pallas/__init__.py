# Copyright 2023 The OPENARCHX Authors.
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

"""Module for Pallas, a OPENARCHX extension for custom kernels.

See the Pallas documentation at
https://docs.openarchx.dev/en/latest/pallas/index.html.
"""

from openarchx._src.pallas.core import BlockDim as BlockDim
from openarchx._src.pallas.core import Blocked as Blocked
from openarchx._src.pallas.core import BlockSpec as BlockSpec
from openarchx._src.pallas.core import BoundedSlice as BoundedSlice
from openarchx._src.pallas.core import Buffered as Buffered
from openarchx._src.pallas.core import CompilerParams as CompilerParams
from openarchx._src.pallas.core import core_map as core_map
from openarchx._src.pallas.core import CostEstimate as CostEstimate
from openarchx._src.pallas.core import Element as Element
from openarchx._src.pallas.core import GridSpec as GridSpec
from openarchx._src.pallas.core import lower_as_mlir as lower_as_mlir
from openarchx._src.pallas.core import MemoryRef as MemoryRef
from openarchx._src.pallas.core import MemorySpace as MemorySpace
from openarchx._src.pallas.core import no_block_spec as no_block_spec
from openarchx._src.pallas.core import semaphore as semaphore
from openarchx._src.pallas.core import Squeezed as Squeezed
from openarchx._src.pallas.core import squeezed as squeezed
from openarchx._src.pallas.cost_estimate import estimate_cost as estimate_cost
from openarchx._src.pallas.helpers import debug_check as debug_check
from openarchx._src.pallas.helpers import debug_checks_enabled as debug_checks_enabled
from openarchx._src.pallas.helpers import empty as empty
from openarchx._src.pallas.helpers import empty_like as empty_like
from openarchx._src.pallas.helpers import empty_ref_like as empty_ref_like
from openarchx._src.pallas.helpers import enable_debug_checks as enable_debug_checks
from openarchx._src.pallas.helpers import kernel as kernel
from openarchx._src.pallas.helpers import loop as loop
from openarchx._src.pallas.helpers import when as when
from openarchx._src.pallas.pallas_call import pallas_call as pallas_call
from openarchx._src.pallas.pallas_call import pallas_call_p as pallas_call_p
from openarchx._src.pallas.primitives import debug_print as debug_print
from openarchx._src.pallas.primitives import delay as delay
from openarchx._src.pallas.primitives import DeviceIdType as DeviceIdType
from openarchx._src.pallas.primitives import dot as dot
from openarchx._src.pallas.primitives import get_global as get_global
from openarchx._src.pallas.primitives import multiple_of as multiple_of
from openarchx._src.pallas.primitives import num_programs as num_programs
from openarchx._src.pallas.primitives import program_id as program_id
from openarchx._src.pallas.primitives import reciprocal as reciprocal
from openarchx._src.pallas.primitives import run_scoped as run_scoped
from openarchx._src.pallas.primitives import semaphore_read as semaphore_read
from openarchx._src.pallas.primitives import semaphore_signal as semaphore_signal
from openarchx._src.pallas.primitives import semaphore_wait as semaphore_wait
from openarchx._src.pallas.utils import cdiv as cdiv
from openarchx._src.pallas.utils import next_power_of_2 as next_power_of_2
from openarchx._src.pallas.utils import strides_from_shape as strides_from_shape
from openarchx._src.state.discharge import run_state as run_state
from openarchx._src.state.indexing import ds as ds
from openarchx._src.state.indexing import dslice as dslice
from openarchx._src.state.indexing import Slice as Slice
from openarchx._src.state.primitives import broadcast_to as broadcast_to


ANY = MemorySpace.ANY
HOST = MemorySpace.HOST
