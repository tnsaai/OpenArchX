# Copyright 2026 The OpenArchX Authors.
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

"""GPU utilities for OpenArchX."""

from openarchx._src.gpu import memory_pool as memory_pool

# Easy access to optimization functions
from openarchx._src.gpu.memory_pool import (
    optimize_for_gpu as optimize,
    managed_memory as managed_memory,
    set_memory_preallocation as set_preallocation
)
from openarchx._src.gpu.optimizations import (
    PrecisionContext as PrecisionContext,
    mixed_precision_matmul as mixed_matmul,
    fuse_ops as fuse
)
