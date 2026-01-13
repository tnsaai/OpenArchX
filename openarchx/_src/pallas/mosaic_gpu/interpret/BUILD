# Copyright 2026 The OPENARCHX Authors.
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

# Package for Pallas GPU Interpret Mode

load("@rules_python//python:defs.bzl", "py_library")
load("//openarchxlib:openarchx.bzl", "pytype_strict_library")

package(
    default_applicable_licenses = [],
    default_visibility = [
        "//openarchx:internal",
    ],
)

py_library(
    name = "interpret_pallas_call",
    srcs = [
        "__init__.py",
        "interpret_pallas_call.py",
    ],
    deps = [
        ":gpu_callbacks",
        ":jaxpr_interpret",
        "//openarchx",
        "//openarchx/_src:callback",
        "//openarchx/_src:core",
        "//openarchx/_src:effects",
        "//openarchx/_src:lax",
        "//openarchx/_src:typing",
        "//openarchx/_src:util",
        "//openarchx/_src/pallas",
        "//openarchx/_src/pallas/mosaic/interpret:thread_map",
        "//openarchx/_src/pallas/mosaic/interpret:utils",
        "//openarchx/_src/pallas/mosaic_gpu:core",
        "//openarchx/experimental:pallas_mosaic_gpu",
    ],
)

pytype_strict_library(
    name = "gpu_callbacks",
    srcs = ["gpu_callbacks.py"],
    deps = [
        "//openarchx",
        "//openarchx/_src:callback",
        "//openarchx/_src:lax",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src/pallas/mosaic/interpret:race_detection_state",
        "//openarchx/_src/pallas/mosaic/interpret:shared_memory",
        "//openarchx/_src/pallas/mosaic/interpret:utils",
        "//openarchx/_src/pallas/mosaic/interpret:vector_clock",
        "//openarchx/_src/pallas/mosaic_gpu:core",
        "//third_party/py/numpy",
    ],
)

pytype_strict_library(
    name = "jaxpr_interpret",
    srcs = ["jaxpr_interpret.py"],
    deps = [
        ":gpu_callbacks",
        "//openarchx",
        "//openarchx/_src:callback",
        "//openarchx/_src:core",
        "//openarchx/_src:lax",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:util",
        "//openarchx/_src/pallas",
        "//openarchx/_src/pallas/mosaic/interpret:utils",
        "//openarchx/_src/pallas/mosaic_gpu:core",
        "//openarchx/experimental:pallas_mosaic_gpu",
    ],
)
