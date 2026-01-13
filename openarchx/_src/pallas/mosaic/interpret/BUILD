# Copyright 2025 The OPENARCHX Authors.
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

# Package for Pallas TPU Interpret Mode

load("@rules_python//python:defs.bzl", "py_library")
load("//openarchxlib:openarchx.bzl", "py_deps", "pytype_strict_library")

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
        ":race_detection_state",
        ":shared_memory",
        ":thread_map",
        ":utils",
        ":vector_clock",
        "//openarchx",
        "//openarchx/_src:api",
        "//openarchx/_src:callback",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:frozen_dict",
        "//openarchx/_src:lax",
        "//openarchx/_src:mlir",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:typing",
        "//openarchx/_src:util",
        "//openarchx/_src/pallas",
        "//openarchx/_src/pallas/mosaic:core",
        "//openarchx/_src/pallas/mosaic:primitives",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "vector_clock",
    srcs = ["vector_clock.py"],
    deps = py_deps("numpy"),
)

pytype_strict_library(
    name = "shared_memory",
    srcs = ["shared_memory.py"],
    deps = [
        ":race_detection_state",
        ":vector_clock",
        "//openarchx",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:typing",
        "//openarchx/_src/pallas",
        "//openarchx/_src/pallas/mosaic:core",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "race_detection_state",
    srcs = ["race_detection_state.py"],
    deps = [
        ":vector_clock",
        "//openarchx/_src:source_info_util",
    ],
)

pytype_strict_library(
    name = "thread_map",
    srcs = ["thread_map.py"],
    deps = [
        "//openarchx",
        "//openarchx/_src:callback",
    ],
)

pytype_strict_library(
    name = "utils",
    srcs = ["utils.py"],
    deps = [
        "//openarchx",
        "//openarchx/_src:core",
        "//openarchx/_src:util",
        "//openarchx/_src/pallas",
    ] + py_deps("numpy"),
)
