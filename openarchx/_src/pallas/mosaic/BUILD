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

# Package for Mosaic-specific Pallas extensions

load("@rules_python//python:defs.bzl", "py_library")
load("//openarchxlib:openarchx.bzl", "py_deps", "pytype_strict_library")

package(
    default_applicable_licenses = [],
    default_visibility = [
        "//openarchx:internal",
    ],
)

py_library(
    name = "core",
    srcs = [
        "__init__.py",
        "core.py",
    ],
    deps = [
        "//openarchx",
        "//openarchx/_src/pallas",
        "//openarchx/extend:backend",
    ],
)

py_library(
    name = "error_handling",
    srcs = ["error_handling.py"],
    deps = [
        "//openarchx/_src:compiler",
        "//openarchx/_src:traceback_util",
        "//openarchx/_src/lib",
    ],
)

py_library(
    name = "primitives",
    srcs = ["primitives.py"],
    deps = [
        ":core",
        "//openarchx",
        "//openarchx/_src:core",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:mlir",
        "//openarchx/_src:pretty_printer",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:typing",
        "//openarchx/_src:util",
        "//openarchx/_src/pallas",
    ],
)

py_library(
    name = "pallas_call_registration",
    srcs = ["pallas_call_registration.py"],
    deps = [
        ":core",
        ":lowering",
        ":sc_lowering",
        "//openarchx",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:frozen_dict",
        "//openarchx/_src:lax",
        "//openarchx/_src:mlir",
        "//openarchx/_src:sharding_impls",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:tpu_custom_call",
        "//openarchx/_src/lib",
        "//openarchx/_src/pallas",
        "//openarchx/experimental:mosaic",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "lowering",
    srcs = ["lowering.py"],
    deps = [
        ":core",
        ":error_handling",
        ":primitives",
        ":random",
        "//openarchx",
        "//openarchx/_src:ad_util",
        "//openarchx/_src:api",
        "//openarchx/_src:checkify",
        "//openarchx/_src:cloud_tpu_init",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:custom_derivatives",
        "//openarchx/_src:debugging",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:export",
        "//openarchx/_src:lax",
        "//openarchx/_src:literals",
        "//openarchx/_src:mesh",
        "//openarchx/_src:mlir",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:random",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:traceback_util",
        "//openarchx/_src:typing",
        "//openarchx/_src:util",
        "//openarchx/_src:xla_bridge",
        "//openarchx/_src/lib",
        "//openarchx/_src/pallas",
        "//openarchx/experimental:mosaic",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "sc_lowering",
    srcs = [
        "sc_lowering.py",
    ],
    visibility = ["//openarchx/experimental:pallas_sc_users"],
    deps = [
        ":core",
        ":lowering",
        ":primitives",
        ":sc_core",
        "//openarchx/_src:api_util",
        "//openarchx/_src:core",
        "//openarchx/_src:debugging",
        "//openarchx/_src:lax",
        "//openarchx/_src:mesh",
        "//openarchx/_src:mlir",
        "//openarchx/_src:numpy",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
        "//openarchx/_src/pallas",
        "//openarchx/experimental:mosaic",
    ],
)

pytype_strict_library(
    name = "sc_core",
    srcs = [
        "sc_core.py",
    ],
    visibility = ["//openarchx/experimental:pallas_sc_users"],
    deps = [
        ":core",
        ":tpu_info",
        "//openarchx",
        "//openarchx/_src:core",
        "//openarchx/_src:lax",
        "//openarchx/_src:tree_util",
        "//openarchx/_src/pallas",
    ],
)

pytype_strict_library(
    name = "sc_primitives",
    srcs = [
        "sc_primitives.py",
    ],
    deps = [
        ":core",
        ":lowering",
        ":sc_core",
        ":sc_lowering",
        "//openarchx",
        "//openarchx/_src:core",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:effects",
        "//openarchx/_src:lax",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src/lib",
        "//openarchx/_src/pallas",
        "//openarchx/experimental:mosaic",
    ],
)

py_library(
    name = "pipeline",
    srcs = ["pipeline.py"],
    deps = [
        ":core",
        ":primitives",
        ":tpu_info",
        "//openarchx",
        "//openarchx/_src:api_util",
        "//openarchx/_src:util",
        "//openarchx/_src/pallas",
        "//openarchx/experimental:pallas",
        "//openarchx/extend:backend",
    ] + py_deps("numpy"),
)

py_library(
    name = "random",
    srcs = ["random.py"],
    deps = [
        ":primitives",
        "//openarchx",
        "//openarchx/_src:blocked_sampler",
        "//openarchx/_src:typing",
    ] + py_deps("numpy"),
)

py_library(
    name = "helpers",
    srcs = ["helpers.py"],
    deps = [
        ":core",
        ":primitives",
        "//openarchx",
        "//openarchx/_src/pallas",
    ],
)

pytype_strict_library(
    name = "tpu_info",
    srcs = ["tpu_info.py"],
    deps = [
        ":core",
        "//openarchx",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:util",
    ],
)
