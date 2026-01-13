# Copyright 2024 The OPENARCHX Authors.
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
load(
    "//openarchxlib:openarchx.bzl",
    "py_deps",
    "pytype_strict_library",
)

package(
    default_applicable_licenses = [],
    default_visibility = [
        "//openarchx:internal",
    ],
)

py_library(
    name = "mosaic_gpu",
    srcs = ["__init__.py"],
    deps = [
        ":core",
        ":pallas_call_registration",
        ":primitives",
    ],
)

pytype_strict_library(
    name = "pallas_call_registration",
    srcs = ["pallas_call_registration.py"],
    deps = [
        ":core",
        ":lowering",
        "//openarchx",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:frozen_dict",
        "//openarchx/_src:mlir",
        "//openarchx/_src:sharding_impls",
        "//openarchx/_src/pallas",
        "//openarchx/experimental:mosaic_gpu",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "lowering",
    srcs = ["lowering.py"],
    deps = [
        ":core",
        "//openarchx",
        "//openarchx/_src:api",
        "//openarchx/_src:checkify",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:debugging",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:lax",
        "//openarchx/_src:literals",
        "//openarchx/_src:mesh",
        "//openarchx/_src:mlir",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:state_types",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
        "//openarchx/_src/pallas",
        "//openarchx/experimental:mosaic_gpu",
        "//openarchx/experimental:pallas",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "core",
    srcs = ["core.py"],
    tags = [
        # Avoid circular dependency.
        "ignore_for_dep=third_party.py.openarchx._src.pallas.mosaic_gpu.primitives.wgmma_accumulator_deref",
    ],
    deps = [
        "//openarchx",
        "//openarchx/_src:core",
        "//openarchx/_src:custom_batching",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:effects",
        "//openarchx/_src:frozen_dict",
        "//openarchx/_src:lax",
        "//openarchx/_src:pretty_printer",
        "//openarchx/_src:state_types",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
        "//openarchx/_src/pallas",
        "//openarchx/experimental:mosaic_gpu",
        "//openarchxlib/mlir:ir",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "primitives",
    srcs = ["primitives.py"],
    deps = [
        ":core",
        ":lowering",
        "//openarchx",
        "//openarchx/_src:core",
        "//openarchx/_src:debugging",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:lax",
        "//openarchx/_src:literals",
        "//openarchx/_src:pretty_printer",
        "//openarchx/_src:state_types",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
        "//openarchx/_src/pallas",
        "//openarchx/experimental:mosaic_gpu",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "pipeline",
    srcs = ["pipeline.py"],
    deps = [
        ":core",
        ":primitives",
        "//openarchx",
        "//openarchx/_src:core",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:state_types",
        "//openarchx/_src:util",
        "//openarchx/_src/pallas",
        "//openarchx/experimental:mosaic_gpu",
        "//openarchx/experimental:pallas",
    ],
)

pytype_strict_library(
    name = "helpers",
    srcs = ["helpers.py"],
    deps = [
        ":core",
        ":primitives",
        "//openarchx",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
        "//openarchx/_src/pallas",
        "//openarchx/experimental:mosaic_gpu",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "torch",
    srcs = ["torch.py"],
    deps = [
        "//openarchx",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
        "//openarchx/experimental:mosaic_gpu",
    ] + py_deps("numpy"),
)
