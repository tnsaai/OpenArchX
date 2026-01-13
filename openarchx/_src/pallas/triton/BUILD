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

# Package for Triton-specific Pallas extensions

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

pytype_strict_library(
    name = "core",
    srcs = [
        "__init__.py",
        "core.py",
    ],
    deps = ["//openarchx/_src/pallas"],
)

pytype_strict_library(
    name = "primitives",
    srcs = ["primitives.py"],
    deps = [
        ":lowering",
        "//openarchx",
        "//openarchx/_src:ad_util",
        "//openarchx/_src:api_util",
        "//openarchx/_src:core",
        "//openarchx/_src:lax",
        "//openarchx/_src:mlir",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
        "//openarchx/_src/pallas",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "lowering",
    srcs = ["lowering.py"],
    deps = [
        "//openarchx",
        "//openarchx/_src:ad_util",
        "//openarchx/_src:api",
        "//openarchx/_src:api_util",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:custom_derivatives",
        "//openarchx/_src:debugging",
        "//openarchx/_src:lax",
        "//openarchx/_src:literals",
        "//openarchx/_src:mlir",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:state_types",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
        "//openarchx/_src/pallas",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "pallas_call_registration",
    srcs = ["pallas_call_registration.py"],
    deps = [
        ":core",
        ":lowering",
        "//openarchx",
        "//openarchx/_src:core",
        "//openarchx/_src:frozen_dict",
        "//openarchx/_src:mlir",
        "//openarchx/_src/lib",
        "//openarchx/_src/pallas",
    ],
)
