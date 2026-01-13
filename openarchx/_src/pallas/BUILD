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

load("@rules_python//python:defs.bzl", "py_library")
load(
    "//openarchxlib:openarchx.bzl",
    "py_deps",
)

package(
    default_applicable_licenses = [],
    default_visibility = [
        "//openarchx:internal",
    ],
)

py_library(
    name = "pallas",
    srcs = [
        "__init__.py",
        "core.py",
        "cost_estimate.py",
        "helpers.py",
        "hlo_interpreter.py",
        "pallas_call.py",
        "primitives.py",
        "utils.py",
    ],
    deps = [
        "//openarchx/_src:ad",
        "//openarchx/_src:ad_util",
        "//openarchx/_src:api",
        "//openarchx/_src:api_util",
        "//openarchx/_src:basearray",
        "//openarchx/_src:batching",
        "//openarchx/_src:checkify",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:custom_derivatives",
        "//openarchx/_src:debugging",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:effects",
        "//openarchx/_src:export",
        "//openarchx/_src:frozen_dict",
        "//openarchx/_src:hijax",
        "//openarchx/_src:lax",
        "//openarchx/_src:mlir",
        "//openarchx/_src:numpy",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:pretty_printer",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:typing",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
    ] + py_deps("numpy"),
)

py_library(
    name = "pallas_test_util",
    srcs = [
        "pallas_test_util.py",
    ],
    deps = [
        ":pallas",
        "//openarchx/_src:test_util",
    ],
)
