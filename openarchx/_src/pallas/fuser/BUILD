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
    name = "fuser",
    srcs = [
        "__init__.py",
    ],
    deps = [
        ":block_spec",
        ":custom_evaluate",
        ":custom_fusion",
        ":fusible",
        ":fusion",
        ":jaxpr_fusion",
    ],
)

pytype_strict_library(
    name = "block_spec",
    srcs = [
        "block_spec.py",
    ],
    deps = [
        ":fuser_utils",
        "//openarchx",
        "//openarchx/_src:ad_util",
        "//openarchx/_src:api",
        "//openarchx/_src:api_util",
        "//openarchx/_src:core",
        "//openarchx/_src:custom_derivatives",
        "//openarchx/_src:hijax",
        "//openarchx/_src:lax",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:random",
        "//openarchx/_src:traceback_util",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:typing",
        "//openarchx/_src:util",
        "//openarchx/_src/pallas",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "custom_fusion",
    srcs = [
        "custom_fusion_lib.py",
    ],
    deps = [
        ":block_spec",
        "//openarchx/_src:api_util",
        "//openarchx/_src:core",
        "//openarchx/_src:custom_api_util",
        "//openarchx/_src:lax",
        "//openarchx/_src:mlir",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:traceback_util",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
        "//openarchx/_src/pallas",
        "//openarchx/_src/pallas/mosaic:lowering",
    ],
)

pytype_strict_library(
    name = "fusible",
    srcs = [
        "fusible.py",
    ],
    deps = [
        ":fusion",
        "//openarchx",
        "//openarchx/_src:api_util",
        "//openarchx/_src:batching",
        "//openarchx/_src:core",
        "//openarchx/_src:mlir",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:traceback_util",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
    ],
)

pytype_strict_library(
    name = "fusion",
    srcs = [
        "fusion.py",
    ],
    deps = [
        "//openarchx",
        "//openarchx/_src:util",
    ],
)

pytype_strict_library(
    name = "jaxpr_fusion",
    srcs = [
        "jaxpr_fusion.py",
    ],
    deps = [
        ":fusible",
        ":fusible_dtype",
        ":fusion",
        "//openarchx",
        "//openarchx/_src:api_util",
        "//openarchx/_src:core",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:traceback_util",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
    ],
)

pytype_strict_library(
    name = "fusible_dtype",
    srcs = [
        "fusible_dtype.py",
    ],
    deps = [
        ":block_spec",
        ":fusible",
        "//openarchx",
        "//openarchx/_src:api_util",
        "//openarchx/_src:core",
        "//openarchx/_src:custom_derivatives",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:lax",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
        "//openarchx/_src/pallas",
    ],
)

pytype_strict_library(
    name = "custom_evaluate",
    srcs = ["custom_evaluate.py"],
    deps = [
        ":fuser_utils",
        "//openarchx",
        "//openarchx/_src:core",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
    ],
)

pytype_strict_library(
    name = "fuser_utils",
    srcs = ["fuser_utils.py"],
    deps = [
        "//openarchx/_src:api_util",
        "//openarchx/_src:core",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:tree_util",
    ],
)
