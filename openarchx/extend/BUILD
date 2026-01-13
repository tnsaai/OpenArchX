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

load(
    "//openarchxlib:openarchx.bzl",
    "py_library_providing_imports_info",
    "pytype_strict_library",
)

package(
    default_applicable_licenses = [],
    default_visibility = ["//openarchx:jax_extend_users"],
)

pytype_strict_library(
    name = "extend",
    srcs = ["__init__.py"],
    deps = [
        ":backend",
        ":core",
        ":linear_util",
        ":random",
        ":sharding",
        ":source_info_util",
        "//openarchx/extend/mlir",
    ],
)

py_library_providing_imports_info(
    name = "core",
    srcs = glob(["core/**/*.py"]),
    lib_rule = pytype_strict_library,
    deps = [
        "//openarchx",
        "//openarchx/_src:abstract_arrays",
        "//openarchx/_src:ad",
        "//openarchx/_src:ad_util",
        "//openarchx/_src:api",
        "//openarchx/_src:core",
        "//openarchx/_src:custom_derivatives",
        "//openarchx/_src:lax",
        "//openarchx/_src:random",
    ],
)

pytype_strict_library(
    name = "linear_util",
    srcs = ["linear_util.py"],
    deps = ["//openarchx/_src:core"],
)

pytype_strict_library(
    name = "backend",
    srcs = ["backend.py"],
    deps = [
        "//openarchx/_src:api",
        "//openarchx/_src:compiler",
        "//openarchx/_src:util",
        "//openarchx/_src:xla_bridge",
        "//openarchx/_src/lib",
    ],
)

pytype_strict_library(
    name = "random",
    srcs = ["random.py"],
    deps = [
        "//openarchx",
        "//openarchx/_src:extend_src",
        "//openarchx/_src:random",
    ],
)

pytype_strict_library(
    name = "sharding",
    srcs = ["sharding.py"],
    deps = [
        "//openarchx/_src:sharding_impls",
        "//openarchx/_src/lib",
    ],
)

pytype_strict_library(
    name = "source_info_util",
    srcs = ["source_info_util.py"],
    deps = ["//openarchx/_src:source_info_util"],
)

pytype_strict_library(
    name = "ifrt_programs",
    srcs = ["ifrt_programs.py"],
    deps = ["//openarchx/_src/lib"],
)
