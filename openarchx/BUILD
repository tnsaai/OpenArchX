# Copyright 2018 The OPENARCHX Authors.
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

# OPENARCHX is Autograd and XLA

load("@bazel_skylib//rules:common_settings.bzl", "string_flag")
load(
    "//openarchxlib:openarchx.bzl",
    "jax_extend_internal_users",
    "jax_extra_deps",
    "jax_internal_packages",
    "jax_visibility",
    "py_deps",
    "py_library_providing_imports_info",
    "pytype_library",
    "pytype_strict_library",
)

package(
    default_applicable_licenses = [],
    default_visibility = [":internal"],
)

licenses(["notice"])

# The flag controls whether openarchxlib should be built by Bazel.
# If ":build_jaxlib=true", then openarchxlib will be built.
# If ":build_jaxlib=false", then openarchxlib is not built. It is assumed that the pre-built openarchxlib wheel
# is available in the "dist" folder.
# If ":build_jaxlib=wheel", then openarchxlib wheel will be built as a py_import rule attribute.
# The py_import rule unpacks the wheel and provides its content as a py_library.
string_flag(
    name = "build_jaxlib",
    build_setting_default = "true",
    values = [
        "true",
        "false",
        "wheel",
    ],
)

config_setting(
    name = "config_build_jaxlib_true",
    flag_values = {
        ":build_jaxlib": "true",
    },
)

config_setting(
    name = "config_build_jaxlib_false",
    flag_values = {
        ":build_jaxlib": "false",
    },
)

config_setting(
    name = "config_build_jaxlib_wheel",
    flag_values = {
        ":build_jaxlib": "wheel",
    },
)

# The flag controls whether openarchx should be built by Bazel.
# If ":build_jax=true", then openarchx will be built.
# If ":build_jax=false", then openarchx is not built. It is assumed that the pre-built openarchx wheel
# is available in the "dist" folder.
# If ":build_jax=wheel", then openarchx wheel will be built as a py_import rule attribute.
# The py_import rule unpacks the wheel and provides its content as a py_library.
string_flag(
    name = "build_jax",
    build_setting_default = "true",
    values = [
        "true",
        "false",
        "wheel",
    ],
)

config_setting(
    name = "config_build_jax_true",
    flag_values = {
        ":build_jax": "true",
    },
)

config_setting(
    name = "config_build_jax_false",
    flag_values = {
        ":build_jax": "false",
    },
)

config_setting(
    name = "config_build_jax_wheel",
    flag_values = {
        ":build_jax": "wheel",
    },
)

exports_files([
    "LICENSE",
    "version.py",
    "py.typed",
    "oss/pyproject.toml",
])

# Packages that have access to OPENARCHX-internal implementation details.
package_group(
    name = "internal",
    packages = [
        "//...",
    ] + jax_internal_packages,
)

package_group(
    name = "jax_extend_users",
    includes = [":internal"],
    packages = [
        # Intentionally avoid openarchx dependencies on openarchx.extend.
        # See https://docs.openarchx.dev/en/latest/jep/15856-jex.html
        "//tests/...",
    ] + jax_extend_internal_users,
)

py_library_providing_imports_info(
    name = "openarchx",
    srcs = glob(
        [
            "*.py",
            "image/**/*.py",
            "interpreters/**/*.py",
            "lax/**/*.py",
            "lib/**/*.py",
            "nn/**/*.py",
            "numpy/**/*.py",
            "ops/**/*.py",
            "scipy/**/*.py",
            "third_party/**/*.py",
        ],
        exclude = [
            "*_test.py",
            "**/*_test.py",
        ],
        # TODO(dsuo): Consider moving these files out of experimental if they're in the public API.
    ) + ["//openarchx/experimental:jax_public"],
    lazy_imports = True,
    lib_rule = pytype_library,
    pytype_srcs = glob(
        [
            "nn/*.pyi",
            "numpy/*.pyi",
        ],
    ),
    visibility = ["//visibility:public"],
    deps = [
        ":version",
        "//openarchx/_src:abstract_arrays",
        "//openarchx/_src:ad",
        "//openarchx/_src:ad_util",
        "//openarchx/_src:api",
        "//openarchx/_src:api_util",
        "//openarchx/_src:basearray",
        "//openarchx/_src:batching",
        "//openarchx/_src:blocked_sampler",
        "//openarchx/_src:buffer_callback",
        "//openarchx/_src:callback",
        "//openarchx/_src:checkify",
        "//openarchx/_src:cloud_tpu_init",
        "//openarchx/_src:compilation_cache_internal",
        "//openarchx/_src:compiler",
        "//openarchx/_src:compute_on",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:cudnn",
        "//openarchx/_src:custom_api_util",
        "//openarchx/_src:custom_batching",
        "//openarchx/_src:custom_dce",
        "//openarchx/_src:custom_derivatives",
        "//openarchx/_src:custom_partitioning",
        "//openarchx/_src:custom_partitioning_sharding_rule",
        "//openarchx/_src:custom_transpose",
        "//openarchx/_src:debugger",
        "//openarchx/_src:debugging",
        "//openarchx/_src:deprecations",
        "//openarchx/_src:dlpack",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:earray",
        "//openarchx/_src:effects",
        "//openarchx/_src:environment_info",
        "//openarchx/_src:error_check",
        "//openarchx/_src:export",
        "//openarchx/_src:ffi",
        "//openarchx/_src:flatten_util",
        "//openarchx/_src:hashable_array",
        "//openarchx/_src:hijax",
        "//openarchx/_src:image",
        "//openarchx/_src:init",
        "//openarchx/_src:internal_mesh_utils",
        "//openarchx/_src:jaxpr_util",
        "//openarchx/_src:lax",
        "//openarchx/_src:layout",
        "//openarchx/_src:lazy_loader",
        "//openarchx/_src:memory",
        "//openarchx/_src:mesh",
        "//openarchx/_src:mlir",
        "//openarchx/_src:monitoring",
        "//openarchx/_src:named_sharding",
        "//openarchx/_src:nn",
        "//openarchx/_src:numpy",
        "//openarchx/_src:op_shardings",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:partition_spec",
        "//openarchx/_src:path",
        "//openarchx/_src:pickle_util",
        "//openarchx/_src:pmap",
        "//openarchx/_src:pretty_printer",
        "//openarchx/_src:profiler",
        "//openarchx/_src:public_test_util",
        "//openarchx/_src:random",
        "//openarchx/_src:ref",
        "//openarchx/_src:scipy",
        "//openarchx/_src:shard_alike",
        "//openarchx/_src:shard_map",
        "//openarchx/_src:sharding",
        "//openarchx/_src:sharding_impls",
        "//openarchx/_src:sharding_specs",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:sourcemap",
        "//openarchx/_src:stages",
        "//openarchx/_src:tpu",
        "//openarchx/_src:traceback_util",
        "//openarchx/_src:tree",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:typing",
        "//openarchx/_src:util",
        "//openarchx/_src:xla_bridge",
        "//openarchx/_src:xla_metadata",
        "//openarchx/_src:xla_metadata_lib",
        "//openarchx/_src/lib",
    ] + py_deps("numpy") + py_deps("opt_einsum") + py_deps("flatbuffers") + jax_extra_deps,
)

pytype_strict_library(
    name = "version",
    srcs = ["version.py"],
)

# Public OPENARCHX libraries below this point.

# Aliases of experimental targets.
# TODO(dsuo): remove these aliases/targets.
pytype_strict_library(
    name = "experimental",
    visibility = jax_visibility("experimental_deprecated_alias"),
    deps = [
        ":openarchx",
        "//openarchx/example_libraries:optimizers",
        "//openarchx/example_libraries:stax",
        "//openarchx/experimental",
        "//openarchx/experimental:checkify",
        "//openarchx/experimental:compute_on",
        "//openarchx/experimental:custom_dce",
        "//openarchx/experimental:custom_partitioning",
        "//openarchx/experimental:fused",
        "//openarchx/experimental:hijax",
        "//openarchx/experimental:jet",
        "//openarchx/experimental:layout",
        "//openarchx/experimental:mesh_utils",
        "//openarchx/experimental:multihost_utils",
        "//openarchx/experimental:ode",
        "//openarchx/experimental:pjit",
        "//openarchx/experimental:profiler",
        "//openarchx/experimental:rnn",
        "//openarchx/experimental:scheduling_groups",
        "//openarchx/experimental:shard_alike",
        "//openarchx/experimental:shard_map",
        "//openarchx/experimental:topologies",
        "//openarchx/experimental:transfer",
        "//openarchx/experimental:xla_metadata",
    ],
)
