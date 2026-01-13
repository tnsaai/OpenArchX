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
    "buffer_callback_internal_users",
    "experimental_transfer_users",
    "if_cuda_is_configured",
    "jax_visibility",
    "mosaic_gpu_internal_users",
    "mosaic_internal_users",
    "pallas_fuser_users",
    "pallas_gpu_internal_users",
    "pallas_sc_internal_users",
    "py_deps",
    "py_library_providing_imports_info",
    "pytype_strict_library",
    "serialize_executable_internal_users",
)

package(
    default_applicable_licenses = [],
    default_visibility = ["//openarchx:internal"],
)

# Package groups for controlling visibility of experimental APIs.

package_group(
    name = "buffer_callback_users",
    includes = ["//openarchx:internal"],
    packages = buffer_callback_internal_users,
)

package_group(
    name = "experimental_transfer_users",
    includes = ["//openarchx:internal"],
    packages = experimental_transfer_users,
)

package_group(
    name = "mosaic_users",
    includes = ["//openarchx:internal"],
    packages = mosaic_internal_users,
)

package_group(
    name = "mosaic_gpu_users",
    includes = ["//openarchx:internal"],
    packages = mosaic_gpu_internal_users,
)

package_group(
    name = "pallas_fuser_users",
    includes = ["//openarchx:internal"],
    packages = pallas_fuser_users,
)

package_group(
    name = "pallas_gpu_users",
    includes = ["//openarchx:internal"],
    packages = pallas_gpu_internal_users,
)

package_group(
    name = "pallas_sc_users",
    includes = ["//openarchx:internal"],
    packages = pallas_sc_internal_users,
)

package_group(
    name = "serialize_executable_users",
    includes = ["//openarchx:internal"],
    packages = serialize_executable_internal_users,
)

pytype_strict_library(
    name = "buffer_callback",
    srcs = [
        "buffer_callback.py",
    ],
    visibility = [":buffer_callback_users"],
    deps = [
        "//openarchx/_src:buffer_callback",
    ],
)

pytype_strict_library(
    name = "checkify",
    srcs = [
        "checkify.py",
    ],
    visibility = [
        "//openarchx:internal",
    ] + jax_visibility("checkify"),
    deps = [
        "//openarchx/_src:checkify",
    ],
)

pytype_strict_library(
    name = "colocated_python",
    srcs = [
        "colocated_python/__init__.py",
        "colocated_python/api.py",
        "colocated_python/func.py",
        "colocated_python/func_backend.py",
        "colocated_python/obj.py",
        "colocated_python/obj_backend.py",
        "colocated_python/serialization.py",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx",
        "//openarchx/_src:api",
        "//openarchx/_src:api_util",
        "//openarchx/_src:config",
        "//openarchx/_src:traceback_util",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
        "//openarchx/_src:xla_bridge",
        "//openarchx/_src/lib",
        "//openarchx/extend:backend",
        "//openarchx/extend:ifrt_programs",
    ] + py_deps("numpy") + py_deps("cloudpickle"),
)

pytype_strict_library(
    name = "compilation_cache",
    srcs = [
        "compilation_cache/__init__.py",
        "compilation_cache/compilation_cache.py",
    ],
    visibility = ["//visibility:public"],
    deps = ["//openarchx/_src:compilation_cache_internal"],
)

pytype_strict_library(
    name = "compute_on",
    srcs = ["compute_on.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:compute_on",
    ],
)

pytype_strict_library(
    name = "custom_dce",
    srcs = ["custom_dce.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:custom_dce",
    ],
)

pytype_strict_library(
    name = "custom_partitioning",
    srcs = ["custom_partitioning.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:custom_partitioning",
        "//openarchx/_src:custom_partitioning_sharding_rule",
    ],
)

pytype_strict_library(
    name = "jet",
    srcs = ["jet.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx",
        "//openarchx/_src:ad_util",
        "//openarchx/_src:api",
        "//openarchx/_src:core",
        "//openarchx/_src:lax",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:sharding_impls",
        "//openarchx/_src:util",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "key_reuse",
    srcs = glob(["key_reuse/**/*.py"]),
    visibility = ["//openarchx:internal"],
    deps = [
        "//openarchx",
        "//openarchx/_src:api",
        "//openarchx/_src:api_util",
        "//openarchx/_src:core",
        "//openarchx/_src:debugging",
        "//openarchx/_src:effects",
        "//openarchx/_src:hashable_array",
        "//openarchx/_src:lax",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:random",
        "//openarchx/_src:shard_map",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:traceback_util",
        "//openarchx/_src:util",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "layout",
    srcs = ["layout.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:api",
        "//openarchx/_src:layout",
    ],
)

pytype_strict_library(
    name = "mesh_utils",
    srcs = ["mesh_utils.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:internal_mesh_utils",
    ],
)

pytype_strict_library(
    name = "mosaic",
    srcs = [
        "mosaic/__init__.py",
        "mosaic/dialects.py",
    ],
    visibility = [":mosaic_users"],
    deps = [
        "//openarchx/_src:tpu_custom_call",
        "//openarchx/_src/lib",
    ],
)

# This target only supports sm_90 GPUs.
py_library_providing_imports_info(
    name = "mosaic_gpu",
    srcs = glob(
        include = ["mosaic/gpu/*.py"],
        exclude = ["mosaic/gpu/test_util.py"],
    ),
    data = if_cuda_is_configured([
        "@local_config_cuda//cuda:runtime_nvdisasm",
        "@nvidia_nvshmem//:libnvshmem_device",
        # OSS-only dependency.
        "@cuda_nvcc//:nvdisasm",
        "@cuda_nvvm//:nvvm",
    ]),
    lib_rule = pytype_strict_library,
    visibility = [
        ":mosaic_gpu_users",
    ],
    deps = [
        "//openarchx",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:mesh",
        "//openarchx/_src:mlir",
        "//openarchx/_src:sharding_impls",
        "//openarchx/_src:stages",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
        "//openarchx/extend:backend",
        "//openarchxlib/mlir:arithmetic_dialect",
        "//openarchxlib/mlir:builtin_dialect",
        "//openarchxlib/mlir:control_flow_dialect",
        "//openarchxlib/mlir:func_dialect",
        "//openarchxlib/mlir:gpu_dialect",
        "//openarchxlib/mlir:ir",
        "//openarchxlib/mlir:llvm_dialect",
        "//openarchxlib/mlir:math_dialect",
        "//openarchxlib/mlir:memref_dialect",
        "//openarchxlib/mlir:nvgpu_dialect",
        "//openarchxlib/mlir:nvvm_dialect",
        "//openarchxlib/mlir:pass_manager",
        "//openarchxlib/mlir:scf_dialect",
        "//openarchxlib/mlir:vector_dialect",
        "//openarchxlib/mosaic/python:gpu_dialect",
    ] + py_deps("absl-all") + py_deps("numpy"),
)

pytype_strict_library(
    name = "mosaic_gpu_test_util",
    testonly = True,
    srcs = ["mosaic/gpu/test_util.py"],
    deps = [
        ":mosaic_gpu",
        "//openarchx",
        "//openarchx/_src/lib",
    ],
)

pytype_strict_library(
    name = "multihost_utils",
    srcs = ["multihost_utils.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx",
        "//openarchx/_src:ad",
        "//openarchx/_src:api",
        "//openarchx/_src:batching",
        "//openarchx/_src:core",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:mlir",
        "//openarchx/_src:random",
        "//openarchx/_src:sharding_impls",
        "//openarchx/_src:util",
        "//openarchx/_src:xla_bridge",
        "//openarchx/_src/lib",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "ode",
    srcs = ["ode.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx",
        "//openarchx/_src:core",
        "//openarchx/_src:numpy",
        "//openarchx/_src:util",
    ],
)

pytype_strict_library(
    name = "pallas",
    srcs = glob(
        [
            "pallas/**/*.py",
        ],
        exclude = [
            "pallas/mosaic_gpu.py",
            "pallas/ops/gpu/**/*.py",
            "pallas/ops/tpu/**/*.py",
            "pallas/tpu.py",
            "pallas/fuser.py",
            "pallas/triton.py",
        ],
    ),
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx",
        "//openarchx/_src:deprecations",
        "//openarchx/_src:lax",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:state_types",
        "//openarchx/_src/pallas",
        "//openarchx/_src/pallas/mosaic:sc_core",
        "//openarchx/_src/pallas/mosaic:sc_primitives",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "pallas_fuser",
    srcs = ["pallas/fuser.py"],
    visibility = [
        ":pallas_fuser_users",
    ],
    deps = [
        ":pallas",  # build_cleaner: keep
        "//openarchx/_src/pallas/fuser:block_spec",
        "//openarchx/_src/pallas/fuser:custom_evaluate",
        "//openarchx/_src/pallas/fuser:custom_fusion",
        "//openarchx/_src/pallas/fuser:fusible",
        "//openarchx/_src/pallas/fuser:fusion",
        "//openarchx/_src/pallas/fuser:jaxpr_fusion",
    ],
)

pytype_strict_library(
    name = "pallas_gpu",
    visibility = [
        ":pallas_gpu_users",
    ],
    deps = [
        ":pallas_triton",
        # TODO(slebedev): Add :pallas_mosaic_gpu once it is ready.
    ],
)

pytype_strict_library(
    name = "pallas_gpu_ops",
    srcs = ["//openarchx/experimental/pallas/ops/gpu:triton_ops"],
    visibility = [
        ":pallas_gpu_users",
    ],
    deps = [
        ":pallas",
        ":pallas_gpu",
        "//openarchx",
        "//openarchx/_src:lax",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "pallas_experimental_gpu_ops",
    srcs = ["//openarchx/experimental/pallas/ops/gpu:mgpu_ops"],
    visibility = [
        ":mosaic_gpu_users",
    ],
    deps = [
        ":mosaic_gpu",
        ":pallas",
        ":pallas_mosaic_gpu",
        "//openarchx",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:test_util",  # This is only to make them runnable as jax_multiplatform_test...
        "//openarchx/_src/lib",
        "//openarchx/extend:backend",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "pallas_mosaic_gpu",
    srcs = ["pallas/mosaic_gpu.py"],
    visibility = [
        ":mosaic_gpu_users",
    ],
    deps = [
        ":mosaic_gpu",
        "//openarchx/_src/pallas/mosaic_gpu:core",
        "//openarchx/_src/pallas/mosaic_gpu:helpers",
        "//openarchx/_src/pallas/mosaic_gpu:pallas_call_registration",  # build_cleaner: keep
        "//openarchx/_src/pallas/mosaic_gpu:pipeline",
        "//openarchx/_src/pallas/mosaic_gpu:primitives",
        "//openarchx/_src/pallas/mosaic_gpu:torch",
    ],
)

pytype_strict_library(
    name = "pallas_tpu",
    srcs = ["pallas/tpu.py"],
    visibility = ["//visibility:public"],
    deps = [
        ":pallas",  # build_cleaner: keep
        "//openarchx/_src:deprecations",
        "//openarchx/_src/pallas",
        "//openarchx/_src/pallas/mosaic:core",
        "//openarchx/_src/pallas/mosaic:helpers",
        "//openarchx/_src/pallas/mosaic:lowering",
        "//openarchx/_src/pallas/mosaic:pallas_call_registration",  # build_cleaner: keep
        "//openarchx/_src/pallas/mosaic:pipeline",
        "//openarchx/_src/pallas/mosaic:primitives",
        "//openarchx/_src/pallas/mosaic:random",
        "//openarchx/_src/pallas/mosaic:tpu_info",
        "//openarchx/_src/pallas/mosaic/interpret:interpret_pallas_call",
    ],
)

pytype_strict_library(
    name = "pallas_tpu_sc",
    srcs = ["pallas/tpu_sc.py"],
    visibility = [
        ":pallas_sc_users",
    ],
    deps = [
        ":pallas",  # build_cleaner: keep
        "//openarchx/_src/pallas/mosaic:sc_core",
        "//openarchx/_src/pallas/mosaic:sc_primitives",
    ],
)

pytype_strict_library(
    name = "pallas_tpu_ops",
    srcs = glob(["pallas/ops/tpu/**/*.py"]),
    visibility = ["//visibility:public"],
    deps = [
        ":pallas",
        ":pallas_tpu",
        "//openarchx",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:random",
        "//openarchx/_src:shard_map",
        "//openarchx/_src:util",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "pallas_triton",
    srcs = [
        "pallas/triton.py",
    ],
    visibility = [
        ":pallas_gpu_users",
    ],
    deps = [
        "//openarchx/_src:deprecations",
        "//openarchx/_src/pallas",
        "//openarchx/_src/pallas/triton:core",
        "//openarchx/_src/pallas/triton:pallas_call_registration",  # build_cleaner: keep
        "//openarchx/_src/pallas/triton:primitives",
    ],
)

pytype_strict_library(
    name = "pjit",
    srcs = ["pjit.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:api",
        "//openarchx/_src:sharding_impls",
    ],
)

pytype_strict_library(
    name = "hijax",
    srcs = ["hijax.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:ad",
        "//openarchx/_src:ad_util",
        "//openarchx/_src:core",
        "//openarchx/_src:effects",
        "//openarchx/_src:hijax",
        "//openarchx/_src:lax",
    ],
)

pytype_strict_library(
    name = "profiler",
    srcs = ["profiler.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src/lib",
    ],
)

pytype_strict_library(
    name = "random",
    srcs = ["random.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:stateful_rng",
    ],
)

pytype_strict_library(
    name = "rnn",
    srcs = ["rnn.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx",
        "//openarchx/_src:api",
        "//openarchx/_src:core",
        "//openarchx/_src:custom_derivatives",
        "//openarchx/_src:lax",
        "//openarchx/_src:typing",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "serialize_executable",
    srcs = ["serialize_executable.py"],
    visibility = [":serialize_executable_users"],
    deps = [
        "//openarchx",
        "//openarchx/_src/lib",
    ],
)

pytype_strict_library(
    name = "scheduling_groups",
    srcs = ["scheduling_groups.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:ad",
        "//openarchx/_src:api",
        "//openarchx/_src:api_util",
        "//openarchx/_src:batching",
        "//openarchx/_src:core",
        "//openarchx/_src:mlir",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
    ],
)

pytype_strict_library(
    name = "shard_alike",
    srcs = ["shard_alike.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:shard_alike",
    ],
)

pytype_strict_library(
    # openarchx.experimental.shard_map is a legacy API and should not
    # be used in new code. Use openarchx.shard_map instead.
    name = "shard_map",
    srcs = ["shard_map.py"],
    visibility = [
        "//openarchx:internal",
    ] + jax_visibility("experimental/shard_map"),
    deps = [
        "//openarchx",
        "//openarchx/_src:mesh",
        "//openarchx/_src:shard_map",
        "//openarchx/_src:traceback_util",
    ],
)

pytype_strict_library(
    name = "fused",
    srcs = ["fused.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:ad",
        "//openarchx/_src:api",
        "//openarchx/_src:api_util",
        "//openarchx/_src:batching",
        "//openarchx/_src:core",
        "//openarchx/_src:mlir",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:tree_util",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
    ],
)

pytype_strict_library(
    name = "source_mapper",
    srcs = glob(include = ["source_mapper/**/*.py"]),
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:source_info_util",
        "//openarchx/_src:sourcemap",
    ] + py_deps("absl/flags"),
)

pytype_strict_library(
    name = "sparse",
    srcs = glob(
        [
            "sparse/*.py",
        ],
        exclude = ["sparse/test_util.py"],
    ),
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx",
        "//openarchx/_src:ad",
        "//openarchx/_src:api",
        "//openarchx/_src:api_util",
        "//openarchx/_src:batching",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:custom_derivatives",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:ffi",
        "//openarchx/_src:lax",
        "//openarchx/_src:mlir",
        "//openarchx/_src:numpy",
        "//openarchx/_src:partial_eval",
        "//openarchx/_src:sharding_impls",
        "//openarchx/_src:traceback_util",
        "//openarchx/_src:typing",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
    ] + py_deps("numpy") + py_deps("scipy"),
)

pytype_strict_library(
    name = "sparse_test_util",
    srcs = [
        "sparse/test_util.py",
    ],
    visibility = ["//openarchx:internal"],
    deps = [
        ":sparse",
        "//openarchx",
        "//openarchx/_src:lax",
        "//openarchx/_src:test_util",
        "//openarchx/_src:typing",
        "//openarchx/_src:util",
    ] + py_deps("numpy"),
)

pytype_strict_library(
    name = "topologies",
    srcs = ["topologies.py"],
    visibility = ["//visibility:public"],
    deps = [
        ":mesh_utils",
        "//openarchx",
        "//openarchx/_src:xla_bridge",
        "//openarchx/_src/lib",
    ],
)

pytype_strict_library(
    name = "transfer",
    srcs = ["transfer.py"],
    visibility = [
        ":experimental_transfer_users",
        "//openarchx:internal",
    ],
    deps = [
        "//openarchx",
        "//openarchx/_src:util",
        "//openarchx/_src/lib",
    ],
)

pytype_strict_library(
    name = "xla_metadata",
    srcs = ["xla_metadata.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:xla_metadata",
    ],
)

# TODO(dsuo): Remove this once experimental aliases from openarchx/BUILD are removed.
py_library_providing_imports_info(
    name = "experimental",
    srcs = [
        "__init__.py",
        "x64_context.py",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//openarchx/_src:api",
        "//openarchx/_src:callback",
        "//openarchx/_src:config",
        "//openarchx/_src:core",
        "//openarchx/_src:dtypes",
        "//openarchx/_src:earray",
    ],
)

# TODO(dsuo): Remove these filegroups once experimental aliases from openarchx/BUILD
# are removed.
filegroup(
    name = "jax_public",
    srcs = glob([
        "key_reuse/**/*.py",
        "roofline/**/*.py",
        "compilation_cache/**/*.py",
    ]) + [
        "checkify.py",
        "fused.py",
        "multihost_utils.py",
        "pjit.py",
        "scheduling_groups.py",
        "shard_map.py",
    ],
    visibility = ["//openarchx:internal"],
)
