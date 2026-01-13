/* Copyright 2021 The OPENARCHX Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "openarchxlib/cpu/lapack_kernels.h"

// From a Python binary, OPENARCHX obtains its LAPACK/BLAS kernels from Scipy, but
// a C++ user should link against LAPACK directly. This is needed when using
// OPENARCHX-generated HLO from C++.

namespace ffi = xla::ffi;

extern "C" {

openarchx::TriMatrixEquationSolver<ffi::DataType::F32>::FnType strsm_;
openarchx::TriMatrixEquationSolver<ffi::DataType::F64>::FnType dtrsm_;
openarchx::TriMatrixEquationSolver<ffi::DataType::C64>::FnType ctrsm_;
openarchx::TriMatrixEquationSolver<ffi::DataType::C128>::FnType ztrsm_;

openarchx::LuDecomposition<ffi::DataType::F32>::FnType sgetrf_;
openarchx::LuDecomposition<ffi::DataType::F64>::FnType dgetrf_;
openarchx::LuDecomposition<ffi::DataType::C64>::FnType cgetrf_;
openarchx::LuDecomposition<ffi::DataType::C128>::FnType zgetrf_;

openarchx::QrFactorization<ffi::DataType::F32>::FnType sgeqrf_;
openarchx::QrFactorization<ffi::DataType::F64>::FnType dgeqrf_;
openarchx::QrFactorization<ffi::DataType::C64>::FnType cgeqrf_;
openarchx::QrFactorization<ffi::DataType::C128>::FnType zgeqrf_;

openarchx::PivotingQrFactorization<ffi::DataType::F32>::FnType sgeqp3_;
openarchx::PivotingQrFactorization<ffi::DataType::F64>::FnType dgeqp3_;
openarchx::PivotingQrFactorization<ffi::DataType::C64>::FnType cgeqp3_;
openarchx::PivotingQrFactorization<ffi::DataType::C128>::FnType zgeqp3_;

openarchx::OrthogonalQr<ffi::DataType::F32>::FnType sorgqr_;
openarchx::OrthogonalQr<ffi::DataType::F64>::FnType dorgqr_;
openarchx::OrthogonalQr<ffi::DataType::C64>::FnType cungqr_;
openarchx::OrthogonalQr<ffi::DataType::C128>::FnType zungqr_;

openarchx::CholeskyFactorization<ffi::DataType::F32>::FnType spotrf_;
openarchx::CholeskyFactorization<ffi::DataType::F64>::FnType dpotrf_;
openarchx::CholeskyFactorization<ffi::DataType::C64>::FnType cpotrf_;
openarchx::CholeskyFactorization<ffi::DataType::C128>::FnType zpotrf_;

openarchx::SingularValueDecomposition<ffi::DataType::F32>::FnType sgesdd_;
openarchx::SingularValueDecomposition<ffi::DataType::F64>::FnType dgesdd_;
openarchx::SingularValueDecompositionComplex<ffi::DataType::C64>::FnType cgesdd_;
openarchx::SingularValueDecompositionComplex<ffi::DataType::C128>::FnType zgesdd_;

openarchx::SingularValueDecompositionQR<ffi::DataType::F32>::FnType sgesvd_;
openarchx::SingularValueDecompositionQR<ffi::DataType::F64>::FnType dgesvd_;
openarchx::SingularValueDecompositionQRComplex<ffi::DataType::C64>::FnType cgesvd_;
openarchx::SingularValueDecompositionQRComplex<ffi::DataType::C128>::FnType zgesvd_;

openarchx::EigenvalueDecompositionSymmetric<ffi::DataType::F32>::FnType ssyevd_;
openarchx::EigenvalueDecompositionSymmetric<ffi::DataType::F64>::FnType dsyevd_;
openarchx::EigenvalueDecompositionHermitian<ffi::DataType::C64>::FnType cheevd_;
openarchx::EigenvalueDecompositionHermitian<ffi::DataType::C128>::FnType zheevd_;

openarchx::EigenvalueDecomposition<ffi::DataType::F32>::FnType sgeev_;
openarchx::EigenvalueDecomposition<ffi::DataType::F64>::FnType dgeev_;
openarchx::EigenvalueDecompositionComplex<ffi::DataType::C64>::FnType cgeev_;
openarchx::EigenvalueDecompositionComplex<ffi::DataType::C128>::FnType zgeev_;

openarchx::SchurDecomposition<ffi::DataType::F32>::FnType sgees_;
openarchx::SchurDecomposition<ffi::DataType::F64>::FnType dgees_;
openarchx::SchurDecompositionComplex<ffi::DataType::C64>::FnType cgees_;
openarchx::SchurDecompositionComplex<ffi::DataType::C128>::FnType zgees_;

openarchx::HessenbergDecomposition<ffi::DataType::F32>::FnType sgehrd_;
openarchx::HessenbergDecomposition<ffi::DataType::F64>::FnType dgehrd_;
openarchx::HessenbergDecomposition<ffi::DataType::C64>::FnType cgehrd_;
openarchx::HessenbergDecomposition<ffi::DataType::C128>::FnType zgehrd_;

openarchx::TridiagonalReduction<ffi::DataType::F32>::FnType ssytrd_;
openarchx::TridiagonalReduction<ffi::DataType::F64>::FnType dsytrd_;
openarchx::TridiagonalReduction<ffi::DataType::C64>::FnType chetrd_;
openarchx::TridiagonalReduction<ffi::DataType::C128>::FnType zhetrd_;

openarchx::TridiagonalSolver<ffi::DataType::F32>::FnType sgtsv_;
openarchx::TridiagonalSolver<ffi::DataType::F64>::FnType dgtsv_;
openarchx::TridiagonalSolver<ffi::DataType::C64>::FnType cgtsv_;
openarchx::TridiagonalSolver<ffi::DataType::C128>::FnType zgtsv_;

}  // extern "C"

namespace openarchx {

static auto init = []() -> int {
  AssignKernelFn<TriMatrixEquationSolver<ffi::DataType::F32>>(strsm_);
  AssignKernelFn<TriMatrixEquationSolver<ffi::DataType::F64>>(dtrsm_);
  AssignKernelFn<TriMatrixEquationSolver<ffi::DataType::C64>>(ctrsm_);
  AssignKernelFn<TriMatrixEquationSolver<ffi::DataType::C128>>(ztrsm_);

  AssignKernelFn<LuDecomposition<ffi::DataType::F32>>(sgetrf_);
  AssignKernelFn<LuDecomposition<ffi::DataType::F64>>(dgetrf_);
  AssignKernelFn<LuDecomposition<ffi::DataType::C64>>(cgetrf_);
  AssignKernelFn<LuDecomposition<ffi::DataType::C128>>(zgetrf_);

  AssignKernelFn<QrFactorization<ffi::DataType::F32>>(sgeqrf_);
  AssignKernelFn<QrFactorization<ffi::DataType::F64>>(dgeqrf_);
  AssignKernelFn<QrFactorization<ffi::DataType::C64>>(cgeqrf_);
  AssignKernelFn<QrFactorization<ffi::DataType::C128>>(zgeqrf_);

  AssignKernelFn<PivotingQrFactorization<ffi::DataType::F32>>(sgeqp3_);
  AssignKernelFn<PivotingQrFactorization<ffi::DataType::F64>>(dgeqp3_);
  AssignKernelFn<PivotingQrFactorization<ffi::DataType::C64>>(cgeqp3_);
  AssignKernelFn<PivotingQrFactorization<ffi::DataType::C128>>(zgeqp3_);

  AssignKernelFn<OrthogonalQr<ffi::DataType::F32>>(sorgqr_);
  AssignKernelFn<OrthogonalQr<ffi::DataType::F64>>(dorgqr_);
  AssignKernelFn<OrthogonalQr<ffi::DataType::C64>>(cungqr_);
  AssignKernelFn<OrthogonalQr<ffi::DataType::C128>>(zungqr_);

  AssignKernelFn<CholeskyFactorization<ffi::DataType::F32>>(spotrf_);
  AssignKernelFn<CholeskyFactorization<ffi::DataType::F64>>(dpotrf_);
  AssignKernelFn<CholeskyFactorization<ffi::DataType::C64>>(cpotrf_);
  AssignKernelFn<CholeskyFactorization<ffi::DataType::C128>>(zpotrf_);

  AssignKernelFn<SingularValueDecomposition<ffi::DataType::F32>>(sgesdd_);
  AssignKernelFn<SingularValueDecomposition<ffi::DataType::F64>>(dgesdd_);
  AssignKernelFn<SingularValueDecompositionComplex<ffi::DataType::C64>>(
      cgesdd_);
  AssignKernelFn<SingularValueDecompositionComplex<ffi::DataType::C128>>(
      zgesdd_);

  AssignKernelFn<SingularValueDecompositionQR<ffi::DataType::F32>>(sgesvd_);
  AssignKernelFn<SingularValueDecompositionQR<ffi::DataType::F64>>(dgesvd_);
  AssignKernelFn<SingularValueDecompositionQRComplex<ffi::DataType::C64>>(
      cgesvd_);
  AssignKernelFn<SingularValueDecompositionQRComplex<ffi::DataType::C128>>(
      zgesvd_);

  AssignKernelFn<EigenvalueDecompositionSymmetric<ffi::DataType::F32>>(ssyevd_);
  AssignKernelFn<EigenvalueDecompositionSymmetric<ffi::DataType::F64>>(dsyevd_);
  AssignKernelFn<EigenvalueDecompositionHermitian<ffi::DataType::C64>>(cheevd_);
  AssignKernelFn<EigenvalueDecompositionHermitian<ffi::DataType::C128>>(
      zheevd_);

  AssignKernelFn<EigenvalueDecomposition<ffi::DataType::F32>>(sgeev_);
  AssignKernelFn<EigenvalueDecomposition<ffi::DataType::F64>>(dgeev_);
  AssignKernelFn<EigenvalueDecompositionComplex<ffi::DataType::C64>>(cgeev_);
  AssignKernelFn<EigenvalueDecompositionComplex<ffi::DataType::C128>>(zgeev_);

  AssignKernelFn<TridiagonalReduction<ffi::DataType::F32>>(ssytrd_);
  AssignKernelFn<TridiagonalReduction<ffi::DataType::F64>>(dsytrd_);
  AssignKernelFn<TridiagonalReduction<ffi::DataType::C64>>(chetrd_);
  AssignKernelFn<TridiagonalReduction<ffi::DataType::C128>>(zhetrd_);

  AssignKernelFn<SchurDecomposition<ffi::DataType::F32>>(sgees_);
  AssignKernelFn<SchurDecomposition<ffi::DataType::F64>>(dgees_);
  AssignKernelFn<SchurDecompositionComplex<ffi::DataType::C64>>(cgees_);
  AssignKernelFn<SchurDecompositionComplex<ffi::DataType::C128>>(zgees_);

  AssignKernelFn<HessenbergDecomposition<ffi::DataType::F32>>(sgehrd_);
  AssignKernelFn<HessenbergDecomposition<ffi::DataType::F64>>(dgehrd_);
  AssignKernelFn<HessenbergDecomposition<ffi::DataType::C64>>(cgehrd_);
  AssignKernelFn<HessenbergDecomposition<ffi::DataType::C128>>(zgehrd_);

  AssignKernelFn<TridiagonalSolver<ffi::DataType::F32>>(sgtsv_);
  AssignKernelFn<TridiagonalSolver<ffi::DataType::F64>>(dgtsv_);
  AssignKernelFn<TridiagonalSolver<ffi::DataType::C64>>(cgtsv_);
  AssignKernelFn<TridiagonalSolver<ffi::DataType::C128>>(zgtsv_);

  lapack_kernels_initialized = true;
  return 0;
}();

}  // namespace openarchx
