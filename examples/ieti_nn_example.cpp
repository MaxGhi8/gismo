/** @file ieti_nn_example.cpp

    @brief IETI solver with a cached neural-network Schur complement.

    Mirrors ieti_example.cpp (CG on the Schur complement formulation), but
    replaces each patch's local Schur complement operator S_k inside the
    scaled Dirichlet preconditioner with a learned model's cached linear
    decomposition. One ONNX session is loaded ONCE and shared across all
    patches; each patch runs the model exactly ONCE, during setup, to
    extract three small per-patch tensors, then never touches ONNX again.

    Discretization: --SquareDiscretization (default "global") uses the same
    makeBenchBasis()/makeInterfacesConforming() helpers as
    solver_benchmark_example.cpp and ieti_dataset_generation_example.cpp
    (see gsBenchDiscretization.h), so every patch gets an identical raw
    basis (mb[k].size()). Even so, per-patch free-dof / skeleton-dof counts
    (N, S) after Dirichlet elimination can still differ slightly, since
    they depend on how many sides of a patch are an interface vs. the outer
    Dirichlet boundary (topology), not on mesh resolution.

    Because a given ONNX export has a fixed input shape, native evaluation
    zero-pads every patch's actual (N, S) up to the model's declared max
    (Nmax, Smax). For a finer or higher-degree solve, --NeuralTransfer idw
    (or nearest) evaluates the model on its original coarse discretization
    and lifts its learned operator with a coordinate projector. The default
    Jacobi complement smooths fine modes outside the projected range:

      S_f = P S_nn,c P^T + (I-PP^T) D_f (I-PP^T),

    where P^T P=I and D_f is the fine local-stiffness diagonal. This follows
    the two-level construction in latex_experiments/close_ref/iganet_prec.tex
    and avoids retraining. Nmax/Smax are always read from the model itself.

    An optional second level corrects difficult modes of the assembled
    preconditioned interface operator. --GlobalSpectralCorrectionMethod exact
    materializes the full setup-time spectrum as a diagnostic reference;
    randomized uses block subspace iteration after forming a dense square root
    of the assembled preconditioner.  randomized-mf instead constructs a
    two-ended block-Krylov Ritz space with applications of F and P_0 only; it
    never materializes either operator.  All variants apply an SPD rank-q update
    during PCG.  Spectral construction is a setup operation and is never
    included in the reported solve-only time.

    NOTE: the bundled model
        filedata/onnx_models/model_GeometryConditionedLinearOperator_best_YetiSchurTransformer.onnx
    was retrained on the yeti domain's 21 patches under the current
    --SquareDiscretization=global default at degree 2 / 2 refinements
    (Nmax=304, Smax=48). Using a coarser/finer discretization, a different
    degree, or --SquareDiscretization off (native, non-square patches) may
    produce per-patch (N, S) that this model was not trained for -- values
    exceeding Nmax/Smax trigger the padding-capacity GISMO_ENSURE below;
    values well below it will still run but are out-of-distribution for
    the model.

    Model contract: this file requires a model exposing the specific
    4-output decomposition below (NOT a generic single-output model):

        input  'input'    : float[1, Smax]     <-- residual on skeleton
                                                     DOFs (f), zero-padded
                                                     from the patch's
                                                     actual S <= Smax
        input  'obj.1'    : float[1, Nmax, 4]  <-- geometry features per
                                                     free local DOF
                                                     (x, y, z, w),
                                                     zero-padded from
                                                     N <= Nmax
                                                     x,y,z : physical coords
                                                     w     : NURBS weight
                                                             (=1 for
                                                             B-splines)
        output 'u'        : float[1, Smax]     <-- preconditioned vector
        output 'Q'        : float[1, Smax, H]  <-- attention weights
        output 'K_scaled' : float[1, Smax, H]  <-- scaled keys
        output 'epsilon'  : float[]             <-- scalar residual-skip
                                                     coefficient

    where u = Q @ (K_scaled^T @ f) + epsilon * f, and Q/K_scaled/epsilon
    depend only on the geometry input ('obj.1'), NOT on f. This identity is
    cross-checked against the model output during setup.
    H (the head count) is read from the model's own 'Q' output shape, not
    hardcoded.

    Because of this, each patch's Q/K_scaled/epsilon are computed ONCE
    during setup (computeCachedSchurTensors, using one random probe f
    purely to cross-check the formula against the model's own 'u' output)
    and cached in a gsCachedNeuralSchurOp, which does only two small dense
    matvecs per apply() -- no ONNX Run() during the CG solve at all.

    Build: requires ONNX Runtime; configure with
        cmake -DONNXRUNTIME_ROOT=/path/to/onnxruntime ..
    Files matching *_nn_example.cpp are skipped automatically otherwise.

    Author(s): M. Ghiotto
*/

#include <ctime>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <set>
#include <vector>
#include <gismo.h>
#include "gsNeuralPrec.h"
#include "gsBenchDiscretization.h"
#include "gsParallelPatchOp.h"
#include "gsTraceCachedIetiOp.h"

namespace gismo {

// Setup batching is independent of the fixed mathematical preconditioner.
static index_t setupBlockSize=32;
static bool repairGlobalMetric=false; // enabled by default after parsing below
static std::string globalSpectralTarget="unity";
static real_t globalSelectionRatio=1;
static bool parallelGlobalProducts=false;
static bool neuralSIMD=false;
static bool fuseNeuralProducts=false;

static real_t spectralTarget(const gsMatrix<>& values,real_t threshold)
{
    std::vector<real_t> positive;
    for (index_t i=0; i<values.size(); ++i)
        if (values(i)>threshold)positive.push_back(values(i));
    if (globalSpectralTarget=="unity" || positive.empty())return 1;
    std::sort(positive.begin(),positive.end());
    if (globalSpectralTarget=="midrange")
        return std::sqrt(positive.front()*positive.back());
    const size_t m=positive.size()/2;
    return positive.size()%2 ? positive[m]:std::sqrt(positive[m-1]*positive[m]);
}

/// @brief Build the (4 x n_free) per-free-DOF geometry feature matrix for
/// patch k, where n_free is the number of DOFs left after Dirichlet
/// elimination (matches ieti_dataset_generation_example.cpp's "zeta").
///
/// Rows are (x, y, z, w):
///   x,y,z : physical coordinates of the basis function's Greville abscissa
///           (z = 0 in 2D);
///   w     : NURBS weight, = 1 for B-spline geometries.
///
/// Columns are ordered by free-dof index (0 .. n_free-1), NOT by raw local
/// basis index -- Dirichlet-eliminated basis functions are skipped
/// entirely, exactly as in the training data.
///
/// The (4 x n_free) column-major layout matches an ONNX [1, n_free, 4]
/// row-major tensor (per-DOF feature vectors contiguous in memory), which
/// is what gsNeuralPrec::setAuxiliaryInput expects.
template <class T>
gsMatrix<T> computePatchGeometryFeatures(const gsMultiPatch<T> & mp,
                                         const gsMultiBasis<T> & mb,
                                         const gsDofMapper & dofMapperLocal,
                                         index_t k)
{
    gsMatrix<T> anchors = mb[k].anchors();         // (paramDim, n_basis)
    gsMatrix<T> phys;
    mp.patch(k).eval_into(anchors, phys);          // (geoDim, n_basis)

    gsMatrix<T> features = gsMatrix<T>::Zero(4, dofMapperLocal.freeSize());
    for (index_t j = 0; j < mb[k].size(); ++j)
    {
        if (!dofMapperLocal.is_free(j, 0))
            continue;
        const index_t i = dofMapperLocal.index(j, 0);
        features(0, i) = phys(0, j);
        features(1, i) = (phys.rows() > 1) ? phys(1, j) : T(0);
        features(2, i) = (phys.rows() > 2) ? phys(2, j) : T(0);
        features(3, i) = mb[k].isRational()
                       ? mb[k].weights()(j, 0)
                       : T(1);
    }
    return features;
}

/// @brief The three per-patch tensors cached from one forward pass of the
/// model, sufficient to reproduce u = Q @ (K_scaled^T @ f) + epsilon * f
/// for any f, without ever calling the model again.
template <class T>
struct gsCachedSchurTensors
{
    gsMatrix<T> Q_T;          // (n_heads x maxSkeleton), == Q^T
    gsMatrix<T> K_scaled_T;   // (n_heads x maxSkeleton), == K_scaled^T
    T           epsilon;
};

/// @brief Runs the model ONCE for one patch's geometry to extract and cache
/// Q, K_scaled, epsilon (verified independent of the residual input), and
/// cross-checks that u = Q @ (K_scaled^T @ f) + epsilon * f reproduces the
/// model's own 'u' output for a random probe f, within `tol`. Throws
/// (naming `patchIndex`) if the cross-check fails.
///
/// `featuresPadded` is the (4 x maxLocal) geometry tensor, already
/// zero-padded (see computePatchGeometryFeatures), in the same layout
/// gsNeuralPrec::setAuxiliaryInput used to expect. `maxSkeleton`/`nHeads`
/// are read once in main() from the model's declared input/output shapes.
template <class T>
gsCachedSchurTensors<T> computeCachedSchurTensors(
    typename gsNeuralModel<T>::Ptr model,
    const std::string & inputName, const std::string & auxName,
    const std::string & outputName, const std::string & qName,
    const std::string & kName, const std::string & epsName,
    const gsMatrix<T> & featuresPadded,
    index_t maxSkeleton, index_t nSkeleton, index_t nHeads,
    T tol, index_t patchIndex)
{
    Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // Random (non-zero) probe residual: Q/K_scaled/epsilon are geometry-only
    // (verified independent of 'input' -- see the design doc), so any
    // nontrivial vector works here. It exists only to make the cross-check
    // below non-vacuous; its value has no bearing on the cached tensors.
    gsMatrix<T> fProbe(maxSkeleton, 1);
    fProbe.setRandom();

    std::vector<float> fBuf(static_cast<size_t>(maxSkeleton));
    for (index_t i = 0; i < maxSkeleton; ++i)
        fBuf[static_cast<size_t>(i)] = static_cast<float>(fProbe(i, 0));

    std::vector<float> auxBuf(static_cast<size_t>(featuresPadded.size()));
    for (index_t i = 0; i < featuresPadded.size(); ++i)
        auxBuf[static_cast<size_t>(i)] = static_cast<float>(featuresPadded.data()[i]);

    std::vector<int64_t> fShape   = { 1, maxSkeleton };
    std::vector<int64_t> auxShape = { 1, featuresPadded.cols(), featuresPadded.rows() };

    Ort::Value inF = Ort::Value::CreateTensor<float>(
        memInfo, fBuf.data(), fBuf.size(), fShape.data(), fShape.size());
    Ort::Value inAux = Ort::Value::CreateTensor<float>(
        memInfo, auxBuf.data(), auxBuf.size(), auxShape.data(), auxShape.size());

    const char * inputNamesArr[]  = { inputName.c_str(), auxName.c_str() };
    const char * outputNamesArr[] = { outputName.c_str(), qName.c_str(), kName.c_str(), epsName.c_str() };
    Ort::Value inputs[] = { std::move(inF), std::move(inAux) };

    auto outputs = model->session().Run(
        Ort::RunOptions{nullptr},
        inputNamesArr, inputs, 2,
        outputNamesArr, 4);

    const float * uPtr   = outputs[0].template GetTensorData<float>();
    const float * qPtr   = outputs[1].template GetTensorData<float>();
    const float * kPtr   = outputs[2].template GetTensorData<float>();
    const float   epsVal = *outputs[3].template GetTensorData<float>();

    // Q and K_scaled are [1, Smax, H] row-major in ONNX (Smax rows of H
    // contiguous values each). Filling a (H x Smax) column-major gsMatrix
    // directly from that flat buffer lands each ONNX row in one column,
    // which is exactly the transpose -- same reshape trick as
    // neuralPrec_nn_example.cpp, so these ARE Q^T / K_scaled^T already.
    gsMatrix<T> Q_T(nHeads, maxSkeleton), K_scaled_T(nHeads, maxSkeleton);
    for (index_t i = 0; i < nHeads * maxSkeleton; ++i)
    {
        Q_T.data()[i]        = static_cast<T>(qPtr[i]);
        K_scaled_T.data()[i] = static_cast<T>(kPtr[i]);
    }

    gsMatrix<T> Kt_f     = K_scaled_T * fProbe;                  // (H x Smax)*(Smax x1)
    gsMatrix<T> Qf       = Q_T.transpose() * Kt_f;               // (Smax x H)*(H x1)
    gsMatrix<T> u_manual = (Qf + static_cast<T>(epsVal) * fProbe).topRows(nSkeleton);

    gsMatrix<T> u_model(nSkeleton, 1);
    for (index_t i = 0; i < nSkeleton; ++i)
        u_model(i, 0) = static_cast<T>(uPtr[i]);

    const T maxErr = (u_manual - u_model).cwiseAbs().maxCoeff();
    gsInfo << "  patch " << patchIndex << ": cached-formula cross-check max error = " << maxErr << "\n";
    GISMO_ENSURE(maxErr < tol,
        "computeCachedSchurTensors: patch " << patchIndex
        << ": cached-formula cross-check failed, max |u_manual - u_model| = "
        << maxErr << " exceeds tolerance " << tol
        << ". The model's Q/K_scaled/epsilon decomposition may not match "
        "the assumed formula for this patch.");

    return gsCachedSchurTensors<T>{ std::move(Q_T), std::move(K_scaled_T), static_cast<T>(epsVal) };
}

/// @brief Batch the setup-only ONNX evaluation across patch geometries.
///
/// Dynamic-batch exports amortize ONNX Runtime dispatch and transformer-weight
/// reads over many subdomains.  The returned tensors are still stored per
/// patch, and no ONNX call occurs during the Krylov solve.  A static-batch
/// legacy model remains supported by selecting batchSize=1.
template <class T>
std::vector<gsCachedSchurTensors<T> > computeCachedSchurTensorsBatch(
    typename gsNeuralModel<T>::Ptr model,
    const std::string & inputName, const std::string & auxName,
    const std::string & outputName, const std::string & qName,
    const std::string & kName, const std::string & epsName,
    const std::vector<gsMatrix<T> > & paddedFeatures,
    const std::vector<index_t> & skeletonSizes,
    index_t maxSkeleton, index_t nHeads,
    index_t batchSize, T tol)
{
    GISMO_ENSURE(paddedFeatures.size() == skeletonSizes.size(),
        "Batched neural setup received inconsistent patch metadata.");
    GISMO_ENSURE(batchSize > 0,
        "Batched neural setup requires a positive batch size.");
    std::vector<gsCachedSchurTensors<T> > result(paddedFeatures.size());
    if (paddedFeatures.empty()) return result;

    const index_t maxLocal = paddedFeatures.front().cols();
    for (size_t patch = 0; patch < paddedFeatures.size(); ++patch)
        GISMO_ENSURE(paddedFeatures[patch].rows() == 4
                  && paddedFeatures[patch].cols() == maxLocal,
            "Batched neural setup: inconsistent padded geometry shape.");

    Ort::MemoryInfo memInfo =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char * inputNamesArr[] = { inputName.c_str(), auxName.c_str() };
    const char * outputNamesArr[] = {
        outputName.c_str(), qName.c_str(), kName.c_str(), epsName.c_str()
    };

    for (size_t begin = 0; begin < paddedFeatures.size();
         begin += static_cast<size_t>(batchSize))
    {
        const index_t currentBatch = static_cast<index_t>(std::min<size_t>(
            static_cast<size_t>(batchSize), paddedFeatures.size() - begin));
        std::vector<float> fBuf(
            static_cast<size_t>(currentBatch * maxSkeleton));
        std::vector<float> auxBuf(
            static_cast<size_t>(currentBatch * maxLocal * 4));
        std::vector<gsMatrix<T> > probes(static_cast<size_t>(currentBatch));
        for (index_t localPatch = 0; localPatch < currentBatch; ++localPatch)
        {
            probes[static_cast<size_t>(localPatch)].setRandom(maxSkeleton, 1);
            const gsMatrix<T> & features =
                paddedFeatures[begin + static_cast<size_t>(localPatch)];
            for (index_t i = 0; i < maxSkeleton; ++i)
                fBuf[static_cast<size_t>(localPatch * maxSkeleton + i)] =
                    static_cast<float>(
                        probes[static_cast<size_t>(localPatch)](i, 0));
            for (index_t i = 0; i < features.size(); ++i)
                auxBuf[static_cast<size_t>(
                    localPatch * features.size() + i)] =
                    static_cast<float>(features.data()[i]);
        }

        std::vector<int64_t> fShape = { currentBatch, maxSkeleton };
        std::vector<int64_t> auxShape = { currentBatch, maxLocal, 4 };
        Ort::Value inF = Ort::Value::CreateTensor<float>(
            memInfo, fBuf.data(), fBuf.size(),
            fShape.data(), fShape.size());
        Ort::Value inAux = Ort::Value::CreateTensor<float>(
            memInfo, auxBuf.data(), auxBuf.size(),
            auxShape.data(), auxShape.size());
        Ort::Value inputs[] = { std::move(inF), std::move(inAux) };
        auto outputs = model->session().Run(
            Ort::RunOptions{nullptr},
            inputNamesArr, inputs, 2,
            outputNamesArr, 4);

        const float * uPtr = outputs[0].template GetTensorData<float>();
        const float * qPtr = outputs[1].template GetTensorData<float>();
        const float * kPtr = outputs[2].template GetTensorData<float>();
        const float epsVal = *outputs[3].template GetTensorData<float>();
        for (index_t localPatch = 0; localPatch < currentBatch; ++localPatch)
        {
            const size_t patch = begin + static_cast<size_t>(localPatch);
            gsMatrix<T> Q_T(nHeads, maxSkeleton);
            gsMatrix<T> K_scaled_T(nHeads, maxSkeleton);
            const size_t factorOffset = static_cast<size_t>(
                localPatch * maxSkeleton * nHeads);
            for (index_t i = 0; i < nHeads * maxSkeleton; ++i)
            {
                Q_T.data()[i] = static_cast<T>(
                    qPtr[factorOffset + static_cast<size_t>(i)]);
                K_scaled_T.data()[i] = static_cast<T>(
                    kPtr[factorOffset + static_cast<size_t>(i)]);
            }

            const gsMatrix<T> & probe =
                probes[static_cast<size_t>(localPatch)];
            const gsMatrix<T> manual =
                (Q_T.transpose() * (K_scaled_T * probe)
                 + static_cast<T>(epsVal) * probe)
                .topRows(skeletonSizes[patch]);
            gsMatrix<T> modelOutput(skeletonSizes[patch], 1);
            const size_t outputOffset =
                static_cast<size_t>(localPatch * maxSkeleton);
            for (index_t i = 0; i < skeletonSizes[patch]; ++i)
                modelOutput(i, 0) = static_cast<T>(
                    uPtr[outputOffset + static_cast<size_t>(i)]);
            const T maxError =
                (manual - modelOutput).cwiseAbs().maxCoeff();
            GISMO_ENSURE(maxError < tol,
                "Batched cached-formula cross-check failed for patch "
                << patch << ": " << maxError << " >= " << tol << ".");
            result[patch] = gsCachedSchurTensors<T>{
                std::move(Q_T), std::move(K_scaled_T),
                static_cast<T>(epsVal)
            };
        }
    }
    return result;
}

/// @brief Zero-pads a patch's actual skeleton-sized residual up to the
/// model's fixed max skeleton size, applies the cached
/// u = Q @ (K_scaled^T @ f) + epsilon * f formula, and truncates the
/// result back down -- see computeCachedSchurTensors above for where
/// Q/K_scaled/epsilon come from. No ONNX Run() ever happens here.
template <class T>
class gsCachedNeuralSchurOp : public gsLinearOperator<T>
{
public:
    typedef memory::shared_ptr<gsCachedNeuralSchurOp> Ptr;

    gsCachedNeuralSchurOp(gsCachedSchurTensors<T> tensors,
                         index_t maxSkeleton, index_t nSkeleton,
                         T jacobiBlend = T(0),
                         gsMatrix<T> jacobiDiagonal = gsMatrix<T>())
    : m_t(std::move(tensors)), m_maxSkeleton(maxSkeleton), m_nSkeleton(nSkeleton),
      m_jacobiBlend(jacobiBlend), m_jacobiDiagonal(std::move(jacobiDiagonal))
    {
        GISMO_ENSURE(m_nSkeleton <= m_maxSkeleton,
            "gsCachedNeuralSchurOp: patch skeleton size " << m_nSkeleton
            << " exceeds the model's maximum of " << m_maxSkeleton
            << ". Use a coarser discretization or a model trained with a "
            "larger maximum skeleton size.");
        GISMO_ENSURE(m_jacobiBlend >= T(0) && m_jacobiBlend <= T(1),
            "gsCachedNeuralSchurOp: Jacobi blend must lie in [0,1].");
        GISMO_ENSURE(m_jacobiBlend == T(0)
                  || (m_jacobiDiagonal.rows() == m_nSkeleton
                      && m_jacobiDiagonal.cols() == 1),
            "gsCachedNeuralSchurOp: Jacobi diagonal has the wrong size.");
    }

    void apply(const gsMatrix<T> & input, gsMatrix<T> & x) const override
    {
        GISMO_ASSERT(input.rows() == m_nSkeleton,
            "gsCachedNeuralSchurOp::apply: expected " << m_nSkeleton
            << " skeleton entries, got " << input.rows());

        // Zero injection and truncation are exact: inactive columns never
        // contribute. Support multiple RHS without constructing padded arrays.
        gsMatrix<T> coefficients;
        coefficients.noalias()=m_t.K_scaled_T.leftCols(m_nSkeleton)*input;
        x.noalias()=m_t.Q_T.leftCols(m_nSkeleton).transpose()*coefficients;
        x.noalias()+=m_t.epsilon*input;
        if (m_jacobiBlend > T(0))
            x = (T(1) - m_jacobiBlend) * x
              + m_jacobiBlend
                * (m_jacobiDiagonal.asDiagonal()*input);
    }

    index_t rows() const override { return m_nSkeleton; }
    index_t cols() const override { return m_nSkeleton; }

private:
    gsCachedSchurTensors<T> m_t;
    index_t m_maxSkeleton, m_nSkeleton;
    T m_jacobiBlend;
    gsMatrix<T> m_jacobiDiagonal;
};

/// @brief Add exact generalized-eigenmode corrections to a cached SPD model.
///
/// If S v_i = lambda_i M v_i and v_i^T M v_j = delta_ij, then
///
///   M_corr = M + (M V) diag(lambda_i - 1) (M V)^T
///
/// agrees with S on every selected v_i and remains SPD for lambda_i > 0.
/// Its repeated application adds only two thin dense products; materializing
/// S and solving the tiny generalized eigenproblem are setup-only operations.
template <class T>
class gsSpectrallyCorrectedSchurOp : public gsLinearOperator<T>
{
public:
    typedef memory::shared_ptr<gsSpectrallyCorrectedSchurOp> Ptr;

    gsSpectrallyCorrectedSchurOp(typename gsLinearOperator<T>::Ptr base,
                                 gsMatrix<T> correctionBasis,
                                 gsMatrix<T> correctionWeights)
    : m_base(std::move(base)), m_W(std::move(correctionBasis)),
      m_weightedW()
    {
        GISMO_ENSURE(m_base, "gsSpectrallyCorrectedSchurOp: null base operator.");
        GISMO_ENSURE(m_W.rows() == m_base->rows()
                  && m_W.cols() == correctionWeights.rows()
                  && correctionWeights.cols() == 1,
            "gsSpectrallyCorrectedSchurOp: inconsistent correction dimensions.");
        // Fold the diagonal weights into one basis once during setup.  The
        // solve then needs exactly two allocation-light GEMV/GEMM products,
        // with no per-application column scaling expression.
        m_weightedW = m_W;
        for (index_t column = 0; column < m_weightedW.cols(); ++column)
            m_weightedW.col(column) *= correctionWeights(column, 0);
        if ((parallelGlobalProducts && m_W.rows()>=512) || neuralSIMD || fuseNeuralProducts
            || dynamic_cast<const gsAssembledInterfaceOp<T>*>(m_base.get()))
        {
            m_weightedRows=m_weightedW;
            m_weightedW.resize(0,0); // retain two thin factors, not three
        }
    }

    void apply(const gsMatrix<T> & input, gsMatrix<T> & output) const override
    {
        if(fuseNeuralProducts && m_W.cols()>0)
        {
            const auto* parallel=dynamic_cast<const gsParallelPatchOp<T>*>(m_base.get());
            if(parallel)
            {
                parallel->applyWithCorrection(input,output,m_W,m_weightedRows,neuralSIMD);return;
            }
        }
        const auto* assembled=dynamic_cast<const gsAssembledInterfaceOp<T>*>(m_base.get());
        if(assembled && input.cols()==1 && m_W.cols()>0)
        {
            output.resize(input.rows(),1);gsMatrix<T> coefficients(m_W.cols(),1);
#           pragma omp parallel
            {
#               pragma omp for schedule(static)
                for(index_t j=0;j<m_W.cols();++j)coefficients(j,0)=m_W.col(j).dot(input.col(0));
#               pragma omp for schedule(static)
                for(index_t i=0;i<input.rows();++i)
                {
                    const T correction=m_weightedRows.rows()>0
                        ? m_weightedRows.row(i).dot(coefficients.col(0))
                        : m_weightedW.row(i).dot(coefficients.col(0));
                    output(i,0)=assembled->rowApply(i,input.data())+correction;
                }
            }
            return;
        }
        m_base->apply(input, output);
        if (m_W.cols() == 0) return;
        gsMatrix<T> coefficients(m_W.cols(), input.cols());
        if (m_weightedRows.rows()>0 && input.cols()==1)
        {
            // Independent coarse dot products and output rows. Row-major
            // storage makes both loops contiguous and permits vectorization.
#           pragma omp parallel
            {
#               pragma omp for schedule(static)
                for (index_t j=0; j<m_W.cols(); ++j)
                    coefficients(j,0)=neuralSIMD ? neural_arithmetic::dot(m_W.col(j).data(),input.data(),m_W.rows()):m_W.col(j).dot(input.col(0));
#               pragma omp for schedule(static)
                for (index_t i=0; i<m_W.rows(); ++i)
                    output(i,0)+=neuralSIMD ? neural_arithmetic::dot(m_weightedRows.row(i).data(),coefficients.data(),m_W.cols()):m_weightedRows.row(i).dot(coefficients.col(0));
            }
            return;
        }
        coefficients.noalias() = m_W.transpose() * input;
        if (m_weightedRows.rows()>0)output.noalias() += m_weightedRows * coefficients;
        else output.noalias() += m_weightedW * coefficients;
    }

    index_t rows() const override { return m_base->rows(); }
    index_t cols() const override { return m_base->cols(); }

private:
    typename gsLinearOperator<T>::Ptr m_base;
    gsMatrix<T> m_W;
    gsMatrix<T> m_weightedW;
    gsEigen::Matrix<T,gsEigen::Dynamic,gsEigen::Dynamic,gsEigen::RowMajor> m_weightedRows;
};

template <class T>
class gsDenseCachedSchurOp : public gsLinearOperator<T>
{
public:
    typedef memory::shared_ptr<gsDenseCachedSchurOp> Ptr;

    explicit gsDenseCachedSchurOp(gsMatrix<T> matrix)
    : m_matrix(std::move(matrix))
    {
        GISMO_ENSURE(m_matrix.rows() == m_matrix.cols(),
            "gsDenseCachedSchurOp: matrix must be square.");
        if(neuralSIMD)m_rows=m_matrix;
    }

    void apply(const gsMatrix<T> & input, gsMatrix<T> & output) const override
    {
        if(m_rows.rows()>0 && input.cols()==1)
        {
            output.resize(rows(),1);
            neural_arithmetic::gemvRows(m_rows.data(),input.data(),output.data(),rows(),cols());
        }
        else output.noalias() = m_matrix * input;
    }

    index_t rows() const override { return m_matrix.rows(); }
    index_t cols() const override { return m_matrix.cols(); }

    const gsMatrix<T>& matrix() const { return m_matrix; }

private:
    gsMatrix<T> m_matrix;
    gsEigen::Matrix<T,gsEigen::Dynamic,gsEigen::Dynamic,gsEigen::RowMajor> m_rows;
};

/// @brief Lift a coarse, cached neural Schur operator to a finer skeleton.
///
/// The columns of `prolongation` are orthonormal and span the coarse modes on
/// the fine skeleton.  Only the learned low-rank part is projected; epsilon*I
/// is applied on the complete fine space.  Consequently, modes outside the
/// coarse range remain positive instead of falling into the nullspace:
///
///   S_f = P Q_c K_c^T P^T + epsilon I_f.
template <class T>
class gsProjectedCachedNeuralSchurOp : public gsLinearOperator<T>
{
public:
    typedef memory::shared_ptr<gsProjectedCachedNeuralSchurOp> Ptr;

    gsProjectedCachedNeuralSchurOp(gsCachedSchurTensors<T> tensors,
                                   gsMatrix<T> prolongation,
                                   index_t nCoarseSkeleton,
                                   gsMatrix<T> jacobiDiagonal = gsMatrix<T>())
    : m_t(std::move(tensors)), m_P(std::move(prolongation)),
      m_nCoarseSkeleton(nCoarseSkeleton),
      m_jacobiDiagonal(std::move(jacobiDiagonal))
    {
        GISMO_ENSURE(m_nCoarseSkeleton <= m_t.Q_T.cols()
                  && m_nCoarseSkeleton <= m_t.K_scaled_T.cols(),
            "gsProjectedCachedNeuralSchurOp: coarse skeleton exceeds the "
            "cached model capacity.");
        GISMO_ENSURE(m_P.cols() == m_nCoarseSkeleton,
            "gsProjectedCachedNeuralSchurOp: projector has " << m_P.cols()
            << " columns, expected " << m_nCoarseSkeleton << ".");
        GISMO_ENSURE(m_jacobiDiagonal.size() == 0
                  || (m_jacobiDiagonal.rows() == m_P.rows()
                      && m_jacobiDiagonal.cols() == 1),
            "gsProjectedCachedNeuralSchurOp: Jacobi diagonal has the wrong size.");
    }

    void apply(const gsMatrix<T> & input, gsMatrix<T> & x) const override
    {
        GISMO_ASSERT(input.rows() == m_P.rows(),
            "gsProjectedCachedNeuralSchurOp::apply: expected " << m_P.rows()
            << " fine-skeleton entries, got " << input.rows());

        const gsMatrix<T> coarseInput = m_P.transpose() * input;
        const gsMatrix<T> latent =
            m_t.K_scaled_T.leftCols(m_nCoarseSkeleton) * coarseInput;
        gsMatrix<T> coarseResult =
            m_t.Q_T.leftCols(m_nCoarseSkeleton).transpose() * latent;
        if (m_jacobiDiagonal.size() == 0)
        {
            // Epsilon stabilizes every unresolved fine mode.
            x = m_P * coarseResult + m_t.epsilon * input;
        }
        else
        {
            // Two-level form: the complete learned operator acts on the coarse
            // range and a stiffness-Jacobi smoother acts on its orthogonal
            // complement.  Projecting the smoothed vector once more keeps the
            // two contributions decoupled and the resulting operator symmetric.
            coarseResult += m_t.epsilon * coarseInput;
            gsMatrix<T> fineHigh = input - m_P * coarseInput;
            gsMatrix<T> smoothHigh = m_jacobiDiagonal.asDiagonal()*fineHigh;
            smoothHigh -= m_P * (m_P.transpose() * smoothHigh);
            x = m_P * coarseResult + smoothHigh;
        }
    }

    index_t rows() const override { return m_P.rows(); }
    index_t cols() const override { return m_P.rows(); }

private:
    gsCachedSchurTensors<T> m_t;
    gsMatrix<T> m_P;
    index_t m_nCoarseSkeleton;
    gsMatrix<T> m_jacobiDiagonal;
};

template <class T>
gsMatrix<T> skeletonCoordinates(const gsMatrix<T> & features,
                                const std::vector<index_t> & skeletonDofs)
{
    gsMatrix<T> coordinates(static_cast<index_t>(skeletonDofs.size()), 3);
    for (index_t i = 0; i < coordinates.rows(); ++i)
        coordinates.row(i) = features.col(skeletonDofs[static_cast<size_t>(i)]).head(3).transpose();
    return coordinates;
}

/// @brief Construct an orthonormal coarse-to-fine projector from physical
/// skeleton coordinates.  `nearest` uses one coarse neighbour per fine DOF;
/// `idw` uses inverse-distance interpolation with `neighbors` neighbours.
/// Orthonormalizing C as P=C(C^T C)^(-1/2) prevents refinement-dependent
/// amplification and makes PP^T an Euclidean orthogonal projector.
template <class T>
gsMatrix<T> makeCoordinateProjector(const gsMatrix<T> & fineCoordinates,
                                    const gsMatrix<T> & coarseCoordinates,
                                    const std::string & kind,
                                    index_t neighbors,
                                    T power,
                                    index_t patchIndex)
{
    const index_t nFine = fineCoordinates.rows();
    const index_t nCoarse = coarseCoordinates.rows();
    GISMO_ENSURE(nFine >= nCoarse,
        "makeCoordinateProjector: patch " << patchIndex << " has " << nFine
        << " fine skeleton DOFs but " << nCoarse << " model-level DOFs. "
        "Choose a model discretization no finer than the solve discretization.");
    GISMO_ENSURE(kind == "nearest" || kind == "idw",
        "Unknown --NeuralTransfer '" << kind << "'. Use native, nearest, or idw.");

    neighbors = kind == "nearest" ? 1 : std::max<index_t>(1, std::min(neighbors, nCoarse));
    gsMatrix<T> interpolation = gsMatrix<T>::Zero(nFine, nCoarse);
    const T exactTolerance = T(100) * std::numeric_limits<T>::epsilon();

    for (index_t i = 0; i < nFine; ++i)
    {
        std::vector<std::pair<T, index_t> > distances;
        distances.reserve(static_cast<size_t>(nCoarse));
        for (index_t j = 0; j < nCoarse; ++j)
            distances.push_back(std::make_pair(
                (fineCoordinates.row(i) - coarseCoordinates.row(j)).norm(), j));
        std::partial_sort(distances.begin(), distances.begin() + neighbors,
                          distances.end());

        if (distances[0].first <= exactTolerance || kind == "nearest")
        {
            interpolation(i, distances[0].second) = T(1);
            continue;
        }

        T weightSum = T(0);
        for (index_t q = 0; q < neighbors; ++q)
        {
            const T weight = T(1) / std::pow(distances[static_cast<size_t>(q)].first, power);
            interpolation(i, distances[static_cast<size_t>(q)].second) = weight;
            weightSum += weight;
        }
        interpolation.row(i) /= weightSum;
    }

    const gsMatrix<T> gram = interpolation.transpose() * interpolation;
    gsEigen::SelfAdjointEigenSolver<typename gsMatrix<T>::Base> eig(gram);
    GISMO_ENSURE(eig.info() == gsEigen::Success,
        "makeCoordinateProjector: eigensolve failed for patch " << patchIndex << ".");
    const T maxEigenvalue = eig.eigenvalues().maxCoeff();
    const T threshold = std::max<T>(T(1e-12), T(1e-10) * maxEigenvalue);
    GISMO_ENSURE(eig.eigenvalues().minCoeff() > threshold,
        "makeCoordinateProjector: rank-deficient " << kind << " interpolation on patch "
        << patchIndex << " (smallest Gram eigenvalue "
        << eig.eigenvalues().minCoeff() << "). Try --ProjectorNeighbors 4 or larger.");

    gsMatrix<T> inverseSqrt =
        eig.eigenvalues().array().sqrt().inverse().matrix().asDiagonal();
    inverseSqrt =
        eig.eigenvectors() * inverseSqrt * eig.eigenvectors().transpose();
    gsMatrix<T> projector = interpolation * inverseSqrt;
    const T defect = (projector.transpose() * projector
                    - gsMatrix<T>::Identity(nCoarse, nCoarse)).norm();
    gsInfo << "  patch " << patchIndex << ": " << kind << " projector "
           << nFine << "x" << nCoarse << ", ||P^T P-I||_F=" << defect << "\n";
    return projector;
}

/// @brief Exact nested B-spline prolongation restricted to skeleton DOFs.
///
/// `uniformRefine_withTransfer` returns the canonical coefficient embedding
/// on the full tensor-product basis.  The IETI local operators use only free
/// DOFs, so map the fine and coarse skeleton indices back to their raw basis
/// indices before extracting the trace-to-trace block.
template <class T>
gsMatrix<T> makeNestedSkeletonProlongation(
    const gsBasis<T> & coarseBasis,
    const gsDofMapper & coarseMapper,
    const std::vector<index_t> & coarseSkeleton,
    const gsBasis<T> & fineBasis,
    const gsDofMapper & fineMapper,
    const std::vector<index_t> & fineSkeleton,
    index_t refinementSteps,
    index_t patchIndex)
{
    GISMO_ENSURE(refinementSteps > 0,
        "makeNestedSkeletonProlongation: refinementSteps must be positive.");

    typename gsBasis<T>::uPtr refined = coarseBasis.clone();
    gsSparseMatrix<T, RowMajor> total(
        coarseBasis.size(), coarseBasis.size());
    total.setIdentity();
    for (index_t step = 0; step < refinementSteps; ++step)
    {
        gsSparseMatrix<T, RowMajor> oneStep;
        refined->uniformRefine_withTransfer(oneStep, 1, 1);
        total = oneStep * total;
    }
    GISMO_ENSURE(refined->size() == fineBasis.size(),
        "makeNestedSkeletonProlongation: patch " << patchIndex
        << " refined coarse basis has size " << refined->size()
        << ", but fine basis has size " << fineBasis.size() << ".");

    auto rawIndex = [patchIndex](
        const gsDofMapper & mapper, index_t basisSize, index_t freeIndex,
        const char * level)
        {
            for (index_t raw = 0; raw < basisSize; ++raw)
                if (mapper.is_free(raw, 0)
                    && mapper.index(raw, 0) == freeIndex)
                    return raw;
            GISMO_ERROR("makeNestedSkeletonProlongation: patch "
                << patchIndex << " cannot map " << level
                << " free DOF " << freeIndex << " to a raw basis index.");
        };

    gsMatrix<T> prolongation(
        static_cast<index_t>(fineSkeleton.size()),
        static_cast<index_t>(coarseSkeleton.size()));
    for (index_t i = 0; i < prolongation.rows(); ++i)
    {
        const index_t fineRaw = rawIndex(
            fineMapper, fineBasis.size(),
            fineSkeleton[static_cast<size_t>(i)], "fine");
        for (index_t j = 0; j < prolongation.cols(); ++j)
        {
            const index_t coarseRaw = rawIndex(
                coarseMapper, coarseBasis.size(),
                coarseSkeleton[static_cast<size_t>(j)], "coarse");
            prolongation(i, j) = total.coeff(fineRaw, coarseRaw);
        }
    }
    const gsMatrix<T> gram = prolongation.transpose() * prolongation;
    gsEigen::SelfAdjointEigenSolver<typename gsMatrix<T>::Base> eig(gram);
    GISMO_ENSURE(eig.info() == gsEigen::Success,
        "makeNestedSkeletonProlongation: eigensolve failed for patch "
        << patchIndex << ".");
    const T maxEigenvalue = eig.eigenvalues().maxCoeff();
    const T threshold = std::max<T>(T(1e-12), T(1e-10) * maxEigenvalue);
    GISMO_ENSURE(eig.eigenvalues().minCoeff() > threshold,
        "makeNestedSkeletonProlongation: rank-deficient trace prolongation "
        "on patch " << patchIndex << " (smallest Gram eigenvalue "
        << eig.eigenvalues().minCoeff() << ").");
    gsMatrix<T> inverseSqrt =
        eig.eigenvalues().array().sqrt().inverse().matrix().asDiagonal();
    inverseSqrt =
        eig.eigenvectors() * inverseSqrt * eig.eigenvectors().transpose();
    gsMatrix<T> projector = prolongation * inverseSqrt;
    const T defect = (projector.transpose() * projector
                    - gsMatrix<T>::Identity(
                        projector.cols(), projector.cols())).norm();
    gsInfo << "  patch " << patchIndex << ": nested B-spline prolongation "
           << prolongation.rows() << "x" << prolongation.cols()
           << ", ||P^T P-I||_F=" << defect << "\n";
    return projector;
}

/// @brief Basis-aware coarse-to-fine trace projector.
///
/// The coordinate-only IDW transfer ignores the spline trace spaces.  Here
/// the coarse basis functions are represented in the target basis by
/// collocation at the target Greville abscissae.  The representation is exact
/// for nested spaces and is the Greville interpolation projection after
/// degree changes.  Restricting the full coefficient map to the free skeleton
/// gives a trace-to-trace map; only its range is used, so Euclidean
/// orthonormalisation removes coefficient scaling without changing that range.
template <class T>
gsMatrix<T> makeBasisSkeletonProjector(
    const gsBasis<T> & coarseBasis,
    const gsDofMapper & coarseMapper,
    const std::vector<index_t> & coarseSkeleton,
    const gsBasis<T> & fineBasis,
    const gsDofMapper & fineMapper,
    const std::vector<index_t> & fineSkeleton,
    index_t patchIndex)
{
    const gsMatrix<T> points = fineBasis.anchors();
    const gsMatrix<T> fineCollocation =
        gsMatrix<T>(fineBasis.collocationMatrix(points));
    const gsMatrix<T> coarseCollocation =
        gsMatrix<T>(coarseBasis.collocationMatrix(points));
    GISMO_ENSURE(fineCollocation.rows() == fineCollocation.cols()
              && fineCollocation.rows() == fineBasis.size()
              && coarseCollocation.rows() == fineBasis.size()
              && coarseCollocation.cols() == coarseBasis.size(),
        "makeBasisSkeletonProjector: inconsistent collocation dimensions "
        "on patch " << patchIndex << ".");

    const gsMatrix<T> fullTransfer =
        fineCollocation.colPivHouseholderQr().solve(coarseCollocation);
    const T relativeResidual =
        (fineCollocation * fullTransfer - coarseCollocation).norm()
        / std::max<T>(
            coarseCollocation.norm(), std::numeric_limits<T>::epsilon());

    auto rawIndex = [patchIndex](
        const gsDofMapper & mapper, index_t basisSize, index_t freeIndex,
        const char * level)
        {
            for (index_t raw = 0; raw < basisSize; ++raw)
                if (mapper.is_free(raw, 0)
                    && mapper.index(raw, 0) == freeIndex)
                    return raw;
            GISMO_ERROR("makeBasisSkeletonProjector: patch "
                << patchIndex << " cannot map " << level
                << " free DOF " << freeIndex << " to a raw basis index.");
        };

    gsMatrix<T> traceTransfer(
        static_cast<index_t>(fineSkeleton.size()),
        static_cast<index_t>(coarseSkeleton.size()));
    for (index_t i = 0; i < traceTransfer.rows(); ++i)
    {
        const index_t fineRaw = rawIndex(
            fineMapper, fineBasis.size(),
            fineSkeleton[static_cast<size_t>(i)], "fine");
        for (index_t j = 0; j < traceTransfer.cols(); ++j)
        {
            const index_t coarseRaw = rawIndex(
                coarseMapper, coarseBasis.size(),
                coarseSkeleton[static_cast<size_t>(j)], "coarse");
            traceTransfer(i, j) = fullTransfer(fineRaw, coarseRaw);
        }
    }

    const gsMatrix<T> gram = traceTransfer.transpose() * traceTransfer;
    gsEigen::SelfAdjointEigenSolver<typename gsMatrix<T>::Base> eig(gram);
    GISMO_ENSURE(eig.info() == gsEigen::Success,
        "makeBasisSkeletonProjector: Gram eigensolve failed for patch "
        << patchIndex << ".");
    const T maxEigenvalue = eig.eigenvalues().maxCoeff();
    const T threshold = std::max<T>(T(1e-12), T(1e-10) * maxEigenvalue);
    GISMO_ENSURE(eig.eigenvalues().minCoeff() > threshold,
        "makeBasisSkeletonProjector: rank-deficient trace interpolation "
        "on patch " << patchIndex << " (smallest Gram eigenvalue "
        << eig.eigenvalues().minCoeff() << ").");
    gsMatrix<T> inverseSqrt =
        eig.eigenvalues().array().sqrt().inverse().matrix().asDiagonal();
    inverseSqrt =
        eig.eigenvectors() * inverseSqrt * eig.eigenvectors().transpose();
    gsMatrix<T> projector = traceTransfer * inverseSqrt;
    const T defect = (projector.transpose() * projector
                    - gsMatrix<T>::Identity(
                        projector.cols(), projector.cols())).norm();
    gsInfo << "  patch " << patchIndex << ": basis-aware projector "
           << projector.rows() << "x" << projector.cols()
           << ", full-space interpolation residual=" << relativeResidual
           << ", ||P^T P-I||_F=" << defect << "\n";
    return projector;
}

struct IetiPrecBenchResult
{
    std::string method;
    index_t iterations;
    double solveMean;
    double solveStd;
    double applyMean;
    real_t finalResidual;
    real_t conditionNumber;
    bool converged;
    gsMatrix<> lambda;
    gsMatrix<> residualHistory;
};

static double populationStd(const std::vector<double> & values, double mean)
{
    if (values.empty()) return 0.0;
    double variance = 0.0;
    for (double value : values)
        variance += (value - mean) * (value - mean);
    return std::sqrt(variance / static_cast<double>(values.size()));
}

static double benchmarkApply(const gsLinearOperator<>::Ptr & op,
                             index_t size, index_t repeats)
{
    if (repeats <= 0) return std::numeric_limits<double>::quiet_NaN();

    std::srand(7);
    gsMatrix<> input(size, 1), output;
    input.setRandom();
    op->apply(input, output); // warm cache and allocate any lazy workspace

    gsStopwatch timer;
    for (index_t i = 0; i < repeats; ++i)
        op->apply(input, output);
    const double elapsed = timer.stop();

    // Keep the output observable to the optimizer without polluting timings.
    volatile real_t checksum = output.squaredNorm();
    (void)checksum;
    return elapsed / static_cast<double>(repeats);
}

static IetiPrecBenchResult runIetiPrecBenchmark(
    const std::string & method,
    const gsLinearOperator<>::Ptr & schur,
    const gsLinearOperator<>::Ptr & preconditioner,
    const gsMatrix<> & rhs,
    const gsOptionList & solverOptions,
    real_t tolerance,
    index_t numRun,
    index_t applyRepeats,
    bool calcEigenvalues)
{
    IetiPrecBenchResult result;
    result.method = method;
    result.iterations = -1;
    result.solveMean = result.solveStd = 0.0;
    result.applyMean = benchmarkApply(preconditioner, rhs.rows(), applyRepeats);
    result.finalResidual = std::numeric_limits<real_t>::quiet_NaN();
    result.conditionNumber = std::numeric_limits<real_t>::quiet_NaN();
    result.converged = false;

    std::vector<double> timings;
    timings.reserve(static_cast<size_t>(numRun));
    gsMatrix<> errorHistory;

    // Exclude first-touch allocations and instruction/data-cache warm-up from
    // every method's repeated solve timing.  The warm solve uses exactly the
    // same initial iterate and stopping options as the measured solves.
    std::srand(1);
    gsMatrix<> warmLambda, warmHistory;
    warmLambda.setRandom(rhs.rows(), 1);
    gsConjugateGradient<> warmPcg(schur, preconditioner);
    warmPcg.setOptions(solverOptions).solveDetailed(rhs, warmLambda, warmHistory);

    for (index_t run = 0; run < numRun; ++run)
    {
        std::srand(1);
        gsMatrix<> lambda;
        lambda.setRandom(rhs.rows(), 1);

        gsStopwatch timer;
        gsConjugateGradient<> pcg(schur, preconditioner);
        pcg.setOptions(solverOptions).solveDetailed(rhs, lambda, errorHistory);
        timings.push_back(timer.stop());

        if (calcEigenvalues && run == numRun - 1)
            result.conditionNumber = pcg.getConditionNumber();
        result.lambda = give(lambda);
    }

    result.solveMean = std::accumulate(timings.begin(), timings.end(), 0.0)
                     / static_cast<double>(timings.size());
    result.solveStd = populationStd(timings, result.solveMean);
    result.iterations = errorHistory.rows() - 1;
    result.residualHistory = errorHistory;
    if (result.iterations >= 0)
    {
        result.finalResidual = errorHistory(result.iterations, 0);
        result.converged = result.finalResidual < tolerance;
    }
    return result;
}

struct PatchSpectralDiagnostic
{
    index_t patch;
    index_t skeletonSize;
    index_t positiveExactModes;
    real_t relativeFrobeniusError;
    real_t symmetryDefect;
    real_t neuralMinEigenvalue;
    real_t equivalenceMin;
    real_t equivalenceMax;
    real_t equivalenceCondition;
};

static gsMatrix<> materializeOperator(const gsLinearOperator<>::Ptr & op)
{
    const index_t size = op->rows();
    GISMO_ENSURE(op->cols() == size,
        "materializeOperator: operator must be square.");
    const auto* cached=dynamic_cast<const gsDenseCachedSchurOp<real_t>*>(op.get());
    if (cached) return cached->matrix();
    gsMatrix<> matrix(size, size);
    for (index_t j = 0; j < size; j+=setupBlockSize)
    {
        const index_t width=std::min(setupBlockSize,size-j);
        gsMatrix<> unit=gsMatrix<>::Zero(size,width), columns;
        for (index_t i=0; i<width; ++i) unit(j+i,i)=1;
        op->apply(unit,columns);
        matrix.middleCols(j,width)=columns;
    }
    return matrix;
}

static gsLinearOperator<>::Ptr makeDenseCachedOperator(
    const gsLinearOperator<>::Ptr & op)
{
    gsMatrix<> matrix = materializeOperator(op);
    matrix = 0.5 * (matrix + matrix.transpose()).eval();
    return gsLinearOperator<>::Ptr(new gsDenseCachedSchurOp<real_t>(
        std::move(matrix)));
}

static gsLinearOperator<>::Ptr makeSpectrallyCorrectedOperator(
    const gsLinearOperator<>::Ptr & exactOp,
    const gsLinearOperator<>::Ptr & neuralOp,
    index_t requestedRank,
    real_t maximumFraction,
    index_t patch)
{
    if (requestedRank <= 0) return neuralOp;

    const gsMatrix<> exactRaw = materializeOperator(exactOp);
    const gsMatrix<> neuralRaw = materializeOperator(neuralOp);
    const gsMatrix<> exact = 0.5 * (exactRaw + exactRaw.transpose());
    const gsMatrix<> neural = 0.5 * (neuralRaw + neuralRaw.transpose());

    gsEigen::SelfAdjointEigenSolver<gsMatrix<>::Base> neuralEig(neural);
    GISMO_ENSURE(neuralEig.info() == gsEigen::Success
              && neuralEig.eigenvalues().minCoeff() > 0,
        "Spectral correction requires an SPD neural operator on patch "
        << patch << ".");

    gsEigen::GeneralizedSelfAdjointEigenSolver<gsMatrix<>::Base> generalized(
        exact, neural);
    GISMO_ENSURE(generalized.info() == gsEigen::Success,
        "Spectral correction generalized eigensolve failed on patch "
        << patch << ".");

    const real_t maxEigenvalue = generalized.eigenvalues().cwiseAbs().maxCoeff();
    const real_t positiveThreshold = std::max<real_t>(
        1e-12, 1e-10 * maxEigenvalue);
    std::vector<std::pair<real_t, index_t> > candidates;
    candidates.reserve(static_cast<size_t>(generalized.eigenvalues().size()));
    for (index_t i = 0; i < generalized.eigenvalues().size(); ++i)
    {
        const real_t lambda = generalized.eigenvalues()(i);
        if (lambda > positiveThreshold)
            candidates.push_back(std::make_pair(
                std::abs(std::log(lambda)), i));
    }
    std::sort(candidates.begin(), candidates.end(),
        [](const std::pair<real_t, index_t> & left,
           const std::pair<real_t, index_t> & right)
        { return left.first > right.first; });

    const index_t fractionalCap = std::max<index_t>(
        1, static_cast<index_t>(std::ceil(
            maximumFraction * static_cast<real_t>(candidates.size()))));
    const index_t rank = std::min<index_t>(
        requestedRank,
        std::min<index_t>(
            fractionalCap, static_cast<index_t>(candidates.size())));
    gsMatrix<> eigenvectors(exact.rows(), rank);
    gsMatrix<> delta(rank, 1);
    gsInfo << "  patch " << patch << ": spectral correction rank " << rank
           << ", selected lambda(S,M)=";
    for (index_t j = 0; j < rank; ++j)
    {
        const index_t mode = candidates[static_cast<size_t>(j)].second;
        const real_t lambda = generalized.eigenvalues()(mode);
        eigenvectors.col(j) = generalized.eigenvectors().col(mode);
        delta(j, 0) = lambda - 1.0;
        gsInfo << (j == 0 ? "[" : ",") << lambda;
    }
    gsInfo << (rank > 0 ? "]" : "[]") << "\n";

    const gsMatrix<> correctionBasis = neural * eigenvectors;
    return gsLinearOperator<>::Ptr(new gsSpectrallyCorrectedSchurOp<real_t>(
        neuralOp, correctionBasis, delta));
}

static gsLinearOperator<>::Ptr makeKernelCompatibleCalibratedOperator(
    const gsLinearOperator<>::Ptr& exactOp,
    const gsLinearOperator<>::Ptr& neuralOp,index_t rank,real_t fraction,index_t patch)
{
    gsMatrix<> exact=materializeOperator(exactOp);
    exact=0.5*(exact+exact.transpose()).eval();
    gsEigen::SelfAdjointEigenSolver<gsMatrix<>::Base> eig(exact);
    GISMO_ENSURE(eig.info()==gsEigen::Success,"Local kernel eigensolve failed.");
    const real_t threshold=std::max(real_t(1e-12),real_t(1e-10)*eig.eigenvalues().cwiseAbs().maxCoeff());
    GISMO_ENSURE(eig.eigenvalues().minCoeff()>=-threshold,"Exact local Schur has a negative energy mode.");
    index_t positive=0;
    for (index_t i=0; i<eig.eigenvalues().size(); ++i)
        if (eig.eigenvalues()(i)>threshold)++positive;
    gsInfo << "LOCAL_KERNEL_CSV," << patch << ',' << exact.rows() << ',' << positive << '\n';
    if (positive==exact.rows())return makeSpectrallyCorrectedOperator(exactOp,neuralOp,rank,fraction,patch);
    if (positive==0)return gsLinearOperator<>::Ptr(new gsDenseCachedSchurOp<real_t>(gsMatrix<>::Zero(exact.rows(),exact.rows())));
    const gsMatrix<> U=eig.eigenvectors().rightCols(positive);
    const gsMatrix<> neural=materializeOperator(neuralOp);
    const gsMatrix<> reducedExact=U.transpose()*exact*U;
    const gsMatrix<> reducedNeural=U.transpose()*neural*U;
    const gsLinearOperator<>::Ptr calibrated=makeSpectrallyCorrectedOperator(
        gsLinearOperator<>::Ptr(new gsDenseCachedSchurOp<real_t>(reducedExact)),
        gsLinearOperator<>::Ptr(new gsDenseCachedSchurOp<real_t>(reducedNeural)),rank,fraction,patch);
    gsMatrix<> result=U*materializeOperator(calibrated)*U.transpose();
    result=0.5*(result+result.transpose()).eval();
    return gsLinearOperator<>::Ptr(new gsDenseCachedSchurOp<real_t>(std::move(result)));
}

static gsLinearOperator<>::Ptr makeGloballyCorrectedPreconditioner(
    const gsLinearOperator<>::Ptr & schurOp,
    const gsLinearOperator<>::Ptr & preconditioner,
    index_t requestedRank,
    const std::string & method,
    index_t oversampling,
    index_t powerIterations,
    index_t minimumBlockSize,
    index_t exactInterfaceThreshold,
    real_t residualTolerance)
{
    if (requestedRank <= 0) return preconditioner;

    const std::string selectedMethod =
        method == "auto"
        ? (preconditioner->rows() <= exactInterfaceThreshold
           ? "exact" : "randomized-mf")
        : method;

    if (selectedMethod == "randomized-mf")
    {
        const index_t n = preconditioner->rows();
        const index_t sketchSize = std::min<index_t>(
            n, requestedRank + oversampling);
        GISMO_ENSURE(sketchSize > 0,
            "Matrix-free randomized correction has an empty sketch.");

        auto applyColumns = [](const gsLinearOperator<>::Ptr & op,
                               const gsMatrix<> & input)
            {
                gsMatrix<> output(op->rows(), input.cols());
                for (index_t j = 0; j < input.cols(); j+=setupBlockSize)
                {
                    const index_t width=std::min(setupBlockSize,input.cols()-j);
                    gsMatrix<> block;
                    op->apply(input.middleCols(j,width),block);
                    output.middleCols(j,width)=block;
                }
                return output;
            };

        // Keep a paired representation Z=P_0 W.  Orthonormalising with the
        // Gram matrix Z^T W is equivalent to Euclidean orthonormalisation of
        // P_0^{-1/2} Z, but requires neither P_0^{-1} nor P_0^{1/2}.
        auto metricOrthonormalize = [](gsMatrix<> & Z, gsMatrix<> & W)
            {
                gsMatrix<> gram = Z.transpose() * W;
                gram = 0.5 * (gram + gram.transpose()).eval();
                gsEigen::SelfAdjointEigenSolver<gsMatrix<>::Base> eig(gram);
                GISMO_ENSURE(eig.info() == gsEigen::Success,
                    "Matrix-free randomized correction: Gram eigensolve failed.");
                const real_t maxEigenvalue = eig.eigenvalues().maxCoeff();
                const real_t threshold = std::max<real_t>(
                    1e-12, 1e-10 * std::abs(maxEigenvalue));
                std::vector<index_t> positive;
                for (index_t i = 0; i < eig.eigenvalues().size(); ++i)
                    if (eig.eigenvalues()(i) > threshold)
                        positive.push_back(i);
                if (positive.empty())
                {
                    Z.resize(Z.rows(), 0);
                    W.resize(W.rows(), 0);
                    return false;
                }

                gsMatrix<> transform(eig.eigenvectors().rows(),
                                     static_cast<index_t>(positive.size()));
                for (index_t j = 0; j < transform.cols(); ++j)
                {
                    const index_t i = positive[static_cast<size_t>(j)];
                    transform.col(j) = eig.eigenvectors().col(i)
                                     / std::sqrt(eig.eigenvalues()(i));
                }
                Z = (Z * transform).eval();
                W = (W * transform).eval();
                return true;
            };

        // Build a block Krylov space for A=P_0 F in paired form.  If Z=P_0 W,
        // then A Z=P_0(FZ) has the new pair (P_0 FZ,FZ).  Consequently every
        // inner product in the P_0^{-1} metric is available as Z_i^T W_j;
        // neither P_0^{-1} nor a square root of P_0 is required.  Unlike power
        // iteration, Rayleigh--Ritz on the retained Krylov powers resolves
        // both ends of the spectrum.
        const index_t depth = std::max<index_t>(1, powerIterations + 1);
        const index_t blockSize = std::min<index_t>(
            sketchSize,
            std::max<index_t>(
                minimumBlockSize,
                (sketchSize + depth - 1) / depth));
        std::srand(19);
        gsMatrix<> Wblock(n, blockSize);
        Wblock.setRandom();
        gsMatrix<> Zblock = applyColumns(preconditioner, Wblock);
        GISMO_ENSURE(metricOrthonormalize(Zblock, Wblock),
            "Matrix-free randomized correction: initial sketch lies in the "
            "nullspace of the preconditioner.");
        gsMatrix<> Z = Zblock;
        gsMatrix<> W = Wblock;

        for (index_t iteration = 1;
             iteration < depth && Z.cols() < sketchSize;
             ++iteration)
        {
            gsMatrix<> Wcandidate = applyColumns(schurOp, Zblock);
            gsMatrix<> Zcandidate = applyColumns(preconditioner, Wcandidate);
            for (index_t pass = 0; pass < 2; ++pass)
            {
                const gsMatrix<> coefficients = Z.transpose() * Wcandidate;
                Zcandidate.noalias() -= Z * coefficients;
                Wcandidate.noalias() -= W * coefficients;
            }
            // On a small interface the retained Krylov space can already span
            // the full positive subspace.  In that case the next candidate is
            // correctly annihilated by reorthogonalisation; stop instead of
            // treating the empty remainder as a construction failure.
            if (!metricOrthonormalize(Zcandidate, Wcandidate))
                break;
            const index_t add = std::min<index_t>(
                Zcandidate.cols(), sketchSize - Z.cols());
            Zblock = Zcandidate.leftCols(add);
            Wblock = Wcandidate.leftCols(add);
            const index_t oldSize = Z.cols();
            Z.conservativeResize(gsEigen::NoChange, oldSize + add);
            W.conservativeResize(gsEigen::NoChange, oldSize + add);
            Z.rightCols(add) = Zblock;
            W.rightCols(add) = Wblock;
        }

        if (repairGlobalMetric)
        {
            const index_t rawColumns=Z.cols();
            // Near-breakdown can amplify null components of W. A rank-revealing
            // Euclidean QR first replaces W by a bounded basis of the same
            // numerically resolved span; subsequent P_0-Gram normalization
            // then removes ambient null directions without cancellation.
            const real_t initialDefect=(Z.transpose()*W-gsMatrix<>::Identity(Z.cols(),Z.cols())).norm()
                                      /std::sqrt(static_cast<real_t>(Z.cols()));
            if (initialDefect>1e-8)
            {
                gsEigen::ColPivHouseholderQR<gsMatrix<>::Base> qr(W);
                qr.setThreshold(1e-10);
                W=(qr.householderQ()*gsMatrix<>::Identity(n,qr.rank())).eval();
            }
            // Refresh the paired relation after cancellation in Arnoldi, then
            // whiten the complete retained space, removing dependent columns.
            // Both operations use P_0 actions and small Gram matrices only.
            real_t defect=1;
            for (index_t pass=0; pass<4 && defect>1e-10; ++pass)
            {
                Z=applyColumns(preconditioner,W);
                if (!metricOrthonormalize(Z,W))return preconditioner;
                defect=(Z.transpose()*W-gsMatrix<>::Identity(Z.cols(),Z.cols())).norm()
                       /std::sqrt(static_cast<real_t>(Z.cols()));
            }
            gsInfo << "RITZ_REPAIR_CSV," << rawColumns << ',' << Z.cols() << ',' << defect << '\n';
            // A rejected space leaves the positive base unchanged, rather than
            // applying a signed update without its normalization hypothesis.
            if (defect>1e-8)
            {
                gsInfo << "Global matrix-free block-Krylov Ritz correction rank 0/" << requestedRank
                       << " (metric certification failed; retaining the base).\n";
                return preconditioner;
            }
        }
        const gsMatrix<> FZ = applyColumns(schurOp, Z);
        gsMatrix<> rayleigh = Z.transpose() * FZ;
        gsInfo << "RITZ_METRIC_CSV," << Z.cols() << ','
               << (Z.transpose()*W-gsMatrix<>::Identity(Z.cols(),Z.cols())).norm()
                  /std::sqrt(static_cast<real_t>(Z.cols())) << '\n';
        rayleigh = 0.5 * (rayleigh + rayleigh.transpose()).eval();
        gsEigen::SelfAdjointEigenSolver<gsMatrix<>::Base> spectrum(rayleigh);
        GISMO_ENSURE(spectrum.info() == gsEigen::Success,
            "Matrix-free randomized correction: Ritz eigensolve failed.");

        const gsMatrix<> eigenvalues = spectrum.eigenvalues();
        const real_t maxEigenvalue = eigenvalues.cwiseAbs().maxCoeff();
        const real_t threshold = std::max<real_t>(
            1e-8, 1e-4 * maxEigenvalue);
        const real_t gamma=spectralTarget(eigenvalues,threshold);
        gsInfo << "RITZ_TARGET_CSV," << gamma << ',' << globalSelectionRatio << '\n';
        const gsMatrix<> ritzVectors = Z * spectrum.eigenvectors();
        const gsMatrix<> ritzDualVectors = W * spectrum.eigenvectors();
        const gsMatrix<> ritzImages = FZ * spectrum.eigenvectors();
        gsMatrix<> residuals(ritzImages.rows(), ritzImages.cols());
        for (index_t i = 0; i < eigenvalues.size(); ++i)
            residuals.col(i).noalias() =
                ritzImages.col(i) - eigenvalues(i) * ritzDualVectors.col(i);
        const gsMatrix<> preconditionedResiduals =
            applyColumns(preconditioner, residuals);
        gsMatrix<> relativeResiduals(eigenvalues.size(), 1);
        for (index_t i = 0; i < eigenvalues.size(); ++i)
        {
            const real_t residualNorm = std::sqrt(std::max<real_t>(
                0.0, residuals.col(i).dot(
                    preconditionedResiduals.col(i))));
            relativeResiduals(i, 0) = residualNorm
                / std::max<real_t>(std::abs(eigenvalues(i)), threshold);
        }
        std::vector<std::pair<real_t, index_t> > candidates;
        for (index_t i = 0; i < eigenvalues.size(); ++i)
            if (eigenvalues(i) > threshold
                && relativeResiduals(i, 0) <= residualTolerance
                && std::abs(std::log(eigenvalues(i)/gamma))>=std::log(globalSelectionRatio))
                candidates.push_back(std::make_pair(
                    std::abs(std::log(eigenvalues(i)/gamma)), i));
        std::sort(candidates.begin(), candidates.end(),
            [](const std::pair<real_t, index_t> & left,
               const std::pair<real_t, index_t> & right)
            { return left.first > right.first; });

        const index_t rank = std::min<index_t>(
            requestedRank, static_cast<index_t>(candidates.size()));
        gsMatrix<> correctionBasis(n, rank), delta(rank, 1);
        gsInfo << "Global matrix-free block-Krylov Ritz correction rank " << rank
               << "/" << requestedRank
               << " (block " << blockSize << ", depth " << depth
               << ", space " << Z.cols()
               << ", residual tolerance " << residualTolerance
               << "), observed spectrum=[" << eigenvalues.minCoeff()
               << "," << eigenvalues.maxCoeff() << "], selected lambda=";
        const index_t printLimit = std::min<index_t>(rank, 12);
        for (index_t j = 0; j < rank; ++j)
        {
            const index_t mode = candidates[static_cast<size_t>(j)].second;
            const real_t lambda = eigenvalues(mode);
            correctionBasis.col(j) = ritzVectors.col(mode);
            delta(j, 0) = gamma / lambda - 1.0;
            if (j < printLimit)
                gsInfo << (j == 0 ? "[" : ",") << lambda
                       << "(r=" << relativeResiduals(mode, 0) << ")";
        }
        if (rank > printLimit)
            gsInfo << ",..." << rank - printLimit << " more";
        gsInfo << (rank > 0 ? "]" : "[]") << "\n";
        if (repairGlobalMetric && rank>0)
        {
            gsMatrix<> selectedDual(n,rank);
            for (index_t j=0; j<rank; ++j)
                selectedDual.col(j)=ritzDualVectors.col(candidates[static_cast<size_t>(j)].second);
            gsMatrix<> gram=correctionBasis.transpose()*selectedDual;
            gram=0.5*(gram+gram.transpose()).eval();
            const real_t upperGram=gram.cwiseAbs().rowwise().sum().maxCoeff();
            // Gershgorin bounds ||Y||_2^2 = ||Z^T P_0^{-1} Z||_2.
            // I+Y D Y^T >= (1+min(0,min(D))*upperGram) I.
            const real_t lowerBound=1+std::min(real_t(0),delta.minCoeff())*upperGram;
            const gsMatrix<> refreshed=applyColumns(preconditioner,selectedDual);
            const real_t pairDefect=(refreshed-correctionBasis).norm()
                                   /std::max(real_t(1),correctionBasis.norm());
            gsInfo << "SPD_CERT_CSV," << rank << ',' << lowerBound << ',' << pairDefect << '\n';
            GISMO_ENSURE(lowerBound>0 && pairDefect<1e-8,
                         "Global correction positivity/paired-relation certificate failed.");
        }
        return gsLinearOperator<>::Ptr(new gsSpectrallyCorrectedSchurOp<real_t>(
            preconditioner, correctionBasis, delta));
    }

    gsMatrix<> prec = materializeOperator(preconditioner);
    prec = 0.5 * (prec + prec.transpose()).eval();

    gsEigen::SelfAdjointEigenSolver<gsMatrix<>::Base> precEig(prec);
    GISMO_ENSURE(precEig.info() == gsEigen::Success,
        "Global spectral correction: preconditioner eigensolve failed.");
    const real_t maxPrec = precEig.eigenvalues().maxCoeff();
    const real_t precThreshold = std::max<real_t>(1e-12, 1e-10 * maxPrec);
    GISMO_ENSURE(precEig.eigenvalues().minCoeff() > -precThreshold,
        "Global spectral correction requires a positive semidefinite assembled preconditioner; "
        "smallest eigenvalue=" << precEig.eigenvalues().minCoeff() << ".");
    gsMatrix<> nonnegative = precEig.eigenvalues().cwiseMax(0.0);
    gsMatrix<> sqrtDiagonal = nonnegative.array().sqrt().matrix().asDiagonal();
    const gsMatrix<> sqrtPrec = precEig.eigenvectors() * sqrtDiagonal
                              * precEig.eigenvectors().transpose();

    gsMatrix<> spectralEigenvalues;
    gsMatrix<> spectralEigenvectors;
    std::string spectrumDescription;
    if (selectedMethod == "exact")
    {
        gsMatrix<> schur = materializeOperator(schurOp);
        schur = 0.5 * (schur + schur.transpose()).eval();
        gsMatrix<> symmetricPreconditioned = sqrtPrec * schur * sqrtPrec;
        symmetricPreconditioned = 0.5
            * (symmetricPreconditioned + symmetricPreconditioned.transpose()).eval();

        gsEigen::SelfAdjointEigenSolver<gsMatrix<>::Base> spectrum(
            symmetricPreconditioned);
        GISMO_ENSURE(spectrum.info() == gsEigen::Success,
            "Global spectral correction: preconditioned eigensolve failed.");
        spectralEigenvalues = spectrum.eigenvalues();
        spectralEigenvectors = spectrum.eigenvectors();
        spectrumDescription = "exact";
    }
    else
    {
        GISMO_ENSURE(
            selectedMethod == "randomized" || selectedMethod == "krylov",
            "Global spectral correction method must be exact, randomized, "
            "randomized-mf, krylov, or auto.");
        const index_t sketchSize = std::min<index_t>(
            prec.rows(), requestedRank + oversampling);
        GISMO_ENSURE(sketchSize > 0,
            "Global randomized spectral correction has an empty sketch.");

        // Randomized block subspace iteration for
        // H = P_0^{1/2} F P_0^{1/2}.  This never materializes F: each power
        // step costs sketchSize ordinary Schur-complement applications.
        auto applySymmetricPreconditioned =
            [&schurOp, &sqrtPrec](const gsMatrix<> & input)
            {
                gsMatrix<> output(input.rows(), input.cols());
                for (index_t j = 0; j < input.cols(); ++j)
                {
                    const gsMatrix<> physical = sqrtPrec * input.col(j);
                    gsMatrix<> schurApplied;
                    schurOp->apply(physical, schurApplied);
                    output.col(j).noalias() = sqrtPrec * schurApplied;
                }
                return output;
            };
        auto orthonormalize = [](const gsMatrix<> & input)
            {
                gsEigen::HouseholderQR<gsMatrix<>::Base> qr(input);
                return (qr.householderQ()
                    * gsMatrix<>::Identity(input.rows(), input.cols())).eval();
            };

        std::srand(19); // deterministic sketch for reproducible experiments
        gsMatrix<> basis, image;
        if (selectedMethod == "randomized")
        {
            gsMatrix<> omega(prec.rows(), sketchSize);
            omega.setRandom();
            basis = orthonormalize(omega);
            for (index_t iteration = 0; iteration <= powerIterations; ++iteration)
            {
                image = applySymmetricPreconditioned(basis);
                if (iteration < powerIterations)
                    basis = orthonormalize(image);
            }
            spectrumDescription = "randomized Ritz (sketch "
                + std::to_string(sketchSize) + ", power "
                + std::to_string(powerIterations) + ")";
        }
        else
        {
            // A block Krylov sketch retains every power instead of discarding
            // earlier blocks.  For target dimension ell and depth q+1, only
            // ceil(ell/(q+1)) fresh random vectors are needed.  Reorthogonalise
            // twice to keep the Rayleigh--Ritz projection symmetric in finite
            // precision.
            const index_t depth = powerIterations + 1;
            const index_t blockSize = std::min<index_t>(sketchSize,
                std::max<index_t>(1, (sketchSize + depth - 1) / depth));
            gsMatrix<> omega(prec.rows(), blockSize);
            omega.setRandom();
            basis = orthonormalize(omega);
            gsMatrix<> block = basis;
            for (index_t iteration = 0;
                 iteration < powerIterations && basis.cols() < sketchSize;
                 ++iteration)
            {
                gsMatrix<> candidate = applySymmetricPreconditioned(block);
                candidate.noalias() -= basis * (basis.transpose() * candidate);
                candidate.noalias() -= basis * (basis.transpose() * candidate);
                candidate = orthonormalize(candidate);
                const index_t add = std::min<index_t>(
                    candidate.cols(), sketchSize - basis.cols());
                block = candidate.leftCols(add);
                const index_t oldSize = basis.cols();
                basis.conservativeResize(gsEigen::NoChange, oldSize + add);
                basis.rightCols(add) = block;
            }
            image = applySymmetricPreconditioned(basis);
            spectrumDescription = "block Krylov Ritz (block "
                + std::to_string(blockSize) + ", depth "
                + std::to_string(depth) + ", space "
                + std::to_string(basis.cols()) + ")";
        }

        gsMatrix<> rayleigh = basis.transpose() * image;
        rayleigh = 0.5 * (rayleigh + rayleigh.transpose()).eval();
        gsEigen::SelfAdjointEigenSolver<gsMatrix<>::Base> spectrum(rayleigh);
        GISMO_ENSURE(spectrum.info() == gsEigen::Success,
            "Global randomized spectral correction: Ritz eigensolve failed.");
        spectralEigenvalues = spectrum.eigenvalues();
        spectralEigenvectors = basis * spectrum.eigenvectors();
    }

    GISMO_ENSURE(spectralEigenvalues.size() > 0,
        "Global spectral correction produced no spectral candidates.");
    const real_t maxEigenvalue = spectralEigenvalues.cwiseAbs().maxCoeff();
    const real_t threshold = std::max<real_t>(1e-12, 1e-10 * maxEigenvalue);
    const real_t gamma=spectralTarget(spectralEigenvalues,threshold);
    std::vector<std::pair<real_t, index_t> > candidates;
    for (index_t i = 0; i < spectralEigenvalues.size(); ++i)
    {
        const real_t lambda = spectralEigenvalues(i);
        if (lambda > threshold && std::abs(std::log(lambda/gamma))>=std::log(globalSelectionRatio))
            candidates.push_back(std::make_pair(
                std::abs(std::log(lambda/gamma)), i));
    }
    std::sort(candidates.begin(), candidates.end(),
        [](const std::pair<real_t, index_t> & left,
           const std::pair<real_t, index_t> & right)
        { return left.first > right.first; });

    const index_t rank = std::min<index_t>(
        requestedRank, static_cast<index_t>(candidates.size()));
    gsMatrix<> correctionBasis(prec.rows(), rank);
    gsMatrix<> delta(rank, 1);
    gsInfo << "Global spectral coarse correction rank " << rank << " ("
           << spectrumDescription << "), observed spectrum=["
           << spectralEigenvalues.minCoeff()
           << "," << spectralEigenvalues.maxCoeff() << "]"
           << ", selected lambda=";
    const index_t printLimit = std::min<index_t>(rank, 12);
    for (index_t j = 0; j < rank; ++j)
    {
        const index_t mode = candidates[static_cast<size_t>(j)].second;
        const real_t lambda = spectralEigenvalues(mode);
        correctionBasis.col(j) = sqrtPrec * spectralEigenvectors.col(mode);
        delta(j, 0) = gamma / lambda - 1.0;
        if (j < printLimit)
            gsInfo << (j == 0 ? "[" : ",") << lambda;
    }
    if (rank > printLimit)
        gsInfo << ",..." << rank - printLimit << " more";
    gsInfo << (rank > 0 ? "]" : "[]") << "\n";

    return gsLinearOperator<>::Ptr(new gsSpectrallyCorrectedSchurOp<real_t>(
        preconditioner, correctionBasis, delta));
}

static PatchSpectralDiagnostic diagnosePatchOperators(
    index_t patch,
    const gsLinearOperator<>::Ptr & exactOp,
    const gsLinearOperator<>::Ptr & neuralOp)
{
    const index_t size = exactOp->rows();
    const gsMatrix<> exact = materializeOperator(exactOp);
    const gsMatrix<> neural = materializeOperator(neuralOp);

    PatchSpectralDiagnostic d;
    d.patch = patch;
    d.skeletonSize = size;
    d.positiveExactModes = 0;
    d.relativeFrobeniusError = (neural - exact).norm()
        / std::max<real_t>(exact.norm(), std::numeric_limits<real_t>::epsilon());
    d.symmetryDefect = (neural - neural.transpose()).norm()
        / std::max<real_t>(neural.norm(), std::numeric_limits<real_t>::epsilon());
    d.neuralMinEigenvalue = d.equivalenceMin = d.equivalenceMax
        = d.equivalenceCondition = std::numeric_limits<real_t>::quiet_NaN();

    const gsMatrix<> exactSym = 0.5 * (exact + exact.transpose());
    const gsMatrix<> neuralSym = 0.5 * (neural + neural.transpose());
    gsEigen::SelfAdjointEigenSolver<gsMatrix<>::Base> neuralEig(neuralSym);
    if (neuralEig.info() == gsEigen::Success)
        d.neuralMinEigenvalue = neuralEig.eigenvalues().minCoeff();

    // Floating patches make S_k positive semidefinite.  Spectral equivalence
    // is therefore measured on the positive eigenspace of the exact S_k.
    gsEigen::SelfAdjointEigenSolver<gsMatrix<>::Base> exactEig(exactSym);
    if (exactEig.info() != gsEigen::Success || exactEig.eigenvalues().size() == 0)
        return d;

    const real_t maxExact = exactEig.eigenvalues().maxCoeff();
    const real_t threshold = std::max<real_t>(1e-12, 1e-10 * std::abs(maxExact));
    std::vector<index_t> positive;
    for (index_t i = 0; i < size; ++i)
        if (exactEig.eigenvalues()(i) > threshold)
            positive.push_back(i);
    d.positiveExactModes = static_cast<index_t>(positive.size());
    if (positive.empty()) return d;

    gsMatrix<> basis(size, d.positiveExactModes);
    gsMatrix<> inverseSqrt = gsMatrix<>::Zero(d.positiveExactModes, d.positiveExactModes);
    for (index_t j = 0; j < d.positiveExactModes; ++j)
    {
        basis.col(j) = exactEig.eigenvectors().col(positive[static_cast<size_t>(j)]);
        inverseSqrt(j, j) = 1.0 / std::sqrt(exactEig.eigenvalues()(positive[static_cast<size_t>(j)]));
    }
    const gsMatrix<> relative = inverseSqrt * basis.transpose()
                              * neuralSym * basis * inverseSqrt;
    gsEigen::SelfAdjointEigenSolver<gsMatrix<>::Base> relativeEig(relative);
    if (relativeEig.info() == gsEigen::Success)
    {
        d.equivalenceMin = relativeEig.eigenvalues().minCoeff();
        d.equivalenceMax = relativeEig.eigenvalues().maxCoeff();
        if (d.equivalenceMin > 0)
            d.equivalenceCondition = d.equivalenceMax / d.equivalenceMin;
    }
    return d;
}

static bool fileIsEmpty(const std::string & path)
{
    std::ifstream input(path.c_str(), std::ios::binary | std::ios::ate);
    return !input || input.tellg() == std::streampos(0);
}

static std::string csvField(const std::string & value)
{
    if (value.find_first_of(",\"\n\r") == std::string::npos)
        return value;
    std::string escaped = "\"";
    for (char ch : value)
    {
        if (ch == '"') escaped += '"';
        escaped += ch;
    }
    escaped += '"';
    return escaped;
}

} // namespace gismo

using namespace gismo;

int main(int argc, char *argv[])
{
    /************** Define command line options *************/

    std::string geometry("domain2d/yeti_mp2.xml");
    std::string coeff("1.0");
    index_t splitPatches = 0;
    real_t stretchGeometry = 1;
    index_t refinements = 2;
    index_t degree = 2;
    std::string squareDiscr("global");
    std::string boundaryConditions("d");
    std::string primals("c");
    bool eliminateCorners = false;
    real_t tolerance = 1.e-8;
    index_t maxIterations = 100;
    bool calcEigenvalues = false;
    index_t numRun = 1;
    index_t applyRepeats = 1000;
    bool spectralDiagnostics = false;
    bool verifySolution = false;
    bool verifyOperators=false;
    std::string patchAssemblyBackend="gather";
    std::string benchmarkLabel;
    std::string benchmarkCsv;
    std::string diagnosticsCsv;
    std::string convergenceCsv;
    std::string out;
    bool plot = false;

    // NN-specific options
    std::string modelPath =
        GISMO_DATA_DIR "onnx_models/"
        "model_GeometryConditionedLinearOperator_best_YetiSchurTransformer.onnx";
    std::string nnInputName    = "input";
    std::string nnOutputName   = "u";
    std::string nnAuxName      = "obj.1";
    std::string nnQName        = "Q";
    std::string nnKScaledName  = "K_scaled";
    std::string nnEpsilonName  = "epsilon";
    std::string neuralTransfer = "native";
    index_t modelDegree = 2;
    index_t modelRefinements = 2;
    index_t projectorNeighbors = 4;
    real_t projectorPower = 2.0;
    std::string transferSmoother = "jacobi";
    real_t transferJacobiScale = 0.75;
    real_t nativeJacobiBlend = 0.0;
    index_t spectralCorrectionRank = 0;
    real_t localSpectralCorrectionFraction = 1.0;
    index_t globalSpectralCorrectionRank = 0;
    bool disableGlobalMetricRepair=false;
    bool localKernelCompatible=false;
    index_t classicalCorrectionRank=-1,classicalCorrectionOversampling=-1;
    std::string globalSpectralCorrectionMethod = "exact";
    index_t globalSpectralCorrectionOversampling = 8;
    index_t globalSpectralCorrectionPower = 2;
    index_t globalSpectralCorrectionMinimumBlockSize = 4;
    index_t globalSpectralCorrectionExactInterfaceThreshold = 16;
    real_t globalSpectralCorrectionResidualTolerance = 1e-2;
    bool classicalGlobalCorrection = false;
    bool denseNeuralCache = false;
    bool denseExactCache = false;
    bool neuralTraceCache=false,matchedTraceControl=false,vanillaControls=false,neuralAssemblyCache=false,parallelPrimalTrace=false;
    bool useCuda = false;
    index_t inferenceBatchSize = 64;

    gsCmdLine cmd("Solves a PDE with IETI, using a neural-network Schur complement inside the scaled Dirichlet preconditioner.");
    cmd.addString("g", "Geometry",              "Geometry file", geometry);
    cmd.addString("a", "Coeff",                 "Coefficient function a(x)", coeff);
    cmd.addInt   ("",  "SplitPatches",          "Split every patch that many times in 2^d patches", splitPatches);
    cmd.addReal  ("",  "StretchGeometry",       "Stretch geometry in x-direction by the given factor", stretchGeometry);
    cmd.addInt   ("r", "Refinements",           "Number of uniform h-refinement steps to perform before solving", refinements);
    cmd.addInt   ("p", "Degree",                "Degree of the B-spline discretization space", degree);
    cmd.addString("",  "SquareDiscretization",  "Element equalisation: off (native, patches differ) | global (all patches identical)", squareDiscr);
    cmd.addString("b", "BoundaryConditions",    "Boundary conditions", boundaryConditions);
    cmd.addString("c", "Primals",               "Primal constraints (c=corners, e=edges, f=faces)", primals);
    cmd.addSwitch("e", "EliminateCorners",      "Eliminate corners (if they are primals)", eliminateCorners);
    cmd.addReal  ("t", "Solver.Tolerance",      "Stopping criterion for linear solver", tolerance);
    cmd.addInt   ("",  "Solver.MaxIterations",  "Maximum iterations for linear solver", maxIterations);
    cmd.addSwitch("",  "Solver.CalcEigenvalues","Estimate eigenvalues based on Lanczos", calcEigenvalues);
    cmd.addInt   ("",  "num_run",               "Number of times the solve is repeated; the reported solve time is the mean over the repeats (setup is measured once)", numRun);
    cmd.addInt   ("",  "apply_repeats",         "Number of preconditioner-only applications used to measure mean application time (0 disables)", applyRepeats);
    cmd.addSwitch("",  "SpectralDiagnostics",   "Compute per-patch neural-vs-exact Schur spectral diagnostics", spectralDiagnostics);
    cmd.addSwitch("",  "VerifySolution", "Audit every reconstructed solution against an independent global direct solve (outside timings)", verifySolution);
    cmd.addString("",  "benchmark_label",       "Optional case label stored in benchmark CSV output", benchmarkLabel);
    cmd.addString("",  "benchmark_csv",         "Append the three-method benchmark summary to this CSV", benchmarkCsv);
    cmd.addString("",  "diagnostics_csv",       "Write per-patch spectral diagnostics to this CSV", diagnosticsCsv);
    cmd.addString("",  "convergence_csv",       "Write last-run residual histories to this CSV", convergenceCsv);
    cmd.addString("m", "model",                 "Path to the ONNX model file", modelPath);
    cmd.addString("",  "nnInput",               "ONNX primary input tensor name", nnInputName);
    cmd.addString("",  "nnOutput",              "ONNX output tensor name (used only for the one-time setup-time formula cross-check)", nnOutputName);
    cmd.addString("",  "nnAux",                 "ONNX auxiliary (geometry) input tensor name", nnAuxName);
    cmd.addString("",  "nnQ",                   "ONNX 'Q' output tensor name", nnQName);
    cmd.addString("",  "nnKScaled",             "ONNX 'K_scaled' output tensor name", nnKScaledName);
    cmd.addString("",  "nnEpsilon",             "ONNX 'epsilon' output tensor name", nnEpsilonName);
    cmd.addString("",  "NeuralTransfer",        "Neural discretization transfer: native | nearest | idw | nested | basis", neuralTransfer);
    cmd.addInt   ("",  "ModelDegree",           "Polynomial degree used to train the model", modelDegree);
    cmd.addInt   ("",  "ModelRefinements",      "Uniform refinement level used to train the model", modelRefinements);
    cmd.addInt   ("",  "ProjectorNeighbors",    "Coarse neighbours for the idw projector", projectorNeighbors);
    cmd.addReal  ("",  "ProjectorPower",        "Inverse-distance exponent for the idw projector", projectorPower);
    cmd.addString("",  "TransferSmoother",      "Fine-mode stabilization for projected models: epsilon | jacobi", transferSmoother);
    cmd.addReal  ("",  "TransferJacobiScale",   "Scale applied to the fine stiffness-Jacobi complement", transferJacobiScale);
    cmd.addReal  ("",  "NativeJacobiBlend",     "Convex weight in [0,1] for blending a native neural operator with stiffness Jacobi", nativeJacobiBlend);
    cmd.addInt   ("",  "SpectralCorrectionRank","Number of worst exact-vs-neural generalized eigenmodes corrected per patch during setup", spectralCorrectionRank);
    cmd.addReal  ("",  "LocalSpectralCorrectionFraction","Maximum fraction in (0,1] of positive local modes corrected on any patch", localSpectralCorrectionFraction);
    cmd.addInt   ("",  "GlobalSpectralCorrectionRank","Number of extremal assembled PCG modes corrected by a global low-rank coarse operator", globalSpectralCorrectionRank);
    cmd.addString("",  "GlobalSpectralCorrectionMethod","Global coarse-space construction: auto | exact | randomized | randomized-mf | krylov", globalSpectralCorrectionMethod);
    cmd.addInt   ("",  "GlobalSpectralCorrectionOversampling","Extra randomized Ritz vectors beyond the requested correction rank", globalSpectralCorrectionOversampling);
    cmd.addInt   ("",  "GlobalSpectralCorrectionPower","Krylov depth minus one (or block-power steps for the dense randomized method)", globalSpectralCorrectionPower);
    cmd.addInt   ("",  "GlobalSpectralCorrectionMinimumBlockSize","Minimum starting block width for the matrix-free Krylov correction (captures repeated interface modes)", globalSpectralCorrectionMinimumBlockSize);
    cmd.addInt   ("",  "GlobalSpectralCorrectionExactInterfaceThreshold","With method=auto, use deterministic dense Ritz construction only when the interface dimension does not exceed this threshold", globalSpectralCorrectionExactInterfaceThreshold);
    cmd.addReal  ("",  "GlobalSpectralCorrectionResidualTolerance","Maximum relative generalized-eigen residual accepted for a matrix-free Ritz correction mode", globalSpectralCorrectionResidualTolerance);
    cmd.addInt("", "SetupBlockSize", "Maximum simultaneous RHS in setup operator applications", setupBlockSize);
    cmd.addSwitch("", "RepairGlobalMetric", "Refresh and certify the paired Ritz Gram normalization", repairGlobalMetric);
    cmd.addSwitch("", "DisableGlobalMetricRepair", "Historical ablation only: disable global metric certification", disableGlobalMetricRepair);
    cmd.addString("", "GlobalSpectralTarget", "Positive spectral replacement target: unity | median | midrange", globalSpectralTarget);
    cmd.addReal("", "GlobalSpectralSelectionRatio", "Retain Ritz modes outside [gamma/ratio,gamma*ratio], ratio >= 1", globalSelectionRatio);
    cmd.addSwitch("", "ParallelGlobalProducts", "Parallel coarse reductions and row-wise low-rank updates", parallelGlobalProducts);
    cmd.addSwitch("", "LocalKernelCompatible", "Calibrate on the positive local Schur subspace and preserve its kernel", localKernelCompatible);
    cmd.addInt("", "ClassicalGlobalCorrectionRank", "Separate classical rank budget; -1 inherits the neural budget", classicalCorrectionRank);
    cmd.addInt("", "ClassicalGlobalCorrectionOversampling", "Separate classical search oversampling; -1 inherits the neural value", classicalCorrectionOversampling);
    cmd.addString("", "PatchAssemblyBackend", "Parallel patch sum: generic | gather (deterministic rows)", patchAssemblyBackend);
    cmd.addSwitch("", "VerifyOperators", "Verify blocked/reference actions and symmetry outside timing", verifyOperators);
    cmd.addSwitch("", "NeuralTraceCache", "Cache exact jump-supported local inverse responses for the neural solve only", neuralTraceCache);
    cmd.addSwitch("", "MatchedTraceControl", "Diagnostic: also time ordinary SD with the neural exact-operator trace cache", matchedTraceControl);
    cmd.addSwitch("", "VanillaControls", "Use unmodified G+Smo Schur and scaled-Dirichlet operator applications for the classical controls", vanillaControls);
    cmd.addSwitch("", "NeuralAssemblyCache", "Cache neural local trace sums as CSR and parallelize the separate primal response", neuralAssemblyCache);
    cmd.addSwitch("", "NeuralSIMD", "Runtime-dispatched neural/trace dot kernels with unchanged Eigen/G+Smo ABI", neuralSIMD);
    cmd.addSwitch("", "ParallelPrimalTrace", "Distribute cached primal response rows among the six-worker team", parallelPrimalTrace);
    cmd.addSwitch("", "FuseNeuralProducts", "Fuse neural patch actions and signed coarse products in one OpenMP team", fuseNeuralProducts);
    cmd.addSwitch("",  "ClassicalGlobalCorrection","Also apply the same global correction to scaled-Dirichlet IETI-DP (reference ablation)", classicalGlobalCorrection);
    cmd.addSwitch("",  "DenseNeuralCache",      "Materialize each final neural local operator and use one cached dense matvec per application", denseNeuralCache);
    cmd.addSwitch("",  "DenseExactCache",       "Materialize each exact local Schur operator and use one cached dense matvec per application", denseExactCache);
    cmd.addInt   ("",  "InferenceBatchSize",    "Maximum number of patch geometries per setup-only ONNX call (dynamic-batch models only)", inferenceBatchSize);
    cmd.addSwitch(     "cuda",                  "Use CUDA execution provider", useCuda);
    cmd.addString("",  "out",                   "Write solution and used options to file", out);
    cmd.addSwitch(     "plot",                  "Plot the result with Paraview", plot);

    try { cmd.getValues(argc,argv); } catch (int rv) { return rv; }

    if (numRun < 1) numRun = 1;
    if(neuralSIMD)gsInfo << "NEURAL_ARITHMETIC_CSV," << (neural_arithmetic::available() ? "avx512":"scalar") << '\n';
    GISMO_ENSURE(setupBlockSize>0,"SetupBlockSize must be positive.");
    repairGlobalMetric=!disableGlobalMetricRepair;
    GISMO_ENSURE(classicalCorrectionRank>=-1 && classicalCorrectionOversampling>=-1,"Classical correction parameters must be >= -1.");
    if (classicalCorrectionRank<0)classicalCorrectionRank=globalSpectralCorrectionRank;
    if (classicalCorrectionOversampling<0)classicalCorrectionOversampling=globalSpectralCorrectionOversampling;
    GISMO_ENSURE(globalSpectralTarget=="unity" || globalSpectralTarget=="median" || globalSpectralTarget=="midrange", "Unknown spectral target.");
    GISMO_ENSURE(globalSelectionRatio>=1 && std::isfinite(globalSelectionRatio), "Spectral selection ratio must be finite and >= 1.");
    GISMO_ENSURE(patchAssemblyBackend=="generic" || patchAssemblyBackend=="gather",
                 "PatchAssemblyBackend must be generic or gather.");
    if (applyRepeats < 0) applyRepeats = 0;
    if (inferenceBatchSize < 1)
    {
        gsInfo << "--InferenceBatchSize must be positive.\n";
        return EXIT_FAILURE;
    }
    if (neuralTransfer != "native" && neuralTransfer != "nearest"
        && neuralTransfer != "idw" && neuralTransfer != "nested"
        && neuralTransfer != "basis")
    {
        gsInfo << "Invalid --NeuralTransfer '" << neuralTransfer
               << "'. Use native, nearest, idw, nested, or basis.\n";
        return EXIT_FAILURE;
    }
    if (neuralTransfer == "nested"
        && (degree != modelDegree || refinements <= modelRefinements))
    {
        gsInfo << "--NeuralTransfer nested requires the same model/target "
                  "degree and a strictly finer target refinement.\n";
        return EXIT_FAILURE;
    }
    if (projectorNeighbors < 1 || projectorPower <= 0)
    {
        gsInfo << "--ProjectorNeighbors must be positive and --ProjectorPower must be > 0.\n";
        return EXIT_FAILURE;
    }
    if ((transferSmoother != "epsilon" && transferSmoother != "jacobi")
        || transferJacobiScale <= 0)
    {
        gsInfo << "--TransferSmoother must be epsilon or jacobi, and "
                  "--TransferJacobiScale must be positive.\n";
        return EXIT_FAILURE;
    }
    if (nativeJacobiBlend < 0 || nativeJacobiBlend > 1)
    {
        gsInfo << "--NativeJacobiBlend must lie in [0,1].\n";
        return EXIT_FAILURE;
    }
    if (spectralCorrectionRank < 0 || globalSpectralCorrectionRank < 0)
    {
        gsInfo << "Both spectral correction ranks must be non-negative.\n";
        return EXIT_FAILURE;
    }
    if (globalSpectralCorrectionMinimumBlockSize < 1
        || globalSpectralCorrectionExactInterfaceThreshold < 0)
    {
        gsInfo << "--GlobalSpectralCorrectionMinimumBlockSize must be positive "
                  "and --GlobalSpectralCorrectionExactInterfaceThreshold "
                  "must be non-negative.\n";
        return EXIT_FAILURE;
    }
    if (localSpectralCorrectionFraction <= 0
        || localSpectralCorrectionFraction > 1)
    {
        gsInfo << "--LocalSpectralCorrectionFraction must lie in (0,1].\n";
        return EXIT_FAILURE;
    }
    if ((globalSpectralCorrectionMethod != "auto"
         && globalSpectralCorrectionMethod != "exact"
         && globalSpectralCorrectionMethod != "randomized"
         && globalSpectralCorrectionMethod != "randomized-mf"
         && globalSpectralCorrectionMethod != "krylov")
        || globalSpectralCorrectionOversampling < 0
        || globalSpectralCorrectionPower < 0
        || globalSpectralCorrectionResidualTolerance <= 0)
    {
        gsInfo << "--GlobalSpectralCorrectionMethod must be auto, exact, randomized, randomized-mf, or krylov, "
                  "oversampling/power must be non-negative, and the residual tolerance must be positive.\n";
        return EXIT_FAILURE;
    }

    if ( ! gsFileManager::fileExists(geometry) )
    {
        gsInfo << "Geometry file could not be found.\n";
        gsInfo << "I was searching in the current directory and in: " << gsFileManager::getSearchPaths() << "\n";
        return EXIT_FAILURE;
    }

    gsInfo << "Run ieti_nn_example with options:\n" << cmd << std::endl;

    /******************* Define geometry ********************/

    gsInfo << "Define geometry... " << std::flush;

    gsMultiPatch<>::uPtr mpPtr = gsReadFile<>(geometry);
    if (!mpPtr)
    {
        gsInfo << "No geometry found in file " << geometry << ".\n";
        return EXIT_FAILURE;
    }
    gsMultiPatch<>& mp = *mpPtr;

    // Ensure a usable topology BEFORE splitting (see solver_benchmark_example.cpp
    // for the rationale): CAD formats like IGES/STEP arrive with no registered
    // interfaces, so recover the topology by geometric matching first, or a
    // subsequent uniformSplit()/IETI setup would silently treat every patch side
    // as an unglued boundary.
    if (mp.nInterfaces() == 0)
    {
        gsInfo << "(no interfaces registered, computing topology) " << std::flush;
        mp.computeTopology();
    }

    for (index_t i=0; i<splitPatches; ++i)
    {
        gsInfo << "split patches uniformly... " << std::flush;
        mp = mp.uniformSplit();
    }

    if (stretchGeometry!=1)
    {
       gsInfo << "and stretch it... " << std::flush;
       for (size_t i=0; i!=mp.nPatches(); ++i)
           const_cast<gsGeometry<>&>(mp[i]).scale(stretchGeometry,0);
    }

    gsInfo << "done.\n";

    /************** Define boundary conditions **************/

    gsInfo << "Define right-hand-side and boundary conditions... " << std::flush;

    gsFunctionExpr<> a( coeff, mp.geoDim() );
    gsFunctionExpr<> f( "2*sin(x)*cos(y)", mp.geoDim() );
    gsFunctionExpr<> gD( "sin(x)*cos(y)", mp.geoDim() );
    gsConstantFunction<> gN( 1.0, mp.geoDim() );

    gsBoundaryConditions<> bc;
    {
        const index_t len = boundaryConditions.length();
        index_t i = 0;
        for (gsMultiPatch<>::const_biterator it = mp.bBegin(); it < mp.bEnd(); ++it)
        {
            char b_local;
            if ( len == 1 )
                b_local = boundaryConditions[0];
            else if ( i < len )
                b_local = boundaryConditions[i];
            else
            {
                gsInfo << "\nNot enough boundary conditions given.\n";
                return EXIT_FAILURE;
            }

            if ( b_local == 'd' )
                bc.addCondition( *it, condition_type::dirichlet, &gD );
            else if ( b_local == 'n' )
                bc.addCondition( *it, condition_type::neumann, &gN );
            else
            {
                gsInfo << "\nInvalid boundary condition given; only 'd' (Dirichlet) and 'n' (Neumann) are supported.\n";
                return EXIT_FAILURE;
            }

            ++i;
        }
        if ( len > i )
            gsInfo << "\nToo many boundary conditions have been specified. Ignoring the remaining ones.\n";
        gsInfo << "done. "<<i<<" boundary conditions set.\n";
    }


    /************ Setup bases and adjust degree *************/

    gsInfo << "Setup bases and adjust degree... " << std::flush;

    // --SquareDiscretization global (default, matches solver_benchmark_example.cpp
    // and ieti_dataset_generation_example.cpp) makes every patch's raw basis
    // identical. makeInterfacesConforming then unions interface knots so the
    // dof-mapper/IETI matchWith still succeeds if patches were non-conforming.
    gsMultiBasis<> mb = makeBenchBasis(mp, degree, refinements, squareDiscr);
    makeInterfacesConforming(mp, mb);

    const bool useProjection = neuralTransfer != "native";
    gsMultiBasis<> modelMb;
    if (useProjection)
    {
        modelMb = makeBenchBasis(mp, modelDegree, modelRefinements, squareDiscr);
        makeInterfacesConforming(mp, modelMb);
        gsInfo << "Neural model discretization: degree " << modelDegree
               << ", refinements " << modelRefinements
               << "; transfer=" << neuralTransfer << ".\n";
    }

    gsInfo << "done.\n";

    for ( size_t i = 0; i < mb.nBases(); ++ i )
    {
        gsInfo << "Patch " << i << ": Degree " << mb[i].degree(0);
        for (short_t d = 1; d < mb[i].domainDim(); ++d) gsInfo << "x" << mb[i].degree(d);
        gsInfo << ", " << mb[i].size() << " basis functions.\n";
    }

    /********* Setup assembler and assemble matrix **********/

    gsInfo << "Setup assembler and assemble matrix... " << std::flush;

    const index_t nPatches = mp.nPatches();
    gsStopwatch combinedSetupTimer;
    double neuralPrecSetup = 0.0;
    double exactPrecSetup = 0.0;
    double localCalibrationTime = 0.0;

    gsIetiMapper<> ietiMapper;
    gsIetiMapper<> modelIetiMapper;

    {
        typedef gsExprAssembler<>::space  space;
        gsExprAssembler<> assembler;
        space u = assembler.getSpace(mb);
        bc.setGeoMap(mp);
        u.setup(bc, dirichlet::interpolation, 0);
        ietiMapper.init( mb, u.mapper(), u.fixedPart() );
    }

    if (useProjection)
    {
        typedef gsExprAssembler<>::space space;
        gsExprAssembler<> assembler;
        space u = assembler.getSpace(modelMb);
        u.setup(bc, dirichlet::interpolation, 0);
        modelIetiMapper.init(modelMb, u.mapper(), u.fixedPart());
    }

    bool cornersAsPrimals = false, edgesAsPrimals = false, facesAsPrimals = false;
    for (size_t i=0; i<primals.length(); ++i)
        switch (primals[i])
        {
            case 'c': cornersAsPrimals = true;   break;
            case 'e': edgesAsPrimals = true;     break;
            case 'f': facesAsPrimals = true;     break;
            default:
                gsInfo << "\nUnkown type of primal constraint: \"" << primals[i] << "\"\n";
                return EXIT_FAILURE;
        }

    if (cornersAsPrimals)
    {
        ietiMapper.cornersAsPrimals();
        if (useProjection) modelIetiMapper.cornersAsPrimals();
    }

    if (edgesAsPrimals)
    {
        ietiMapper.interfaceAveragesAsPrimals(mp,1);
        if (useProjection) modelIetiMapper.interfaceAveragesAsPrimals(mp,1);
    }

    if (facesAsPrimals)
    {
        ietiMapper.interfaceAveragesAsPrimals(mp,2);
        if (useProjection) modelIetiMapper.interfaceAveragesAsPrimals(mp,2);
    }

    bool fullyRedundant = true,
         noLagrangeMultipliersForCorners = cornersAsPrimals;
    ietiMapper.computeJumpMatrices(fullyRedundant, noLagrangeMultipliersForCorners);
    if (useProjection)
        modelIetiMapper.computeJumpMatrices(fullyRedundant, noLagrangeMultipliersForCorners);

    gsIetiSystem<> ieti;
    ieti.reserve(nPatches+1);

    gsScaledDirichletPrec<> neuralPrec, exactPrec;
    neuralPrec.reserve(nPatches);
    exactPrec.reserve(nPatches);
    std::vector<gsLinearOperator<>::Ptr> neuralSchurOps, exactSchurOps;
    neuralSchurOps.reserve(static_cast<size_t>(nPatches));
    exactSchurOps.reserve(static_cast<size_t>(nPatches));

    gsPrimalSystem<> primal(ietiMapper.nPrimalDofs());
    if (eliminateCorners)
        primal.setEliminatePointwiseConstraints(true);

    /******** Neural-network Schur complement setup *********/

    // Load the ONNX model ONCE and share the session across all patches.
    // Each per-patch gsNeuralPrec then only allocates its own small I/O
    // buffers + the bound geometry tensor, so adding patches is O(buffers)
    // not O(reload-model). Critical when patch count grows and even more
    // so with --cuda (no repeated upload of model weights to the GPU).
    gsInfo << "Load ONNX model: " << modelPath << " ("
           << (useCuda ? "CUDA" : "CPU") << ")... " << std::flush;
    gsStopwatch modelTimer;
    gsNeuralModel<real_t>::Ptr nnModel =
        gsNeuralModel<real_t>::Ptr(new gsNeuralModel<real_t>(modelPath, useCuda));
    const double modelLoadTime = modelTimer.stop();
    neuralPrecSetup += modelLoadTime;
    gsInfo << "done (" << modelLoadTime << " s).\n";

    // The model's fixed max shapes (see file header): patches with fewer
    // skeleton/free dofs than these are zero-padded up to them.
    auto modelInputTrailingElems = [&nnModel](
        const std::string & name) -> index_t
    {
        const auto & names  = nnModel->inputNames();
        const auto & shapes = nnModel->inputShapes();
        for (size_t i = 0; i < names.size(); ++i)
            if (names[i] == name)
            {
                int64_t numel = 1;
                GISMO_ENSURE(shapes[i].size() >= 2,
                    "ieti_nn_example: model input '" << name
                    << "' must have a batch axis and at least one data axis.");
                for (size_t axis = 1; axis < shapes[i].size(); ++axis)
                {
                    const int64_t dimension = shapes[i][axis];
                    GISMO_ENSURE(dimension > 0,
                        "ieti_nn_example: only the leading batch axis may be "
                        "dynamic for model input '" << name << "'.");
                    numel *= dimension;
                }
                return static_cast<index_t>(numel);
            }
        GISMO_ERROR("ieti_nn_example: model input '" << name << "' not found.");
    };
    const index_t maxSkeleton = modelInputTrailingElems(nnInputName);
    const index_t maxLocal    = modelInputTrailingElems(nnAuxName) / 4;
    gsInfo << "NN model max shapes: skeleton dofs <= " << maxSkeleton
           << ", free local dofs <= " << maxLocal
           << " (patches are zero-padded up to these).\n";

    // Head count H for the Q/K_scaled decomposition: read from the model's
    // own 'Q' output shape [1, Smax, H], not hardcoded.
    auto modelOutputShape = [&nnModel](const std::string & name) -> std::vector<int64_t>
    {
        const auto & names  = nnModel->outputNames();
        const auto & shapes = nnModel->outputShapes();
        for (size_t i = 0; i < names.size(); ++i)
            if (names[i] == name) return shapes[i];
        GISMO_ERROR("ieti_nn_example: model output '" << name << "' not found.");
    };
    const std::vector<int64_t> qShape = modelOutputShape(nnQName);
    GISMO_ENSURE(qShape.size() == 3,
        "ieti_nn_example: model output '" << nnQName << "' has shape rank "
        << qShape.size() << ", expected rank 3.");
    index_t nHeads = qShape[2] > 0
        ? static_cast<index_t>(qShape[2]) : 0;
    if (nHeads == 0 || (qShape[1] > 0 && qShape[1] != maxSkeleton))
    {
        // Some legacy ONNX exporters propagate symbolic dimensions beyond the
        // requested batch axis.  Resolve the actual fixed factor dimensions
        // with one setup-only shape probe instead of hardcoding model width.
        Ort::MemoryInfo memoryInfo =
            Ort::MemoryInfo::CreateCpu(
                OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<float> residual(
            static_cast<size_t>(maxSkeleton), 0.0f);
        std::vector<float> geometryProbe(
            static_cast<size_t>(maxLocal * 4), 0.0f);
        for (index_t point = 0; point < maxLocal; ++point)
            geometryProbe[static_cast<size_t>(4 * point + 3)] = 1.0f;
        std::vector<int64_t> residualShape = {1, maxSkeleton};
        std::vector<int64_t> geometryShape = {1, maxLocal, 4};
        Ort::Value residualInput = Ort::Value::CreateTensor<float>(
            memoryInfo, residual.data(), residual.size(),
            residualShape.data(), residualShape.size());
        Ort::Value geometryInput = Ort::Value::CreateTensor<float>(
            memoryInfo, geometryProbe.data(), geometryProbe.size(),
            geometryShape.data(), geometryShape.size());
        const char * inputNames[] = {
            nnInputName.c_str(), nnAuxName.c_str()
        };
        const char * outputNames[] = {nnQName.c_str()};
        Ort::Value inputs[] = {
            std::move(residualInput), std::move(geometryInput)
        };
        auto outputs = nnModel->session().Run(
            Ort::RunOptions{nullptr}, inputNames, inputs, 2,
            outputNames, 1);
        const std::vector<int64_t> actualShape =
            outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        GISMO_ENSURE(actualShape.size() == 3
                  && actualShape[1] == maxSkeleton
                  && actualShape[2] > 0,
            "Runtime shape probe for '" << nnQName
            << "' did not produce [1,S,H].");
        nHeads = static_cast<index_t>(actualShape[2]);
    }
    gsInfo << "NN model head count H = " << nHeads
           << " (from '" << nnQName << "' output shape).\n";

    const real_t cacheTol = 1e-4;
    bool modelHasDynamicBatch = false;
    {
        const auto & names = nnModel->inputNames();
        const auto & shapes = nnModel->inputShapes();
        const auto & dynamicBatch = nnModel->inputDynamicBatch();
        for (size_t input = 0; input < names.size(); ++input)
            if (names[input] == nnInputName)
            {
                GISMO_ENSURE(!shapes[input].empty(),
                    "Neural input shape has no batch axis.");
                modelHasDynamicBatch = dynamicBatch[input];
                GISMO_ENSURE(modelHasDynamicBatch || shapes[input][0] == 1,
                    "Only dynamic-batch or legacy batch-1 neural inputs are "
                    "supported.");
            }
    }
    const index_t effectiveInferenceBatch =
        modelHasDynamicBatch ? inferenceBatchSize : 1;

    // Geometry and topology are known before local matrix assembly.  Evaluate
    // every patch's cacheable neural factors in setup batches now, then consume
    // the corresponding tensors inside the assembly loop.
    std::vector<gsMatrix<real_t> > fineFeaturesByPatch(
        static_cast<size_t>(nPatches));
    std::vector<gsMatrix<real_t> > modelFeaturesByPatch(
        static_cast<size_t>(nPatches));
    std::vector<std::vector<index_t> > modelSkeletonByPatch(
        static_cast<size_t>(nPatches));
    std::vector<gsMatrix<real_t> > inferenceFeatures(
        static_cast<size_t>(nPatches));
    std::vector<index_t> inferenceSkeletonSizes(
        static_cast<size_t>(nPatches));
    for (index_t k = 0; k < nPatches; ++k)
    {
        fineFeaturesByPatch[static_cast<size_t>(k)] =
            computePatchGeometryFeatures(
                mp, mb, ietiMapper.dofMapperLocal(k), k);
        const index_t nFineSkeleton = static_cast<index_t>(
            ietiMapper.skeletonDofs(k).size());
        if (!useProjection)
        {
            GISMO_ENSURE(
                fineFeaturesByPatch[static_cast<size_t>(k)].cols() <= maxLocal,
                "ieti_nn_example: patch " << k << " has "
                << fineFeaturesByPatch[static_cast<size_t>(k)].cols()
                << " free local dofs, exceeding model capacity "
                << maxLocal << ".");
            GISMO_ENSURE(nFineSkeleton <= maxSkeleton,
                "ieti_nn_example: patch " << k << " has " << nFineSkeleton
                << " skeleton dofs, exceeding model capacity "
                << maxSkeleton << ".");
            inferenceFeatures[static_cast<size_t>(k)] =
                gsMatrix<real_t>::Zero(4, maxLocal);
            inferenceFeatures[static_cast<size_t>(k)].leftCols(
                fineFeaturesByPatch[static_cast<size_t>(k)].cols()) =
                fineFeaturesByPatch[static_cast<size_t>(k)];
            inferenceSkeletonSizes[static_cast<size_t>(k)] = nFineSkeleton;
        }
        else
        {
            modelFeaturesByPatch[static_cast<size_t>(k)] =
                computePatchGeometryFeatures(
                    mp, modelMb, modelIetiMapper.dofMapperLocal(k), k);
            modelSkeletonByPatch[static_cast<size_t>(k)] =
                modelIetiMapper.skeletonDofs(k);
            const index_t nModelSkeleton = static_cast<index_t>(
                modelSkeletonByPatch[static_cast<size_t>(k)].size());
            GISMO_ENSURE(
                modelFeaturesByPatch[static_cast<size_t>(k)].cols() <= maxLocal,
                "ieti_nn_example: model-level patch " << k << " has "
                << modelFeaturesByPatch[static_cast<size_t>(k)].cols()
                << " free local dofs, exceeding model capacity "
                << maxLocal << ".");
            GISMO_ENSURE(nModelSkeleton <= maxSkeleton,
                "ieti_nn_example: model-level patch " << k << " has "
                << nModelSkeleton
                << " skeleton dofs, exceeding model capacity "
                << maxSkeleton << ".");
            inferenceFeatures[static_cast<size_t>(k)] =
                gsMatrix<real_t>::Zero(4, maxLocal);
            inferenceFeatures[static_cast<size_t>(k)].leftCols(
                modelFeaturesByPatch[static_cast<size_t>(k)].cols()) =
                modelFeaturesByPatch[static_cast<size_t>(k)];
            inferenceSkeletonSizes[static_cast<size_t>(k)] = nModelSkeleton;
        }
    }
    gsStopwatch batchedInferenceTimer;
    std::vector<gsCachedSchurTensors<real_t> > cachedPatchTensors =
        computeCachedSchurTensorsBatch<real_t>(
            nnModel, nnInputName, nnAuxName, nnOutputName,
            nnQName, nnKScaledName, nnEpsilonName,
            inferenceFeatures, inferenceSkeletonSizes,
            maxSkeleton, nHeads, effectiveInferenceBatch,
            cacheTol);
    const double batchedInferenceTime = batchedInferenceTimer.stop();
    neuralPrecSetup += batchedInferenceTime;
    gsInfo << "Cached neural factors for " << nPatches << " patches in "
           << batchedInferenceTime << " s using ONNX batches <= "
           << effectiveInferenceBatch << ".\n";

    for (index_t k=0; k<nPatches; ++k)
    {
        gsBoundaryConditions<> bc_local;
        bc.getConditionsForPatch(k,bc_local);
        gsMultiPatch<> mp_local = mp[k];
        gsMultiBasis<> mb_local = mb[k];

        typedef gsExprAssembler<>::geometryMap geometryMap;
        typedef gsExprAssembler<>::variable    variable;
        typedef gsExprAssembler<>::space       space;

        gsExprAssembler<> assembler(1,1);
        assembler.setIntegrationDomain(mb_local.domain());
        gsExprEvaluator<> ev(assembler);
        geometryMap G = assembler.getMap(mp_local);
        space u = assembler.getSpace(mb_local);
        bc_local.setGeoMap(mp_local);
        u.setup(bc_local, dirichlet::interpolation, 0);
        ietiMapper.initFeSpace(u,k);

        auto ff = assembler.getCoeff(f, G);
        auto aa = assembler.getCoeff(a, G);

        assembler.initSystem();
        assembler.assemble( aa.val() * igrad(u, G) * igrad(u, G).tr() * meas(G), u * ff * meas(G) );

        variable g_N = assembler.getBdrFunction();
        assembler.assembleBdr(bc_local.get("Neumann"),  u * g_N.val() * nv(G).norm() );

        gsSparseMatrix<real_t, RowMajor> jumpMatrix  = ietiMapper.jumpMatrix(k);
        gsSparseMatrix<>                 localMatrix = assembler.matrix();
        gsMatrix<>                       localRhs    = assembler.rhs();

        const std::vector<index_t> skeletonDofs = ietiMapper.skeletonDofs(k);

        // Exact scaled-Dirichlet local Schur operator.  Its interior Cholesky
        // factorization is incremental preconditioner setup; the IETI operator's
        // own local LU factors are common to all three methods and are timed below.
        gsStopwatch exactTimer;
        std::pair<gsSparseMatrix<real_t, RowMajor>,
                  gsLinearOperator<>::Ptr> exactData =
            gsScaledDirichletPrec<>::restrictToSkeleton(
                jumpMatrix, localMatrix, skeletonDofs);
        gsLinearOperator<>::Ptr exactSchurOp = exactData.second;
        if (denseExactCache)
            exactSchurOp = makeDenseCachedOperator(exactSchurOp);
        exactPrec.addSubdomain(exactData.first.moveToPtr(), exactSchurOp);
        exactSchurOps.push_back(exactSchurOp);
        exactPrecSetup += exactTimer.stop();

        // --- Cached neural Schur complement for this patch ---------------
        // Runs the model ONCE (computeCachedSchurTensors) to extract and
        // cross-check Q/K_scaled/epsilon for this patch's geometry; the CG
        // solve below then only ever calls gsCachedNeuralSchurOp::apply(),
        // which is pure gsMatrix algebra -- no ONNX Run() per iteration.
        gsStopwatch neuralTimer;
        const gsMatrix<real_t> & fineFeatures =
            fineFeaturesByPatch[static_cast<size_t>(k)];
        const index_t nSkeleton = static_cast<index_t>(skeletonDofs.size());

        gsLinearOperator<>::Ptr nnSchurOp;
        if (!useProjection)
        {
            gsCachedSchurTensors<real_t> tensors =
                std::move(cachedPatchTensors[static_cast<size_t>(k)]);
            gsMatrix<real_t> jacobiDiagonal;
            if (nativeJacobiBlend > 0)
            {
                jacobiDiagonal.resize(nSkeleton, 1);
                for (index_t i = 0; i < nSkeleton; ++i)
                    jacobiDiagonal(i, 0) = transferJacobiScale
                        * localMatrix.coeff(skeletonDofs[static_cast<size_t>(i)],
                                            skeletonDofs[static_cast<size_t>(i)]);
            }
            nnSchurOp = std::make_shared<gsCachedNeuralSchurOp<real_t>>(
                std::move(tensors), maxSkeleton, nSkeleton, nativeJacobiBlend,
                std::move(jacobiDiagonal));
        }
        else
        {
            const gsMatrix<real_t> & modelFeatures =
                modelFeaturesByPatch[static_cast<size_t>(k)];
            const std::vector<index_t> & modelSkeletonDofs =
                modelSkeletonByPatch[static_cast<size_t>(k)];
            const index_t nModelSkeleton =
                static_cast<index_t>(modelSkeletonDofs.size());
            gsCachedSchurTensors<real_t> tensors =
                std::move(cachedPatchTensors[static_cast<size_t>(k)]);

            gsMatrix<real_t> projector;
            if (neuralTransfer == "nested")
            {
                projector = makeNestedSkeletonProlongation(
                    modelMb[k], modelIetiMapper.dofMapperLocal(k),
                    modelSkeletonDofs,
                    mb[k], ietiMapper.dofMapperLocal(k), skeletonDofs,
                    refinements - modelRefinements, k);
            }
            else if (neuralTransfer == "basis")
            {
                projector = makeBasisSkeletonProjector(
                    modelMb[k], modelIetiMapper.dofMapperLocal(k),
                    modelSkeletonDofs,
                    mb[k], ietiMapper.dofMapperLocal(k), skeletonDofs, k);
            }
            else
            {
                const gsMatrix<real_t> fineCoordinates =
                    skeletonCoordinates(fineFeatures, skeletonDofs);
                const gsMatrix<real_t> modelCoordinates =
                    skeletonCoordinates(modelFeatures, modelSkeletonDofs);
                projector = makeCoordinateProjector(
                    fineCoordinates, modelCoordinates, neuralTransfer,
                    projectorNeighbors, projectorPower, k);
            }
            gsMatrix<real_t> jacobiDiagonal;
            if (transferSmoother == "jacobi")
            {
                jacobiDiagonal.resize(nSkeleton, 1);
                for (index_t i = 0; i < nSkeleton; ++i)
                    jacobiDiagonal(i, 0) = transferJacobiScale
                        * localMatrix.coeff(skeletonDofs[static_cast<size_t>(i)],
                                            skeletonDofs[static_cast<size_t>(i)]);
            }
            nnSchurOp = std::make_shared<gsProjectedCachedNeuralSchurOp<real_t>>(
                std::move(tensors), std::move(projector), nModelSkeleton,
                std::move(jacobiDiagonal));
        }

        gsStopwatch localCalibrationTimer;
        nnSchurOp = localKernelCompatible
            ? makeKernelCompatibleCalibratedOperator(exactSchurOp,nnSchurOp,spectralCorrectionRank,localSpectralCorrectionFraction,k)
            : makeSpectrallyCorrectedOperator(exactSchurOp,nnSchurOp,spectralCorrectionRank,localSpectralCorrectionFraction,k);
        localCalibrationTime += localCalibrationTimer.stop();
        if (denseNeuralCache)
            nnSchurOp = makeDenseCachedOperator(nnSchurOp);

        neuralPrec.addSubdomain(
            gsScaledDirichletPrec<>::restrictJumpMatrix(jumpMatrix, skeletonDofs).moveToPtr(),
            nnSchurOp
        );
        neuralSchurOps.push_back(nnSchurOp);
        neuralPrecSetup += neuralTimer.stop();
        // ----------------------------------------------------------------

        // primal.handleConstraints rewrites jumpMatrix/localMatrix/localRhs;
        // must run after prec.addSubdomain so the un-modified jump matrix
        // is what we restricted above.
        auto const & pConstraints = ietiMapper.primalConstraints(k);
        auto const & pDofIndices  = ietiMapper.primalDofIndices(k);

        std::vector<gsSparseVector<real_t>> uniqueConstraints;
        std::vector<index_t> uniqueDofIndices;
        // A collapsed CAD edge can identify distinct local corners with one
        // global primal value. Retain each independent local constraint.
        for (size_t i = 0; i < pDofIndices.size(); ++i)
        {
            // Skip constraints whose vector is zero: the corner DOF is entirely
            // on the Dirichlet boundary for this patch, so it has been eliminated
            // from the local free-DOF basis. Adding a zero row/column to the
            // saddle-point system would make it singular and crash the SparseLU
            // solve (see solver_benchmark_example.cpp's IETI-DP block).
            if (pConstraints[i].nonZeros() == 0) continue;
            bool duplicate = false;
            for (size_t j=0; j<uniqueConstraints.size(); ++j)
                if (uniqueDofIndices[j] == pDofIndices[i]
                    && (uniqueConstraints[j]-pConstraints[i]).norm() == 0)
                    duplicate = true;
            if (!duplicate)
            {
                uniqueConstraints.push_back(pConstraints[i]);
                uniqueDofIndices.push_back(pDofIndices[i]);
            }
        }

        primal.handleConstraints(
            uniqueConstraints,
            uniqueDofIndices,
            jumpMatrix,
            localMatrix,
            localRhs
        );

        ieti.addSubdomain(
            jumpMatrix.moveToPtr(),
            makeMatrixOp(localMatrix.moveToPtr()),
            give(localRhs)
        );
    } // end for

    if (ietiMapper.nPrimalDofs()>0)
    {
        gsLinearOperator<>::Ptr localSolver
            = makeSparseCholeskySolver(primal.localMatrix());

        ieti.addSubdomain(
            primal.jumpMatrix().moveToPtr(),
            makeMatrixOp(primal.localMatrix().moveToPtr()),
            give(primal.localRhs()),
            localSolver
        );
    }

    gsInfo << "done. " << ietiMapper.nPrimalDofs() << " primal dofs.\n";

    /**************** Setup solver and solve ****************/

    gsInfo << "Setup solver and solve... \n"
        "    Setup multiplicity scaling... " << std::flush;

    gsStopwatch exactScalingTimer;
    exactPrec.setupMultiplicityScaling();
    exactPrecSetup += exactScalingTimer.stop();

    gsStopwatch neuralScalingTimer;
    neuralPrec.setupMultiplicityScaling();
    neuralPrecSetup += neuralScalingTimer.stop();

    gsInfo << "done.\n    Setup rhs... " << std::flush;
    gsMatrix<> rhsForSchur = ieti.rhsForSchurComplement();

    gsLinearOperator<>::Ptr schurOp = ieti.schurComplement();
    const gsLinearOperator<>::Ptr referenceSchurOp=schurOp;
    if (patchAssemblyBackend=="gather")schurOp=makeParallelIetiOp<real_t>(
        ieti,nPatches+(ietiMapper.nPrimalDofs()>0 ? 1:0));
    gsStopwatch exactOpTimer;
    gsLinearOperator<>::Ptr exactPrecOp = exactPrec.preconditioner();
    const gsLinearOperator<>::Ptr referenceExactPrecOp=exactPrecOp;
    if (patchAssemblyBackend=="gather")exactPrecOp=makeParallelPrecOp<real_t>(exactPrec,nPatches);
    exactPrecSetup += exactOpTimer.stop();
    if(vanillaControls)exactPrecOp=referenceExactPrecOp;
    const gsLinearOperator<>::Ptr classicalSchurOp=vanillaControls ? referenceSchurOp:schurOp;
    gsLinearOperator<>::Ptr correctedExactPrecOp = exactPrecOp;
    double exactCorrectionSetup = 0.0;
    if (classicalGlobalCorrection)
    {
        gsStopwatch exactCorrectionTimer;
        correctedExactPrecOp = makeGloballyCorrectedPreconditioner(
            schurOp, exactPrecOp, classicalCorrectionRank,
            globalSpectralCorrectionMethod,
            classicalCorrectionOversampling,
            globalSpectralCorrectionPower,
            globalSpectralCorrectionMinimumBlockSize,
            globalSpectralCorrectionExactInterfaceThreshold,
            globalSpectralCorrectionResidualTolerance);
        exactCorrectionSetup = exactCorrectionTimer.stop();
    }
    gsStopwatch neuralOpTimer;
    gsLinearOperator<>::Ptr neuralSchurOp=schurOp;
    double traceCacheSetup=0.0;
    if(neuralTraceCache)
    {
        gsStopwatch cacheTimer;size_t cacheBytes=0;
        neuralSchurOp=makeTraceCachedIetiOp<real_t>(ieti,
            nPatches+(ietiMapper.nPrimalDofs()>0 ? 1:0),setupBlockSize,cacheBytes,
            neuralAssemblyCache,ietiMapper.nPrimalDofs()>0 ? nPatches:-1,neuralSIMD,parallelPrimalTrace);
        traceCacheSetup=cacheTimer.stop();
        gsInfo << "TRACE_CACHE_CSV," << nPatches << ',' << cacheBytes << ',' << traceCacheSetup << '\n';
    }
    gsLinearOperator<>::Ptr neuralPrecOp = neuralPrec.preconditioner();
    if (patchAssemblyBackend=="gather")neuralPrecOp=makeParallelPrecOp<real_t>(neuralPrec,nPatches);
    if(neuralAssemblyCache)
    {
        size_t cacheBytes=0;
        neuralPrecOp=makeDenseCachedPrecOp<real_t>(neuralPrec,nPatches,setupBlockSize,cacheBytes,true,neuralSIMD);
        gsInfo << "NEURAL_ASSEMBLY_CSV," << cacheBytes << '\n';
    }
    gsStopwatch globalCorrectionTimer;
    neuralPrecOp = makeGloballyCorrectedPreconditioner(
        neuralSchurOp, neuralPrecOp, globalSpectralCorrectionRank,
        globalSpectralCorrectionMethod,
        globalSpectralCorrectionOversampling,
        globalSpectralCorrectionPower,
        globalSpectralCorrectionMinimumBlockSize,
        globalSpectralCorrectionExactInterfaceThreshold,
        globalSpectralCorrectionResidualTolerance);
    const double globalCorrectionTime = globalCorrectionTimer.stop();
    neuralPrecSetup += neuralOpTimer.stop();
    // Diagnostic only: split of the neural setup into its components.
    gsInfo << "SETUP_BREAKDOWN_CSV," << modelLoadTime << ',' << batchedInferenceTime
           << ',' << localCalibrationTime << ',' << traceCacheSetup << ','
           << globalCorrectionTime << ',' << exactCorrectionSetup << ','
           << neuralPrecSetup << '\n';
    gsLinearOperator<>::Ptr identityPrecOp =
        gsIdentityOp<>::make(ieti.nLagrangeMultipliers());

    const double combinedSetup = combinedSetupTimer.stop();
    const double commonSetup = std::max(0.0,
        combinedSetup - exactPrecSetup - exactCorrectionSetup - neuralPrecSetup);

    gsLinearOperator<>::Ptr matchedPrecOp=exactPrecOp;
    double matchedCacheSetup=0.0;
    if(matchedTraceControl)
    {
        gsStopwatch cacheTimer;size_t cacheBytes=0;
        matchedPrecOp=makeDenseCachedPrecOp<real_t>(exactPrec,nPatches,setupBlockSize,cacheBytes,neuralAssemblyCache,neuralSIMD);
        matchedCacheSetup=cacheTimer.stop();
        gsInfo << "MATCHED_CACHE_CSV," << cacheBytes << ',' << matchedCacheSetup << '\n';
    }

    if (verifyOperators)
    {
        const index_t n=schurOp->rows();
        if(neuralTraceCache)
        {
            gsInfo << "OP_COST_CSV,F_original," << benchmarkApply(schurOp,n,10) << '\n';
            gsInfo << "OP_COST_CSV,F_neural," << benchmarkApply(neuralSchurOp,n,1000) << '\n';
            gsInfo << "OP_COST_CSV,P_neural," << benchmarkApply(neuralPrecOp,n,1000) << '\n';
        }
        gsMatrix<> probes(n,7);
        for (index_t j=0; j<7; ++j)
            for (index_t i=0; i<n; ++i)probes(i,j)=std::sin(real_t(i+1)*real_t(j+2));
        std::vector<std::pair<std::string,gsLinearOperator<>::Ptr> > audited={
            {"F",schurOp},{"SD",exactPrecOp},{"N",neuralPrecOp},{"SD+G",correctedExactPrecOp}};
        if(neuralTraceCache)audited.push_back({"F_N",neuralSchurOp});
        if(matchedTraceControl)audited.push_back({"SD_C",matchedPrecOp});
        for (const auto& item:audited)
        {
            gsMatrix<> block,columns(n,7),image;
            item.second->apply(probes,block);
            for (index_t j=0; j<7; ++j)
            {
                item.second->apply(probes.col(j),image);
                columns.col(j)=image;
            }
            const real_t blockError=(block-columns).norm()/std::max(real_t(1),columns.norm());
            const gsMatrix<> projected=probes.transpose()*block;
            const real_t symmetry=(projected-projected.transpose()).norm()
                                /std::max(real_t(1),projected.norm());
            real_t referenceError=0;
            if (item.first=="F" || item.first=="F_N" || item.first=="SD" || item.first=="SD_C")
            {
                ((item.first=="SD" || item.first=="SD_C") ? referenceExactPrecOp:referenceSchurOp)->apply(probes,image);
                referenceError=(block-image).norm()/std::max(real_t(1),image.norm());
            }
            gsInfo << "OP_VERIFY_CSV," << item.first << ',' << blockError << ','
                   << symmetry << ',' << referenceError << '\n';
            GISMO_ENSURE(blockError<1e-10 && symmetry<1e-10 && referenceError<1e-10,
                         "Blocked/reference operator audit failed for " << item.first);
        }
    }

    gsInfo << "done.\n    Benchmark the three IETI-DP variants... " << std::flush;

    const gsOptionList solverOptions = cmd.getGroup("Solver");
    const std::string reportedGlobalMethod =
        globalSpectralCorrectionMethod == "auto"
        ? (ieti.nLagrangeMultipliers()
               <= globalSpectralCorrectionExactInterfaceThreshold
           ? "exact" : "randomized-mf")
        : globalSpectralCorrectionMethod;
    std::string neuralMethod = useProjection
        ? std::string("neural projected ") + neuralTransfer
        : std::string("neural native");
    if (localKernelCompatible)neuralMethod+=" + kernel";
    if (spectralCorrectionRank > 0)
        neuralMethod += std::string(" + spectral-r")
                     + std::to_string(spectralCorrectionRank)
                     + "-f"
                     + std::to_string(localSpectralCorrectionFraction);
    if (globalSpectralCorrectionRank > 0)
        neuralMethod += std::string(" + global-r")
                     + std::to_string(globalSpectralCorrectionRank)
                     + (reportedGlobalMethod == "exact"
                        ? "-exact" : (reportedGlobalMethod == "krylov"
                          ? "-krylov" : (reportedGlobalMethod == "randomized-mf"
                            ? "-mfritz" : "-ritz")));
    if (denseNeuralCache)
        neuralMethod += " + dense";
    if(neuralTraceCache)neuralMethod+=" + trace-cache";
    if(neuralAssemblyCache)neuralMethod+=" + assembled";
    if(neuralSIMD)neuralMethod+=" + simd";
    std::vector<IetiPrecBenchResult> results;
    results.push_back(runIetiPrecBenchmark(
        neuralMethod, neuralSchurOp, neuralPrecOp, rhsForSchur,
        solverOptions, tolerance, numRun, applyRepeats, calcEigenvalues));
    if(matchedTraceControl)
        results.push_back(runIetiPrecBenchmark("scaled Dirichlet + matched caches",
            neuralSchurOp,matchedPrecOp,rhsForSchur,solverOptions,tolerance,numRun,applyRepeats,calcEigenvalues));
    if (classicalGlobalCorrection && matchedTraceControl)
    {
        // Diagnostic control: the same global correction on top of scaled
        // Dirichlet with the same dense caches as the neural solve.
        gsStopwatch matchedCorrectionTimer;
        gsLinearOperator<>::Ptr correctedMatchedPrecOp = makeGloballyCorrectedPreconditioner(
            neuralSchurOp, matchedPrecOp, classicalCorrectionRank,
            globalSpectralCorrectionMethod,
            classicalCorrectionOversampling,
            globalSpectralCorrectionPower,
            globalSpectralCorrectionMinimumBlockSize,
            globalSpectralCorrectionExactInterfaceThreshold,
            globalSpectralCorrectionResidualTolerance);
        gsInfo << "MATCHED_GLOBAL_SETUP_CSV," << matchedCacheSetup << ','
               << matchedCorrectionTimer.stop() << '\n';
        results.push_back(runIetiPrecBenchmark("scaled Dirichlet + matched caches + global",
            neuralSchurOp,correctedMatchedPrecOp,rhsForSchur,solverOptions,tolerance,numRun,applyRepeats,calcEigenvalues));
    }
    if (classicalGlobalCorrection)
    {
        std::string correctedClassicalMethod = std::string("scaled Dirichlet + global-r")
            + std::to_string(classicalCorrectionRank)
            + (reportedGlobalMethod == "exact"
               ? "-exact" : (reportedGlobalMethod == "krylov"
                 ? "-krylov" : (reportedGlobalMethod == "randomized-mf"
                   ? "-mfritz" : "-ritz")));
        results.push_back(runIetiPrecBenchmark(
            correctedClassicalMethod, classicalSchurOp, correctedExactPrecOp,
            rhsForSchur, solverOptions, tolerance, numRun, applyRepeats,
            calcEigenvalues));
    }
    results.push_back(runIetiPrecBenchmark(
        "scaled Dirichlet", classicalSchurOp, exactPrecOp, rhsForSchur,
        solverOptions, tolerance, numRun, applyRepeats, calcEigenvalues));
    results.push_back(runIetiPrecBenchmark(
        "none", classicalSchurOp, identityPrecOp, rhsForSchur,
        solverOptions, tolerance, numRun, applyRepeats, calcEigenvalues));

    gsInfo << "done.\n    Reconstruct neural solution from Lagrange multipliers... " << std::flush;
    std::vector<gsMatrix<>> uLocal = primal.distributePrimalSolution(
        ieti.constructSolutionFromLagrangeMultipliers(results[0].lambda)
    );
    gsMatrix<> uGlobal = ietiMapper.constructGlobalSolutionFromLocalSolutions(uLocal);
    gsInfo << "done.\n\n";

    if (verifySolution)
    {
        gsExprAssembler<> referenceAssembler(1,1);
        referenceAssembler.setIntegrationElements(mb);
        auto referenceMap = referenceAssembler.getMap(mp);
        auto referenceSpace = referenceAssembler.getSpace(mb);
        bc.setGeoMap(mp);
        referenceSpace.setup(bc, dirichlet::interpolation, 0);
        auto referenceLoad = referenceAssembler.getCoeff(f, referenceMap);
        auto referenceCoefficient = referenceAssembler.getCoeff(a, referenceMap);
        referenceAssembler.initSystem();
        referenceAssembler.assemble(
            referenceCoefficient.val()*igrad(referenceSpace,referenceMap)
            *igrad(referenceSpace,referenceMap).tr()*meas(referenceMap),
            referenceSpace*referenceLoad*meas(referenceMap));
        auto referenceNeumann = referenceAssembler.getBdrFunction();
        referenceAssembler.assembleBdr(bc.get("Neumann"),
            referenceSpace*referenceNeumann.val()*nv(referenceMap).norm());
        gsSparseSolver<>::SimplicialLDLT direct;
        direct.compute(referenceAssembler.matrix());
        GISMO_ENSURE(direct.info()==gsEigen::Success, "Reference factorization failed.");
        const gsMatrix<> reference = direct.solve(referenceAssembler.rhs());
        GISMO_ENSURE(direct.info()==gsEigen::Success, "Reference solve failed.");
        const real_t directResidual = (referenceAssembler.matrix()*reference
            -referenceAssembler.rhs()).norm()/referenceAssembler.rhs().norm();
        GISMO_ENSURE(directResidual < 1.e-8, "Reference residual is too large.");
        for (const IetiPrecBenchResult & result : results)
        {
            const auto local = primal.distributePrimalSolution(
                ieti.constructSolutionFromLagrangeMultipliers(result.lambda));
            const gsMatrix<> global = ietiMapper.constructGlobalSolutionFromLocalSolutions(local);
            const real_t physicalResidual = (referenceAssembler.matrix()*global
                -referenceAssembler.rhs()).norm()/referenceAssembler.rhs().norm();
            const real_t solutionDifference = (global-reference).norm()/reference.norm();
            real_t continuityDefect = 0;
            for (index_t k=0; k<nPatches; ++k)
                for (index_t j=0; j<mb[k].size(); ++j)
                    if (referenceSpace.mapper().is_free(j,k))
                        continuityDefect = std::max(continuityDefect,
                            std::abs(local[k](ietiMapper.dofMapperLocal(k).index(j,0),0)
                                     -global(referenceSpace.mapper().index(j,k),0)));
            continuityDefect /= std::max(real_t(1),global.cwiseAbs().maxCoeff());
            gsMatrix<> applied;
            schurOp->apply(result.lambda,applied);
            const real_t trueDualResidual = (applied-rhsForSchur).norm()/rhsForSchur.norm();
            gsInfo << "VERIFY_CSV," << csvField(result.method) << ','
                   << std::setprecision(17) << physicalResidual << ','
                   << solutionDifference << ',' << continuityDefect << ','
                   << trueDualResidual << ',' << directResidual << '\n';
            GISMO_ENSURE(physicalResidual < 100*tolerance
                         && solutionDifference < 100*tolerance
                         && continuityDefect < 100*tolerance
                         && trueDualResidual < 10*tolerance,
                         "Independent solution audit failed for " << result.method);
        }
    }

    /******************** Print end Exit ********************/

    gsInfo << "\n======================= IETI-DP preconditioner benchmark =======================\n"
           << "Common IETI setup [s]: " << commonSetup
           << "  (combined diagnostic run: " << combinedSetup << " s)\n"
           << "Patches: " << nPatches
           << ", multipliers: " << ieti.nLagrangeMultipliers()
           << ", primals: " << ietiMapper.nPrimalDofs() << "\n";
    gsInfo << std::left << std::setw(20) << "preconditioner"
           << std::right << std::setw(13) << "extra setup"
           << std::setw(15) << "solve mean"
           << std::setw(14) << "solve std"
           << std::setw(14) << "apply [us]"
           << std::setw(9) << "iters"
           << std::setw(14) << "final resid"
           << std::setw(12) << "cond. est."
           << std::setw(11) << "converged" << "\n";
    gsInfo << "-----------------------------------------------------------------------------------------------\n";

    bool success = true;
    for (size_t i = 0; i < results.size(); ++i)
    {
        const IetiPrecBenchResult & result = results[i];
        const double extraSetup = result.method == "scaled Dirichlet + matched caches"
            ? exactPrecSetup + traceCacheSetup + matchedCacheSetup
            : result.method == "scaled Dirichlet"
            ? exactPrecSetup
            : (result.method.find("scaled Dirichlet + global") == 0
               ? exactPrecSetup + exactCorrectionSetup
               : (result.method.find("neural") == 0 ? neuralPrecSetup : 0.0));
        success = success && result.converged;
        gsInfo << std::left << std::setw(20) << result.method
               << std::right << std::fixed << std::setprecision(6)
               << std::setw(13) << extraSetup
               << std::setw(15) << result.solveMean
               << std::setw(14) << result.solveStd
               << std::setw(14) << 1e6 * result.applyMean
               << std::setw(9) << result.iterations
               << std::scientific << std::setprecision(3)
               << std::setw(14) << result.finalResidual
               << std::setw(12) << result.conditionNumber
               << std::setw(11) << (result.converged ? "yes" : "NO") << "\n";

        gsInfo << "NNBENCH_CSV," << csvField(benchmarkLabel) << "," << csvField(geometry) << "," << csvField(modelPath) << ","
               << csvField(coeff) << "," << csvField(boundaryConditions) << "," << csvField(primals) << ","
               << tolerance << "," << maxIterations << "," << splitPatches << ","
               << stretchGeometry << "," << degree << "," << refinements << ","
               << modelDegree << "," << modelRefinements << "," << csvField(neuralTransfer) << ","
               << csvField(transferSmoother) << "," << transferJacobiScale << ","
               << nativeJacobiBlend << "," << spectralCorrectionRank << ","
               << localSpectralCorrectionFraction << ","
               << globalSpectralCorrectionRank << ","
               << csvField(globalSpectralCorrectionMethod) << ","
               << globalSpectralCorrectionOversampling << ","
               << globalSpectralCorrectionPower << ","
               << globalSpectralCorrectionMinimumBlockSize << ","
               << globalSpectralCorrectionExactInterfaceThreshold << ","
               << globalSpectralCorrectionResidualTolerance << ","
               << (denseNeuralCache ? 1 : 0) << "," << (denseExactCache ? 1 : 0) << ","
               << nPatches << "," << ieti.nLagrangeMultipliers() << ","
               << ietiMapper.nPrimalDofs() << "," << csvField(result.method) << ","
               << commonSetup << "," << extraSetup << ","
               << result.solveMean << "," << result.solveStd << ","
               << result.applyMean << "," << result.iterations << ","
               << result.finalResidual << "," << result.conditionNumber << ","
               << (result.converged ? 1 : 0) << "\n";
    }
    gsInfo << "===============================================================================================\n";

    const IetiPrecBenchResult * exactResult = NULL;
    for (size_t i = 0; i < results.size(); ++i)
        if (results[i].method == "scaled Dirichlet")
            exactResult = &results[i];
    GISMO_ENSURE(exactResult != NULL,
        "The scaled-Dirichlet reference result is missing.");
    if (exactResult->applyMean > 0 && results[0].applyMean > 0)
        gsInfo << "Neural/exact preconditioner-application speedup: "
               << exactResult->applyMean / results[0].applyMean << "x\n";
    const double solveSaving = exactResult->solveMean - results[0].solveMean;
    if (solveSaving > 0)
    {
        const double breakEven = std::max(0.0,
            (neuralPrecSetup - exactPrecSetup) / solveSaving);
        gsInfo << "Neural-vs-exact setup/solve break-even: " << breakEven
               << " right-hand sides (continuous estimate).\n";
    }
    else
        gsInfo << "Neural solve is not faster than exact in this run; no positive break-even exists.\n";

    if (!benchmarkCsv.empty())
    {
        const bool writeHeader = fileIsEmpty(benchmarkCsv);
        std::ofstream csv(benchmarkCsv.c_str(), std::ios::app);
        GISMO_ENSURE(csv, "Could not open benchmark CSV '" << benchmarkCsv << "'.");
        if (writeHeader)
            csv << "benchmark_label,geometry,model,coefficient,boundary_conditions,primals,tolerance,"
                   "max_iterations,split_patches,stretch,degree,refinements,"
                   "model_degree,model_refinements,neural_transfer,transfer_smoother,"
                   "transfer_jacobi_scale,native_jacobi_blend,spectral_correction_rank,"
                   "local_spectral_correction_fraction,"
                   "global_spectral_correction_rank,global_spectral_correction_method,"
                   "global_spectral_correction_oversampling,global_spectral_correction_power,"
                   "global_spectral_correction_minimum_block_size,"
                   "global_spectral_correction_exact_interface_threshold,"
                   "global_spectral_correction_residual_tolerance,"
                   "dense_neural_cache,dense_exact_cache,patches,"
                   "lagrange_dofs,primal_dofs,method,common_setup_s,prec_setup_s,"
                   "solve_mean_s,solve_std_s,apply_mean_s,iterations,final_residual,"
                   "condition_estimate,converged\n";
        csv << std::setprecision(17);
        for (size_t i = 0; i < results.size(); ++i)
        {
            const IetiPrecBenchResult & result = results[i];
            const double extraSetup = result.method == "scaled Dirichlet + matched caches"
            ? exactPrecSetup + traceCacheSetup + matchedCacheSetup
            : result.method == "scaled Dirichlet"
                ? exactPrecSetup
                : (result.method.find("scaled Dirichlet + global") == 0
                   ? exactPrecSetup + exactCorrectionSetup
                   : (result.method.find("neural") == 0 ? neuralPrecSetup : 0.0));
            csv << csvField(benchmarkLabel) << ',' << csvField(geometry) << ',' << csvField(modelPath) << ',' << csvField(coeff) << ','
                << csvField(boundaryConditions) << ',' << csvField(primals) << ',' << tolerance << ','
                << maxIterations << ',' << splitPatches << ',' << stretchGeometry << ','
                << degree << ',' << refinements << ',' << modelDegree << ','
                << modelRefinements << ',' << csvField(neuralTransfer) << ','
                << csvField(transferSmoother) << ',' << transferJacobiScale << ','
                << nativeJacobiBlend << ',' << spectralCorrectionRank << ','
                << localSpectralCorrectionFraction << ','
                << globalSpectralCorrectionRank << ','
                << csvField(globalSpectralCorrectionMethod) << ','
                << globalSpectralCorrectionOversampling << ','
                << globalSpectralCorrectionPower << ','
                << globalSpectralCorrectionMinimumBlockSize << ','
                << globalSpectralCorrectionExactInterfaceThreshold << ','
                << globalSpectralCorrectionResidualTolerance << ','
                << (denseNeuralCache ? 1 : 0) << ',' << (denseExactCache ? 1 : 0) << ','
                << nPatches << ','
                << ieti.nLagrangeMultipliers() << ',' << ietiMapper.nPrimalDofs() << ','
                << csvField(result.method) << ',' << commonSetup << ',' << extraSetup << ','
                << result.solveMean << ',' << result.solveStd << ','
                << result.applyMean << ',' << result.iterations << ','
                << result.finalResidual << ',' << result.conditionNumber << ','
                << (result.converged ? 1 : 0) << '\n';
        }
    }

    if (!convergenceCsv.empty())
    {
        std::ofstream csv(convergenceCsv.c_str());
        GISMO_ENSURE(csv, "Could not open convergence CSV '" << convergenceCsv << "'.");
        csv << "benchmark_label,degree,refinements,model_degree,model_refinements,"
               "neural_transfer,transfer_smoother,transfer_jacobi_scale,"
               "native_jacobi_blend,spectral_correction_rank,"
               "local_spectral_correction_fraction,global_spectral_correction_rank,"
               "global_spectral_correction_method,global_spectral_correction_oversampling,"
               "global_spectral_correction_power,global_spectral_correction_minimum_block_size,"
               "global_spectral_correction_exact_interface_threshold,"
               "global_spectral_correction_residual_tolerance,"
               "dense_neural_cache,dense_exact_cache,method,iteration,residual\n"
               << std::setprecision(17);
        for (const IetiPrecBenchResult & result : results)
            for (index_t iteration = 0; iteration < result.residualHistory.rows(); ++iteration)
                csv << csvField(benchmarkLabel) << ',' << degree << ',' << refinements << ','
                    << modelDegree << ',' << modelRefinements << ','
                    << csvField(neuralTransfer) << ',' << csvField(transferSmoother) << ','
                    << transferJacobiScale << ',' << nativeJacobiBlend << ','
                    << spectralCorrectionRank << ','
                    << localSpectralCorrectionFraction << ','
                    << globalSpectralCorrectionRank << ','
                    << csvField(globalSpectralCorrectionMethod) << ','
                    << globalSpectralCorrectionOversampling << ','
                    << globalSpectralCorrectionPower << ','
                    << globalSpectralCorrectionMinimumBlockSize << ','
                    << globalSpectralCorrectionExactInterfaceThreshold << ','
                    << globalSpectralCorrectionResidualTolerance << ','
                    << (denseNeuralCache ? 1 : 0) << ',' << (denseExactCache ? 1 : 0) << ','
                    << csvField(result.method) << ','
                    << iteration << ',' << result.residualHistory(iteration, 0) << '\n';
    }

    if (spectralDiagnostics || !diagnosticsCsv.empty())
    {
        std::vector<PatchSpectralDiagnostic> diagnostics;
        diagnostics.reserve(static_cast<size_t>(nPatches));
        for (index_t k = 0; k < nPatches; ++k)
            diagnostics.push_back(diagnosePatchOperators(
                k, exactSchurOps[static_cast<size_t>(k)],
                neuralSchurOps[static_cast<size_t>(k)]));

        gsInfo << "\nPatch spectral diagnostics (N_theta relative to exact S_k):\n"
               << "patch,S,positive_modes,relative_frobenius,symmetry_defect,"
                  "neural_min_eigenvalue,equiv_min,equiv_max,equiv_condition\n";
        for (const PatchSpectralDiagnostic & d : diagnostics)
            gsInfo << d.patch << ',' << d.skeletonSize << ',' << d.positiveExactModes
                   << ',' << d.relativeFrobeniusError << ',' << d.symmetryDefect
                   << ',' << d.neuralMinEigenvalue << ',' << d.equivalenceMin
                   << ',' << d.equivalenceMax << ',' << d.equivalenceCondition << '\n';

        if (!diagnosticsCsv.empty())
        {
            std::ofstream csv(diagnosticsCsv.c_str());
            GISMO_ENSURE(csv, "Could not open diagnostics CSV '" << diagnosticsCsv << "'.");
            csv << "patch,skeleton_dofs,positive_exact_modes,relative_frobenius_error,"
                   "symmetry_defect,neural_min_eigenvalue,equivalence_min,"
                   "equivalence_max,equivalence_condition\n" << std::setprecision(17);
            for (const PatchSpectralDiagnostic & d : diagnostics)
                csv << d.patch << ',' << d.skeletonSize << ',' << d.positiveExactModes
                    << ',' << d.relativeFrobeniusError << ',' << d.symmetryDefect
                    << ',' << d.neuralMinEigenvalue << ',' << d.equivalenceMin
                    << ',' << d.equivalenceMax << ',' << d.equivalenceCondition << '\n';
        }
    }

    if (!out.empty())
    {
        gsFileData<> fd;
        std::time_t time = std::time(NULL);
        fd.add(cmd);
        fd.add(uGlobal);
        fd.addComment(std::string("ieti_nn_example   Timestamp:")+std::ctime(&time));
        fd.save(out);
        gsInfo << "Write solution to file " << out << "\n";
    }

    if (plot)
    {
        gsInfo << "Write Paraview data to file ieti_nn_result.pvd\n";
        gsMultiPatch<> mpsol;
        for (index_t k=0; k<nPatches; ++k)
            mpsol.addPatch( mb[k].makeGeometry( ietiMapper.incorporateFixedPart(k, uLocal[k])  ) );
        gsWriteParaview<>( gsField<>( mp, mpsol ), "ieti_nn_result", 1000);
    }

    if (!plot&&out.empty())
    {
        gsInfo << "Done. No output created, re-run with --plot to get a ParaView "
                  "file containing the solution or --out to write solution to xml file.\n";
    }
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
