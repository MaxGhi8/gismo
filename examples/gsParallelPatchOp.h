/** @file gsParallelPatchOp.h
 * Deterministic parallel application of sum_k T_k A_k T_k^T.
 * The local operators and transfer coefficients are unchanged. Each patch
 * owns its solve workspace and each output row has exactly one writer.
 * SPDX-License-Identifier: MPL-2.0
 */
#pragma once

#include <gismo.h>
#include <mutex>
#include "gsNeuralArithmetic.h"

namespace gismo {

template<class T>
class gsParallelPatchOp : public gsLinearOperator<T>
{
    struct Entry { index_t patch, local; T value; };
    typedef gsSparseMatrix<T,RowMajor> Transfer;
public:
    typedef gsEigen::Matrix<T,gsEigen::Dynamic,gsEigen::Dynamic,gsEigen::RowMajor> DenseRows;
    gsParallelPatchOp(std::vector<Transfer> transfers,
                      std::vector<typename gsLinearOperator<T>::Ptr> ops,
                      index_t rowParallelPatch=-1,gsMatrix<T> dense=gsMatrix<T>(),bool simd=false)
    : m_transfers(std::move(transfers)),m_ops(std::move(ops)),
      m_rowParallelPatch(rowParallelPatch),m_parallelDense(std::move(dense)),m_simd(simd)
    {
        GISMO_ASSERT(!m_transfers.empty() && m_transfers.size()==m_ops.size(),
                     "Patch transfers and operators must be nonempty and matched.");
        const index_t count=this->m_ops.size();
        m_transposes.resize(count);
        m_rhs.resize(count);
        m_values.resize(count);
        std::vector<std::vector<Entry> > rows(this->rows());
        for (index_t patch=0; patch<count; ++patch)
        {
            const Transfer& transfer=m_transfers[patch];
            GISMO_ASSERT(transfer.rows()==this->rows() &&
                         transfer.cols()==m_ops[patch]->rows() &&
                         m_ops[patch]->rows()==m_ops[patch]->cols(),
                         "Incompatible patch dimensions.");
            m_transposes[patch]=transfer.transpose();
            for (index_t row=0; row<transfer.rows(); ++row)
                for (typename Transfer::InnerIterator it(transfer,row); it; ++it)
                    rows[row].push_back(Entry{patch,it.col(),it.value()});
        }
        m_offsets.push_back(0);
        for (const auto& row:rows)
        {
            m_entries.insert(m_entries.end(),row.begin(),row.end());
            m_offsets.push_back(m_entries.size());
        }
    }

    index_t rows() const override { return m_transfers.front().rows(); }
    index_t cols() const override { return rows(); }

    void apply(const gsMatrix<T>& input, gsMatrix<T>& output) const override
    {applyCombined(input,output,nullptr,nullptr,false);}

    void applyWithCorrection(const gsMatrix<T>& input,gsMatrix<T>& output,
                             const gsMatrix<T>& basis,const DenseRows& weighted,bool simd) const
    {applyCombined(input,output,&basis,&weighted,simd);}

private:
    void applyCombined(const gsMatrix<T>& input,gsMatrix<T>& output,
                       const gsMatrix<T>* basis,const DenseRows* weighted,bool simd) const
    {
        GISMO_ASSERT(input.rows()==this->rows(), "Patch operator dimension mismatch.");
        // Reuse allocations across PCG applications while protecting concurrent
        // top-level calls. Parallelism within one call remains patch/row based.
        std::lock_guard<std::mutex> lock(m_workspaceMutex);
        output.resize(this->rows(),input.cols());
        const index_t count=this->m_ops.size(), n=this->rows(), columns=input.cols();
        gsMatrix<T> coefficients(basis ? basis->cols():0,columns);
#       pragma omp parallel
        {
#           pragma omp for schedule(static) nowait
            for (index_t patch=0; patch<count; ++patch)
            {
                if(patch==m_rowParallelPatch)continue;
                m_rhs[patch].resize(m_transposes[patch].rows(),columns);
                // Avoid Eigen's nested sparse-product dispatch for many tiny
                // restrictions. Each CSR row retains the same summation order.
                for(index_t column=0;column<columns;++column)
                    for(index_t row=0;row<m_transposes[patch].rows();++row)
                    {
                        T value=0;
                        for(typename Transfer::InnerIterator it(m_transposes[patch],row);it;++it)value+=it.value()*input(it.col(),column);
                        m_rhs[patch](row,column)=value;
                    }
                this->m_ops[patch]->apply(m_rhs[patch],m_values[patch]);
            }
#           pragma omp for collapse(2) schedule(static)
            for(index_t column=0;column<columns;++column)
                for(index_t j=0;j<coefficients.rows();++j)
                    coefficients(j,column)=simd
                        ? neural_arithmetic::dot(basis->col(j).data(),input.col(column).data(),n)
                        : basis->col(j).dot(input.col(column));
            if(m_rowParallelPatch>=0)
            {
#               pragma omp single
                {
                    m_rhs[m_rowParallelPatch].resize(m_parallelDense.rows(),columns);
                    m_values[m_rowParallelPatch].resize(m_parallelDense.rows(),columns);
                }
#               pragma omp for collapse(2) schedule(static)
                for(index_t column=0;column<columns;++column)
                    for(index_t row=0;row<m_parallelDense.rows();++row)
                    {
                        T value=0;
                        for(typename Transfer::InnerIterator it(m_transposes[m_rowParallelPatch],row);it;++it)value+=it.value()*input(it.col(),column);
                        m_rhs[m_rowParallelPatch](row,column)=value;
                    }
#               pragma omp for collapse(2) schedule(static)
                for(index_t column=0;column<columns;++column)
                    for(index_t row=0;row<m_parallelDense.rows();++row)
                        m_values[m_rowParallelPatch](row,column)=m_simd
                            ? neural_arithmetic::dot(m_parallelDense.row(row).data(),m_rhs[m_rowParallelPatch].col(column).data(),m_parallelDense.cols())
                            : m_parallelDense.row(row).dot(m_rhs[m_rowParallelPatch].col(column));
            }
            // All patch outputs are available after the implicit barrier.
            // The CSR lists are ordered by patch and local index, so summation
            // order does not depend on the OpenMP team size or scheduling.
#           pragma omp for collapse(2) schedule(static)
            for (index_t column=0; column<columns; ++column)
                for (index_t row=0; row<n; ++row)
                {
                    T sum=0;
                    for (size_t j=m_offsets[row]; j<m_offsets[row+1]; ++j)
                    {
                        const Entry& entry=m_entries[j];
                        sum+=entry.value*m_values[entry.patch](entry.local,column);
                    }
                    if(weighted)
                        sum+=simd ? neural_arithmetic::dot(weighted->row(row).data(),coefficients.col(column).data(),weighted->cols())
                                  : weighted->row(row).dot(coefficients.col(column));
                    output(row,column)=sum;
                }
        }
    }
private:
    std::vector<Transfer> m_transfers;
    std::vector<typename gsLinearOperator<T>::Ptr> m_ops;
    std::vector<Transfer> m_transposes;
    std::vector<size_t> m_offsets;
    std::vector<Entry> m_entries;
    mutable std::vector<gsMatrix<T> > m_rhs,m_values;
    mutable std::mutex m_workspaceMutex;
    index_t m_rowParallelPatch;
    gsEigen::Matrix<T,gsEigen::Dynamic,gsEigen::Dynamic,gsEigen::RowMajor> m_parallelDense;
    bool m_simd;
};

template<class T>
typename gsLinearOperator<T>::Ptr makeParallelIetiOp(
    const gsIetiSystem<T>& system,index_t count)
{
    std::vector<gsSparseMatrix<T,RowMajor> > transfers;
    std::vector<typename gsLinearOperator<T>::Ptr> ops;
    for (index_t i=0; i<count; ++i)
    {
        transfers.push_back(*system.jumpMatrix(i));
        ops.push_back(system.localSolverOp(i));
    }
    return typename gsLinearOperator<T>::Ptr(new gsParallelPatchOp<T>(std::move(transfers),std::move(ops)));
}

template<class T>
typename gsLinearOperator<T>::Ptr makeParallelPrecOp(
    const gsScaledDirichletPrec<T>& prec,index_t count)
{
    std::vector<gsSparseMatrix<T,RowMajor> > transfers;
    std::vector<typename gsLinearOperator<T>::Ptr> ops;
    for (index_t patch=0; patch<count; ++patch)
    {
        gsSparseMatrix<T,RowMajor> transfer=*prec.jumpMatrix(patch);
        const gsMatrix<T>& scaling=prec.localScaling(patch);
        for (index_t row=0; row<transfer.rows(); ++row)
            for (typename gsSparseMatrix<T,RowMajor>::InnerIterator it(transfer,row); it; ++it)
            {
                GISMO_ASSERT(scaling(it.col(),0)>0, "Patch multiplicities must be positive.");
                it.valueRef()/=scaling(it.col(),0);
            }
        transfers.push_back(std::move(transfer));
        ops.push_back(prec.localSchurOps(patch));
    }
    return typename gsLinearOperator<T>::Ptr(new gsParallelPatchOp<T>(std::move(transfers),std::move(ops)));
}
} // namespace gismo
