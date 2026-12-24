/** @file gsTraceCachedIetiOp.h
 * Cache only jump-supported local inverse responses, including primals.
 * F=sum T_k Q_k (Q_k^T A_k^{-1} Q_k) Q_k^T T_k^T is unchanged.
 * No global inverse or global dense matrix is formed.
 * SPDX-License-Identifier: MPL-2.0
 */
#pragma once
#include "gsParallelPatchOp.h"
#include "gsAssembledInterfaceOp.h"
#include "gsNeuralArithmetic.h"
#include <algorithm>
#include <numeric>

namespace gismo {
template<class T>
class gsTraceResponseOp : public gsLinearOperator<T>
{
public:
    explicit gsTraceResponseOp(gsMatrix<T> matrix,bool simd=false):m_matrix(std::move(matrix))
    {if(simd)m_rows=m_matrix;}
    index_t rows() const override{return m_matrix.rows();}
    index_t cols() const override{return m_matrix.cols();}
    void apply(const gsMatrix<T>& x,gsMatrix<T>& y) const override
    {
        if(m_rows.rows()>0 && x.cols()==1)
        {
            y.resize(rows(),1);
            neural_arithmetic::gemvRows(m_rows.data(),x.data(),y.data(),rows(),cols());
        }
        else y.noalias()=m_matrix*x;
    }
    const gsMatrix<T>& matrix() const{return m_matrix;}
private:
    gsMatrix<T> m_matrix;
    gsEigen::Matrix<T,gsEigen::Dynamic,gsEigen::Dynamic,gsEigen::RowMajor> m_rows;
};

template<class T>
typename gsLinearOperator<T>::Ptr makeTraceCachedIetiOp(
    const gsIetiSystem<T>& system,index_t count,index_t block,size_t& bytes,bool assemble=false,index_t primal=-1,bool simd=false,bool parallelPrimal=false)
{
    typedef gsSparseMatrix<T,RowMajor> Transfer;
    std::vector<Transfer> transfers(count);
    std::vector<typename gsLinearOperator<T>::Ptr> ops(count);
    std::vector<size_t> storage(count,0);
#   pragma omp parallel for schedule(static)
    for(index_t patch=0;patch<count;++patch)
    {
        const Transfer original=*system.jumpMatrix(patch);
        const auto local=system.localSolverOp(patch);
        std::vector<index_t> active;
        std::vector<index_t> position(original.cols(),-1);
        for(index_t row=0;row<original.rows();++row)
            for(typename Transfer::InnerIterator it(original,row);it;++it)
                if(position[it.col()]<0){position[it.col()]=0;active.push_back(it.col());}
        std::sort(active.begin(),active.end());
        for(index_t i=0;i<static_cast<index_t>(active.size());++i)position[active[i]]=i;
        Transfer reduced(original.rows(),active.size());
        reduced.reserve(original.nonZeros());
        for(index_t row=0;row<original.rows();++row)
            for(typename Transfer::InnerIterator it(original,row);it;++it)
                reduced.insert(row,position[it.col()])=it.value();
        reduced.makeCompressed();
        const index_t size=active.size();gsMatrix<T> response(size,size);
        for(index_t first=0;first<size;first+=block)
        {
            const index_t width=std::min(block,size-first);
            gsMatrix<T> rhs=gsMatrix<T>::Zero(local->cols(),width),image;
            for(index_t j=0;j<width;++j)rhs(active[first+j],j)=1;
            local->apply(rhs,image);
            for(index_t i=0;i<size;++i)response.block(i,first,1,width)=image.row(active[i]);
        }
        response=(T(.5)*(response+response.transpose())).eval();
        storage[patch]=sizeof(T)*size*size*(simd ? 2:1);
        transfers[patch]=std::move(reduced);
        ops[patch]=typename gsLinearOperator<T>::Ptr(new gsTraceResponseOp<T>(std::move(response),simd));
    }
    bytes=std::accumulate(storage.begin(),storage.end(),size_t(0));
    if(assemble)
    {
        std::vector<gsMatrix<T> > matrices;
        for(const auto& op:ops)matrices.push_back(static_cast<const gsTraceResponseOp<T>*>(op.get())->matrix());
        auto* result=new gsAssembledInterfaceOp<T>(transfers,matrices,primal);bytes=result->bytes();
        return typename gsLinearOperator<T>::Ptr(result);
    }
    if(parallelPrimal && primal>=0)
    {
        gsMatrix<T> matrix=static_cast<const gsTraceResponseOp<T>*>(ops[primal].get())->matrix();
        bytes+=sizeof(T)*matrix.size();
        return typename gsLinearOperator<T>::Ptr(new gsParallelPatchOp<T>(std::move(transfers),std::move(ops),primal,std::move(matrix),simd));
    }
    return typename gsLinearOperator<T>::Ptr(new gsParallelPatchOp<T>(std::move(transfers),std::move(ops)));
}

template<class T>
typename gsLinearOperator<T>::Ptr makeDenseCachedPrecOp(
    const gsScaledDirichletPrec<T>& prec,index_t count,index_t block,size_t& bytes,bool assemble=false,bool simd=false)
{
    typedef gsSparseMatrix<T,RowMajor> Transfer;
    std::vector<Transfer> transfers(count);
    std::vector<typename gsLinearOperator<T>::Ptr> ops(count);
    std::vector<size_t> storage(count,0);
#   pragma omp parallel for schedule(static)
    for(index_t patch=0;patch<count;++patch)
    {
        Transfer transfer=*prec.jumpMatrix(patch);
        const gsMatrix<T>& scaling=prec.localScaling(patch);
        for(index_t row=0;row<transfer.rows();++row)
            for(typename Transfer::InnerIterator it(transfer,row);it;++it)
                it.valueRef()/=scaling(it.col(),0);
        const auto local=prec.localSchurOps(patch);const index_t size=local->cols();
        gsMatrix<T> matrix(size,size);
        for(index_t first=0;first<size;first+=block)
        {
            const index_t width=std::min(block,size-first);
            gsMatrix<T> rhs=gsMatrix<T>::Zero(size,width),image;
            for(index_t j=0;j<width;++j)rhs(first+j,j)=1;
            local->apply(rhs,image);matrix.middleCols(first,width)=image;
        }
        storage[patch]=sizeof(T)*size*size*(simd ? 2:1);
        transfers[patch]=std::move(transfer);
        ops[patch]=typename gsLinearOperator<T>::Ptr(new gsTraceResponseOp<T>(std::move(matrix),simd));
    }
    bytes=std::accumulate(storage.begin(),storage.end(),size_t(0));
    if(assemble)
    {
        std::vector<gsMatrix<T> > matrices;
        for(const auto& op:ops)matrices.push_back(static_cast<const gsTraceResponseOp<T>*>(op.get())->matrix());
        auto* result=new gsAssembledInterfaceOp<T>(transfers,matrices);bytes=result->bytes();
        return typename gsLinearOperator<T>::Ptr(result);
    }
    return typename gsLinearOperator<T>::Ptr(new gsParallelPatchOp<T>(std::move(transfers),std::move(ops)));
}
} // namespace gismo
