/** @file gsAssembledInterfaceOp.h
 * Parallel CSR sum of cached local trace actions with a separate primal term.
 * No global dense interface matrix or inverse is formed.
 * SPDX-License-Identifier: MPL-2.0
 */
#pragma once
#include <gismo.h>
#include <mutex>

namespace gismo {
template<class T>
class gsAssembledInterfaceOp : public gsLinearOperator<T>
{
public:
    typedef gsSparseMatrix<T,RowMajor> Sparse;
    gsAssembledInterfaceOp(const std::vector<Sparse>& transfers,
                          const std::vector<gsMatrix<T> >& matrices,index_t primal=-1)
    {
        const index_t n=transfers.front().rows();
        std::vector<gsEigen::Triplet<T,index_t> > entries;
        for(index_t k=0;k<static_cast<index_t>(transfers.size());++k)
        {
            if(k==primal)
            {
                m_transfer=transfers[k];m_transpose=m_transfer.transpose();m_coarse=matrices[k];continue;
            }
            const Sparse transpose=transfers[k].transpose();
            const gsMatrix<T>& local=matrices[k];
            for(index_t i=0;i<local.rows();++i)
                for(index_t j=0;j<local.cols();++j)
                    for(typename Sparse::InnerIterator row(transpose,i);row;++row)
                        for(typename Sparse::InnerIterator col(transpose,j);col;++col)
                            entries.emplace_back(row.col(),col.col(),row.value()*local(i,j)*col.value());
        }
        m_rows.resize(n,n);m_rows.setFromTriplets(entries.begin(),entries.end());m_rows.makeCompressed();
    }
    index_t rows() const override{return m_rows.rows();}
    index_t cols() const override{return m_rows.cols();}
    const Sparse& matrix() const{return m_rows;}
    size_t bytes() const{return m_rows.nonZeros()*(sizeof(T)+sizeof(index_t))+sizeof(T)*m_coarse.size();}
    T rowApply(index_t row,const T* x) const
    {
        T value=0;
        for(typename Sparse::InnerIterator it(m_rows,row);it;++it)value+=it.value()*x[it.col()];
        return value;
    }
    void apply(const gsMatrix<T>& x,gsMatrix<T>& y) const override
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        y.resize(rows(),x.cols());m_rhs.resize(m_coarse.rows(),x.cols());m_values.resize(m_coarse.rows(),x.cols());
        if(m_coarse.rows()==0)
        {
#           pragma omp parallel for collapse(2) schedule(static)
            for(index_t c=0;c<x.cols();++c)
                for(index_t row=0;row<rows();++row)y(row,c)=rowApply(row,x.col(c).data());
            return;
        }
#       pragma omp parallel
        {
#           pragma omp for collapse(2) schedule(static)
            for(index_t c=0;c<x.cols();++c)
                for(index_t i=0;i<m_coarse.rows();++i)
                {
                    T value=0;
                    for(typename Sparse::InnerIterator it(m_transpose,i);it;++it)value+=it.value()*x(it.col(),c);
                    m_rhs(i,c)=value;
                }
#           pragma omp for collapse(2) schedule(static)
            for(index_t c=0;c<x.cols();++c)
                for(index_t i=0;i<m_coarse.rows();++i)
                    m_values(i,c)=m_coarse.row(i).dot(m_rhs.col(c));
#           pragma omp for collapse(2) schedule(static)
            for(index_t c=0;c<x.cols();++c)
                for(index_t row=0;row<rows();++row)
                {
                    T value=rowApply(row,x.col(c).data());
                    if(m_coarse.rows())
                        for(typename Sparse::InnerIterator it(m_transfer,row);it;++it)value+=it.value()*m_values(it.col(),c);
                    y(row,c)=value;
                }
        }
    }
private:
    Sparse m_rows,m_transfer,m_transpose;
    gsEigen::Matrix<T,gsEigen::Dynamic,gsEigen::Dynamic,gsEigen::RowMajor> m_coarse;
    mutable gsMatrix<T> m_rhs,m_values;
    mutable std::mutex m_mutex;
};
} // namespace gismo
