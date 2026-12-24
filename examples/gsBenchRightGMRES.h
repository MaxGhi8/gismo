/** @file gsBenchRightGMRES.h
 * Restarted right-preconditioned GMRES for the focused solver benchmark.
 * Arnoldi with selective reorthogonalization, incremental Givens rotations,
 * and a true unpreconditioned residual check at every restart/termination.
 * SPDX-License-Identifier: MPL-2.0
 */
#pragma once
#include <gismo.h>
#include <cmath>
#include <limits>

namespace gismo {
class gsBenchRightGMRES
{
public:
    gsBenchRightGMRES(const gsSparseMatrix<>& matrix,const gsLinearOperator<>::Ptr& prec)
        : m_matrix(matrix),m_prec(prec) {}
    gsBenchRightGMRES& setOptions(const gsOptionList& options)
    { m_options=options;return *this; }
    bool solveDetailed(const gsMatrix<>& rhs,gsMatrix<>& x,gsMatrix<>& history) const
    {
        const index_t limit=m_options.getInt("MaxIterations");
        const index_t width=std::max<index_t>(1,std::min<index_t>(m_matrix.rows(),m_options.askInt("Restart",50)));
        const real_t tolerance=m_options.getReal("Tolerance");
        const real_t norm=std::max<real_t>(rhs.norm(),std::numeric_limits<real_t>::min());
        gsMatrix<> V(m_matrix.rows(),width+1),Z(m_matrix.rows(),width),H(width+1,width);
        gsVector<> cs(width),sn(width),g(width+1);
        gsMatrix<> residual=rhs-m_matrix*x,w,z;
        std::vector<real_t> errors(1,residual.norm()/norm);
        index_t iterations=0;
        while (errors.back()>tolerance && iterations<limit)
        {
            const real_t beta=residual.norm();
            V.col(0)=residual/beta;H.setZero();g.setZero();g(0)=beta;
            index_t active=0;
            for (index_t j=0;j<width && iterations<limit;++j)
            {
                gsMatrix<> v=V.col(j);
                m_prec->apply(v,z);Z.col(j)=z;
                w.noalias()=m_matrix*z;
                const real_t original=w.norm();
                for (index_t i=0;i<=j;++i)
                { H(i,j)=V.col(i).dot(w.col(0));w.col(0).noalias()-=H(i,j)*V.col(i); }
                if (w.norm()<0.7*original)
                    for (index_t i=0;i<=j;++i)
                    {
                        const real_t extra=V.col(i).dot(w.col(0));
                        H(i,j)+=extra;w.col(0).noalias()-=extra*V.col(i);
                    }
                const real_t next=w.norm();
                const bool breakdown=next<=10*std::numeric_limits<real_t>::epsilon()*original;
                H(j+1,j)=next;
                if (!breakdown)V.col(j+1)=w/next;
                for (index_t i=0;i<j;++i)
                {
                    const real_t upper=H(i,j),lower=H(i+1,j);
                    H(i,j)=cs(i)*upper+sn(i)*lower;
                    H(i+1,j)=-sn(i)*upper+cs(i)*lower;
                }
                const real_t diagonal=std::hypot(H(j,j),H(j+1,j));
                GISMO_ENSURE(diagonal>0,"GMRES encountered an unresolved singular Arnoldi system.");
                cs(j)=H(j,j)/diagonal;sn(j)=H(j+1,j)/diagonal;
                H(j,j)=diagonal;H(j+1,j)=0;
                g(j+1)=-sn(j)*g(j);g(j)*=cs(j);
                ++iterations;active=j+1;
                errors.push_back(std::abs(g(j+1))/norm);
                if (errors.back()<=tolerance || breakdown)break;
            }
            const gsVector<> y=H.topLeftCorner(active,active).template triangularView<gsEigen::Upper>().solve(g.head(active));
            x.noalias()+=Z.leftCols(active)*y;
            residual.noalias()=rhs-m_matrix*x;
            errors.back()=residual.norm()/norm;
        }
        history.resize(errors.size(),1);
        for (size_t i=0;i<errors.size();++i)history(i,0)=errors[i];
        return errors.back()<=tolerance;
    }
private:
    const gsSparseMatrix<>& m_matrix;
    gsLinearOperator<>::Ptr m_prec;
    gsOptionList m_options;
};

inline void verifyBenchGMRES()
{
    for (index_t n : {12,24,48})
        for (index_t restart : {5,50})
            for (index_t kind : {0,1})
            {
                gsSparseMatrix<> A(n,n);
                for (index_t i=0;i<n;++i)
                {
                    A.insert(i,i)=2.5+0.01*i;
                    if (i)A.insert(i,i-1)=-1;
                    if (i+1<n)A.insert(i,i+1)=-1;
                }
                A.makeCompressed();
                gsMatrix<> rhs(n,1),x=gsMatrix<>::Constant(n,1,0.2),h;
                for (index_t i=0;i<n;++i)rhs(i,0)=std::sin(real_t(i+1));
                gsOptionList options;options.addInt("MaxIterations","",1000);
                options.addInt("Restart","",restart);options.addReal("Tolerance","",1e-11);
                gsLinearOperator<>::Ptr P=kind ? gsLinearOperator<>::Ptr(makeSymmetricGaussSeidelOp(A)) : gsIdentityOp<>::make(n);
                GISMO_ENSURE(gsBenchRightGMRES(A,P).setOptions(options).solveDetailed(rhs,x,h),"GMRES fixture did not converge.");
                gsSparseSolver<>::SimplicialLDLT direct;direct.compute(A);
                const gsMatrix<> reference=direct.solve(rhs);
                GISMO_ENSURE((A*x-rhs).norm()/rhs.norm()<1e-11 && (x-reference).norm()/reference.norm()<1e-10,
                             "GMRES fixture disagrees with independent direct solve.");
            }
    gsSparseMatrix<> identity(8,8);identity.setIdentity();
    gsMatrix<> rhs=gsMatrix<>::Ones(8,1),x=gsMatrix<>::Zero(8,1),h;
    gsOptionList options;options.addInt("MaxIterations","",10);options.addInt("Restart","",5);options.addReal("Tolerance","",1e-12);
    GISMO_ENSURE(gsBenchRightGMRES(identity,gsIdentityOp<>::make(8)).setOptions(options).solveDetailed(rhs,x,h) && h.rows()==2,
                 "GMRES happy-breakdown fixture failed.");
    x.setZero();rhs.setZero();
    GISMO_ENSURE(gsBenchRightGMRES(identity,gsIdentityOp<>::make(8)).setOptions(options).solveDetailed(rhs,x,h) && h.rows()==1,
                 "GMRES zero-residual fixture failed.");
    gsInfo << "GMRES_ALGEBRA_PASS,14,independent_direct_and_true_residual\n";
}
} // namespace gismo
