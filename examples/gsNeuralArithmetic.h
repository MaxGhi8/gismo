/** SPDX-License-Identifier: MPL-2.0
 * Isolated, runtime-dispatched arithmetic; Eigen/G+Smo ABI is unchanged.
 */
#pragma once
#include <cstddef>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif
namespace gismo {
namespace neural_arithmetic {
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx512f,avx512dq,fma")))
inline double dot512(const double* a,const double* b,size_t n)
{
    __m512d s0=_mm512_setzero_pd(),s1=s0;size_t i=0;
    for(;i+16<=n;i+=16)
    {
        s0=_mm512_fmadd_pd(_mm512_loadu_pd(a+i),_mm512_loadu_pd(b+i),s0);
        s1=_mm512_fmadd_pd(_mm512_loadu_pd(a+i+8),_mm512_loadu_pd(b+i+8),s1);
    }
    if(i+8<=n){s0=_mm512_fmadd_pd(_mm512_loadu_pd(a+i),_mm512_loadu_pd(b+i),s0);i+=8;}
    double sum=_mm512_reduce_add_pd(_mm512_add_pd(s0,s1));
    for(;i<n;++i)sum+=a[i]*b[i];
    return sum;
}
__attribute__((target("avx512f,avx512dq,fma")))
inline void gemvRows512(const double* matrix,const double* x,double* y,size_t rows,size_t cols)
{for(size_t i=0;i<rows;++i)y[i]=dot512(matrix+i*cols,x,cols);}
inline bool available()
{static const bool enabled=__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512dq")&&__builtin_cpu_supports("fma");return enabled;}
#else
inline bool available(){return false;}
#endif
inline double dot(const double* a,const double* b,size_t n)
{
#if defined(__x86_64__) && defined(__GNUC__)
    if(available())return dot512(a,b,n);
#endif
    double value=0;for(size_t i=0;i<n;++i)value+=a[i]*b[i];return value;
}
template<class T> inline T dot(const T* a,const T* b,size_t n)
{T value=0;for(size_t i=0;i<n;++i)value+=a[i]*b[i];return value;}
inline void gemvRows(const double* matrix,const double* x,double* y,size_t rows,size_t cols)
{
#if defined(__x86_64__) && defined(__GNUC__)
    if(available()){gemvRows512(matrix,x,y,rows,cols);return;}
#endif
    for(size_t i=0;i<rows;++i)y[i]=dot(matrix+i*cols,x,cols);
}
template<class T> inline void gemvRows(const T* matrix,const T* x,T* y,size_t rows,size_t cols)
{for(size_t i=0;i<rows;++i)y[i]=dot(matrix+i*cols,x,cols);}
} // namespace neural_arithmetic
} // namespace gismo
