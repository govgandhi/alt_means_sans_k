// Exact expectation over five iid negative proposals. See the derivation in the report.
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include <algorithm>
#include <cmath>
#include <vector>

using Array = std::vector<double>;
#ifndef COMMUNITY_RANK
#define COMMUNITY_RANK 16
#endif
constexpr int d = COMMUNITY_RANK, kneg = 5, cross = kneg*(kneg-1);
extern "C" int expected_rank() {return d;}

static void gemm(bool ta, bool tb, int m, int n, int k, const double* x, const double* y,
                 double* z, double alpha=1, double beta=0) {
    cblas_dgemm(CblasRowMajor,ta?CblasTrans:CblasNoTrans,tb?CblasTrans:CblasNoTrans,m,n,k,
                alpha,x,ta?m:k,y,tb?k:n,beta,z,n);
}

struct Workspace {
    Array p,h,z,adjoint,exponential,mean,gmean,u2,v2,coef_u,coef_v;
    explicit Workspace(int n):p(n*n),h(n*n),z(n*n),adjoint(n*n),exponential(n*n),
        mean(n*d),gmean(n*d),u2(n),v2(n),coef_u(n),coef_v(n) {}
};

extern "C" void* expected_workspace(int n) {return new Workspace(n);}
extern "C" void expected_free(void* buffer) {delete static_cast<Workspace*>(buffer);}

extern "C" double expected_gradient(void* buffer,int n,const double* pos,const double* count,
    const double* q,const double* x,double* gradient,double eta,int measure) {
    auto& b = *static_cast<Workspace*>(buffer);
    const int size=n*n;
    const double* v=x+n*d;
    double* gv=gradient+n*d;
    gemm(false,true,n,n,d,x,v,b.p.data(),-1);
#ifdef __APPLE__
    vvexp(b.exponential.data(),b.p.data(),&size);
#else
    for(int s=0;s<size;++s) b.exponential[s]=std::exp(b.p[s]);
#endif
    double loss=0, penalty=0;
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
        const int s=i*n+j;
        const double p=1/(1+b.exponential[s]), r=1-p;
        const double h=q[j]*p, a=pos[s], neg=(count[i]-a)*kneg*q[j];
        b.p[s]=p;
        if(measure) loss -= a*std::log(std::max(p,1e-300)) + neg*std::log(std::max(r,1e-300));
        if(eta) {
            b.h[s]=h;
            b.z[s]=-2*a*(kneg*r + cross*h);
        } else b.adjoint[s]=(a+neg)*p-a;
    }
    if(!eta) {
        gemm(false,false,n,d,n,b.adjoint.data(),v,gradient);
        gemm(true,false,n,d,n,b.adjoint.data(),x,gv);
        return loss;
    }
    gemm(false,false,n,d,n,b.h.data(),v,b.mean.data());
    gemm(false,false,n,d,n,b.z.data(),v,b.gmean.data());
    for(int i=0;i<n;++i) {
        double u2=0,v2=0,m2=0;
        for(int t=0;t<d;++t) {
            const int h=i*d+t;
            u2+=x[h]*x[h]; v2+=v[h]*v[h]; m2+=b.mean[h]*b.mean[h];
            b.gmean[h]+=2*cross*count[i]*b.mean[h];
        }
        b.u2[i]=u2; b.v2[i]=v2;
        if(measure) penalty+=cross*count[i]*m2;
    }
    gemm(false,true,n,n,d,b.gmean.data(),v,b.adjoint.data());
    gemm(true,false,n,d,n,b.z.data(),b.mean.data(),gv,eta/4);
    gemm(true,false,n,d,n,b.h.data(),b.gmean.data(),gv,eta/4,1);
    std::fill(b.coef_v.begin(),b.coef_v.end(),0);
    for(int i=0;i<n;++i) {
        double sum_f=0;
        for(int j=0;j<n;++j) {
            const int s=i*n+j;
            const double a=pos[s], other=count[i]-a, p=b.p[s], r=1-p, h=b.h[s], qj=q[j];
            const double neg=other*kneg*qj, second=other*(kneg*qj+cross*qj*qj);
            const double e=a*(r*r+2*kneg*r*h+cross*h*h)+neg*p*p;
            const double f=a*r*r+second*p*p;
            b.coef_v[j]+=e; sum_f+=f;
            double mv=0;
            if(a) for(int t=0;t<d;++t) mv+=b.mean[i*d+t]*v[j*d+t];
            if(measure) penalty+=e*b.v2[j]+f*b.u2[i]+b.z[s]*mv;
            const double ep=a*(-2*r+2*kneg*(qj*r-h)+2*cross*h*qj)+2*neg*p;
            const double fp=-2*a*r+2*second*p;
            const double zp=2*a*(kneg-cross*qj);
            const double dp=ep*b.v2[j]+fp*b.u2[i]+zp*mv+qj*b.adjoint[s];
            b.adjoint[s]=(a+neg)*p-a+(eta/4)*p*r*dp;
        }
        b.coef_u[i]=sum_f;
    }
    gemm(false,false,n,d,n,b.adjoint.data(),v,gradient);
    gemm(true,false,n,d,n,b.adjoint.data(),x,gv,1,1);
    for(int i=0;i<n;++i) for(int t=0;t<d;++t) {
        gradient[i*d+t]+=(eta/2)*b.coef_u[i]*x[i*d+t];
        gv[i*d+t]+=(eta/2)*b.coef_v[i]*v[i*d+t];
    }
    return loss+eta*penalty/4;
}
