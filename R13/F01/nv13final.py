"""R13 CUDA acceleration. NVRTC compiles in memory, no toolchain files needed.

Each head uses a bounded working set of extreme points (plus the initial
feasible point). The KKT inverse is updated on insertion and downdated on
deletion. The residual and its support certificate are recomputed directly.
A numerically singular face, capacity limit or poor affine trial restarts
at an exact segment step. A failed improvement keeps the best feasible
point and reports its unresolved bounds.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import glob
import sys

import torch


_SRC = r"""
#define WARPS 8
#define TH (32*WARPS)
#define M 32
#define MD 1024
#define EPS 2.2204460492503131e-16
typedef unsigned char flag;
typedef double real;

__device__ __forceinline__ real clip(real x,real a,real b){return fmin(fmax(x,a),b);}
__device__ __forceinline__ real sq(real a){return a*a;}
__device__ __forceinline__ real warp_sum(real a){
    #pragma unroll
    for(int s=16;s>0;s>>=1)a+=__shfl_down_sync(0xffffffffu,a,s);
    return a;
}
// All threads in a block receive the result. No scratch alias with the next call.
__device__ __forceinline__ real sum(real a,real* scratch){
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    real u=warp_sum(a);
    if(!lane)scratch[warp]=u;
    __syncthreads();
    // Replicate this short reduction in each warp.
    real b=lane<int(blockDim.x)/32?scratch[lane]:0.;
    real v=warp_sum(b);
    v=__shfl_sync(0xffffffffu,v,0);
    __syncthreads();
    return v;
}
__device__ __forceinline__ bool bare(const flag* mask,int mode,int row){
    return mode<0 ? mask[row]!=0 : mode!=0;
}
extern "C" __global__ void triangle(
    const real* T,const real* Mu,const real* LL,const real* Y,
    const flag* mask,int mode,int D,real* S,real* A,real* B,real* ES){
    __shared__ real tmp[32];
    const int i=blockIdx.x, d=threadIdx.x, off=i*D+d;
    real t=0.,u=0.,h=0.,y=0.;
    if(d<D){t=T[off];u=Mu[off];h=LL[off]-u;y=Y[off];}
    real r=u-t,z=y-t;
    real hh=sum(h*h,tmp);
    real yh=sum((y-u)*h,tmp);
    real c=hh>0.?clip(yh/hh,.5,2.):1., a=1.;
    real best=u+c*h;
    real E=sum(sq(best-y),tmp);
    if(!bare(mask,mode,i)){
        real rh=sum(r*h,tmp);
        real zh=sum(z*h,tmp);
        real ratio=hh>0.?rh/hh:0.;
        real zproj=hh>0.?zh/hh:0.;
        real ortho=r-ratio*h;
        #pragma unroll
        for(int j=0;j<3;j++){
            real g=(j==0?.5:2.);
            real e=j==2?ortho:r+g*h;
            real ee=sum(e*e,tmp);
            real ze=sum((j==2?z-zproj*h:z)*e,tmp);
            real aj=ee>0.?clip(ze/ee,0.,1.):0.;
            real cj=(j==2&&hh>0.)?clip(zproj-aj*ratio,.5*aj,2.*aj):g*aj;
            real x=(1.-aj)*t+aj*u+cj*h;
            real err=sum(sq(x-y),tmp);
            if(err<E){E=err;a=aj;c=cj;best=x;}
        }
    }
    if(d<D)S[off]=best;
    if(!d){A[i]=a;B[i]=a>0.?clip(c/a,.5,2.):1.;ES[i]=E;}
}

// One dimension per thread, with the low rank the serial axis. The
// bounding envelope also guards a support plane against roundoff.
extern "C" __global__ void prefix(
    const void* V,int kind,const real* Mu,const int* lengths,
    int B,int N,int D,real* C,real* envelope){
    int q=blockIdx.x*int(blockDim.x)+threadIdx.x;
    if(q>=B*D)return;
    int i=q/D,d=q-i*D;
    int n=lengths?max(1,min(N,lengths[i])):N;
    real mu=Mu[q],s=0.,v=0.;
    for(int j=0;j<n;j++){
        int p=(i*N+j)*D+d;
        real z=kind==0?((const real*)V)[p]:(kind==1?(real)((const float*)V)[p]:
              (real)__uint_as_float(((unsigned int)((const unsigned short*)V)[p])<<16));
        real r=z-mu;
        v=fmax(v,fabs(r));
        s+=r;
        C[p]=s/(real)(j+1);
    }
    envelope[q]=v;
}

extern "C" __global__ __launch_bounds__(TH) void ordered(
    const real* C, const real* T, const real* Mu, const real* Y,
    const real* LLL, const real* HHL, const real* S, const real* ES,
    const real* envelope, const flag* mask,int mode,const int* lengths,
    int N,int D,real rtol,int limit,real* active,
    real* Q,real* lower,real* upper,int* steps,flag* degenerate,flag* converged){
    const int i=blockIdx.x, tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    const bool no_text=bare(mask,mode,i);
    const int n=lengths?max(1,min(N,lengths[i])):N;
    const int off=i*D;
    T+=off; Mu+=off; Y+=off; LLL+=off; HHL+=off; S+=off; Q+=off; envelope+=off;
    C+=i*N*D;
    active+=i*M*D;
    __shared__ real e[MD], z[MD], trial[MD], tmp[32];
    __shared__ real inv[M][M], w[M], g[M], h[M], bestdot[WARPS];
    __shared__ int bestidx[WARPS], choice, remove_id;
    __shared__ real chosen, pivot, normw;
    real ell=0.,eh=0.,yy=0.,ll=0.,ss=0.;
    for(int d=tid;d<D;d+=TH){
        ell+=sq(LLL[d]-Y[d]); eh+=sq(HHL[d]-Y[d]);
        yy+=sq(Y[d]); ll+=sq(LLL[d]);
        ss+=sq(fabs(Y[d])+fmax(no_text?0.:fabs(T[d]),fabs(Mu[d])+2.*envelope[d]));
    }
    ell=sum(ell,tmp);eh=sum(eh,tmp);yy=sum(yy,tmp);ll=sum(ll,tmp);ss=sum(ss,tmp);
    const real ES0=ES[i], scale=sqrt(fmax(1.,ss));
    const bool small=ES0<=1.e-12*fmax(1.,fmax(yy,ll));
    const real* first=ES0<=fmin(ell,eh)?S:(eh<=ell?HHL:LLL);
    real us=0.;
    for(int d=tid;d<D;d+=TH){
        real r=first[d]-Y[d];
        e[d]=r;active[D+d]=r;us+=r*r;
    }
    real U=sum(us,tmp),L=0.;
    int k=1, count=0;
    if(!tid){inv[0][0]=-U;inv[1][1]=0.;inv[0][1]=1.;inv[1][0]=1.;w[1]=1.;}
    __syncthreads();
    for(;;){
        // The minimizing gain is determined by the sign of the minimum
        // prefix dot. One dot per prefix suffices for both gains.
        real bd=1.7976931348623157e308; int bi=-1;
        for(int j=warp;j<n;j+=WARPS){
            real v=0.;
            #pragma unroll 4
            for(int d=lane;d<D;d+=32)v+=e[d]*C[j*D+d];
            v=warp_sum(v);
            if(!lane && v<bd){bd=v;bi=j;}
        }
        if(!lane){bestdot[warp]=bd;bestidx[warp]=bi;}
        __syncthreads();
        if(!tid){
            int id=0;
            for(int r=1;r<WARPS;r++)if(bestdot[r]<bestdot[id] ||
                 (bestdot[r]==bestdot[id]&&bestidx[r]<bestidx[id]))id=r;
            chosen=bestdot[id];choice=bestidx[id];
        }
        __syncthreads();
        real b=chosen>=0.?.5:2.;
        real vd=0.,td=0.;
        for(int d=tid;d<D;d+=TH){
            vd+=e[d]*(Mu[d]-Y[d]);
            if(!no_text)td+=e[d]*(T[d]-Y[d]);
        }
        vd=sum(vd,tmp)+b*chosen;
        if(!no_text)td=sum(td,tmp);
        bool text=!no_text && td<vd;
        real support=text?td:vd;
        real sep=fmax(0.,support-32.*EPS*max(n,D)*scale*sqrt(U));
        if(U>0.)L=fmax(L,sq(sep)/U);
        if(small || U-L<=rtol*ES0 || count>=limit)break;
        real zz=0.,dir2=0.;
        for(int d=tid;d<D;d+=TH){
            real r=text?T[d]-Y[d]:(Mu[d]-Y[d])+b*C[choice*D+d];
            z[d]=r;zz+=r*r;dir2+=sq(r-e[d]);
        }
        zz=sum(zz,tmp);dir2=sum(dir2,tmp);
        bool ok=k+1<M;
        if(ok){
            // Border [0 1'; 1 Gram] with the entering atom.
            if(!tid)g[0]=1.;
            for(int j=1+warp;j<=k;j+=WARPS){
                real v=0.;
                for(int d=lane;d<D;d+=32)v+=active[j*D+d]*z[d];
                v=warp_sum(v);
                if(!lane)g[j]=v;
            }
            __syncthreads();
            for(int j=warp;j<=k;j+=WARPS){
                real v=lane<=k ? inv[j][lane]*g[lane]:0.;
                v=warp_sum(v);
                if(!lane)h[j]=v;
            }
            __syncthreads();
            if(!tid){
                real s=zz,m=fabs(zz);
                for(int j=0;j<=k;j++){s-=g[j]*h[j];m+=fabs(g[j]*h[j]);}
                pivot=s>128.*EPS*m ? s : 0.;
                h[k+1]=-1.;w[k+1]=0.;
            }
            __syncthreads();
            ok=pivot>0.;
            if(ok){
                k++;
                int side=k+1;
                for(int p=tid;p<side*side;p+=TH){
                    int r=p/side,c=p-r*side;
                    real v=r==k||c==k?0.:inv[r][c];
                    inv[r][c]=v+(h[r]*h[c])/pivot;
                }
                for(int d=tid;d<D;d+=TH)active[k*D+d]=z[d];
                __syncthreads();
                // Walk to feasible boundaries and re-solve the reduced face.
                for(;;){
                    if(!tid){
                        real theta=1.;int id=0;
                        for(int j=1;j<=k;j++){
                            real v=inv[j][0];
                            if(!isfinite(v)){id=-1;break;}
                            if(v< -32.*EPS){
                                real ratio=w[j]/(w[j]-v);
                                if(ratio<theta){id=j;theta=ratio;}
                            }
                        }
                        real total=0.;
                        for(int j=1;j<=k;j++){
                            real a=id==0?inv[j][0]:w[j]+theta*(inv[j][0]-w[j]);
                            w[j]=j==id?0.:fmax(0.,a);total+=w[j];
                        }
                        if(!(total>0.)||!isfinite(total))id=-1;
                        if(id>0 && (!(inv[id][id]>0.) || k==1))id=-1;
                        normw=total;remove_id=id;
                    }
                    __syncthreads();
                    int id=remove_id;
                    if(id<=0){ok=(id==0);break;}
                    // Delete column id and put the last atom in its place.
                    // Cache the pivot column before modifying the inverse.
                    if(tid<=k)h[tid]=inv[tid][id];
                    __syncthreads();
                    int side=k+1;
                    for(int p=tid;p<side*side;p+=TH){
                        int r=p/side,c=p-r*side;
                        inv[r][c]-=h[r]*h[c]/h[id];
                    }
                    __syncthreads();
                    if(id!=k){
                        if(tid<k){
                            if(tid==id)inv[id][id]=inv[k][k];
                            else{inv[tid][id]=inv[tid][k];inv[id][tid]=inv[k][tid];}
                        }
                        if(!tid)w[id]=w[k];
                        for(int d=tid;d<D;d+=TH)active[id*D+d]=active[k*D+d];
                    }
                    k--;
                    __syncthreads();
                }
            }
        }
        real cand=0.;
        if(ok){
            for(int d=tid;d<D;d+=TH){
                real v=0.;
                for(int j=1;j<=k;j++)v+=active[j*D+d]*w[j];
                trial[d]=v/normw;cand+=sq(trial[d]);
            }
            cand=sum(cand,tmp);
            if(tid>0 && tid<=k)w[tid]/=normw;
            __syncthreads();
            ok=cand<U;
        }
        if(!ok){
            real gamma=dir2>0.?clip((U-support)/dir2,0.,1.):0.;
            real v2=0.;
            for(int d=tid;d<D;d+=TH){
                real v=(1.-gamma)*e[d]+gamma*z[d];
                trial[d]=v;v2+=v*v;
            }
            cand=sum(v2,tmp);
            if(!(cand<U))break;
            k=1;
            if(!tid){inv[0][0]=-cand;inv[1][1]=0.;inv[0][1]=1.;inv[1][0]=1.;w[1]=1.;}
            for(int d=tid;d<D;d+=TH)active[D+d]=trial[d];
        }
        for(int d=tid;d<D;d+=TH)e[d]=trial[d];
        U=cand;count++;
        __syncthreads();
    }
    for(int d=tid;d<D;d+=TH)Q[d]=count?Y[d]+e[d]:first[d];
    if(!tid){
        lower[i]=L; upper[i]=U; steps[i]=count;
        degenerate[i]=small;converged[i]=!small && U-L<=rtol*ES0;
    }
}
"""


def _library():
    paths = glob.glob(sys.prefix + '/lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so*')
    paths.extend(['libnvrtc.so.12', 'libnvrtc.so.13', 'libnvrtc.so'])
    for name in paths:
        try:
            return ct.CDLL(name)
        except OSError:
            pass
    raise RuntimeError("Cannot find libnvrtc. For the explicit CPU/SVD fallback set backend='torch'.")


@lru_cache(maxsize=8)
def _module(dev):
    nv = _library()
    cu = ct.CDLL('libcuda.so.1')
    program = ct.c_void_p()
    def checked(rc, what):
        if rc:
            raise RuntimeError(f"CUDA {what} status {rc}")
    checked(nv.nvrtcCreateProgram(ct.byref(program), _SRC.encode('ascii'), b'opt13.cu', 0, None, None), 'create')
    major, minor = torch.cuda.get_device_capability(dev)
    options = (ct.c_char_p * 2)(b'--std=c++14', f'--gpu-architecture=compute_{major}{minor}'.encode())
    try:
        rc = nv.nvrtcCompileProgram(program, len(options), options)
        size = ct.c_size_t()
        if rc:
            nv.nvrtcGetProgramLogSize(program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            nv.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"opt13 NVRTC error {rc}: {log.value.decode(errors='replace')}")
        checked(nv.nvrtcGetPTXSize(program, ct.byref(size)), 'ptx size')
        ptx = ct.create_string_buffer(size.value)
        checked(nv.nvrtcGetPTX(program, ptx), 'ptx')
    finally:
        nv.nvrtcDestroyProgram(ct.byref(program))
    mod = ct.c_void_p()
    checked(cu.cuModuleLoadData(ct.byref(mod), ptx), 'load')
    funcs = {}
    for name in ('ordered', 'prefix', 'triangle'):
        kernel = ct.c_void_p()
        checked(cu.cuModuleGetFunction(ct.byref(kernel), mod, name.encode()), name)
        funcs[name] = kernel
    return cu, funcs


def _launch(name, blocks, threads, dev, *args):
    cu, funcs = _module(dev)
    stream = ct.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    val = [ct.c_void_p(a.data_ptr()) if torch.is_tensor(a) else
           ct.c_void_p() if a is None else
           ct.c_double(a) if isinstance(a, float) else ct.c_int(a) for a in args]
    buf = (ct.c_void_p * len(val))(*(ct.addressof(a) for a in val))
    rc = cu.cuLaunchKernel(funcs[name], blocks, 1, 1, threads, 1, 1, 0, stream, buf, None)
    if rc:
        raise RuntimeError(f"opt13 {name} launch status {rc}")


def _mask(no_text):
    return (no_text, -1) if torch.is_tensor(no_text) else (None, int(no_text))


def _check(dev, *tensors):
    if any(v is not None and (v.device != dev or not v.is_contiguous()) for v in tensors):
        raise ValueError("opt13 kernels require contiguous tensors on one device")


def s(t, mu, m, y, no_text):
    dev = y.device
    B, D = y.shape
    S = torch.empty_like(y)
    a, b, ES = y.new_empty((3, B)).unbind()
    mask, mode = _mask(no_text)
    _check(dev, t, mu, m, y, mask)
    with torch.cuda.device(dev):
        _launch('triangle', B, max(32, (D + 31) // 32 * 32), dev,
                t, mu, m, y, mask, mode, D, S, a, b, ES)
    return dict(S=S, a=a, b=b, ES=ES)


def q(VL, t, mu, y, lll, hhl, S, ES, no_text, lengths, rtol, steps):
    dev = y.device
    B, N, D = VL.shape
    if VL.dtype not in (torch.float64, torch.float32, torch.bfloat16):
        VL = VL.double()
    kind = {torch.float64: 0, torch.float32: 1, torch.bfloat16: 2}[VL.dtype]
    mask, mode = _mask(no_text)
    _check(dev, t, mu, y, lll, hhl, S, ES, mask, lengths)
    if VL.device != dev or N * D >= 2 ** 31:
        raise ValueError("invalid CUDA VL device or dimensions")
    Q = torch.empty_like(y)
    lower, upper = y.new_empty((2, B)).unbind()
    count = y.new_empty(B, dtype=torch.int32)
    degenerate, converged = y.new_empty((2, B), dtype=torch.bool).unbind()
    # Keep the extra prefix and active buffers near 256 MiB or less.
    chunk = min(B, max(1, 32 * 2 ** 20 // ((N + 33) * D)))
    C = y.new_empty((chunk, N, D))
    env = y.new_empty((chunk, D))
    face = y.new_empty((chunk, 32, D))
    with torch.cuda.device(dev):
        for i in range(0, B, chunk):
            b = min(chunk, B - i)
            sl = slice(i, i + b)
            length = None if lengths is None else lengths[sl]
            isbare = None if mask is None else mask[sl]
            rows = VL[sl].contiguous()
            _launch('prefix', (b * D + 127) // 128, 128, dev,
                    rows, kind, mu[sl], length, b, N, D, C, env)
            _launch('ordered', b, 256, dev, C, t[sl], mu[sl], y[sl], lll[sl], hhl[sl],
                    S[sl], ES[sl], env, isbare, mode, length, N, D, float(rtol), steps, face,
                    Q[sl], lower[sl], upper[sl], count[sl], degenerate[sl], converged[sl])
    return dict(Q=Q, lower=lower, upper=upper, steps=count, degenerate=degenerate, converged=converged)
