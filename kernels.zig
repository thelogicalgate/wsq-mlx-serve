// Copyright (c) 2026 thelogicalgate. Patent Pending. Licensed strictly for inference under the WSQ Reference Decoder License (LICENSE / PATENTS.md); no license to reverse engineer, port, or build encoders/quantizers (human or AI-assisted).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const lut_data = @import("lut_data.zig");

const K_HDR: [*:0]const u8 =
    "__attribute__((always_inline)) inline void st4(device half* o,half4 v){*reinterpret_cast<device half4*>(o)=v;}\n" ++
    "__attribute__((always_inline)) inline void st4(device float* o,half4 v){*reinterpret_cast<device float4*>(o)=float4(v);}\n" ++
    "#if __METAL_VERSION__ >= 310\n" ++
    "__attribute__((always_inline)) inline void st4(device bfloat* o,half4 v){*reinterpret_cast<device bfloat4*>(o)=bfloat4(v);}\n" ++
    "#endif\n" ++
    "__attribute__((always_inline)) inline half w0d(uint c,half4 xl,half4 xh,const device half4* c4){" ++
    "uint sb=c&255u,ix=((c>>8u)&255u)<<1u;" ++
    "half4 sl=half4((sb&1u)?-xl.x:xl.x,(sb&2u)?-xl.y:xl.y,(sb&4u)?-xl.z:xl.z,(sb&8u)?-xl.w:xl.w);" ++
    "half4 sh=half4((sb&16u)?-xh.x:xh.x,(sb&32u)?-xh.y:xh.y,(sb&64u)?-xh.z:xh.z,(sb&128u)?-xh.w:xh.w);" ++
    "return dot(c4[ix],sl)+dot(c4[ix+1u],sh);}\n" ++
    "__attribute__((always_inline)) inline half w1d(uint c,uint nb,half4 xl,half4 xh,const device half4* c4){" ++
    "uint sb=c&255u,ix=((c>>8u)&255u)<<1u;half4 ml=c4[ix],mh=c4[ix+1u];" ++
    "half4 cl=half4((nb&1u)?ml.y:ml.x,(nb&1u)?ml.x:ml.y,(nb&2u)?ml.w:ml.z,(nb&2u)?ml.z:ml.w);" ++
    "half4 ch=half4((nb&4u)?mh.y:mh.x,(nb&4u)?mh.x:mh.y,(nb&8u)?mh.w:mh.z,(nb&8u)?mh.z:mh.w);" ++
    "half4 sl=half4((sb&1u)?-xl.x:xl.x,(sb&2u)?-xl.y:xl.y,(sb&4u)?-xl.z:xl.z,(sb&8u)?-xl.w:xl.w);" ++
    "half4 sh=half4((sb&16u)?-xh.x:xh.x,(sb&32u)?-xh.y:xh.y,(sb&64u)?-xh.z:xh.z,(sb&128u)?-xh.w:xh.w);" ++
    "return dot(cl,sl)+dot(ch,sh);}\n" ++
    "__attribute__((always_inline)) inline half w2d(uint ix,uint sb,half4 x,const device half4* c4){" ++
    "half4 sx=half4((sb&1u)?-x.x:x.x,(sb&2u)?-x.y:x.y,(sb&4u)?-x.z:x.z,(sb&8u)?-x.w:x.w);" ++
    "return dot(c4[ix&255u],sx);}\n" ++
    "__attribute__((always_inline)) inline void u0d(uint c,half sc,const device half4* c4,thread half4& wl,thread half4& wh){" ++
    "uint sb=c&255u,ix=((c>>8u)&255u)<<1u;half4 cl=c4[ix]*sc,ch=c4[ix+1u]*sc;" ++
    "wl=half4((sb&1u)?-cl.x:cl.x,(sb&2u)?-cl.y:cl.y,(sb&4u)?-cl.z:cl.z,(sb&8u)?-cl.w:cl.w);" ++
    "wh=half4((sb&16u)?-ch.x:ch.x,(sb&32u)?-ch.y:ch.y,(sb&64u)?-ch.z:ch.z,(sb&128u)?-ch.w:ch.w);}\n" ++
    "__attribute__((always_inline)) inline void u1d(uint c,uint nb,half sc,const device half4* c4,thread half4& wl,thread half4& wh){" ++
    "uint sb=c&255u,ix=((c>>8u)&255u)<<1u;half4 ml=c4[ix]*sc,mh=c4[ix+1u]*sc;" ++
    "half4 cl=half4((nb&1u)?ml.y:ml.x,(nb&1u)?ml.x:ml.y,(nb&2u)?ml.w:ml.z,(nb&2u)?ml.z:ml.w);" ++
    "half4 ch=half4((nb&4u)?mh.y:mh.x,(nb&4u)?mh.x:mh.y,(nb&8u)?mh.w:mh.z,(nb&8u)?mh.z:mh.w);" ++
    "wl=half4((sb&1u)?-cl.x:cl.x,(sb&2u)?-cl.y:cl.y,(sb&4u)?-cl.z:cl.z,(sb&8u)?-cl.w:cl.w);" ++
    "wh=half4((sb&16u)?-ch.x:ch.x,(sb&32u)?-ch.y:ch.y,(sb&64u)?-ch.z:ch.z,(sb&128u)?-ch.w:ch.w);}\n" ++
    "__attribute__((always_inline)) inline half4 u2d(uint ix,uint sb,half sc,const device half4* c4){" ++
    "half4 m=c4[ix&255u]*sc;" ++
    "return half4((sb&1u)?-m.x:m.x,(sb&2u)?-m.y:m.y,(sb&4u)?-m.z:m.z,(sb&8u)?-m.w:m.w);}\n" ++
    "__attribute__((always_inline)) inline float actf(float gv,float uv,uint mode,float lim){" ++
    "if(mode==2u){float s=gv/(1.0f+exp(-gv));return min(s,lim)*clamp(uv,-lim,lim);}" ++
    "if(mode==1u){float gc=min(gv,lim),uc=clamp(uv,-lim,lim);return (gc/(1.0f+exp(-gc)))*uc;}" ++
    "return (gv/(1.0f+exp(-gv)))*uv;}\n" ++
    "template<typename T> __attribute__((always_inline)) inline void s0d(uint c,half sc,const device half4* c4,device T* o){" ++
    "uint sb=c&255u,ix=((c>>8u)&255u)<<1u;half4 ml=c4[ix]*sc,mh=c4[ix+1u]*sc;" ++
    "st4(o,half4((sb&1u)?-ml.x:ml.x,(sb&2u)?-ml.y:ml.y,(sb&4u)?-ml.z:ml.z,(sb&8u)?-ml.w:ml.w));" ++
    "st4(o+4u,half4((sb&16u)?-mh.x:mh.x,(sb&32u)?-mh.y:mh.y,(sb&64u)?-mh.z:mh.z,(sb&128u)?-mh.w:mh.w));}\n" ++
    "template<typename T> __attribute__((always_inline)) inline void s1d(uint c,uint nb,half sc,const device half4* c4,device T* o){" ++
    "uint sb=c&255u,ix=((c>>8u)&255u)<<1u;half4 ml=c4[ix]*sc,mh=c4[ix+1u]*sc;" ++
    "half4 cl=half4((nb&1u)?ml.y:ml.x,(nb&1u)?ml.x:ml.y,(nb&2u)?ml.w:ml.z,(nb&2u)?ml.z:ml.w);" ++
    "half4 ch=half4((nb&4u)?mh.y:mh.x,(nb&4u)?mh.x:mh.y,(nb&8u)?mh.w:mh.z,(nb&8u)?mh.z:mh.w);" ++
    "st4(o,half4((sb&1u)?-cl.x:cl.x,(sb&2u)?-cl.y:cl.y,(sb&4u)?-cl.z:cl.z,(sb&8u)?-cl.w:cl.w));" ++
    "st4(o+4u,half4((sb&16u)?-ch.x:ch.x,(sb&32u)?-ch.y:ch.y,(sb&64u)?-ch.z:ch.z,(sb&128u)?-ch.w:ch.w));}\n" ++
    "template<typename T> __attribute__((always_inline)) inline void s2d(uint ix,uint sb,half sc,const device half4* c4,device T* o){" ++
    "half4 m=c4[ix&255u]*sc;" ++
    "st4(o,half4((sb&1u)?-m.x:m.x,(sb&2u)?-m.y:m.y,(sb&4u)?-m.z:m.z,(sb&8u)?-m.w:m.w));}\n" ++
    "template<typename RP> __attribute__((always_inline)) inline void gv14(RP R,size_t rbase,uint t,uint ln,thread float& v0,thread float& v1,threadgroup float* q){" ++
    "{float ag=float(R[rbase+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=v0,v=v1;v0=ca*u+sa*v;v1=-sa*u+ca*v;}" ++
    "_Pragma(\"clang loop unroll(full)\") " ++
    "for(uint si=1u;si<=5u;++si){uint d=1u<<si,msk=d>>1u,t_lo=t&(~msk);uint t_ang0=((t_lo>>si)<<si)|((t_lo<<1u)&(d-1u));bool hi=(ln&msk)!=0u;" ++
    "float ag=float(R[rbase+si*64u+t_ang0+(hi?1u:0u)])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca);" ++
    "float2 co=float2(ca,sa),cp=simd_shuffle_xor(co,ushort(msk)),vp=simd_shuffle_xor(float2(v0,v1),ushort(msk));" ++
    "float c0=hi?cp.x:co.x,s0=hi?cp.y:co.y,c1=hi?co.x:cp.x,s1=hi?co.y:cp.y;" ++
    "v0=hi?(-s0*vp.x+c0*v0):(c0*v0+s0*vp.x);v1=hi?(-s1*vp.y+c1*v1):(c1*v1+s1*vp.y);}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "{float ag=float(R[rbase+6u*64u+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=q[t],v=q[t+64u];q[t]=ca*u+sa*v;q[t+64u]=-sa*u+ca*v;}" ++
    "{float ag=float(R[rbase+7u*64u+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=q[t],v=q[t+64u];q[t]=ca*u+sa*v;q[t+64u]=-sa*u+ca*v;}" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);v0=q[t*2u];v1=q[t*2u+1u];" ++
    "_Pragma(\"clang loop unroll(full)\") " ++
    "for(uint ir=0u;ir<5u;++ir){uint si=5u-ir,st=8u+ir,d=1u<<si,msk=d>>1u,t_lo=t&(~msk);uint t_ang0=((t_lo>>si)<<si)|((t_lo<<1u)&(d-1u));bool hi=(ln&msk)!=0u;" ++
    "float ag=float(R[rbase+st*64u+t_ang0+(hi?1u:0u)])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca);" ++
    "float2 co=float2(ca,sa),cp=simd_shuffle_xor(co,ushort(msk)),vp=simd_shuffle_xor(float2(v0,v1),ushort(msk));" ++
    "float c0=hi?cp.x:co.x,s0=hi?cp.y:co.y,c1=hi?co.x:cp.x,s1=hi?co.y:cp.y;" ++
    "v0=hi?(-s0*vp.x+c0*v0):(c0*v0+s0*vp.x);v1=hi?(-s1*vp.y+c1*v1):(c1*v1+s1*vp.y);}" ++
    "{float ag=float(R[rbase+13u*64u+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=v0,v=v1;v0=ca*u+sa*v;v1=-sa*u+ca*v;}}\n";

const K_NAX_HDR: [*:0]const u8 =
    "#if __METAL_VERSION__ >= 400\n" ++
    "#include <metal_tensor>\n" ++
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" ++
    "using namespace mpp::tensor_ops;\n" ++
    "__attribute__((always_inline)) inline void tg4(threadgroup half* o,half4 v){*reinterpret_cast<threadgroup half4*>(o)=v;}\n" ++
    "__attribute__((always_inline)) inline void tg4(threadgroup bfloat* o,half4 v){*reinterpret_cast<threadgroup bfloat4*>(o)=bfloat4(v);}\n" ++
    "template<typename T> __attribute__((always_inline)) inline void n0d(uint c,half sc,const device half4* c4,threadgroup T* o){" ++
    "uint sb=c&255u,ix=((c>>8u)&255u)<<1u;half4 ml=c4[ix]*sc,mh=c4[ix+1u]*sc;" ++
    "tg4(o,half4((sb&1u)?-ml.x:ml.x,(sb&2u)?-ml.y:ml.y,(sb&4u)?-ml.z:ml.z,(sb&8u)?-ml.w:ml.w));" ++
    "tg4(o+4u,half4((sb&16u)?-mh.x:mh.x,(sb&32u)?-mh.y:mh.y,(sb&64u)?-mh.z:mh.z,(sb&128u)?-mh.w:mh.w));}\n" ++
    "template<typename T> __attribute__((always_inline)) inline void n1d(uint c,uint nb,half sc,const device half4* c4,threadgroup T* o){" ++
    "uint sb=c&255u,ix=((c>>8u)&255u)<<1u;half4 ml=c4[ix]*sc,mh=c4[ix+1u]*sc;" ++
    "half4 cl=half4((nb&1u)?ml.y:ml.x,(nb&1u)?ml.x:ml.y,(nb&2u)?ml.w:ml.z,(nb&2u)?ml.z:ml.w);" ++
    "half4 ch=half4((nb&4u)?mh.y:mh.x,(nb&4u)?mh.x:mh.y,(nb&8u)?mh.w:mh.z,(nb&8u)?mh.z:mh.w);" ++
    "tg4(o,half4((sb&1u)?-cl.x:cl.x,(sb&2u)?-cl.y:cl.y,(sb&4u)?-cl.z:cl.z,(sb&8u)?-cl.w:cl.w));" ++
    "tg4(o+4u,half4((sb&16u)?-ch.x:ch.x,(sb&32u)?-ch.y:ch.y,(sb&64u)?-ch.z:ch.z,(sb&128u)?-ch.w:ch.w));}\n" ++
    "template<typename T> __attribute__((always_inline)) inline void n2d(uint ix,uint sb,half sc,const device half4* c4,threadgroup T* o){" ++
    "half4 m=c4[ix&255u]*sc;" ++
    "tg4(o,half4((sb&1u)?-m.x:m.x,(sb&2u)?-m.y:m.y,(sb&4u)?-m.z:m.z,(sb&8u)?-m.w:m.w));}\n" ++
    "#endif\n";

const K_R0: [*:0]const u8 =
    "uint t=thread_position_in_threadgroup.x,b=threadgroup_position_in_grid.x,n=threadgroup_position_in_grid.y;" ++
    "uint C=P[0],S=P[1],F=P[2];" ++
    "threadgroup float q[128];" ++
    "uint o=b*128u;size_t xb=(size_t)n*C+o;" ++
    "q[t*2u]=float(X[xb+t*2u])*float(CS[o+t*2u]);" ++
    "q[t*2u+1u]=float(X[xb+t*2u+1u])*float(CS[o+t*2u+1u]);" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(F){for(uint k=0u;k<7u;++k){uint d=1u<<k,g=t/d,r=t&(d-1u),i=g*(d<<1u)+r,j=i+d;float a=q[i],v=q[j];q[i]=a+v;q[j]=a-v;threadgroup_barrier(mem_flags::mem_threadgroup);}" ++
    "q[t*2u]*=0.0883883476f;q[t*2u+1u]*=0.0883883476f;threadgroup_barrier(mem_flags::mem_threadgroup);}" ++
    "for(uint st=0u;st<S;++st){uint sw=st/7u,k=st%7u,si=(sw&1u)?(6u-k):k,d=1u<<si,g=t/d,r=t&(d-1u),i=g*(d<<1u)+r,j=i+d;" ++
    "float ag=float(R[((size_t)b*S+st)*64u+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=q[i],v=q[j];q[i]=ca*u+sa*v;q[j]=-sa*u+ca*v;threadgroup_barrier(mem_flags::mem_threadgroup);}" ++
    "size_t yb=(size_t)n*C+(size_t)uint(GP[b])*128u;Y[yb+t*2u]=static_cast<T_X>(q[t*2u]);Y[yb+t*2u+1u]=static_cast<T_X>(q[t*2u+1u]);";

const K_M0: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,n=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],rsg=I[2],nw=C>>4u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*rsg+sg*2u;if(rb>=R)return;" ++
    "uint r0=rb,r1=min(rb+1u,R-1u);" ++
    "const device uint* w0=P0+(size_t)r0*nw;const device uint* w1=P0+(size_t)r1*nw;" ++
    "const device half* s0=S+(size_t)r0*ng;const device half* s1=S+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L0);const device T_X* xr=X+(size_t)n*C;" ++
    "float a0=0.0f,a1=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,xb=wi<<4u;" ++
    "half4 x0=half4(half(xr[xb]),half(xr[xb+1u]),half(xr[xb+2u]),half(xr[xb+3u]));" ++
    "half4 x1=half4(half(xr[xb+4u]),half(xr[xb+5u]),half(xr[xb+6u]),half(xr[xb+7u]));" ++
    "half4 x2=half4(half(xr[xb+8u]),half(xr[xb+9u]),half(xr[xb+10u]),half(xr[xb+11u]));" ++
    "half4 x3=half4(half(xr[xb+12u]),half(xr[xb+13u]),half(xr[xb+14u]),half(xr[xb+15u]));" ++
    "uint u0=w0[wi],u1=w1[wi];" ++
    "a0+=float(s0[g])*float(w0d(u0&65535u,x0,x1,c4)+w0d(u0>>16u,x2,x3,c4));" ++
    "a1+=float(s1[g])*float(w0d(u1&65535u,x0,x1,c4)+w0d(u1>>16u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(ln==0u){size_t ob=(size_t)n*R;Y[ob+r0]=static_cast<T_X>(a0);if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(a1);}";

const K_M1: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,n=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],rsg=I[2],nw=C>>4u,ns=C>>6u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*rsg+sg*2u;if(rb>=R)return;" ++
    "uint r0=rb,r1=min(rb+1u,R-1u);" ++
    "const device uint* w0=P0+(size_t)r0*nw;const device uint* w1=P0+(size_t)r1*nw;" ++
    "const device uint* b0=P1+(size_t)r0*ns;const device uint* b1=P1+(size_t)r1*ns;" ++
    "const device half* s0=S+(size_t)r0*ng;const device half* s1=S+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L1);const device T_X* xr=X+(size_t)n*C;" ++
    "float a0=0.0f,a1=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u,xb=wi<<4u;" ++
    "half4 x0=half4(half(xr[xb]),half(xr[xb+1u]),half(xr[xb+2u]),half(xr[xb+3u]));" ++
    "half4 x1=half4(half(xr[xb+4u]),half(xr[xb+5u]),half(xr[xb+6u]),half(xr[xb+7u]));" ++
    "half4 x2=half4(half(xr[xb+8u]),half(xr[xb+9u]),half(xr[xb+10u]),half(xr[xb+11u]));" ++
    "half4 x3=half4(half(xr[xb+12u]),half(xr[xb+13u]),half(xr[xb+14u]),half(xr[xb+15u]));" ++
    "uint u0=w0[wi],u1=w1[wi],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "a0+=float(s0[g])*float(w1d(u0&65535u,v0,x0,x1,c4)+w1d(u0>>16u,v0>>4u,x2,x3,c4));" ++
    "a1+=float(s1[g])*float(w1d(u1&65535u,v1,x0,x1,c4)+w1d(u1>>16u,v1>>4u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(ln==0u){size_t ob=(size_t)n*R;Y[ob+r0]=static_cast<T_X>(a0);if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(a1);}";

const K_M2: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,n=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],rsg=I[2],ni=C>>4u,ns=C>>5u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*rsg+sg*2u;if(rb>=R)return;" ++
    "uint r0=rb,r1=min(rb+1u,R-1u);" ++
    "const device uint* w0=P0+(size_t)r0*ni;const device uint* w1=P0+(size_t)r1*ni;" ++
    "const device uint* b0=P1+(size_t)r0*ns;const device uint* b1=P1+(size_t)r1*ns;" ++
    "const device half* s0=S+(size_t)r0*ng;const device half* s1=S+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L2);const device T_X* xr=X+(size_t)n*C;" ++
    "float a0=0.0f,a1=0.0f;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u,xb=k<<4u;" ++
    "half4 x0=half4(half(xr[xb]),half(xr[xb+1u]),half(xr[xb+2u]),half(xr[xb+3u]));" ++
    "half4 x1=half4(half(xr[xb+4u]),half(xr[xb+5u]),half(xr[xb+6u]),half(xr[xb+7u]));" ++
    "half4 x2=half4(half(xr[xb+8u]),half(xr[xb+9u]),half(xr[xb+10u]),half(xr[xb+11u]));" ++
    "half4 x3=half4(half(xr[xb+12u]),half(xr[xb+13u]),half(xr[xb+14u]),half(xr[xb+15u]));" ++
    "uint u0=w0[k],u1=w1[k],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "a0+=float(s0[g])*float(w2d(u0,v0,x0,c4)+w2d(u0>>8u,v0>>4u,x1,c4)+w2d(u0>>16u,v0>>8u,x2,c4)+w2d(u0>>24u,v0>>12u,x3,c4));" ++
    "a1+=float(s1[g])*float(w2d(u1,v1,x0,c4)+w2d(u1>>8u,v1>>4u,x1,c4)+w2d(u1>>16u,v1>>8u,x2,c4)+w2d(u1>>24u,v1>>12u,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(ln==0u){size_t ob=(size_t)n*R;Y[ob+r0]=static_cast<T_X>(a0);if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(a1);}";

const K_M5: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,n=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],rsg=I[2],n0=I[3],n1=I[4],n2=I[5],p1w=I[6],nw=C>>4u,ng=C>>7u;" ++
    "uint rb=threadgroup_position_in_grid.x*rsg+sg*2u;if(rb>=R)return;uint r0=rb,r1=min(rb+1u,R-1u);" ++
    "const device uint* w0=P0+(size_t)r0*nw;const device uint* w1=P0+(size_t)r1*nw;" ++
    "const device uint* b0=P1+(size_t)r0*p1w;const device uint* b1=P1+(size_t)r1*p1w;" ++
    "const device half* s0=S+(size_t)r0*ng;const device half* s1=S+(size_t)r1*ng;" ++
    "const device half4* c0=reinterpret_cast<const device half4*>(L0);" ++
    "const device half4* c1=reinterpret_cast<const device half4*>(L1);" ++
    "const device half4* c2=reinterpret_cast<const device half4*>(L2);" ++
    "const device T_X* xr=X+(size_t)n*C;float a0=0.0f,a1=0.0f;" ++
    "uint w_end0=n0<<3u;for(uint wi=ln;wi<w_end0;wi+=32u){uint g=wi>>3u,xb=wi<<4u;" ++
    "half4 x0=half4(half(xr[xb]),half(xr[xb+1u]),half(xr[xb+2u]),half(xr[xb+3u]));" ++
    "half4 x1=half4(half(xr[xb+4u]),half(xr[xb+5u]),half(xr[xb+6u]),half(xr[xb+7u]));" ++
    "half4 x2=half4(half(xr[xb+8u]),half(xr[xb+9u]),half(xr[xb+10u]),half(xr[xb+11u]));" ++
    "half4 x3=half4(half(xr[xb+12u]),half(xr[xb+13u]),half(xr[xb+14u]),half(xr[xb+15u]));" ++
    "uint u0=w0[wi],u1=w1[wi];a0+=float(s0[g])*float(w0d(u0&65535u,x0,x1,c0)+w0d(u0>>16u,x2,x3,c0));a1+=float(s1[g])*float(w0d(u1&65535u,x0,x1,c0)+w0d(u1>>16u,x2,x3,c0));}" ++
    "uint w_cnt1=n1<<3u;for(uint j=ln;j<w_cnt1;j+=32u){uint wi=w_end0+j,g=wi>>3u,si=j>>2u,sh=(j&3u)<<3u,xb=wi<<4u;" ++
    "half4 x0=half4(half(xr[xb]),half(xr[xb+1u]),half(xr[xb+2u]),half(xr[xb+3u]));" ++
    "half4 x1=half4(half(xr[xb+4u]),half(xr[xb+5u]),half(xr[xb+6u]),half(xr[xb+7u]));" ++
    "half4 x2=half4(half(xr[xb+8u]),half(xr[xb+9u]),half(xr[xb+10u]),half(xr[xb+11u]));" ++
    "half4 x3=half4(half(xr[xb+12u]),half(xr[xb+13u]),half(xr[xb+14u]),half(xr[xb+15u]));" ++
    "uint u0=w0[wi],u1=w1[wi],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "a0+=float(s0[g])*float(w1d(u0&65535u,v0,x0,x1,c1)+w1d(u0>>16u,v0>>4u,x2,x3,c1));a1+=float(s1[g])*float(w1d(u1&65535u,v1,x0,x1,c1)+w1d(u1>>16u,v1>>4u,x2,x3,c1));}" ++
    "uint w_base2=w_end0+w_cnt1,w_cnt2=n2<<3u,p1_base2=n1<<1u;for(uint k=ln;k<w_cnt2;k+=32u){uint wi=w_base2+k,g=wi>>3u,si=p1_base2+(k>>1u),sh=(k&1u)<<4u,xb=wi<<4u;" ++
    "half4 x0=half4(half(xr[xb]),half(xr[xb+1u]),half(xr[xb+2u]),half(xr[xb+3u]));" ++
    "half4 x1=half4(half(xr[xb+4u]),half(xr[xb+5u]),half(xr[xb+6u]),half(xr[xb+7u]));" ++
    "half4 x2=half4(half(xr[xb+8u]),half(xr[xb+9u]),half(xr[xb+10u]),half(xr[xb+11u]));" ++
    "half4 x3=half4(half(xr[xb+12u]),half(xr[xb+13u]),half(xr[xb+14u]),half(xr[xb+15u]));" ++
    "uint u0=w0[wi],u1=w1[wi],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "a0+=float(s0[g])*float(w2d(u0,v0,x0,c2)+w2d(u0>>8u,v0>>4u,x1,c2)+w2d(u0>>16u,v0>>8u,x2,c2)+w2d(u0>>24u,v0>>12u,x3,c2));" ++
    "a1+=float(s1[g])*float(w2d(u1,v1,x0,c2)+w2d(u1>>8u,v1>>4u,x1,c2)+w2d(u1>>16u,v1>>8u,x2,c2)+w2d(u1>>24u,v1>>12u,x3,c2));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(ln==0u){size_t ob=(size_t)n*R;Y[ob+r0]=static_cast<T_X>(a0);if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(a1);}";

const K_ER0: [*:0]const u8 =
    "uint t=thread_position_in_threadgroup.x,ln=t&31u,b=threadgroup_position_in_grid.x,p=threadgroup_position_in_grid.y;" ++
    "uint C=P[0],S=P[1],F=P[2],K=P[3],RE=P[4],xk=P[5];uint e=uint(IDX[p]),m=xk?p:(p/K),nb=C>>7u;if(P_shape[0]>=8){e=e*P[6]+P[7];}uint eb=RE>1u?e:0u;" ++
    "threadgroup float q[128];uint o=b*128u;size_t xb=(size_t)m*C+o,csb=(size_t)e*C+o,yb=(size_t)p*C+o;" ++
    "float v0=float(X[xb+t*2u])*float(CS[csb+t*2u]),v1=float(X[xb+t*2u+1u])*float(CS[csb+t*2u+1u]);" ++
    "if(F){float a=v0;v0=a+v1;v1=a-v1;" ++
    "for(uint k=0u;k<5u;++k){ushort msk=ushort(1u<<k);float p0=simd_shuffle_xor(v0,msk),p1=simd_shuffle_xor(v1,msk);bool hi=(ln&msk)!=0u;v0=hi?(p0-v0):(v0+p0);v1=hi?(p1-v1):(v1+p1);}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "float a6=q[t],b6=q[t+64u];" ++
    "if(S==0u){Y[yb+t]=static_cast<T_X>((a6+b6)*0.0883883476f);Y[yb+t+64u]=static_cast<T_X>((a6-b6)*0.0883883476f);return;}" ++
    "q[t]=(a6+b6)*0.0883883476f;q[t+64u]=(a6-b6)*0.0883883476f;threadgroup_barrier(mem_flags::mem_threadgroup);v0=q[t*2u];v1=q[t*2u+1u];" ++
    "}else if(S==0u){Y[yb+t*2u]=static_cast<T_X>(v0);Y[yb+t*2u+1u]=static_cast<T_X>(v1);return;}" ++
    "size_t rbase=(((size_t)eb*nb+b)*S)*64u;" ++
    "if(S==14u){gv14(R,rbase,t,ln,v0,v1,q);Y[yb+t*2u]=static_cast<T_X>(v0);Y[yb+t*2u+1u]=static_cast<T_X>(v1);return;}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "for(uint st=0u;st<S;++st){uint sw=st/7u,k=st%7u,si=(sw&1u)?(6u-k):k,d=1u<<si,g=t/d,r=t&(d-1u),i=g*(d<<1u)+r,j=i+d;" ++
    "float ag=float(R[rbase+st*64u+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=q[i],v=q[j];q[i]=ca*u+sa*v;q[j]=-sa*u+ca*v;threadgroup_barrier(mem_flags::mem_threadgroup);}" ++
    "Y[yb+t*2u]=static_cast<T_X>(q[t*2u]);Y[yb+t*2u+1u]=static_cast<T_X>(q[t*2u+1u]);";

const K_ER0_S: [*:0]const u8 =
    "uint t=thread_position_in_threadgroup.x,ln=t&31u,b=threadgroup_position_in_grid.x,p=threadgroup_position_in_grid.y;" ++
    "uint C=P[0],S=P[1],F=P[2],K=P[3],RE=P[4],xk=P[5];uint q0=uint(ORD[p]),e=uint(IDX[q0]),m=xk?q0:(q0/K),nb=C>>7u;if(P_shape[0]>=8){e=e*P[6]+P[7];}uint eb=RE>1u?e:0u;" ++
    "threadgroup float q[128];uint o=b*128u;size_t xb=(size_t)m*C+o,csb=(size_t)e*C+o,yb=(size_t)p*C+o;" ++
    "float v0=float(X[xb+t*2u])*float(CS[csb+t*2u]),v1=float(X[xb+t*2u+1u])*float(CS[csb+t*2u+1u]);" ++
    "if(F){float a=v0;v0=a+v1;v1=a-v1;" ++
    "for(uint k=0u;k<5u;++k){ushort msk=ushort(1u<<k);float p0=simd_shuffle_xor(v0,msk),p1=simd_shuffle_xor(v1,msk);bool hi=(ln&msk)!=0u;v0=hi?(p0-v0):(v0+p0);v1=hi?(p1-v1):(v1+p1);}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "float a6=q[t],b6=q[t+64u];" ++
    "if(S==0u){Y[yb+t]=static_cast<T_X>((a6+b6)*0.0883883476f);Y[yb+t+64u]=static_cast<T_X>((a6-b6)*0.0883883476f);return;}" ++
    "q[t]=(a6+b6)*0.0883883476f;q[t+64u]=(a6-b6)*0.0883883476f;threadgroup_barrier(mem_flags::mem_threadgroup);v0=q[t*2u];v1=q[t*2u+1u];" ++
    "}else if(S==0u){Y[yb+t*2u]=static_cast<T_X>(v0);Y[yb+t*2u+1u]=static_cast<T_X>(v1);return;}" ++
    "size_t rbase=(((size_t)eb*nb+b)*S)*64u;" ++
    "if(S==14u){gv14(R,rbase,t,ln,v0,v1,q);Y[yb+t*2u]=static_cast<T_X>(v0);Y[yb+t*2u+1u]=static_cast<T_X>(v1);return;}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "for(uint st=0u;st<S;++st){uint sw=st/7u,k=st%7u,si=(sw&1u)?(6u-k):k,d=1u<<si,g=t/d,r=t&(d-1u),i=g*(d<<1u)+r,j=i+d;" ++
    "float ag=float(R[rbase+st*64u+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=q[i],v=q[j];q[i]=ca*u+sa*v;q[j]=-sa*u+ca*v;threadgroup_barrier(mem_flags::mem_threadgroup);}" ++
    "Y[yb+t*2u]=static_cast<T_X>(q[t*2u]);Y[yb+t*2u+1u]=static_cast<T_X>(q[t*2u+1u]);";

const K_ER0_H: [*:0]const u8 =
    "uint t=thread_position_in_threadgroup.x,ln=t&31u,b=threadgroup_position_in_grid.x,p=threadgroup_position_in_grid.y;" ++
    "uint C=P[0],S=P[1],F=P[2],K=P[3],RE=P[4],xk=P[5];uint e=uint(IDX[p]),m=xk?p:(p/K),nb=C>>7u;if(P_shape[0]>=8){e=e*P[6]+P[7];}uint eb=RE>1u?e:0u;" ++
    "threadgroup float q[128];uint o=b*128u;size_t xb=(size_t)m*C+o,csb=(size_t)e*C+o,yb=(size_t)p*C+o;" ++
    "float v0=float(X[xb+t*2u])*float(CS[csb+t*2u]),v1=float(X[xb+t*2u+1u])*float(CS[csb+t*2u+1u]);" ++
    "if(F){float a=v0;v0=a+v1;v1=a-v1;" ++
    "for(uint k=0u;k<5u;++k){ushort msk=ushort(1u<<k);float p0=simd_shuffle_xor(v0,msk),p1=simd_shuffle_xor(v1,msk);bool hi=(ln&msk)!=0u;v0=hi?(p0-v0):(v0+p0);v1=hi?(p1-v1):(v1+p1);}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "float a6=q[t],b6=q[t+64u];" ++
    "if(S==0u){Y[yb+t]=half((a6+b6)*0.0883883476f);Y[yb+t+64u]=half((a6-b6)*0.0883883476f);return;}" ++
    "q[t]=(a6+b6)*0.0883883476f;q[t+64u]=(a6-b6)*0.0883883476f;threadgroup_barrier(mem_flags::mem_threadgroup);v0=q[t*2u];v1=q[t*2u+1u];" ++
    "}else if(S==0u){Y[yb+t*2u]=half(v0);Y[yb+t*2u+1u]=half(v1);return;}" ++
    "size_t rbase=(((size_t)eb*nb+b)*S)*64u;" ++
    "if(S==14u){gv14(R,rbase,t,ln,v0,v1,q);Y[yb+t*2u]=half(v0);Y[yb+t*2u+1u]=half(v1);return;}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "for(uint st=0u;st<S;++st){uint sw=st/7u,k=st%7u,si=(sw&1u)?(6u-k):k,d=1u<<si,g=t/d,r=t&(d-1u),i=g*(d<<1u)+r,j=i+d;" ++
    "float ag=float(R[rbase+st*64u+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=q[i],v=q[j];q[i]=ca*u+sa*v;q[j]=-sa*u+ca*v;threadgroup_barrier(mem_flags::mem_threadgroup);}" ++
    "Y[yb+t*2u]=half(q[t*2u]);Y[yb+t*2u+1u]=half(q[t*2u+1u]);";

const K_ER0_PAR: [*:0]const u8 =
    "uint t=thread_position_in_threadgroup.x,ln=t&31u,b=threadgroup_position_in_grid.x,py=threadgroup_position_in_grid.y;" ++
    "uint NP=threadgroups_per_grid.y>>1u;bool is_u=(py>=NP);uint p=is_u?(py-NP):py;" ++
    "uint C=P[0],S=P[1],F=P[2],K=P[3],RE=P[4],xk=P[5];uint e=uint(IDX[p]),m=xk?p:(p/K),nb=C>>7u,eb=RE>1u?e:0u;" ++
    "const device half* CS=is_u?CSU:CSG;const device short* R=is_u?RU:RG;device half* Y=is_u?YU:YG;" ++
    "threadgroup float q[128];uint o=b*128u;size_t xb=(size_t)m*C+o,csb=(size_t)e*C+o,yb=(size_t)p*C+o;" ++
    "float v0=float(X[xb+t*2u])*float(CS[csb+t*2u]),v1=float(X[xb+t*2u+1u])*float(CS[csb+t*2u+1u]);" ++
    "if(F){float a=v0;v0=a+v1;v1=a-v1;" ++
    "for(uint k=0u;k<5u;++k){ushort msk=ushort(1u<<k);float p0=simd_shuffle_xor(v0,msk),p1=simd_shuffle_xor(v1,msk);bool hi=(ln&msk)!=0u;v0=hi?(p0-v0):(v0+p0);v1=hi?(p1-v1):(v1+p1);}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "float a6=q[t],b6=q[t+64u];" ++
    "if(S==0u){Y[yb+t]=half((a6+b6)*0.0883883476f);Y[yb+t+64u]=half((a6-b6)*0.0883883476f);return;}" ++
    "q[t]=(a6+b6)*0.0883883476f;q[t+64u]=(a6-b6)*0.0883883476f;threadgroup_barrier(mem_flags::mem_threadgroup);v0=q[t*2u];v1=q[t*2u+1u];" ++
    "}else if(S==0u){Y[yb+t*2u]=half(v0);Y[yb+t*2u+1u]=half(v1);return;}" ++
    "size_t rbase=(((size_t)eb*nb+b)*S)*64u;" ++
    "if(S==14u){gv14(R,rbase,t,ln,v0,v1,q);Y[yb+t*2u]=half(v0);Y[yb+t*2u+1u]=half(v1);return;}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "for(uint st=0u;st<S;++st){uint sw=st/7u,k=st%7u,si=(sw&1u)?(6u-k):k,d=1u<<si,g=t/d,r=t&(d-1u),i=g*(d<<1u)+r,j=i+d;" ++
    "float ag=float(R[rbase+st*64u+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=q[i],v=q[j];q[i]=ca*u+sa*v;q[j]=-sa*u+ca*v;threadgroup_barrier(mem_flags::mem_threadgroup);}" ++
    "Y[yb+t*2u]=half(q[t*2u]);Y[yb+t*2u+1u]=half(q[t*2u+1u]);";

const K_E0: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],rsg=I[2],nw=C>>4u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*rsg+sg*2u;if(rb>=R)return;" ++
    "uint e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u);if(I_shape[0]>=5){e=e*I[3]+I[4];}size_t ew=(size_t)e*R*nw,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L0);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi];a0+=float(s0[g])*float(w0d(u0&65535u,x0,x1,c4)+w0d(u0>>16u,x2,x3,c4));a1+=float(s1[g])*float(w0d(u1&65535u,x0,x1,c4)+w0d(u1>>16u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(ln==0u){size_t ob=(size_t)p*R;Y[ob+r0]=static_cast<T_X>(a0);if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(a1);}";

const K_E1: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],rsg=I[2],nw=C>>4u,ns=C>>6u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*rsg+sg*2u;if(rb>=R)return;" ++
    "uint e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u);if(I_shape[0]>=5){e=e*I[3]+I[4];}size_t ew=(size_t)e*R*nw,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L1);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "a0+=float(s0[g])*float(w1d(u0&65535u,v0,x0,x1,c4)+w1d(u0>>16u,v0>>4u,x2,x3,c4));a1+=float(s1[g])*float(w1d(u1&65535u,v1,x0,x1,c4)+w1d(u1>>16u,v1>>4u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(ln==0u){size_t ob=(size_t)p*R;Y[ob+r0]=static_cast<T_X>(a0);if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(a1);}";

const K_E2: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],rsg=I[2],ni=C>>4u,ns=C>>5u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*rsg+sg*2u;if(rb>=R)return;" ++
    "uint e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u);if(I_shape[0]>=5){e=e*I[3]+I[4];}size_t ew=(size_t)e*R*ni,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*ni,*w1=P0+ew+(size_t)r1*ni;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L2);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u;" ++
    "half4 x0=x4[k*4u],x1=x4[k*4u+1u],x2=x4[k*4u+2u],x3=x4[k*4u+3u];" ++
    "uint u0=w0[k],u1=w1[k],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "a0+=float(s0[g])*float(w2d(u0,v0,x0,c4)+w2d(u0>>8u,v0>>4u,x1,c4)+w2d(u0>>16u,v0>>8u,x2,c4)+w2d(u0>>24u,v0>>12u,x3,c4));" ++
    "a1+=float(s1[g])*float(w2d(u1,v1,x0,c4)+w2d(u1>>8u,v1>>4u,x1,c4)+w2d(u1>>16u,v1>>8u,x2,c4)+w2d(u1>>24u,v1>>12u,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(ln==0u){size_t ob=(size_t)p*R;Y[ob+r0]=static_cast<T_X>(a0);if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(a1);}";

// Parallel 2-SG Fused Gate + Up + SwiGLU (4 rows/TG, sg=0 gate, sg=1 up, optional limit/limit_out)
const K_GU0_PAR: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],mode=I[2],nw=C>>4u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);size_t ew=(size_t)e*R*nw,es=(size_t)e*R*ng;" ++
    "const device uint* P0=sg?UP0:GP0;const device half* S=sg?US:GS;" ++
    "const device half4* x4=reinterpret_cast<const device half4*>((sg?XU:XG)+(size_t)p*C);" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L0);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi];" ++
    "a0+=float(s0[g])*float(w0d(u0&65535u,x0,x1,c4)+w0d(u0>>16u,x2,x3,c4));a1+=float(s1[g])*float(w0d(u1&65535u,x0,x1,c4)+w0d(u1>>16u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w0d(u2&65535u,x0,x1,c4)+w0d(u2>>16u,x2,x3,c4));a3+=float(s3[g])*float(w0d(u3&65535u,x0,x1,c4)+w0d(u3>>16u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);a2=simd_sum(a2);a3=simd_sum(a3);threadgroup float sm[4];if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;sm[2]=a2;sm[3]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p*R;" ++
    "Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));if(rb+2u<R)Y[ob+r2]=static_cast<T_X>(actf(sm[2],a2,mode,lim));if(rb+3u<R)Y[ob+r3]=static_cast<T_X>(actf(sm[3],a3,mode,lim));}";

const K_GU1_PAR: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],mode=I[2],nw=C>>4u,ns=C>>6u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);size_t ew=(size_t)e*R*nw,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* P0=sg?UP0:GP0,*P1=sg?UP1:GP1;const device half* S=sg?US:GS;" ++
    "const device half4* x4=reinterpret_cast<const device half4*>((sg?XU:XG)+(size_t)p*C);" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L1);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w1d(u0&65535u,v0,x0,x1,c4)+w1d(u0>>16u,v0>>4u,x2,x3,c4));a1+=float(s1[g])*float(w1d(u1&65535u,v1,x0,x1,c4)+w1d(u1>>16u,v1>>4u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w1d(u2&65535u,v2,x0,x1,c4)+w1d(u2>>16u,v2>>4u,x2,x3,c4));a3+=float(s3[g])*float(w1d(u3&65535u,v3,x0,x1,c4)+w1d(u3>>16u,v3>>4u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);a2=simd_sum(a2);a3=simd_sum(a3);threadgroup float sm[4];if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;sm[2]=a2;sm[3]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p*R;" ++
    "Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));if(rb+2u<R)Y[ob+r2]=static_cast<T_X>(actf(sm[2],a2,mode,lim));if(rb+3u<R)Y[ob+r3]=static_cast<T_X>(actf(sm[3],a3,mode,lim));}";

const K_GU2_PAR: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],mode=I[2],ni=C>>4u,ns=C>>5u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);size_t ew=(size_t)e*R*ni,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* P0=sg?UP0:GP0,*P1=sg?UP1:GP1;const device half* S=sg?US:GS;" ++
    "const device half4* x4=reinterpret_cast<const device half4*>((sg?XU:XG)+(size_t)p*C);" ++
    "const device uint* w0=P0+ew+(size_t)r0*ni,*w1=P0+ew+(size_t)r1*ni,*w2=P0+ew+(size_t)r2*ni,*w3=P0+ew+(size_t)r3*ni;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L2);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u;" ++
    "half4 x0=x4[k*4u],x1=x4[k*4u+1u],x2=x4[k*4u+2u],x3=x4[k*4u+3u];" ++
    "uint u0=w0[k],u1=w1[k],u2=w2[k],u3=w3[k],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w2d(u0,v0,x0,c4)+w2d(u0>>8u,v0>>4u,x1,c4)+w2d(u0>>16u,v0>>8u,x2,c4)+w2d(u0>>24u,v0>>12u,x3,c4));" ++
    "a1+=float(s1[g])*float(w2d(u1,v1,x0,c4)+w2d(u1>>8u,v1>>4u,x1,c4)+w2d(u1>>16u,v1>>8u,x2,c4)+w2d(u1>>24u,v1>>12u,x3,c4));" ++
    "a2+=float(s2[g])*float(w2d(u2,v2,x0,c4)+w2d(u2>>8u,v2>>4u,x1,c4)+w2d(u2>>16u,v2>>8u,x2,c4)+w2d(u2>>24u,v2>>12u,x3,c4));" ++
    "a3+=float(s3[g])*float(w2d(u3,v3,x0,c4)+w2d(u3>>8u,v3>>4u,x1,c4)+w2d(u3>>16u,v3>>8u,x2,c4)+w2d(u3>>24u,v3>>12u,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);a2=simd_sum(a2);a3=simd_sum(a3);threadgroup float sm[4];if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;sm[2]=a2;sm[3]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p*R;" ++
    "Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));if(rb+2u<R)Y[ob+r2]=static_cast<T_X>(actf(sm[2],a2,mode,lim));if(rb+3u<R)Y[ob+r3]=static_cast<T_X>(actf(sm[3],a3,mode,lim));}";

// Parallel 8-SG Fused Down + Top-K=8 Weighted Reduction (4 rows/TG, tg=256 = 8 SGs = 8 active experts in parallel!)
const K_DR0_PAR: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,t=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],nw=C>>4u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint p=t*8u+sg,e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);float wt=float(SC[p]);" ++
    "size_t ew=(size_t)e*R*nw,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L0);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi];" ++
    "a0+=float(s0[g])*float(w0d(u0&65535u,x0,x1,c4)+w0d(u0>>16u,x2,x3,c4));a1+=float(s1[g])*float(w0d(u1&65535u,x0,x1,c4)+w0d(u1>>16u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w0d(u2&65535u,x0,x1,c4)+w0d(u2>>16u,x2,x3,c4));a3+=float(s3[g])*float(w0d(u3&65535u,x0,x1,c4)+w0d(u3>>16u,x2,x3,c4));}" ++
    "a0=simd_sum(a0)*wt;a1=simd_sum(a1)*wt;a2=simd_sum(a2)*wt;a3=simd_sum(a3)*wt;threadgroup float sm[32];if(ln==0u){sm[sg]=a0;sm[8u+sg]=a1;sm[16u+sg]=a2;sm[24u+sg]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(tid<4u){float s=0.0f;for(uint k=0u;k<8u;++k)s+=sm[tid*8u+k];if(rb+tid<R)Y[(size_t)t*R+rb+tid]=static_cast<T_X>(s);}";

const K_DR1_PAR: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,t=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],nw=C>>4u,ns=C>>6u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint p=t*8u+sg,e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);float wt=float(SC[p]);" ++
    "size_t ew=(size_t)e*R*nw,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L1);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w1d(u0&65535u,v0,x0,x1,c4)+w1d(u0>>16u,v0>>4u,x2,x3,c4));a1+=float(s1[g])*float(w1d(u1&65535u,v1,x0,x1,c4)+w1d(u1>>16u,v1>>4u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w1d(u2&65535u,v2,x0,x1,c4)+w1d(u2>>16u,v2>>4u,x2,x3,c4));a3+=float(s3[g])*float(w1d(u3&65535u,v3,x0,x1,c4)+w1d(u3>>16u,v3>>4u,x2,x3,c4));}" ++
    "a0=simd_sum(a0)*wt;a1=simd_sum(a1)*wt;a2=simd_sum(a2)*wt;a3=simd_sum(a3)*wt;threadgroup float sm[32];if(ln==0u){sm[sg]=a0;sm[8u+sg]=a1;sm[16u+sg]=a2;sm[24u+sg]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(tid<4u){float s=0.0f;for(uint k=0u;k<8u;++k)s+=sm[tid*8u+k];if(rb+tid<R)Y[(size_t)t*R+rb+tid]=static_cast<T_X>(s);}";

const K_DR2_PAR: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,t=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],ni=C>>4u,ns=C>>5u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint p=t*8u+sg,e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);float wt=float(SC[p]);" ++
    "size_t ew=(size_t)e*R*ni,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*ni,*w1=P0+ew+(size_t)r1*ni,*w2=P0+ew+(size_t)r2*ni,*w3=P0+ew+(size_t)r3*ni;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L2);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u;" ++
    "half4 x0=x4[k*4u],x1=x4[k*4u+1u],x2=x4[k*4u+2u],x3=x4[k*4u+3u];" ++
    "uint u0=w0[k],u1=w1[k],u2=w2[k],u3=w3[k],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w2d(u0,v0,x0,c4)+w2d(u0>>8u,v0>>4u,x1,c4)+w2d(u0>>16u,v0>>8u,x2,c4)+w2d(u0>>24u,v0>>12u,x3,c4));" ++
    "a1+=float(s1[g])*float(w2d(u1,v1,x0,c4)+w2d(u1>>8u,v1>>4u,x1,c4)+w2d(u1>>16u,v1>>8u,x2,c4)+w2d(u1>>24u,v1>>12u,x3,c4));" ++
    "a2+=float(s2[g])*float(w2d(u2,v2,x0,c4)+w2d(u2>>8u,v2>>4u,x1,c4)+w2d(u2>>16u,v2>>8u,x2,c4)+w2d(u2>>24u,v2>>12u,x3,c4));" ++
    "a3+=float(s3[g])*float(w2d(u3,v3,x0,c4)+w2d(u3>>8u,v3>>4u,x1,c4)+w2d(u3>>16u,v3>>8u,x2,c4)+w2d(u3>>24u,v3>>12u,x3,c4));}" ++
    "a0=simd_sum(a0)*wt;a1=simd_sum(a1)*wt;a2=simd_sum(a2)*wt;a3=simd_sum(a3)*wt;threadgroup float sm[32];if(ln==0u){sm[sg]=a0;sm[8u+sg]=a1;sm[16u+sg]=a2;sm[24u+sg]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(tid<4u){float s=0.0f;for(uint k=0u;k<8u;++k)s+=sm[tid*8u+k];if(rb+tid<R)Y[(size_t)t*R+rb+tid]=static_cast<T_X>(s);}";

// Expert grouping kernel for BM=4 tiles (N <= 256, E <= 256)
const K_GRP4: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,sg=tid>>5u,ln=tid&31u;" ++
    "uint N=IDX_shape[0],E=P[0];" ++
    "threadgroup uint idx_s[256];threadgroup uint sg_sums[8];" ++
    "for(uint p=tid;p<N;p+=256u)idx_s[p]=IDX[p];" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "uint cnt=0u;if(tid<E){for(uint p=0u;p<N;++p)cnt+=(idx_s[p]==tid)?1u:0u;}" ++
    "uint my_t=(cnt+3u)>>2u;" ++
    "uint sg_off=simd_prefix_exclusive_sum(my_t);uint sg_tot=simd_sum(my_t);" ++
    "if(ln==0u)sg_sums[sg]=sg_tot;" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "uint sg_base=0u,tot=0u;for(uint s=0u;s<8u;++s){if(s<sg)sg_base+=sg_sums[s];tot+=sg_sums[s];}" ++
    "if(tid<E&&cnt>0u){uint base=sg_base+sg_off;" ++
    "for(uint t=0u;t<my_t;++t){TEXP[base+t]=tid;TCNT[base+t]=min(4u,cnt-(t<<2u));}" ++
    "uint k=0u;for(uint p=0u;p<N;++p){if(idx_s[p]==tid){TPICK[(base+(k>>2u))*4u+(k&3u)]=p;++k;}}}" ++
    "for(uint t=tot+tid;t<N;t+=256u){TEXP[t]=0xFFFFFFFFu;TCNT[t]=0u;}";

// Expert-grouped BM=4 Fused Gate + Up + SwiGLU (Tiers 0, 1, 2; 2 rows/SG, named scalar regs, cnt==1 fast path)
const K_GU0_G4: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,tile=threadgroup_position_in_grid.y;" ++
    "uint e=TEXP[tile];if(e==0xFFFFFFFFu)return;" ++
    "uint cnt=TCNT[tile];uint R=I[0],C=I[1],mode=I[2],nw=C>>4u,ng=C>>7u;" ++
    "uint rb=threadgroup_position_in_grid.x*2u;if(rb>=R)return;" ++
    "uint r0=rb,r1=min(rb+1u,R-1u);size_t ew=(size_t)e*R*nw,es=(size_t)e*R*ng;" ++
    "const device uint* P0=sg?UP0:GP0;const device half* S=sg?US:GS;const device half* XB=sg?XU:XG;" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L0);" ++
    "uint tb=tile*4u;uint p0=TPICK[tb];threadgroup float sm[8];" ++
    "if(cnt==1u){const device half4* x4=reinterpret_cast<const device half4*>(XB+(size_t)p0*C);float a0=0.0f,a1=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u;half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi];a0+=float(s0[g])*float(w0d(u0&65535u,x0,x1,c4)+w0d(u0>>16u,x2,x3,c4));a1+=float(s1[g])*float(w0d(u1&65535u,x0,x1,c4)+w0d(u1>>16u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p0*R;Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));}return;}" ++
    "uint p1=TPICK[tb+1u],p2=cnt>2u?TPICK[tb+2u]:p0,p3=cnt>3u?TPICK[tb+3u]:p0;" ++
    "const device half4* xp0=reinterpret_cast<const device half4*>(XB+(size_t)p0*C);" ++
    "const device half4* xp1=reinterpret_cast<const device half4*>(XB+(size_t)p1*C);" ++
    "const device half4* xp2=reinterpret_cast<const device half4*>(XB+(size_t)p2*C);" ++
    "const device half4* xp3=reinterpret_cast<const device half4*>(XB+(size_t)p3*C);" ++
    "float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u;half sc0=s0[g],sc1=s1[g];uint u0=w0[wi],u1=w1[wi];" ++
    "half4 d00,d01,d02,d03,d10,d11,d12,d13;u0d(u0&65535u,sc0,c4,d00,d01);u0d(u0>>16u,sc0,c4,d02,d03);u0d(u1&65535u,sc1,c4,d10,d11);u0d(u1>>16u,sc1,c4,d12,d13);uint xb=wi*4u;" ++
    "half4 x0=xp0[xb],x1=xp0[xb+1u],x2=xp0[xb+2u],x3=xp0[xb+3u];a00+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a10+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "x0=xp1[xb];x1=xp1[xb+1u];x2=xp1[xb+2u];x3=xp1[xb+3u];a01+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a11+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "if(cnt>2u){x0=xp2[xb];x1=xp2[xb+1u];x2=xp2[xb+2u];x3=xp2[xb+3u];a02+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a12+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}" ++
    "if(cnt>3u){x0=xp3[xb];x1=xp3[xb+1u];x2=xp3[xb+2u];x3=xp3[xb+3u];a03+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a13+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}}" ++
    "a00=simd_sum(a00);a10=simd_sum(a10);a01=simd_sum(a01);a11=simd_sum(a11);if(cnt>2u){a02=simd_sum(a02);a12=simd_sum(a12);}if(cnt>3u){a03=simd_sum(a03);a13=simd_sum(a13);}" ++
    "if(sg==0u&&ln==0u){sm[0]=a00;sm[1]=a10;sm[2]=a01;sm[3]=a11;sm[4]=a02;sm[5]=a12;sm[6]=a03;sm[7]=a13;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t o0=(size_t)p0*R,o1=(size_t)p1*R;" ++
    "Y[o0+r0]=static_cast<T_X>(actf(sm[0],a00,mode,lim));if(rb+1u<R)Y[o0+r1]=static_cast<T_X>(actf(sm[1],a10,mode,lim));" ++
    "Y[o1+r0]=static_cast<T_X>(actf(sm[2],a01,mode,lim));if(rb+1u<R)Y[o1+r1]=static_cast<T_X>(actf(sm[3],a11,mode,lim));" ++
    "if(cnt>2u){size_t o2=(size_t)p2*R;Y[o2+r0]=static_cast<T_X>(actf(sm[4],a02,mode,lim));if(rb+1u<R)Y[o2+r1]=static_cast<T_X>(actf(sm[5],a12,mode,lim));}" ++
    "if(cnt>3u){size_t o3=(size_t)p3*R;Y[o3+r0]=static_cast<T_X>(actf(sm[6],a03,mode,lim));if(rb+1u<R)Y[o3+r1]=static_cast<T_X>(actf(sm[7],a13,mode,lim));}}";

const K_GU1_G4: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,tile=threadgroup_position_in_grid.y;" ++
    "uint e=TEXP[tile];if(e==0xFFFFFFFFu)return;" ++
    "uint cnt=TCNT[tile];uint R=I[0],C=I[1],mode=I[2],nw=C>>4u,ns=C>>6u,ng=C>>7u;" ++
    "uint rb=threadgroup_position_in_grid.x*2u;if(rb>=R)return;" ++
    "uint r0=rb,r1=min(rb+1u,R-1u);size_t ew=(size_t)e*R*nw,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* P0=sg?UP0:GP0,*P1=sg?UP1:GP1;const device half* S=sg?US:GS;const device half* XB=sg?XU:XG;" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L1);" ++
    "uint tb=tile*4u;uint p0=TPICK[tb];threadgroup float sm[8];" ++
    "if(cnt==1u){const device half4* x4=reinterpret_cast<const device half4*>(XB+(size_t)p0*C);float a0=0.0f,a1=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u;half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],v0=b0[si]>>sh,v1=b1[si]>>sh;a0+=float(s0[g])*float(w1d(u0&65535u,v0,x0,x1,c4)+w1d(u0>>16u,v0>>4u,x2,x3,c4));a1+=float(s1[g])*float(w1d(u1&65535u,v1,x0,x1,c4)+w1d(u1>>16u,v1>>4u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p0*R;Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));}return;}" ++
    "uint p1=TPICK[tb+1u],p2=cnt>2u?TPICK[tb+2u]:p0,p3=cnt>3u?TPICK[tb+3u]:p0;" ++
    "const device half4* xp0=reinterpret_cast<const device half4*>(XB+(size_t)p0*C);" ++
    "const device half4* xp1=reinterpret_cast<const device half4*>(XB+(size_t)p1*C);" ++
    "const device half4* xp2=reinterpret_cast<const device half4*>(XB+(size_t)p2*C);" ++
    "const device half4* xp3=reinterpret_cast<const device half4*>(XB+(size_t)p3*C);" ++
    "float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u;half sc0=s0[g],sc1=s1[g];uint u0=w0[wi],u1=w1[wi],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "half4 d00,d01,d02,d03,d10,d11,d12,d13;u1d(u0&65535u,v0,sc0,c4,d00,d01);u1d(u0>>16u,v0>>4u,sc0,c4,d02,d03);u1d(u1&65535u,v1,sc1,c4,d10,d11);u1d(u1>>16u,v1>>4u,sc1,c4,d12,d13);uint xb=wi*4u;" ++
    "half4 x0=xp0[xb],x1=xp0[xb+1u],x2=xp0[xb+2u],x3=xp0[xb+3u];a00+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a10+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "x0=xp1[xb];x1=xp1[xb+1u];x2=xp1[xb+2u];x3=xp1[xb+3u];a01+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a11+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "if(cnt>2u){x0=xp2[xb];x1=xp2[xb+1u];x2=xp2[xb+2u];x3=xp2[xb+3u];a02+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a12+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}" ++
    "if(cnt>3u){x0=xp3[xb];x1=xp3[xb+1u];x2=xp3[xb+2u];x3=xp3[xb+3u];a03+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a13+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}}" ++
    "a00=simd_sum(a00);a10=simd_sum(a10);a01=simd_sum(a01);a11=simd_sum(a11);if(cnt>2u){a02=simd_sum(a02);a12=simd_sum(a12);}if(cnt>3u){a03=simd_sum(a03);a13=simd_sum(a13);}" ++
    "if(sg==0u&&ln==0u){sm[0]=a00;sm[1]=a10;sm[2]=a01;sm[3]=a11;sm[4]=a02;sm[5]=a12;sm[6]=a03;sm[7]=a13;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t o0=(size_t)p0*R,o1=(size_t)p1*R;" ++
    "Y[o0+r0]=static_cast<T_X>(actf(sm[0],a00,mode,lim));if(rb+1u<R)Y[o0+r1]=static_cast<T_X>(actf(sm[1],a10,mode,lim));" ++
    "Y[o1+r0]=static_cast<T_X>(actf(sm[2],a01,mode,lim));if(rb+1u<R)Y[o1+r1]=static_cast<T_X>(actf(sm[3],a11,mode,lim));" ++
    "if(cnt>2u){size_t o2=(size_t)p2*R;Y[o2+r0]=static_cast<T_X>(actf(sm[4],a02,mode,lim));if(rb+1u<R)Y[o2+r1]=static_cast<T_X>(actf(sm[5],a12,mode,lim));}" ++
    "if(cnt>3u){size_t o3=(size_t)p3*R;Y[o3+r0]=static_cast<T_X>(actf(sm[6],a03,mode,lim));if(rb+1u<R)Y[o3+r1]=static_cast<T_X>(actf(sm[7],a13,mode,lim));}}";

const K_GU2_G4: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,tile=threadgroup_position_in_grid.y;" ++
    "uint e=TEXP[tile];if(e==0xFFFFFFFFu)return;" ++
    "uint cnt=TCNT[tile];uint R=I[0],C=I[1],mode=I[2],ni=C>>4u,ns=C>>5u,ng=C>>7u;" ++
    "uint rb=threadgroup_position_in_grid.x*2u;if(rb>=R)return;" ++
    "uint r0=rb,r1=min(rb+1u,R-1u);size_t ew=(size_t)e*R*ni,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* P0=sg?UP0:GP0,*P1=sg?UP1:GP1;const device half* S=sg?US:GS;const device half* XB=sg?XU:XG;" ++
    "const device uint* w0=P0+ew+(size_t)r0*ni,*w1=P0+ew+(size_t)r1*ni;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L2);" ++
    "uint tb=tile*4u;uint p0=TPICK[tb];threadgroup float sm[8];" ++
    "if(cnt==1u){const device half4* x4=reinterpret_cast<const device half4*>(XB+(size_t)p0*C);float a0=0.0f,a1=0.0f;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u;half4 x0=x4[k*4u],x1=x4[k*4u+1u],x2=x4[k*4u+2u],x3=x4[k*4u+3u];" ++
    "uint u0=w0[k],u1=w1[k],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "a0+=float(s0[g])*float(w2d(u0,v0,x0,c4)+w2d(u0>>8u,v0>>4u,x1,c4)+w2d(u0>>16u,v0>>8u,x2,c4)+w2d(u0>>24u,v0>>12u,x3,c4));" ++
    "a1+=float(s1[g])*float(w2d(u1,v1,x0,c4)+w2d(u1>>8u,v1>>4u,x1,c4)+w2d(u1>>16u,v1>>8u,x2,c4)+w2d(u1>>24u,v1>>12u,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p0*R;Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));}return;}" ++
    "uint p1=TPICK[tb+1u],p2=cnt>2u?TPICK[tb+2u]:p0,p3=cnt>3u?TPICK[tb+3u]:p0;" ++
    "const device half4* xp0=reinterpret_cast<const device half4*>(XB+(size_t)p0*C);" ++
    "const device half4* xp1=reinterpret_cast<const device half4*>(XB+(size_t)p1*C);" ++
    "const device half4* xp2=reinterpret_cast<const device half4*>(XB+(size_t)p2*C);" ++
    "const device half4* xp3=reinterpret_cast<const device half4*>(XB+(size_t)p3*C);" ++
    "float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u;half sc0=s0[g],sc1=s1[g];uint u0=w0[k],u1=w1[k],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "half4 d00=u2d(u0,v0,sc0,c4),d01=u2d(u0>>8u,v0>>4u,sc0,c4),d02=u2d(u0>>16u,v0>>8u,sc0,c4),d03=u2d(u0>>24u,v0>>12u,sc0,c4);" ++
    "half4 d10=u2d(u1,v1,sc1,c4),d11=u2d(u1>>8u,v1>>4u,sc1,c4),d12=u2d(u1>>16u,v1>>8u,sc1,c4),d13=u2d(u1>>24u,v1>>12u,sc1,c4);uint xb=k*4u;" ++
    "half4 x0=xp0[xb],x1=xp0[xb+1u],x2=xp0[xb+2u],x3=xp0[xb+3u];a00+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a10+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "x0=xp1[xb];x1=xp1[xb+1u];x2=xp1[xb+2u];x3=xp1[xb+3u];a01+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a11+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "if(cnt>2u){x0=xp2[xb];x1=xp2[xb+1u];x2=xp2[xb+2u];x3=xp2[xb+3u];a02+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a12+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}" ++
    "if(cnt>3u){x0=xp3[xb];x1=xp3[xb+1u];x2=xp3[xb+2u];x3=xp3[xb+3u];a03+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a13+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}}" ++
    "a00=simd_sum(a00);a10=simd_sum(a10);a01=simd_sum(a01);a11=simd_sum(a11);if(cnt>2u){a02=simd_sum(a02);a12=simd_sum(a12);}if(cnt>3u){a03=simd_sum(a03);a13=simd_sum(a13);}" ++
    "if(sg==0u&&ln==0u){sm[0]=a00;sm[1]=a10;sm[2]=a01;sm[3]=a11;sm[4]=a02;sm[5]=a12;sm[6]=a03;sm[7]=a13;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t o0=(size_t)p0*R,o1=(size_t)p1*R;" ++
    "Y[o0+r0]=static_cast<T_X>(actf(sm[0],a00,mode,lim));if(rb+1u<R)Y[o0+r1]=static_cast<T_X>(actf(sm[1],a10,mode,lim));" ++
    "Y[o1+r0]=static_cast<T_X>(actf(sm[2],a01,mode,lim));if(rb+1u<R)Y[o1+r1]=static_cast<T_X>(actf(sm[3],a11,mode,lim));" ++
    "if(cnt>2u){size_t o2=(size_t)p2*R;Y[o2+r0]=static_cast<T_X>(actf(sm[4],a02,mode,lim));if(rb+1u<R)Y[o2+r1]=static_cast<T_X>(actf(sm[5],a12,mode,lim));}" ++
    "if(cnt>3u){size_t o3=(size_t)p3*R;Y[o3+r0]=static_cast<T_X>(actf(sm[6],a03,mode,lim));if(rb+1u<R)Y[o3+r1]=static_cast<T_X>(actf(sm[7],a13,mode,lim));}}";

// Expert-grouped BM=4 Projection (Down or standalone MoE, Tiers 0, 1, 2)
const K_DN0_G4: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,tile=threadgroup_position_in_grid.y;" ++
    "uint e=TEXP[tile];if(e==0xFFFFFFFFu)return;" ++
    "uint cnt=TCNT[tile];uint R=I[0],C=I[1],nw=C>>4u,ng=C>>7u;" ++
    "uint rb=threadgroup_position_in_grid.x*4u+sg*2u;if(rb>=R)return;" ++
    "uint r0=rb,r1=min(rb+1u,R-1u);size_t ew=(size_t)e*R*nw,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L0);" ++
    "uint tb=tile*4u;uint p0=TPICK[tb];" ++
    "if(cnt==1u){const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p0*C);float a0=0.0f,a1=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u;half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi];a0+=float(s0[g])*float(w0d(u0&65535u,x0,x1,c4)+w0d(u0>>16u,x2,x3,c4));a1+=float(s1[g])*float(w0d(u1&65535u,x0,x1,c4)+w0d(u1>>16u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(ln==0u){size_t ob=(size_t)p0*R;Y[ob+r0]=static_cast<T_X>(a0);if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(a1);}return;}" ++
    "uint p1=TPICK[tb+1u],p2=cnt>2u?TPICK[tb+2u]:p0,p3=cnt>3u?TPICK[tb+3u]:p0;" ++
    "const device half4* xp0=reinterpret_cast<const device half4*>(X+(size_t)p0*C);" ++
    "const device half4* xp1=reinterpret_cast<const device half4*>(X+(size_t)p1*C);" ++
    "const device half4* xp2=reinterpret_cast<const device half4*>(X+(size_t)p2*C);" ++
    "const device half4* xp3=reinterpret_cast<const device half4*>(X+(size_t)p3*C);" ++
    "float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u;half sc0=s0[g],sc1=s1[g];uint u0=w0[wi],u1=w1[wi];" ++
    "half4 d00,d01,d02,d03,d10,d11,d12,d13;u0d(u0&65535u,sc0,c4,d00,d01);u0d(u0>>16u,sc0,c4,d02,d03);u0d(u1&65535u,sc1,c4,d10,d11);u0d(u1>>16u,sc1,c4,d12,d13);uint xb=wi*4u;" ++
    "half4 x0=xp0[xb],x1=xp0[xb+1u],x2=xp0[xb+2u],x3=xp0[xb+3u];a00+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a10+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "x0=xp1[xb];x1=xp1[xb+1u];x2=xp1[xb+2u];x3=xp1[xb+3u];a01+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a11+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "if(cnt>2u){x0=xp2[xb];x1=xp2[xb+1u];x2=xp2[xb+2u];x3=xp2[xb+3u];a02+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a12+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}" ++
    "if(cnt>3u){x0=xp3[xb];x1=xp3[xb+1u];x2=xp3[xb+2u];x3=xp3[xb+3u];a03+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a13+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}}" ++
    "a00=simd_sum(a00);a10=simd_sum(a10);a01=simd_sum(a01);a11=simd_sum(a11);if(cnt>2u){a02=simd_sum(a02);a12=simd_sum(a12);}if(cnt>3u){a03=simd_sum(a03);a13=simd_sum(a13);}" ++
    "if(ln==0u){size_t o0=(size_t)p0*R,o1=(size_t)p1*R;" ++
    "Y[o0+r0]=static_cast<T_X>(a00);if(rb+1u<R)Y[o0+r1]=static_cast<T_X>(a10);" ++
    "Y[o1+r0]=static_cast<T_X>(a01);if(rb+1u<R)Y[o1+r1]=static_cast<T_X>(a11);" ++
    "if(cnt>2u){size_t o2=(size_t)p2*R;Y[o2+r0]=static_cast<T_X>(a02);if(rb+1u<R)Y[o2+r1]=static_cast<T_X>(a12);}" ++
    "if(cnt>3u){size_t o3=(size_t)p3*R;Y[o3+r0]=static_cast<T_X>(a03);if(rb+1u<R)Y[o3+r1]=static_cast<T_X>(a13);}}";

const K_DN1_G4: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,tile=threadgroup_position_in_grid.y;" ++
    "uint e=TEXP[tile];if(e==0xFFFFFFFFu)return;" ++
    "uint cnt=TCNT[tile];uint R=I[0],C=I[1],nw=C>>4u,ns=C>>6u,ng=C>>7u;" ++
    "uint rb=threadgroup_position_in_grid.x*4u+sg*2u;if(rb>=R)return;" ++
    "uint r0=rb,r1=min(rb+1u,R-1u);size_t ew=(size_t)e*R*nw,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L1);" ++
    "uint tb=tile*4u;uint p0=TPICK[tb];" ++
    "if(cnt==1u){const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p0*C);float a0=0.0f,a1=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u;half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],v0=b0[si]>>sh,v1=b1[si]>>sh;a0+=float(s0[g])*float(w1d(u0&65535u,v0,x0,x1,c4)+w1d(u0>>16u,v0>>4u,x2,x3,c4));a1+=float(s1[g])*float(w1d(u1&65535u,v1,x0,x1,c4)+w1d(u1>>16u,v1>>4u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(ln==0u){size_t ob=(size_t)p0*R;Y[ob+r0]=static_cast<T_X>(a0);if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(a1);}return;}" ++
    "uint p1=TPICK[tb+1u],p2=cnt>2u?TPICK[tb+2u]:p0,p3=cnt>3u?TPICK[tb+3u]:p0;" ++
    "const device half4* xp0=reinterpret_cast<const device half4*>(X+(size_t)p0*C);" ++
    "const device half4* xp1=reinterpret_cast<const device half4*>(X+(size_t)p1*C);" ++
    "const device half4* xp2=reinterpret_cast<const device half4*>(X+(size_t)p2*C);" ++
    "const device half4* xp3=reinterpret_cast<const device half4*>(X+(size_t)p3*C);" ++
    "float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u;half sc0=s0[g],sc1=s1[g];uint u0=w0[wi],u1=w1[wi],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "half4 d00,d01,d02,d03,d10,d11,d12,d13;u1d(u0&65535u,v0,sc0,c4,d00,d01);u1d(u0>>16u,v0>>4u,sc0,c4,d02,d03);u1d(u1&65535u,v1,sc1,c4,d10,d11);u1d(u1>>16u,v1>>4u,sc1,c4,d12,d13);uint xb=wi*4u;" ++
    "half4 x0=xp0[xb],x1=xp0[xb+1u],x2=xp0[xb+2u],x3=xp0[xb+3u];a00+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a10+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "x0=xp1[xb];x1=xp1[xb+1u];x2=xp1[xb+2u];x3=xp1[xb+3u];a01+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a11+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "if(cnt>2u){x0=xp2[xb];x1=xp2[xb+1u];x2=xp2[xb+2u];x3=xp2[xb+3u];a02+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a12+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}" ++
    "if(cnt>3u){x0=xp3[xb];x1=xp3[xb+1u];x2=xp3[xb+2u];x3=xp3[xb+3u];a03+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a13+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}}" ++
    "a00=simd_sum(a00);a10=simd_sum(a10);a01=simd_sum(a01);a11=simd_sum(a11);if(cnt>2u){a02=simd_sum(a02);a12=simd_sum(a12);}if(cnt>3u){a03=simd_sum(a03);a13=simd_sum(a13);}" ++
    "if(ln==0u){size_t o0=(size_t)p0*R,o1=(size_t)p1*R;" ++
    "Y[o0+r0]=static_cast<T_X>(a00);if(rb+1u<R)Y[o0+r1]=static_cast<T_X>(a10);" ++
    "Y[o1+r0]=static_cast<T_X>(a01);if(rb+1u<R)Y[o1+r1]=static_cast<T_X>(a11);" ++
    "if(cnt>2u){size_t o2=(size_t)p2*R;Y[o2+r0]=static_cast<T_X>(a02);if(rb+1u<R)Y[o2+r1]=static_cast<T_X>(a12);}" ++
    "if(cnt>3u){size_t o3=(size_t)p3*R;Y[o3+r0]=static_cast<T_X>(a03);if(rb+1u<R)Y[o3+r1]=static_cast<T_X>(a13);}}";

const K_DN2_G4: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,tile=threadgroup_position_in_grid.y;" ++
    "uint e=TEXP[tile];if(e==0xFFFFFFFFu)return;" ++
    "uint cnt=TCNT[tile];uint R=I[0],C=I[1],ni=C>>4u,ns=C>>5u,ng=C>>7u;" ++
    "uint rb=threadgroup_position_in_grid.x*4u+sg*2u;if(rb>=R)return;" ++
    "uint r0=rb,r1=min(rb+1u,R-1u);size_t ew=(size_t)e*R*ni,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*ni,*w1=P0+ew+(size_t)r1*ni;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L2);" ++
    "uint tb=tile*4u;uint p0=TPICK[tb];" ++
    "if(cnt==1u){const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p0*C);float a0=0.0f,a1=0.0f;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u;half4 x0=x4[k*4u],x1=x4[k*4u+1u],x2=x4[k*4u+2u],x3=x4[k*4u+3u];" ++
    "uint u0=w0[k],u1=w1[k],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "a0+=float(s0[g])*float(w2d(u0,v0,x0,c4)+w2d(u0>>8u,v0>>4u,x1,c4)+w2d(u0>>16u,v0>>8u,x2,c4)+w2d(u0>>24u,v0>>12u,x3,c4));" ++
    "a1+=float(s1[g])*float(w2d(u1,v1,x0,c4)+w2d(u1>>8u,v1>>4u,x1,c4)+w2d(u1>>16u,v1>>8u,x2,c4)+w2d(u1>>24u,v1>>12u,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);if(ln==0u){size_t ob=(size_t)p0*R;Y[ob+r0]=static_cast<T_X>(a0);if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(a1);}return;}" ++
    "uint p1=TPICK[tb+1u],p2=cnt>2u?TPICK[tb+2u]:p0,p3=cnt>3u?TPICK[tb+3u]:p0;" ++
    "const device half4* xp0=reinterpret_cast<const device half4*>(X+(size_t)p0*C);" ++
    "const device half4* xp1=reinterpret_cast<const device half4*>(X+(size_t)p1*C);" ++
    "const device half4* xp2=reinterpret_cast<const device half4*>(X+(size_t)p2*C);" ++
    "const device half4* xp3=reinterpret_cast<const device half4*>(X+(size_t)p3*C);" ++
    "float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u;half sc0=s0[g],sc1=s1[g];uint u0=w0[k],u1=w1[k],v0=b0[si]>>sh,v1=b1[si]>>sh;" ++
    "half4 d00=u2d(u0,v0,sc0,c4),d01=u2d(u0>>8u,v0>>4u,sc0,c4),d02=u2d(u0>>16u,v0>>8u,sc0,c4),d03=u2d(u0>>24u,v0>>12u,sc0,c4);" ++
    "half4 d10=u2d(u1,v1,sc1,c4),d11=u2d(u1>>8u,v1>>4u,sc1,c4),d12=u2d(u1>>16u,v1>>8u,sc1,c4),d13=u2d(u1>>24u,v1>>12u,sc1,c4);uint xb=k*4u;" ++
    "half4 x0=xp0[xb],x1=xp0[xb+1u],x2=xp0[xb+2u],x3=xp0[xb+3u];a00+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a10+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "x0=xp1[xb];x1=xp1[xb+1u];x2=xp1[xb+2u];x3=xp1[xb+3u];a01+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a11+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));" ++
    "if(cnt>2u){x0=xp2[xb];x1=xp2[xb+1u];x2=xp2[xb+2u];x3=xp2[xb+3u];a02+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a12+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}" ++
    "if(cnt>3u){x0=xp3[xb];x1=xp3[xb+1u];x2=xp3[xb+2u];x3=xp3[xb+3u];a03+=float(dot(d00,x0)+dot(d01,x1)+dot(d02,x2)+dot(d03,x3));a13+=float(dot(d10,x0)+dot(d11,x1)+dot(d12,x2)+dot(d13,x3));}}" ++
    "a00=simd_sum(a00);a10=simd_sum(a10);a01=simd_sum(a01);a11=simd_sum(a11);if(cnt>2u){a02=simd_sum(a02);a12=simd_sum(a12);}if(cnt>3u){a03=simd_sum(a03);a13=simd_sum(a13);}" ++
    "if(ln==0u){size_t o0=(size_t)p0*R,o1=(size_t)p1*R;" ++
    "Y[o0+r0]=static_cast<T_X>(a00);if(rb+1u<R)Y[o0+r1]=static_cast<T_X>(a10);" ++
    "Y[o1+r0]=static_cast<T_X>(a01);if(rb+1u<R)Y[o1+r1]=static_cast<T_X>(a11);" ++
    "if(cnt>2u){size_t o2=(size_t)p2*R;Y[o2+r0]=static_cast<T_X>(a02);if(rb+1u<R)Y[o2+r1]=static_cast<T_X>(a12);}" ++
    "if(cnt>3u){size_t o3=(size_t)p3*R;Y[o3+r0]=static_cast<T_X>(a03);if(rb+1u<R)Y[o3+r1]=static_cast<T_X>(a13);}}";

const K_D0: [*:0]const u8 =
    "uint wi=thread_position_in_grid.x,r=thread_position_in_grid.y;uint R=I[0],C=I[1],nw=C>>4u,ng=C>>7u;if(wi>=nw||r>=R)return;" ++
    "uint g=wi>>3u,u=P0[(size_t)r*nw+wi];half sc=S[(size_t)r*ng+g];const device half4* c4=reinterpret_cast<const device half4*>(L0);" ++
    "device T_X* o=Y+(size_t)r*C+(wi<<4u);s0d(u&65535u,sc,c4,o);s0d(u>>16u,sc,c4,o+8u);";

const K_D1: [*:0]const u8 =
    "uint wi=thread_position_in_grid.x,r=thread_position_in_grid.y;uint R=I[0],C=I[1],nw=C>>4u,ns=C>>6u,ng=C>>7u;if(wi>=nw||r>=R)return;" ++
    "uint g=wi>>3u,u=P0[(size_t)r*nw+wi],v=P1[(size_t)r*ns+(wi>>2u)]>>((wi&3u)<<3u);half sc=S[(size_t)r*ng+g];const device half4* c4=reinterpret_cast<const device half4*>(L1);" ++
    "device T_X* o=Y+(size_t)r*C+(wi<<4u);s1d(u&65535u,v,sc,c4,o);s1d(u>>16u,v>>4u,sc,c4,o+8u);";

const K_D2: [*:0]const u8 =
    "uint wi=thread_position_in_grid.x,r=thread_position_in_grid.y;uint R=I[0],C=I[1],ni=C>>4u,ns=C>>5u,ng=C>>7u;if(wi>=ni||r>=R)return;" ++
    "uint g=wi>>3u,u=P0[(size_t)r*ni+wi],v=P1[(size_t)r*ns+(wi>>1u)]>>((wi&1u)<<4u);half sc=S[(size_t)r*ng+g];const device half4* c4=reinterpret_cast<const device half4*>(L2);" ++
    "device T_X* o=Y+(size_t)r*C+(wi<<4u);s2d(u,v,sc,c4,o);s2d(u>>8u,v>>4u,sc,c4,o+4u);s2d(u>>16u,v>>8u,sc,c4,o+8u);s2d(u>>24u,v>>12u,sc,c4,o+12u);";

const K_D5: [*:0]const u8 =
    "uint wi=thread_position_in_grid.x,r=thread_position_in_grid.y;uint R=I[0],C=I[1],n0=I[3],n1=I[4],p1w=I[6],nw=C>>4u,ng=C>>7u;if(wi>=nw||r>=R)return;" ++
    "uint g=wi>>3u,u=P0[(size_t)r*nw+wi];half sc=S[(size_t)r*ng+g];device T_X* o=Y+(size_t)r*C+(wi<<4u);" ++
    "if(g<n0){const device half4* c4=reinterpret_cast<const device half4*>(L0);s0d(u&65535u,sc,c4,o);s0d(u>>16u,sc,c4,o+8u);}" ++
    "else if(g<n0+n1){uint j=wi-(n0<<3u),v=P1[(size_t)r*p1w+(j>>2u)]>>((j&3u)<<3u);const device half4* c4=reinterpret_cast<const device half4*>(L1);s1d(u&65535u,v,sc,c4,o);s1d(u>>16u,v>>4u,sc,c4,o+8u);}" ++
    "else{uint k=wi-((n0+n1)<<3u),v=P1[(size_t)r*p1w+(n1<<1u)+(k>>1u)]>>((k&1u)<<4u);const device half4* c4=reinterpret_cast<const device half4*>(L2);s2d(u,v,sc,c4,o);s2d(u>>8u,v>>4u,sc,c4,o+4u);s2d(u>>16u,v>>8u,sc,c4,o+8u);s2d(u>>24u,v>>12u,sc,c4,o+12u);}";

const K_ACT: [*:0]const u8 =
    "size_t i=(size_t)thread_position_in_grid.y*(size_t)I[0]+(size_t)thread_position_in_grid.x;" ++
    "if(thread_position_in_grid.x>=I[0])return;" ++
    "float g=float(G[i]),u=float(U[i]);uint mode=I[1];float lim=L[0];" ++
    "Y[i]=static_cast<T_X>(actf(g,u,mode,lim));";

const K_RED: [*:0]const u8 =
    "uint c=thread_position_in_grid.x,t=thread_position_in_grid.y,R=I[0],K=I[1];if(c>=R)return;" ++
    "size_t sb=(size_t)t*K,db=(size_t)t*K*R+c;float acc=0.0f;" ++
    "for(uint k=0u;k<K;++k){acc+=float(D[db+(size_t)k*R])*float(SC[sb+k]);}" ++
    "Y[(size_t)t*R+c]=static_cast<T_X>(acc);";

const K_RED_INV: [*:0]const u8 =
    "uint c=thread_position_in_grid.x,t=thread_position_in_grid.y,R=I[0],K=I[1];if(c>=R)return;" ++
    "size_t sb=(size_t)t*K;float acc=0.0f;" ++
    "for(uint k=0u;k<K;++k){uint sr=uint(INV[sb+k]);acc+=float(D[(size_t)sr*R+c])*float(SC[sb+k]);}" ++
    "Y[(size_t)t*R+c]=static_cast<T_X>(acc);";

const K_MVER: [*:0]const u8 =
    "if(thread_position_in_grid.x==0u){Y[0]=uint(__METAL_VERSION__)+(P[0]&0u);}";

const K_TILES: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x;uint E=P[0],NP=P[1],BM=P[2];" ++
    "threadgroup atomic_uint cnt[1024];threadgroup uint off[1024];threadgroup uint ntile[1024];threadgroup uint toff[1024];" ++
    "for(uint e=tid;e<E;e+=256u)atomic_store_explicit(&cnt[e],0u,memory_order_relaxed);" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "for(uint i=tid;i<NP;i+=256u){uint e=uint(IDX_S[i]);atomic_fetch_add_explicit(&cnt[e],1u,memory_order_relaxed);}" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(tid==0u){uint rsum=0u,tsum=0u;for(uint e=0u;e<E;++e){uint c=atomic_load_explicit(&cnt[e],memory_order_relaxed);" ++
    "off[e]=rsum;uint nt=(c+BM-1u)/BM;ntile[e]=nt;toff[e]=tsum;rsum+=c;tsum+=nt;}TCNT[0]=tsum;}" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "for(uint e=tid;e<E;e+=256u){uint c=atomic_load_explicit(&cnt[e],memory_order_relaxed),br=off[e],bt=toff[e],nt=ntile[e];" ++
    "for(uint k=0u;k<nt;++k){uint rs=br+k*BM,rem=min(BM,c-k*BM),ti=(bt+k)*4u;" ++
    "TILES[ti]=e;TILES[ti+1u]=rs;TILES[ti+2u]=rem;TILES[ti+3u]=0u;}}";

const K_NAX_T0: [*:0]const u8 =
    "#if __METAL_VERSION__ >= 400\n" ++
    "constexpr int BM=32,BN=64,AK=64,NSG=2,CAP=32;" ++
    "uint tid=thread_position_in_threadgroup.x,tile_id=threadgroup_position_in_grid.y;if(tile_id>=TCNT[0])return;" ++
    "uint n0=threadgroup_position_in_grid.x*64u,N=I[0],K=I[1];if(n0>=N)return;int n_live=min(64,int(N-n0));" ++
    "uint ex=TILES[tile_id*4u],row_start=TILES[tile_id*4u+1u];int tile_rows=int(TILES[tile_id*4u+2u]);if(I_shape[0]>=4){ex=ex*I[2]+I[3];}" ++
    "uint ng=K>>7u,nw_row=K>>4u;" ++
    "threadgroup T_X wbuf[64*64] __attribute__((aligned(16)));" ++
    "constexpr auto desc_m=matmul2d_descriptor(BM,BN,AK,false,true,false,matmul2d_descriptor::mode::multiply);" ++
    "constexpr auto desc_a=matmul2d_descriptor(BM,BN,AK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);" ++
    "matmul2d<desc_m,execution_simdgroups<NSG>> op_m;matmul2d<desc_a,execution_simdgroups<NSG>> op_a;" ++
    "using w_tensor=tensor<threadgroup T_X,extents<int,AK,BN>,tensor_inline>;" ++
    "w_tensor sW(wbuf,extents<int,AK,BN>(),array<int,2>({1,AK}));" ++
    "tensor<device T_X,dextents<int32_t,2>,tensor_inline> tX((device T_X*)X+size_t(row_start)*size_t(K),dextents<int32_t,2>(int(K),tile_rows),array<int32_t,2>({1,int(K)}));" ++
    "auto cT=op_m.template get_destination_cooperative_tensor<decltype(tX.template slice<AK,BM>(0,0)),w_tensor,float>();" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L0);" ++
    "const size_t ep0=(size_t)ex*N*nw_row,es=(size_t)ex*N*ng;" ++
    "uint rl0=tid>>2u,wl=tid&3u;" ++
    "uint ra0=n0+min(rl0,uint(n_live-1)),ra1=n0+min(rl0+16u,uint(n_live-1)),ra2=n0+min(rl0+32u,uint(n_live-1)),ra3=n0+min(rl0+48u,uint(n_live-1));" ++
    "bool ok0=(int(rl0)<n_live),ok1=(int(rl0+16u)<n_live),ok2=(int(rl0+32u)<n_live),ok3=(int(rl0+48u)<n_live);" ++
    "for(uint g=0u;g<ng;++g){" ++
    "half sc0=ok0?S[es+(size_t)ra0*ng+g]:half(0.0h),sc1=ok1?S[es+(size_t)ra1*ng+g]:half(0.0h);" ++
    "half sc2=ok2?S[es+(size_t)ra2*ng+g]:half(0.0h),sc3=ok3?S[es+(size_t)ra3*ng+g]:half(0.0h);" ++
    "for(uint h=0u;h<2u;++h){uint sl=g*2u+h,wi=sl*4u+wl;" ++
    "{uint u=P0[ep0+(size_t)ra0*nw_row+wi];threadgroup T_X* dst=wbuf+rl0*64u+wl*16u;n0d(u&65535u,sc0,c4,dst);n0d(u>>16u,sc0,c4,dst+8u);}" ++
    "{uint u=P0[ep0+(size_t)ra1*nw_row+wi];threadgroup T_X* dst=wbuf+(rl0+16u)*64u+wl*16u;n0d(u&65535u,sc1,c4,dst);n0d(u>>16u,sc1,c4,dst+8u);}" ++
    "{uint u=P0[ep0+(size_t)ra2*nw_row+wi];threadgroup T_X* dst=wbuf+(rl0+32u)*64u+wl*16u;n0d(u&65535u,sc2,c4,dst);n0d(u>>16u,sc2,c4,dst+8u);}" ++
    "{uint u=P0[ep0+(size_t)ra3*nw_row+wi];threadgroup T_X* dst=wbuf+(rl0+48u)*64u+wl*16u;n0d(u&65535u,sc3,c4,dst);n0d(u>>16u,sc3,c4,dst+8u);}" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "auto sA=tX.template slice<AK,BM>(int(sl*64u),0);if(sl==0u){op_m.run(sA,sW,cT);}else{op_a.run(sA,sW,cT);}" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);}}\n" ++
    "_Pragma(\"clang loop unroll(full)\") for(short i=0;i<CAP;++i){if(cT.is_valid_element(i)){const auto ids=cT.get_multidimensional_index(i);int m=int(ids[1]),n=int(ids[0]);if(m<tile_rows&&n<n_live){Y[(size_t)(row_start+uint(m))*N+(n0+uint(n))]=static_cast<T_X>(cT[i]);}}}\n" ++
    "#endif\n";

const K_NAX_T1: [*:0]const u8 =
    "#if __METAL_VERSION__ >= 400\n" ++
    "constexpr int BM=32,BN=64,AK=64,NSG=2,CAP=32;" ++
    "uint tid=thread_position_in_threadgroup.x,tile_id=threadgroup_position_in_grid.y;if(tile_id>=TCNT[0])return;" ++
    "uint n0=threadgroup_position_in_grid.x*64u,N=I[0],K=I[1];if(n0>=N)return;int n_live=min(64,int(N-n0));" ++
    "uint ex=TILES[tile_id*4u],row_start=TILES[tile_id*4u+1u];int tile_rows=int(TILES[tile_id*4u+2u]);if(I_shape[0]>=4){ex=ex*I[2]+I[3];}" ++
    "uint ng=K>>7u,nw_row=K>>4u,ns_row=K>>6u;" ++
    "threadgroup T_X wbuf[64*64] __attribute__((aligned(16)));" ++
    "constexpr auto desc_m=matmul2d_descriptor(BM,BN,AK,false,true,false,matmul2d_descriptor::mode::multiply);" ++
    "constexpr auto desc_a=matmul2d_descriptor(BM,BN,AK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);" ++
    "matmul2d<desc_m,execution_simdgroups<NSG>> op_m;matmul2d<desc_a,execution_simdgroups<NSG>> op_a;" ++
    "using w_tensor=tensor<threadgroup T_X,extents<int,AK,BN>,tensor_inline>;" ++
    "w_tensor sW(wbuf,extents<int,AK,BN>(),array<int,2>({1,AK}));" ++
    "tensor<device T_X,dextents<int32_t,2>,tensor_inline> tX((device T_X*)X+size_t(row_start)*size_t(K),dextents<int32_t,2>(int(K),tile_rows),array<int32_t,2>({1,int(K)}));" ++
    "auto cT=op_m.template get_destination_cooperative_tensor<decltype(tX.template slice<AK,BM>(0,0)),w_tensor,float>();" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L1);" ++
    "const size_t ep0=(size_t)ex*N*nw_row,ep1=(size_t)ex*N*ns_row,es=(size_t)ex*N*ng;" ++
    "uint rl0=tid>>2u,wl=tid&3u;" ++
    "uint ra0=n0+min(rl0,uint(n_live-1)),ra1=n0+min(rl0+16u,uint(n_live-1)),ra2=n0+min(rl0+32u,uint(n_live-1)),ra3=n0+min(rl0+48u,uint(n_live-1));" ++
    "bool ok0=(int(rl0)<n_live),ok1=(int(rl0+16u)<n_live),ok2=(int(rl0+32u)<n_live),ok3=(int(rl0+48u)<n_live);" ++
    "for(uint g=0u;g<ng;++g){" ++
    "half sc0=ok0?S[es+(size_t)ra0*ng+g]:half(0.0h),sc1=ok1?S[es+(size_t)ra1*ng+g]:half(0.0h);" ++
    "half sc2=ok2?S[es+(size_t)ra2*ng+g]:half(0.0h),sc3=ok3?S[es+(size_t)ra3*ng+g]:half(0.0h);" ++
    "for(uint h=0u;h<2u;++h){uint sl=g*2u+h,wi=sl*4u+wl,si=sl,sh=wl<<3u;" ++
    "{uint u=P0[ep0+(size_t)ra0*nw_row+wi],v=P1[ep1+(size_t)ra0*ns_row+si]>>sh;threadgroup T_X* dst=wbuf+rl0*64u+wl*16u;n1d(u&65535u,v,sc0,c4,dst);n1d(u>>16u,v>>4u,sc0,c4,dst+8u);}" ++
    "{uint u=P0[ep0+(size_t)ra1*nw_row+wi],v=P1[ep1+(size_t)ra1*ns_row+si]>>sh;threadgroup T_X* dst=wbuf+(rl0+16u)*64u+wl*16u;n1d(u&65535u,v,sc1,c4,dst);n1d(u>>16u,v>>4u,sc1,c4,dst+8u);}" ++
    "{uint u=P0[ep0+(size_t)ra2*nw_row+wi],v=P1[ep1+(size_t)ra2*ns_row+si]>>sh;threadgroup T_X* dst=wbuf+(rl0+32u)*64u+wl*16u;n1d(u&65535u,v,sc2,c4,dst);n1d(u>>16u,v>>4u,sc2,c4,dst+8u);}" ++
    "{uint u=P0[ep0+(size_t)ra3*nw_row+wi],v=P1[ep1+(size_t)ra3*ns_row+si]>>sh;threadgroup T_X* dst=wbuf+(rl0+48u)*64u+wl*16u;n1d(u&65535u,v,sc3,c4,dst);n1d(u>>16u,v>>4u,sc3,c4,dst+8u);}" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "auto sA=tX.template slice<AK,BM>(int(sl*64u),0);if(sl==0u){op_m.run(sA,sW,cT);}else{op_a.run(sA,sW,cT);}" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);}}\n" ++
    "_Pragma(\"clang loop unroll(full)\") for(short i=0;i<CAP;++i){if(cT.is_valid_element(i)){const auto ids=cT.get_multidimensional_index(i);int m=int(ids[1]),n=int(ids[0]);if(m<tile_rows&&n<n_live){Y[(size_t)(row_start+uint(m))*N+(n0+uint(n))]=static_cast<T_X>(cT[i]);}}}\n" ++
    "#endif\n";

const K_NAX_T2: [*:0]const u8 =
    "#if __METAL_VERSION__ >= 400\n" ++
    "constexpr int BM=32,BN=64,AK=64,NSG=2,CAP=32;" ++
    "uint tid=thread_position_in_threadgroup.x,tile_id=threadgroup_position_in_grid.y;if(tile_id>=TCNT[0])return;" ++
    "uint n0=threadgroup_position_in_grid.x*64u,N=I[0],K=I[1];if(n0>=N)return;int n_live=min(64,int(N-n0));" ++
    "uint ex=TILES[tile_id*4u],row_start=TILES[tile_id*4u+1u];int tile_rows=int(TILES[tile_id*4u+2u]);if(I_shape[0]>=4){ex=ex*I[2]+I[3];}" ++
    "uint ng=K>>7u,nw_row=K>>4u,ns_row=K>>5u;" ++
    "threadgroup T_X wbuf[64*64] __attribute__((aligned(16)));" ++
    "constexpr auto desc_m=matmul2d_descriptor(BM,BN,AK,false,true,false,matmul2d_descriptor::mode::multiply);" ++
    "constexpr auto desc_a=matmul2d_descriptor(BM,BN,AK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);" ++
    "matmul2d<desc_m,execution_simdgroups<NSG>> op_m;matmul2d<desc_a,execution_simdgroups<NSG>> op_a;" ++
    "using w_tensor=tensor<threadgroup T_X,extents<int,AK,BN>,tensor_inline>;" ++
    "w_tensor sW(wbuf,extents<int,AK,BN>(),array<int,2>({1,AK}));" ++
    "tensor<device T_X,dextents<int32_t,2>,tensor_inline> tX((device T_X*)X+size_t(row_start)*size_t(K),dextents<int32_t,2>(int(K),tile_rows),array<int32_t,2>({1,int(K)}));" ++
    "auto cT=op_m.template get_destination_cooperative_tensor<decltype(tX.template slice<AK,BM>(0,0)),w_tensor,float>();" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L2);" ++
    "const size_t ep0=(size_t)ex*N*nw_row,ep1=(size_t)ex*N*ns_row,es=(size_t)ex*N*ng;" ++
    "uint rl0=tid>>2u,wl=tid&3u;" ++
    "uint ra0=n0+min(rl0,uint(n_live-1)),ra1=n0+min(rl0+16u,uint(n_live-1)),ra2=n0+min(rl0+32u,uint(n_live-1)),ra3=n0+min(rl0+48u,uint(n_live-1));" ++
    "bool ok0=(int(rl0)<n_live),ok1=(int(rl0+16u)<n_live),ok2=(int(rl0+32u)<n_live),ok3=(int(rl0+48u)<n_live);" ++
    "for(uint g=0u;g<ng;++g){" ++
    "half sc0=ok0?S[es+(size_t)ra0*ng+g]:half(0.0h),sc1=ok1?S[es+(size_t)ra1*ng+g]:half(0.0h);" ++
    "half sc2=ok2?S[es+(size_t)ra2*ng+g]:half(0.0h),sc3=ok3?S[es+(size_t)ra3*ng+g]:half(0.0h);" ++
    "for(uint h=0u;h<2u;++h){uint sl=g*2u+h,wi=sl*4u+wl,si=wi>>1u,sh=(wi&1u)<<4u;" ++
    "{uint u=P0[ep0+(size_t)ra0*nw_row+wi],v=P1[ep1+(size_t)ra0*ns_row+si]>>sh;threadgroup T_X* dst=wbuf+rl0*64u+wl*16u;n2d(u,v,sc0,c4,dst);n2d(u>>8u,v>>4u,sc0,c4,dst+4u);n2d(u>>16u,v>>8u,sc0,c4,dst+8u);n2d(u>>24u,v>>12u,sc0,c4,dst+12u);}" ++
    "{uint u=P0[ep0+(size_t)ra1*nw_row+wi],v=P1[ep1+(size_t)ra1*ns_row+si]>>sh;threadgroup T_X* dst=wbuf+(rl0+16u)*64u+wl*16u;n2d(u,v,sc1,c4,dst);n2d(u>>8u,v>>4u,sc1,c4,dst+4u);n2d(u>>16u,v>>8u,sc1,c4,dst+8u);n2d(u>>24u,v>>12u,sc1,c4,dst+12u);}" ++
    "{uint u=P0[ep0+(size_t)ra2*nw_row+wi],v=P1[ep1+(size_t)ra2*ns_row+si]>>sh;threadgroup T_X* dst=wbuf+(rl0+32u)*64u+wl*16u;n2d(u,v,sc2,c4,dst);n2d(u>>8u,v>>4u,sc2,c4,dst+4u);n2d(u>>16u,v>>8u,sc2,c4,dst+8u);n2d(u>>24u,v>>12u,sc2,c4,dst+12u);}" ++
    "{uint u=P0[ep0+(size_t)ra3*nw_row+wi],v=P1[ep1+(size_t)ra3*ns_row+si]>>sh;threadgroup T_X* dst=wbuf+(rl0+48u)*64u+wl*16u;n2d(u,v,sc3,c4,dst);n2d(u>>8u,v>>4u,sc3,c4,dst+4u);n2d(u>>16u,v>>8u,sc3,c4,dst+8u);n2d(u>>24u,v>>12u,sc3,c4,dst+12u);}" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "auto sA=tX.template slice<AK,BM>(int(sl*64u),0);if(sl==0u){op_m.run(sA,sW,cT);}else{op_a.run(sA,sW,cT);}" ++
    "threadgroup_barrier(mem_flags::mem_threadgroup);}}\n" ++
    "_Pragma(\"clang loop unroll(full)\") for(short i=0;i<CAP;++i){if(cT.is_valid_element(i)){const auto ids=cT.get_multidimensional_index(i);int m=int(ids[1]),n=int(ids[0]);if(m<tile_rows&&n<n_live){Y[(size_t)(row_start+uint(m))*N+(n0+uint(n))]=static_cast<T_X>(cT[i]);}}}\n" ++
    "#endif\n";

// Packed-GU parallel rotation (single GU_CS [2*S,C], GU_R [2*S,nb,S_st,64]; gate=2*e, up=2*e+1)
const K_ER0_PGU: [*:0]const u8 =
    "uint t=thread_position_in_threadgroup.x,ln=t&31u,b=threadgroup_position_in_grid.x,py=threadgroup_position_in_grid.y;" ++
    "uint NP=threadgroups_per_grid.y>>1u;bool is_u=(py>=NP);uint p=is_u?(py-NP):py;" ++
    "uint C=P[0],S=P[1],F=P[2],K=P[3],RE=P[4],xk=P[5];uint e=(uint(IDX[p])<<1u)+(is_u?1u:0u),m=xk?p:(p/K),nb=C>>7u,eb=RE>1u?e:0u;" ++
    "device half* Y=is_u?YU:YG;" ++
    "threadgroup float q[128];uint o=b*128u;size_t xb=(size_t)m*C+o,csb=(size_t)e*C+o,yb=(size_t)p*C+o;" ++
    "float v0=float(X[xb+t*2u])*float(CS[csb+t*2u]),v1=float(X[xb+t*2u+1u])*float(CS[csb+t*2u+1u]);" ++
    "if(F){float a=v0;v0=a+v1;v1=a-v1;" ++
    "for(uint k=0u;k<5u;++k){ushort msk=ushort(1u<<k);float p0=simd_shuffle_xor(v0,msk),p1=simd_shuffle_xor(v1,msk);bool hi=(ln&msk)!=0u;v0=hi?(p0-v0):(v0+p0);v1=hi?(p1-v1):(v1+p1);}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "float a6=q[t],b6=q[t+64u];" ++
    "if(S==0u){Y[yb+t]=half((a6+b6)*0.0883883476f);Y[yb+t+64u]=half((a6-b6)*0.0883883476f);return;}" ++
    "q[t]=(a6+b6)*0.0883883476f;q[t+64u]=(a6-b6)*0.0883883476f;threadgroup_barrier(mem_flags::mem_threadgroup);v0=q[t*2u];v1=q[t*2u+1u];" ++
    "}else if(S==0u){Y[yb+t*2u]=half(v0);Y[yb+t*2u+1u]=half(v1);return;}" ++
    "size_t rbase=(((size_t)eb*nb+b)*S)*64u;" ++
    "if(S==14u){gv14(R,rbase,t,ln,v0,v1,q);Y[yb+t*2u]=half(v0);Y[yb+t*2u+1u]=half(v1);return;}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "for(uint st=0u;st<S;++st){uint sw=st/7u,k=st%7u,si=(sw&1u)?(6u-k):k,d=1u<<si,g=t/d,r=t&(d-1u),i=g*(d<<1u)+r,j=i+d;" ++
    "float ag=float(R[rbase+st*64u+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=q[i],v=q[j];q[i]=ca*u+sa*v;q[j]=-sa*u+ca*v;threadgroup_barrier(mem_flags::mem_threadgroup);}" ++
    "Y[yb+t*2u]=half(q[t*2u]);Y[yb+t*2u+1u]=half(q[t*2u+1u]);";

// Packed-GU 2-SG fused Gate + Up + SwiGLU (single P0/P1/S [2*S,R,...]; sg=0 gate 2*e, sg=1 up 2*e+1)
const K_GU0_PGU: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],mode=I[2],nw=C>>4u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint e=(uint(IDX[p])<<1u)+sg,r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);size_t ew=(size_t)e*R*nw,es=(size_t)e*R*ng;" ++
    "const device half4* x4=reinterpret_cast<const device half4*>((sg?XU:XG)+(size_t)p*C);" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L0);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi];" ++
    "a0+=float(s0[g])*float(w0d(u0&65535u,x0,x1,c4)+w0d(u0>>16u,x2,x3,c4));a1+=float(s1[g])*float(w0d(u1&65535u,x0,x1,c4)+w0d(u1>>16u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w0d(u2&65535u,x0,x1,c4)+w0d(u2>>16u,x2,x3,c4));a3+=float(s3[g])*float(w0d(u3&65535u,x0,x1,c4)+w0d(u3>>16u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);a2=simd_sum(a2);a3=simd_sum(a3);threadgroup float sm[4];if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;sm[2]=a2;sm[3]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p*R;" ++
    "Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));if(rb+2u<R)Y[ob+r2]=static_cast<T_X>(actf(sm[2],a2,mode,lim));if(rb+3u<R)Y[ob+r3]=static_cast<T_X>(actf(sm[3],a3,mode,lim));}";

const K_GU1_PGU: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],mode=I[2],nw=C>>4u,ns=C>>6u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint e=(uint(IDX[p])<<1u)+sg,r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);size_t ew=(size_t)e*R*nw,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device half4* x4=reinterpret_cast<const device half4*>((sg?XU:XG)+(size_t)p*C);" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L1);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w1d(u0&65535u,v0,x0,x1,c4)+w1d(u0>>16u,v0>>4u,x2,x3,c4));a1+=float(s1[g])*float(w1d(u1&65535u,v1,x0,x1,c4)+w1d(u1>>16u,v1>>4u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w1d(u2&65535u,v2,x0,x1,c4)+w1d(u2>>16u,v2>>4u,x2,x3,c4));a3+=float(s3[g])*float(w1d(u3&65535u,v3,x0,x1,c4)+w1d(u3>>16u,v3>>4u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);a2=simd_sum(a2);a3=simd_sum(a3);threadgroup float sm[4];if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;sm[2]=a2;sm[3]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p*R;" ++
    "Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));if(rb+2u<R)Y[ob+r2]=static_cast<T_X>(actf(sm[2],a2,mode,lim));if(rb+3u<R)Y[ob+r3]=static_cast<T_X>(actf(sm[3],a3,mode,lim));}";

const K_GU2_PGU: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],mode=I[2],ni=C>>4u,ns=C>>5u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint e=(uint(IDX[p])<<1u)+sg,r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);size_t ew=(size_t)e*R*ni,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device half4* x4=reinterpret_cast<const device half4*>((sg?XU:XG)+(size_t)p*C);" ++
    "const device uint* w0=P0+ew+(size_t)r0*ni,*w1=P0+ew+(size_t)r1*ni,*w2=P0+ew+(size_t)r2*ni,*w3=P0+ew+(size_t)r3*ni;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L2);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u;" ++
    "half4 x0=x4[k*4u],x1=x4[k*4u+1u],x2=x4[k*4u+2u],x3=x4[k*4u+3u];" ++
    "uint u0=w0[k],u1=w1[k],u2=w2[k],u3=w3[k],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w2d(u0,v0,x0,c4)+w2d(u0>>8u,v0>>4u,x1,c4)+w2d(u0>>16u,v0>>8u,x2,c4)+w2d(u0>>24u,v0>>12u,x3,c4));" ++
    "a1+=float(s1[g])*float(w2d(u1,v1,x0,c4)+w2d(u1>>8u,v1>>4u,x1,c4)+w2d(u1>>16u,v1>>8u,x2,c4)+w2d(u1>>24u,v1>>12u,x3,c4));" ++
    "a2+=float(s2[g])*float(w2d(u2,v2,x0,c4)+w2d(u2>>8u,v2>>4u,x1,c4)+w2d(u2>>16u,v2>>8u,x2,c4)+w2d(u2>>24u,v2>>12u,x3,c4));" ++
    "a3+=float(s3[g])*float(w2d(u3,v3,x0,c4)+w2d(u3>>8u,v3>>4u,x1,c4)+w2d(u3>>16u,v3>>8u,x2,c4)+w2d(u3>>24u,v3>>12u,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);a2=simd_sum(a2);a3=simd_sum(a3);threadgroup float sm[4];if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;sm[2]=a2;sm[3]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p*R;" ++
    "Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));if(rb+2u<R)Y[ob+r2]=static_cast<T_X>(actf(sm[2],a2,mode,lim));if(rb+3u<R)Y[ob+r3]=static_cast<T_X>(actf(sm[3],a3,mode,lim));}";

// Parallel 6-SG Fused Down + Top-K=6 Weighted Reduction -> float32 (4 rows/TG, tg=192)
const K_DR0_PAR6: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,t=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],nw=C>>4u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint p=t*6u+sg,e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);float wt=float(SC[p]);" ++
    "size_t ew=(size_t)e*R*nw,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L0);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi];" ++
    "a0+=float(s0[g])*float(w0d(u0&65535u,x0,x1,c4)+w0d(u0>>16u,x2,x3,c4));a1+=float(s1[g])*float(w0d(u1&65535u,x0,x1,c4)+w0d(u1>>16u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w0d(u2&65535u,x0,x1,c4)+w0d(u2>>16u,x2,x3,c4));a3+=float(s3[g])*float(w0d(u3&65535u,x0,x1,c4)+w0d(u3>>16u,x2,x3,c4));}" ++
    "a0=simd_sum(a0)*wt;a1=simd_sum(a1)*wt;a2=simd_sum(a2)*wt;a3=simd_sum(a3)*wt;threadgroup float sm[24];if(ln==0u){sm[sg]=a0;sm[6u+sg]=a1;sm[12u+sg]=a2;sm[18u+sg]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(tid<4u){float s=0.0f;for(uint k=0u;k<6u;++k)s+=sm[tid*6u+k];if(rb+tid<R)Y[(size_t)t*R+rb+tid]=s;}";

const K_DR1_PAR6: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,t=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],nw=C>>4u,ns=C>>6u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint p=t*6u+sg,e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);float wt=float(SC[p]);" ++
    "size_t ew=(size_t)e*R*nw,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L1);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w1d(u0&65535u,v0,x0,x1,c4)+w1d(u0>>16u,v0>>4u,x2,x3,c4));a1+=float(s1[g])*float(w1d(u1&65535u,v1,x0,x1,c4)+w1d(u1>>16u,v1>>4u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w1d(u2&65535u,v2,x0,x1,c4)+w1d(u2>>16u,v2>>4u,x2,x3,c4));a3+=float(s3[g])*float(w1d(u3&65535u,v3,x0,x1,c4)+w1d(u3>>16u,v3>>4u,x2,x3,c4));}" ++
    "a0=simd_sum(a0)*wt;a1=simd_sum(a1)*wt;a2=simd_sum(a2)*wt;a3=simd_sum(a3)*wt;threadgroup float sm[24];if(ln==0u){sm[sg]=a0;sm[6u+sg]=a1;sm[12u+sg]=a2;sm[18u+sg]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(tid<4u){float s=0.0f;for(uint k=0u;k<6u;++k)s+=sm[tid*6u+k];if(rb+tid<R)Y[(size_t)t*R+rb+tid]=s;}";

const K_DR2_PAR6: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,t=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],ni=C>>4u,ns=C>>5u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint p=t*6u+sg,e=uint(IDX[p]),r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);float wt=float(SC[p]);" ++
    "size_t ew=(size_t)e*R*ni,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* w0=P0+ew+(size_t)r0*ni,*w1=P0+ew+(size_t)r1*ni,*w2=P0+ew+(size_t)r2*ni,*w3=P0+ew+(size_t)r3*ni;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L2);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u;" ++
    "half4 x0=x4[k*4u],x1=x4[k*4u+1u],x2=x4[k*4u+2u],x3=x4[k*4u+3u];" ++
    "uint u0=w0[k],u1=w1[k],u2=w2[k],u3=w3[k],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w2d(u0,v0,x0,c4)+w2d(u0>>8u,v0>>4u,x1,c4)+w2d(u0>>16u,v0>>8u,x2,c4)+w2d(u0>>24u,v0>>12u,x3,c4));" ++
    "a1+=float(s1[g])*float(w2d(u1,v1,x0,c4)+w2d(u1>>8u,v1>>4u,x1,c4)+w2d(u1>>16u,v1>>8u,x2,c4)+w2d(u1>>24u,v1>>12u,x3,c4));" ++
    "a2+=float(s2[g])*float(w2d(u2,v2,x0,c4)+w2d(u2>>8u,v2>>4u,x1,c4)+w2d(u2>>16u,v2>>8u,x2,c4)+w2d(u2>>24u,v2>>12u,x3,c4));" ++
    "a3+=float(s3[g])*float(w2d(u3,v3,x0,c4)+w2d(u3>>8u,v3>>4u,x1,c4)+w2d(u3>>16u,v3>>8u,x2,c4)+w2d(u3>>24u,v3>>12u,x3,c4));}" ++
    "a0=simd_sum(a0)*wt;a1=simd_sum(a1)*wt;a2=simd_sum(a2)*wt;a3=simd_sum(a3)*wt;threadgroup float sm[24];if(ln==0u){sm[sg]=a0;sm[6u+sg]=a1;sm[12u+sg]=a2;sm[18u+sg]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(tid<4u){float s=0.0f;for(uint k=0u;k<6u;++k)s+=sm[tid*6u+k];if(rb+tid<R)Y[(size_t)t*R+rb+tid]=s;}";

// Deterministic zero-atomic weighted scatter-add into [n, H] float32 (multi-bank / multi-wave)
const K_ACC_F32: [*:0]const u8 =
    "uint col=thread_position_in_grid.x,t=thread_position_in_grid.y,H=I[0],use_inv=I[1],has_prev=I[2],K=I[3];" ++
    "if(col>=H)return;" ++
    "float acc=has_prev?PREV[(size_t)t*H+col]:0.0f;" ++
    "uint rs=K+1u;size_t rb=(size_t)t*rs,wb=(size_t)t*K;" ++
    "uint cnt=uint(TROWS[rb]);" ++
    "for(uint j=0u;j<cnt;++j){uint pr=uint(TROWS[rb+1u+j]);uint sr=use_inv?uint(INV[pr]):pr;acc+=float(D[(size_t)sr*H+col])*TWTS[wb+j];}" ++
    "Y[(size_t)t*H+col]=acc;";

// 3-Bank Packed-GU parallel rotation (IDX encodes (bank_id<<24)|row; bank_id in {0:base,1:ext,2:transient})
const K_ER0_PGU3: [*:0]const u8 =
    "uint t=thread_position_in_threadgroup.x,ln=t&31u,b=threadgroup_position_in_grid.x,py=threadgroup_position_in_grid.y;" ++
    "uint NP=threadgroups_per_grid.y>>1u;bool is_u=(py>=NP);uint p=is_u?(py-NP):py;" ++
    "uint C=P[0],S=P[1],F=P[2],K=P[3],RE=P[4],xk=P[5];" ++
    "uint raw=uint(IDX[p]),bk=raw>>24u,row=raw&0xFFFFFFu;" ++
    "uint e=(row<<1u)+(is_u?1u:0u),m=xk?p:(p/K),nb=C>>7u,eb=RE>1u?e:0u;" ++
    "const device half* CS=(bk==0u)?CS0:((bk==1u)?CS1:CS2);" ++
    "const device short* R=(bk==0u)?R0:((bk==1u)?R1:R2);" ++
    "device half* Y=is_u?YU:YG;" ++
    "threadgroup float q[128];uint o=b*128u;size_t xb=(size_t)m*C+o,csb=(size_t)e*C+o,yb=(size_t)p*C+o;" ++
    "float v0=float(X[xb+t*2u])*float(CS[csb+t*2u]),v1=float(X[xb+t*2u+1u])*float(CS[csb+t*2u+1u]);" ++
    "if(F){float a=v0;v0=a+v1;v1=a-v1;" ++
    "for(uint k=0u;k<5u;++k){ushort msk=ushort(1u<<k);float p0=simd_shuffle_xor(v0,msk),p1=simd_shuffle_xor(v1,msk);bool hi=(ln&msk)!=0u;v0=hi?(p0-v0):(v0+p0);v1=hi?(p1-v1):(v1+p1);}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "float a6=q[t],b6=q[t+64u];" ++
    "if(S==0u){Y[yb+t]=half((a6+b6)*0.0883883476f);Y[yb+t+64u]=half((a6-b6)*0.0883883476f);return;}" ++
    "q[t]=(a6+b6)*0.0883883476f;q[t+64u]=(a6-b6)*0.0883883476f;threadgroup_barrier(mem_flags::mem_threadgroup);v0=q[t*2u];v1=q[t*2u+1u];" ++
    "}else if(S==0u){Y[yb+t*2u]=half(v0);Y[yb+t*2u+1u]=half(v1);return;}" ++
    "size_t rbase=(((size_t)eb*nb+b)*S)*64u;" ++
    "if(S==14u){gv14(R,rbase,t,ln,v0,v1,q);Y[yb+t*2u]=half(v0);Y[yb+t*2u+1u]=half(v1);return;}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "for(uint st=0u;st<S;++st){uint sw=st/7u,k=st%7u,si=(sw&1u)?(6u-k):k,d=1u<<si,g=t/d,r=t&(d-1u),i=g*(d<<1u)+r,j=i+d;" ++
    "float ag=float(R[rbase+st*64u+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=q[i],v=q[j];q[i]=ca*u+sa*v;q[j]=-sa*u+ca*v;threadgroup_barrier(mem_flags::mem_threadgroup);}" ++
    "Y[yb+t*2u]=half(q[t*2u]);Y[yb+t*2u+1u]=half(q[t*2u+1u]);";

// 3-Bank Packed-GU 2-SG fused Gate + Up + SwiGLU (Tiers 0, 1, 2)
const K_GU0_PGU3: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],mode=I[2],nw=C>>4u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint raw=uint(IDX[p]),bk=raw>>24u,row=raw&0xFFFFFFu;" ++
    "uint e=(row<<1u)+sg,r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);size_t ew=(size_t)e*R*nw,es=(size_t)e*R*ng;" ++
    "const device uint* P0=(bk==0u)?P0_0:((bk==1u)?P0_1:P0_2);" ++
    "const device half* S=(bk==0u)?S0:((bk==1u)?S1:S2);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>((sg?XU:XG)+(size_t)p*C);" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L0);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi];" ++
    "a0+=float(s0[g])*float(w0d(u0&65535u,x0,x1,c4)+w0d(u0>>16u,x2,x3,c4));a1+=float(s1[g])*float(w0d(u1&65535u,x0,x1,c4)+w0d(u1>>16u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w0d(u2&65535u,x0,x1,c4)+w0d(u2>>16u,x2,x3,c4));a3+=float(s3[g])*float(w0d(u3&65535u,x0,x1,c4)+w0d(u3>>16u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);a2=simd_sum(a2);a3=simd_sum(a3);threadgroup float sm[4];if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;sm[2]=a2;sm[3]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p*R;" ++
    "Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));if(rb+2u<R)Y[ob+r2]=static_cast<T_X>(actf(sm[2],a2,mode,lim));if(rb+3u<R)Y[ob+r3]=static_cast<T_X>(actf(sm[3],a3,mode,lim));}";

const K_GU1_PGU3: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],mode=I[2],nw=C>>4u,ns=C>>6u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint raw=uint(IDX[p]),bk=raw>>24u,row=raw&0xFFFFFFu;" ++
    "uint e=(row<<1u)+sg,r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);size_t ew=(size_t)e*R*nw,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* P0=(bk==0u)?P0_0:((bk==1u)?P0_1:P0_2);" ++
    "const device uint* P1=(bk==0u)?P1_0:((bk==1u)?P1_1:P1_2);" ++
    "const device half* S=(bk==0u)?S0:((bk==1u)?S1:S2);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>((sg?XU:XG)+(size_t)p*C);" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L1);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w1d(u0&65535u,v0,x0,x1,c4)+w1d(u0>>16u,v0>>4u,x2,x3,c4));a1+=float(s1[g])*float(w1d(u1&65535u,v1,x0,x1,c4)+w1d(u1>>16u,v1>>4u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w1d(u2&65535u,v2,x0,x1,c4)+w1d(u2>>16u,v2>>4u,x2,x3,c4));a3+=float(s3[g])*float(w1d(u3&65535u,v3,x0,x1,c4)+w1d(u3>>16u,v3>>4u,x2,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);a2=simd_sum(a2);a3=simd_sum(a3);threadgroup float sm[4];if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;sm[2]=a2;sm[3]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p*R;" ++
    "Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));if(rb+2u<R)Y[ob+r2]=static_cast<T_X>(actf(sm[2],a2,mode,lim));if(rb+3u<R)Y[ob+r3]=static_cast<T_X>(actf(sm[3],a3,mode,lim));}";

const K_GU2_PGU3: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,p=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],mode=I[2],ni=C>>4u,ns=C>>5u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint raw=uint(IDX[p]),bk=raw>>24u,row=raw&0xFFFFFFu;" ++
    "uint e=(row<<1u)+sg,r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);size_t ew=(size_t)e*R*ni,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* P0=(bk==0u)?P0_0:((bk==1u)?P0_1:P0_2);" ++
    "const device uint* P1=(bk==0u)?P1_0:((bk==1u)?P1_1:P1_2);" ++
    "const device half* S=(bk==0u)?S0:((bk==1u)?S1:S2);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>((sg?XU:XG)+(size_t)p*C);" ++
    "const device uint* w0=P0+ew+(size_t)r0*ni,*w1=P0+ew+(size_t)r1*ni,*w2=P0+ew+(size_t)r2*ni,*w3=P0+ew+(size_t)r3*ni;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L2);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u;" ++
    "half4 x0=x4[k*4u],x1=x4[k*4u+1u],x2=x4[k*4u+2u],x3=x4[k*4u+3u];" ++
    "uint u0=w0[k],u1=w1[k],u2=w2[k],u3=w3[k],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w2d(u0,v0,x0,c4)+w2d(u0>>8u,v0>>4u,x1,c4)+w2d(u0>>16u,v0>>8u,x2,c4)+w2d(u0>>24u,v0>>12u,x3,c4));" ++
    "a1+=float(s1[g])*float(w2d(u1,v1,x0,c4)+w2d(u1>>8u,v1>>4u,x1,c4)+w2d(u1>>16u,v1>>8u,x2,c4)+w2d(u1>>24u,v1>>12u,x3,c4));" ++
    "a2+=float(s2[g])*float(w2d(u2,v2,x0,c4)+w2d(u2>>8u,v2>>4u,x1,c4)+w2d(u2>>16u,v2>>8u,x2,c4)+w2d(u2>>24u,v2>>12u,x3,c4));" ++
    "a3+=float(s3[g])*float(w2d(u3,v3,x0,c4)+w2d(u3>>8u,v3>>4u,x1,c4)+w2d(u3>>16u,v3>>8u,x2,c4)+w2d(u3>>24u,v3>>12u,x3,c4));}" ++
    "a0=simd_sum(a0);a1=simd_sum(a1);a2=simd_sum(a2);a3=simd_sum(a3);threadgroup float sm[4];if(sg==0u&&ln==0u){sm[0]=a0;sm[1]=a1;sm[2]=a2;sm[3]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(sg==1u&&ln==0u){float lim=LIM[0];size_t ob=(size_t)p*R;" ++
    "Y[ob+r0]=static_cast<T_X>(actf(sm[0],a0,mode,lim));if(rb+1u<R)Y[ob+r1]=static_cast<T_X>(actf(sm[1],a1,mode,lim));if(rb+2u<R)Y[ob+r2]=static_cast<T_X>(actf(sm[2],a2,mode,lim));if(rb+3u<R)Y[ob+r3]=static_cast<T_X>(actf(sm[3],a3,mode,lim));}";

// 3-Bank Down rotation -> half
const K_ER0_H3: [*:0]const u8 =
    "uint t=thread_position_in_threadgroup.x,ln=t&31u,b=threadgroup_position_in_grid.x,p=threadgroup_position_in_grid.y;" ++
    "uint C=P[0],S=P[1],F=P[2],K=P[3],RE=P[4],xk=P[5];" ++
    "uint raw=uint(IDX[p]),bk=raw>>24u,e=raw&0xFFFFFFu,m=xk?p:(p/K),nb=C>>7u,eb=RE>1u?e:0u;" ++
    "const device half* CS=(bk==0u)?CS0:((bk==1u)?CS1:CS2);" ++
    "const device short* R=(bk==0u)?R0:((bk==1u)?R1:R2);" ++
    "threadgroup float q[128];uint o=b*128u;size_t xb=(size_t)m*C+o,csb=(size_t)e*C+o,yb=(size_t)p*C+o;" ++
    "float v0=float(X[xb+t*2u])*float(CS[csb+t*2u]),v1=float(X[xb+t*2u+1u])*float(CS[csb+t*2u+1u]);" ++
    "if(F){float a=v0;v0=a+v1;v1=a-v1;" ++
    "for(uint k=0u;k<5u;++k){ushort msk=ushort(1u<<k);float p0=simd_shuffle_xor(v0,msk),p1=simd_shuffle_xor(v1,msk);bool hi=(ln&msk)!=0u;v0=hi?(p0-v0):(v0+p0);v1=hi?(p1-v1):(v1+p1);}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "float a6=q[t],b6=q[t+64u];" ++
    "if(S==0u){Y[yb+t]=half((a6+b6)*0.0883883476f);Y[yb+t+64u]=half((a6-b6)*0.0883883476f);return;}" ++
    "q[t]=(a6+b6)*0.0883883476f;q[t+64u]=(a6-b6)*0.0883883476f;threadgroup_barrier(mem_flags::mem_threadgroup);v0=q[t*2u];v1=q[t*2u+1u];" ++
    "}else if(S==0u){Y[yb+t*2u]=half(v0);Y[yb+t*2u+1u]=half(v1);return;}" ++
    "size_t rbase=(((size_t)eb*nb+b)*S)*64u;" ++
    "if(S==14u){gv14(R,rbase,t,ln,v0,v1,q);Y[yb+t*2u]=half(v0);Y[yb+t*2u+1u]=half(v1);return;}" ++
    "q[t*2u]=v0;q[t*2u+1u]=v1;threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "for(uint st=0u;st<S;++st){uint sw=st/7u,k=st%7u,si=(sw&1u)?(6u-k):k,d=1u<<si,g=t/d,r=t&(d-1u),i=g*(d<<1u)+r,j=i+d;" ++
    "float ag=float(R[rbase+st*64u+t])*9.5876725e-5f,ca;float sa=metal::fast::sincos(ag,ca),u=q[i],v=q[j];q[i]=ca*u+sa*v;q[j]=-sa*u+ca*v;threadgroup_barrier(mem_flags::mem_threadgroup);}" ++
    "Y[yb+t*2u]=half(q[t*2u]);Y[yb+t*2u+1u]=half(q[t*2u+1u]);";

// 3-Bank Parallel 6-SG Fused Down + Top-K=6 Weighted Reduction -> float32
const K_DR0_PAR6_3: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,t=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],nw=C>>4u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint p=t*6u+sg,raw=uint(IDX[p]),bk=raw>>24u,e=raw&0xFFFFFFu,r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);float wt=float(SC[p]);" ++
    "size_t ew=(size_t)e*R*nw,es=(size_t)e*R*ng;" ++
    "const device uint* P0=(bk==0u)?P0_0:((bk==1u)?P0_1:P0_2);" ++
    "const device half* S=(bk==0u)?S0:((bk==1u)?S1:S2);" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L0);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi];" ++
    "a0+=float(s0[g])*float(w0d(u0&65535u,x0,x1,c4)+w0d(u0>>16u,x2,x3,c4));a1+=float(s1[g])*float(w0d(u1&65535u,x0,x1,c4)+w0d(u1>>16u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w0d(u2&65535u,x0,x1,c4)+w0d(u2>>16u,x2,x3,c4));a3+=float(s3[g])*float(w0d(u3&65535u,x0,x1,c4)+w0d(u3>>16u,x2,x3,c4));}" ++
    "a0=simd_sum(a0)*wt;a1=simd_sum(a1)*wt;a2=simd_sum(a2)*wt;a3=simd_sum(a3)*wt;threadgroup float sm[24];if(ln==0u){sm[sg]=a0;sm[6u+sg]=a1;sm[12u+sg]=a2;sm[18u+sg]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(tid<4u){float s=0.0f;for(uint k=0u;k<6u;++k)s+=sm[tid*6u+k];if(rb+tid<R)Y[(size_t)t*R+rb+tid]=s;}";

const K_DR1_PAR6_3: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,t=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],nw=C>>4u,ns=C>>6u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint p=t*6u+sg,raw=uint(IDX[p]),bk=raw>>24u,e=raw&0xFFFFFFu,r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);float wt=float(SC[p]);" ++
    "size_t ew=(size_t)e*R*nw,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* P0=(bk==0u)?P0_0:((bk==1u)?P0_1:P0_2);" ++
    "const device uint* P1=(bk==0u)?P1_0:((bk==1u)?P1_1:P1_2);" ++
    "const device half* S=(bk==0u)?S0:((bk==1u)?S1:S2);" ++
    "const device uint* w0=P0+ew+(size_t)r0*nw,*w1=P0+ew+(size_t)r1*nw,*w2=P0+ew+(size_t)r2*nw,*w3=P0+ew+(size_t)r3*nw;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L1);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint wi=ln;wi<nw;wi+=32u){uint g=wi>>3u,si=wi>>2u,sh=(wi&3u)<<3u;" ++
    "half4 x0=x4[wi*4u],x1=x4[wi*4u+1u],x2=x4[wi*4u+2u],x3=x4[wi*4u+3u];" ++
    "uint u0=w0[wi],u1=w1[wi],u2=w2[wi],u3=w3[wi],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w1d(u0&65535u,v0,x0,x1,c4)+w1d(u0>>16u,v0>>4u,x2,x3,c4));a1+=float(s1[g])*float(w1d(u1&65535u,v1,x0,x1,c4)+w1d(u1>>16u,v1>>4u,x2,x3,c4));" ++
    "a2+=float(s2[g])*float(w1d(u2&65535u,v2,x0,x1,c4)+w1d(u2>>16u,v2>>4u,x2,x3,c4));a3+=float(s3[g])*float(w1d(u3&65535u,v3,x0,x1,c4)+w1d(u3>>16u,v3>>4u,x2,x3,c4));}" ++
    "a0=simd_sum(a0)*wt;a1=simd_sum(a1)*wt;a2=simd_sum(a2)*wt;a3=simd_sum(a3)*wt;threadgroup float sm[24];if(ln==0u){sm[sg]=a0;sm[6u+sg]=a1;sm[12u+sg]=a2;sm[18u+sg]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(tid<4u){float s=0.0f;for(uint k=0u;k<6u;++k)s+=sm[tid*6u+k];if(rb+tid<R)Y[(size_t)t*R+rb+tid]=s;}";

const K_DR2_PAR6_3: [*:0]const u8 =
    "uint tid=thread_position_in_threadgroup.x,ln=tid&31u,sg=tid>>5u,t=threadgroup_position_in_grid.y;" ++
    "uint R=I[0],C=I[1],ni=C>>4u,ns=C>>5u,ng=C>>7u;uint rb=threadgroup_position_in_grid.x*4u;if(rb>=R)return;" ++
    "uint p=t*6u+sg,raw=uint(IDX[p]),bk=raw>>24u,e=raw&0xFFFFFFu,r0=rb,r1=min(rb+1u,R-1u),r2=min(rb+2u,R-1u),r3=min(rb+3u,R-1u);float wt=float(SC[p]);" ++
    "size_t ew=(size_t)e*R*ni,eb=(size_t)e*R*ns,es=(size_t)e*R*ng;" ++
    "const device uint* P0=(bk==0u)?P0_0:((bk==1u)?P0_1:P0_2);" ++
    "const device uint* P1=(bk==0u)?P1_0:((bk==1u)?P1_1:P1_2);" ++
    "const device half* S=(bk==0u)?S0:((bk==1u)?S1:S2);" ++
    "const device uint* w0=P0+ew+(size_t)r0*ni,*w1=P0+ew+(size_t)r1*ni,*w2=P0+ew+(size_t)r2*ni,*w3=P0+ew+(size_t)r3*ni;" ++
    "const device uint* b0=P1+eb+(size_t)r0*ns,*b1=P1+eb+(size_t)r1*ns,*b2=P1+eb+(size_t)r2*ns,*b3=P1+eb+(size_t)r3*ns;" ++
    "const device half* s0=S+es+(size_t)r0*ng,*s1=S+es+(size_t)r1*ng,*s2=S+es+(size_t)r2*ng,*s3=S+es+(size_t)r3*ng;" ++
    "const device half4* c4=reinterpret_cast<const device half4*>(L2);" ++
    "const device half4* x4=reinterpret_cast<const device half4*>(X+(size_t)p*C);float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;" ++
    "for(uint k=ln;k<ni;k+=32u){uint g=k>>3u,si=k>>1u,sh=(k&1u)<<4u;" ++
    "half4 x0=x4[k*4u],x1=x4[k*4u+1u],x2=x4[k*4u+2u],x3=x4[k*4u+3u];" ++
    "uint u0=w0[k],u1=w1[k],u2=w2[k],u3=w3[k],v0=b0[si]>>sh,v1=b1[si]>>sh,v2=b2[si]>>sh,v3=b3[si]>>sh;" ++
    "a0+=float(s0[g])*float(w2d(u0,v0,x0,c4)+w2d(u0>>8u,v0>>4u,x1,c4)+w2d(u0>>16u,v0>>8u,x2,c4)+w2d(u0>>24u,v0>>12u,x3,c4));" ++
    "a1+=float(s1[g])*float(w2d(u1,v1,x0,c4)+w2d(u1>>8u,v1>>4u,x1,c4)+w2d(u1>>16u,v1>>8u,x2,c4)+w2d(u1>>24u,v1>>12u,x3,c4));" ++
    "a2+=float(s2[g])*float(w2d(u2,v2,x0,c4)+w2d(u2>>8u,v2>>4u,x1,c4)+w2d(u2>>16u,v2>>8u,x2,c4)+w2d(u2>>24u,v2>>12u,x3,c4));" ++
    "a3+=float(s3[g])*float(w2d(u3,v3,x0,c4)+w2d(u3>>8u,v3>>4u,x1,c4)+w2d(u3>>16u,v3>>8u,x2,c4)+w2d(u3>>24u,v3>>12u,x3,c4));}" ++
    "a0=simd_sum(a0)*wt;a1=simd_sum(a1)*wt;a2=simd_sum(a2)*wt;a3=simd_sum(a3)*wt;threadgroup float sm[24];if(ln==0u){sm[sg]=a0;sm[6u+sg]=a1;sm[12u+sg]=a2;sm[18u+sg]=a3;}threadgroup_barrier(mem_flags::mem_threadgroup);" ++
    "if(tid<4u){float s=0.0f;for(uint k=0u;k<6u;++k)s+=sm[tid*6u+k];if(rb+tid<R)Y[(size_t)t*R+rb+tid]=s;}";

var k_r0: ?mlx.mlx_fast_metal_kernel = null;
var k_m0: ?mlx.mlx_fast_metal_kernel = null;
var k_m1: ?mlx.mlx_fast_metal_kernel = null;
var k_m2: ?mlx.mlx_fast_metal_kernel = null;
var k_m5: ?mlx.mlx_fast_metal_kernel = null;
var k_er0: ?mlx.mlx_fast_metal_kernel = null;
var k_er0s: ?mlx.mlx_fast_metal_kernel = null;
var k_er0h: ?mlx.mlx_fast_metal_kernel = null;
var k_er0p: ?mlx.mlx_fast_metal_kernel = null;
var k_e0: ?mlx.mlx_fast_metal_kernel = null;
var k_e1: ?mlx.mlx_fast_metal_kernel = null;
var k_e2: ?mlx.mlx_fast_metal_kernel = null;
var k_gu0: ?mlx.mlx_fast_metal_kernel = null;
var k_gu1: ?mlx.mlx_fast_metal_kernel = null;
var k_gu2: ?mlx.mlx_fast_metal_kernel = null;
var k_dr0: ?mlx.mlx_fast_metal_kernel = null;
var k_dr1: ?mlx.mlx_fast_metal_kernel = null;
var k_dr2: ?mlx.mlx_fast_metal_kernel = null;
var k_grp4: ?mlx.mlx_fast_metal_kernel = null;
var k_gu0g: ?mlx.mlx_fast_metal_kernel = null;
var k_gu1g: ?mlx.mlx_fast_metal_kernel = null;
var k_gu2g: ?mlx.mlx_fast_metal_kernel = null;
var k_dn0g: ?mlx.mlx_fast_metal_kernel = null;
var k_dn1g: ?mlx.mlx_fast_metal_kernel = null;
var k_dn2g: ?mlx.mlx_fast_metal_kernel = null;
var k_d0: ?mlx.mlx_fast_metal_kernel = null;
var k_d1: ?mlx.mlx_fast_metal_kernel = null;
var k_d2: ?mlx.mlx_fast_metal_kernel = null;
var k_d5: ?mlx.mlx_fast_metal_kernel = null;
var k_act: ?mlx.mlx_fast_metal_kernel = null;
var k_red: ?mlx.mlx_fast_metal_kernel = null;
var k_red_inv: ?mlx.mlx_fast_metal_kernel = null;
var k_mver: ?mlx.mlx_fast_metal_kernel = null;
var k_tiles: ?mlx.mlx_fast_metal_kernel = null;
var k_nax0: ?mlx.mlx_fast_metal_kernel = null;
var k_nax1: ?mlx.mlx_fast_metal_kernel = null;
var k_nax2: ?mlx.mlx_fast_metal_kernel = null;
var k_er0pgu: ?mlx.mlx_fast_metal_kernel = null;
var k_gu0pgu: ?mlx.mlx_fast_metal_kernel = null;
var k_gu1pgu: ?mlx.mlx_fast_metal_kernel = null;
var k_gu2pgu: ?mlx.mlx_fast_metal_kernel = null;
var k_dr0p6: ?mlx.mlx_fast_metal_kernel = null;
var k_dr1p6: ?mlx.mlx_fast_metal_kernel = null;
var k_dr2p6: ?mlx.mlx_fast_metal_kernel = null;
var k_accf32: ?mlx.mlx_fast_metal_kernel = null;
var k_er0pgu3: ?mlx.mlx_fast_metal_kernel = null;
var k_gu0pgu3: ?mlx.mlx_fast_metal_kernel = null;
var k_gu1pgu3: ?mlx.mlx_fast_metal_kernel = null;
var k_gu2pgu3: ?mlx.mlx_fast_metal_kernel = null;
var k_er0h3: ?mlx.mlx_fast_metal_kernel = null;
var k_dr0p6_3: ?mlx.mlx_fast_metal_kernel = null;
var k_dr1p6_3: ?mlx.mlx_fast_metal_kernel = null;
var k_dr2p6_3: ?mlx.mlx_fast_metal_kernel = null;

var init_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);
// 0 = unchecked, 1 = unavailable, 2 = available (M5+ G17/G18p & Metal 4.0+)
var nax_state: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

inline fn lockInit() void {
    while (init_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

inline fn unlockInit() void {
    init_lock.store(0, .release);
}

pub var lut0: mlx.mlx_array = .{};
pub var lut1: mlx.mlx_array = .{};
pub var lut2: mlx.mlx_array = .{};
var luts_ready: bool = false;

pub fn ensureLuts() !void {
    if (luts_ready) return;
    lockInit();
    defer unlockInit();
    if (luts_ready) return;
    const s0 = [_]c_int{@intCast(lut_data.T0.len)};
    const s1 = [_]c_int{@intCast(lut_data.T1.len)};
    const s2 = [_]c_int{@intCast(lut_data.T2.len)};
    lut0 = mlx.mlx_array_new_data(@ptrCast(&lut_data.T0[0]), &s0, 1, .float16);
    lut1 = mlx.mlx_array_new_data(@ptrCast(&lut_data.T1[0]), &s1, 1, .float16);
    lut2 = mlx.mlx_array_new_data(@ptrCast(&lut_data.T2[0]), &s2, 1, .float16);
    if (lut0.ctx == null or lut1.ctx == null or lut2.ctx == null) return error.E1;
    luts_ready = true;
}

fn gpuArchSupportsNax() bool {
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    var info = mlx.mlx_device_info_new();
    defer _ = mlx.mlx_device_info_free(info);
    if (mlx.mlx_device_info_get(&info, dev) != 0) return false;
    var cstr: [*:0]const u8 = undefined;
    if (mlx.mlx_device_info_get_string(&cstr, info, "architecture") != 0) return false;
    const arch = std.mem.span(cstr);
    var buf: [128]u8 = undefined;
    const n = @min(arch.len, buf.len);
    for (arch[0..n], 0..) |c, i| buf[i] = std.ascii.toLower(c);
    const a = buf[0..n];
    const suffix = if (std.mem.startsWith(u8, a, "applegpu_g")) a[10..] else if (a.len >= 2 and a[0] == 'g') a[1..] else return false;
    var digits: usize = 0;
    while (digits < suffix.len and std.ascii.isDigit(suffix[digits])) digits += 1;
    if (digits == 0 or suffix.len - digits > 1) return false;
    const gen = std.fmt.parseInt(u32, suffix[0..digits], 10) catch return false;
    const phone = (digits < suffix.len and suffix[digits] == 'p');
    return gen >= (if (phone) @as(u32, 18) else @as(u32, 17));
}

pub fn naxSupported(s: mlx.mlx_stream) bool {
    const st = nax_state.load(.acquire);
    if (st != 0) return st == 2;
    if (!gpuArchSupportsNax()) {
        nax_state.store(1, .release);
        return false;
    }
    const km = compile2(&k_mver, "wsq_k31", &.{"P"}, &.{"Y"}, K_MVER) catch {
        nax_state.store(1, .release);
        return false;
    };
    const p = u32Vec(&.{0});
    defer _ = mlx.mlx_array_free(p);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{1};
    mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, 1, .uint32)) catch {
        nax_state.store(1, .release);
        return false;
    };
    mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 1, 1, 1)) catch {
        nax_state.store(1, .release);
        return false;
    };
    mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1, 1, 1)) catch {
        nax_state.store(1, .release);
        return false;
    };
    const ins = [_]mlx.mlx_array{p};
    const iv = mlx.mlx_vector_array_new_data(&ins, 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, km, iv, cfg, s)) catch {
        nax_state.store(1, .release);
        return false;
    };
    var out_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_arr);
    mlx.check(mlx.mlx_vector_array_get(&out_arr, ov, 0)) catch {
        nax_state.store(1, .release);
        return false;
    };
    mlx.check(mlx.mlx_array_eval(out_arr)) catch {
        nax_state.store(1, .release);
        return false;
    };
    const ptr = mlx.mlx_array_data_uint32(out_arr) orelse {
        nax_state.store(1, .release);
        return false;
    };
    const ok = (ptr[0] >= 400);
    nax_state.store(if (ok) 2 else 1, .release);
    return ok;
}

const HdrMode = enum { none, base, nax };

fn compileDirect(
    slot: *?mlx.mlx_fast_metal_kernel,
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    src: [*:0]const u8,
    hdr_mode: HdrMode,
) !mlx.mlx_fast_metal_kernel {
    lockInit();
    defer unlockInit();
    if (slot.*) |existing| return existing;
    const hptr: [*:0]const u8 = switch (hdr_mode) {
        .none => "",
        .base => K_HDR,
        .nax => K_NAX_HDR,
    };
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, hptr, true, false);
    if (kern.ctx == null) return error.E2;
    slot.* = kern;
    return kern;
}

fn compile(slot: *?mlx.mlx_fast_metal_kernel, comptime name: [*:0]const u8, ins: []const [*:0]const u8, comptime src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const outs = [_][*:0]const u8{"Y"};
    return compileDirect(slot, name, ins, &outs, src, .base);
}

fn compile2(slot: *?mlx.mlx_fast_metal_kernel, comptime name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, comptime src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    return compileDirect(slot, name, ins, outs, src, .none);
}

fn compile2Hdr(slot: *?mlx.mlx_fast_metal_kernel, comptime name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, comptime src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    return compileDirect(slot, name, ins, outs, src, .base);
}

fn compileNax(slot: *?mlx.mlx_fast_metal_kernel, comptime name: [*:0]const u8, ins: []const [*:0]const u8, comptime src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const outs = [_][*:0]const u8{"Y"};
    return compileDirect(slot, name, ins, &outs, src, .nax);
}

fn runKernelNoT(
    k: mlx.mlx_fast_metal_kernel,
    inputs: []const mlx.mlx_array,
    out_shape: []const c_int,
    out_dtype: mlx.mlx_dtype,
    gx: c_int,
    gy: c_int,
    tx: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tx, 1, 1));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

fn runKernelT(
    k: mlx.mlx_fast_metal_kernel,
    inputs: []const mlx.mlx_array,
    out_shape: []const c_int,
    out_dtype: mlx.mlx_dtype,
    tmpl_dtype: mlx.mlx_dtype,
    gx: c_int,
    gy: c_int,
    tx: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tx, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T_X", tmpl_dtype));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

fn runKernel2T(
    k: mlx.mlx_fast_metal_kernel,
    inputs: []const mlx.mlx_array,
    out_shape: []const c_int,
    out_dtype: mlx.mlx_dtype,
    tmpl_dtype: mlx.mlx_dtype,
    gx: c_int,
    gy: c_int,
    tx: c_int,
    s: mlx.mlx_stream,
) ![2]mlx.mlx_array {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tx, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T_X", tmpl_dtype));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var y0 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y0);
    var y1 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y1);
    try mlx.check(mlx.mlx_vector_array_get(&y0, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&y1, ov, 1));
    return .{ y0, y1 };
}

fn runKernel3U32(
    k: mlx.mlx_fast_metal_kernel,
    inputs: []const mlx.mlx_array,
    s0: []const c_int,
    s1: []const c_int,
    s2: []const c_int,
    gx: c_int,
    gy: c_int,
    tx: c_int,
    s: mlx.mlx_stream,
) ![3]mlx.mlx_array {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, s0.ptr, s0.len, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, s1.ptr, s1.len, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, s2.ptr, s2.len, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tx, 1, 1));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var y0 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y0);
    var y1 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y1);
    var y2 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y2);
    try mlx.check(mlx.mlx_vector_array_get(&y0, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&y1, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&y2, ov, 2));
    return .{ y0, y1, y2 };
}

fn runKernel(
    k: mlx.mlx_fast_metal_kernel,
    inputs: []const mlx.mlx_array,
    out_shape: []const c_int,
    out_dtype: mlx.mlx_dtype,
    gx: c_int,
    gy: c_int,
    tx: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return runKernelT(k, inputs, out_shape, out_dtype, out_dtype, gx, gy, tx, s);
}

pub fn u32Vec(vals: []const u32) mlx.mlx_array {
    const sh = [_]c_int{@intCast(vals.len)};
    return mlx.mlx_array_new_data(@ptrCast(vals.ptr), &sh, 1, .uint32);
}

pub fn dummyI16() mlx.mlx_array {
    const z = [_]i16{0};
    const sh = [_]c_int{1};
    return mlx.mlx_array_new_data(@ptrCast(&z[0]), &sh, 1, .int16);
}

pub fn applyRotCached(
    x2d: mlx.mlx_array,
    cs: mlx.mlx_array,
    r_use: mlx.mlx_array,
    gp: mlx.mlx_array,
    rot_p: mlx.mlx_array,
    n_rows: c_int,
    c_dim: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const k = try compile(&k_r0, "wsq_k00", &.{ "X", "CS", "R", "GP", "P" }, K_R0);
    const nb = @divExact(c_dim, 128);
    const out_sh = [_]c_int{ n_rows, c_dim };
    return runKernel(k, &.{ x2d, cs, r_use, gp, rot_p }, &out_sh, mlx.mlx_array_dtype(x2d), nb * 64, n_rows, 64, s);
}

pub fn denseMatmulCached(
    x_rot: mlx.mlx_array,
    tier: u8,
    p0: mlx.mlx_array,
    p1_use: mlx.mlx_array,
    sc: mlx.mlx_array,
    info_gemv: mlx.mlx_array,
    info_deq: mlx.mlx_array,
    n_rows: c_int,
    r_dim: c_int,
    c_dim: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    try ensureLuts();
    const dt = mlx.mlx_array_dtype(x_rot);
    if (n_rows > 16) {
        const nw: c_int = @divExact(c_dim, 16);
        const tx: c_int = @min(nw, 64);
        const gx_d: c_int = @divTrunc(nw + tx - 1, tx) * tx;
        const w_sh = [_]c_int{ r_dim, c_dim };
        const w_deq = switch (tier) {
            0 => try runKernel(try compile(&k_d0, "wsq_k01", &.{ "P0", "S", "L0", "I" }, K_D0), &.{ p0, sc, lut0, info_deq }, &w_sh, dt, gx_d, r_dim, tx, s),
            1 => try runKernel(try compile(&k_d1, "wsq_k02", &.{ "P0", "P1", "S", "L1", "I" }, K_D1), &.{ p0, p1_use, sc, lut1, info_deq }, &w_sh, dt, gx_d, r_dim, tx, s),
            2 => try runKernel(try compile(&k_d2, "wsq_k03", &.{ "P0", "P1", "S", "L2", "I" }, K_D2), &.{ p0, p1_use, sc, lut2, info_deq }, &w_sh, dt, gx_d, r_dim, tx, s),
            5 => try runKernel(try compile(&k_d5, "wsq_k04", &.{ "P0", "P1", "S", "L0", "L1", "L2", "I" }, K_D5), &.{ p0, p1_use, sc, lut0, lut1, lut2, info_deq }, &w_sh, dt, gx_d, r_dim, tx, s),
            else => return error.E3,
        };
        defer _ = mlx.mlx_array_free(w_deq);
        var w_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_t);
        try mlx.check(mlx.mlx_transpose(&w_t, w_deq, s));
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_matmul(&y, x_rot, w_t, s));
        return y;
    }

    const rsg: c_int = 4;
    const tg: c_int = 64;
    const gx: c_int = @divTrunc(r_dim + rsg - 1, rsg) * tg;
    const out_sh = [_]c_int{ n_rows, r_dim };

    return switch (tier) {
        0 => runKernel(try compile(&k_m0, "wsq_k05", &.{ "X", "P0", "S", "L0", "I" }, K_M0), &.{ x_rot, p0, sc, lut0, info_gemv }, &out_sh, dt, gx, n_rows, tg, s),
        1 => runKernel(try compile(&k_m1, "wsq_k06", &.{ "X", "P0", "P1", "S", "L1", "I" }, K_M1), &.{ x_rot, p0, p1_use, sc, lut1, info_gemv }, &out_sh, dt, gx, n_rows, tg, s),
        2 => runKernel(try compile(&k_m2, "wsq_k07", &.{ "X", "P0", "P1", "S", "L2", "I" }, K_M2), &.{ x_rot, p0, p1_use, sc, lut2, info_gemv }, &out_sh, dt, gx, n_rows, tg, s),
        5 => runKernel(try compile(&k_m5, "wsq_k08", &.{ "X", "P0", "P1", "S", "L0", "L1", "L2", "I" }, K_M5), &.{ x_rot, p0, p1_use, sc, lut0, lut1, lut2, info_gemv }, &out_sh, dt, gx, n_rows, tg, s),
        else => error.E3,
    };
}

pub fn f32Vec(vals: []const f32) mlx.mlx_array {
    const sh = [_]c_int{@intCast(vals.len)};
    return mlx.mlx_array_new_data(@ptrCast(vals.ptr), &sh, 1, .float32);
}

fn runKernelTiles(
    k: mlx.mlx_fast_metal_kernel,
    inputs: []const mlx.mlx_array,
    max_tiles: c_int,
    s: mlx.mlx_stream,
) ![2]mlx.mlx_array {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const s_tiles = [_]c_int{ max_tiles, 4 };
    const s_cnt = [_]c_int{1};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &s_tiles, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &s_cnt, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var y0 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y0);
    var y1 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y1);
    try mlx.check(mlx.mlx_vector_array_get(&y0, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&y1, ov, 1));
    return .{ y0, y1 };
}

pub fn emitNaxTiles(idx_s: mlx.mlx_array, e_dim: c_int, n_pairs: c_int, bm: c_int, s: mlx.mlx_stream) ![2]mlx.mlx_array {
    const kt = try compile2(&k_tiles, "wsq_k32", &.{ "IDX_S", "P" }, &.{ "TILES", "TCNT" }, K_TILES);
    const max_tiles: c_int = e_dim + @divTrunc(n_pairs + bm - 1, bm);
    const pt = u32Vec(&.{ @intCast(e_dim), @intCast(n_pairs), @intCast(bm) });
    defer _ = mlx.mlx_array_free(pt);
    return runKernelTiles(kt, &.{ idx_s, pt }, max_tiles, s);
}

pub fn moeProjNaxF(
    x_in: mlx.mlx_array,
    idx_use: mlx.mlx_array,
    order_use: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcnt: mlx.mlx_array,
    tier: u8,
    p0: mlx.mlx_array,
    p1_use: mlx.mlx_array,
    sc: mlx.mlx_array,
    cs: mlx.mlx_array,
    r_use: mlx.mlx_array,
    info_deq: mlx.mlx_array,
    pr_cached: mlx.mlx_array,
    n_pairs: c_int,
    k_top: u32,
    e_dim: c_int,
    r_dim: c_int,
    c_dim: c_int,
    n_stages: u32,
    r_experts: u32,
    xin_per_pair: bool,
    input_sorted: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    try ensureLuts();
    const dt = mlx.mlx_array_dtype(x_in);
    const nb = @divExact(c_dim, 128);
    var pr_tmp: mlx.mlx_array = .{};
    defer if (pr_tmp.ctx != null) {
        _ = mlx.mlx_array_free(pr_tmp);
    };
    const pr = if (pr_cached.ctx != null) pr_cached else blk: {
        pr_tmp = u32Vec(&.{ @intCast(c_dim), n_stages, 1, k_top, r_experts, if (xin_per_pair) 1 else 0 });
        break :blk pr_tmp;
    };
    const rot_sh = [_]c_int{ n_pairs, c_dim };
    const x_s = if (input_sorted)
        try runKernel(try compile(&k_er0, "wsq_k09", &.{ "X", "CS", "R", "IDX", "P" }, K_ER0), &.{ x_in, cs, r_use, idx_use, pr }, &rot_sh, dt, nb * 64, n_pairs, 64, s)
    else
        try runKernel(try compile(&k_er0s, "wsq_k30", &.{ "X", "CS", "R", "IDX", "ORD", "P" }, K_ER0_S), &.{ x_in, cs, r_use, idx_use, order_use, pr }, &rot_sh, dt, nb * 64, n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_s);

    const max_tiles: c_int = e_dim + @divTrunc(n_pairs + 31, 32);
    const n_blocks: c_int = @divTrunc(r_dim + 63, 64);
    const out_sh = [_]c_int{ n_pairs, r_dim };
    return switch (tier) {
        0 => runKernel(try compileNax(&k_nax0, "wsq_k34", &.{ "X", "P0", "S", "L0", "TILES", "TCNT", "I" }, K_NAX_T0), &.{ x_s, p0, sc, lut0, tiles, tcnt, info_deq }, &out_sh, dt, n_blocks * 64, max_tiles, 64, s),
        1 => runKernel(try compileNax(&k_nax1, "wsq_k35", &.{ "X", "P0", "P1", "S", "L1", "TILES", "TCNT", "I" }, K_NAX_T1), &.{ x_s, p0, p1_use, sc, lut1, tiles, tcnt, info_deq }, &out_sh, dt, n_blocks * 64, max_tiles, 64, s),
        2 => runKernel(try compileNax(&k_nax2, "wsq_k36", &.{ "X", "P0", "P1", "S", "L2", "TILES", "TCNT", "I" }, K_NAX_T2), &.{ x_s, p0, p1_use, sc, lut2, tiles, tcnt, info_deq }, &out_sh, dt, n_blocks * 64, max_tiles, 64, s),
        else => error.E3,
    };
}

pub fn moeReduceInv(
    d_sorted: mlx.mlx_array,
    inv_arr: mlx.mlx_array,
    scores_flat: mlx.mlx_array,
    n_tok: c_int,
    r_dim: c_int,
    info: mlx.mlx_array,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(d_sorted);
    const k = try compile(&k_red_inv, "wsq_k37", &.{ "D", "INV", "SC", "I" }, K_RED_INV);
    const tx: c_int = @min(r_dim, 256);
    const gx: c_int = @divTrunc(r_dim + tx - 1, tx) * tx;
    const out_sh = [_]c_int{ n_tok, r_dim };
    return runKernel(k, &.{ d_sorted, inv_arr, scores_flat, info }, &out_sh, dt, gx, n_tok, tx, s);
}

pub fn moeProjCached(
    x_in: mlx.mlx_array,
    idx_flat: mlx.mlx_array,
    tier: u8,
    p0: mlx.mlx_array,
    p1_use: mlx.mlx_array,
    sc: mlx.mlx_array,
    cs: mlx.mlx_array,
    r_use: mlx.mlx_array,
    info_gemv: mlx.mlx_array,
    info_bank_deq: mlx.mlx_array,
    pr_cached: mlx.mlx_array,
    order_opt: mlx.mlx_array,
    inv_opt: mlx.mlx_array,
    idx_s_opt: mlx.mlx_array,
    n_pairs: c_int,
    k_top: u32,
    e_dim: c_int,
    r_dim: c_int,
    c_dim: c_int,
    n_stages: u32,
    r_experts: u32,
    xin_per_pair: bool,
    input_sorted: bool,
    unsort_out: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    try ensureLuts();
    const dt = mlx.mlx_array_dtype(x_in);
    const nb = @divExact(c_dim, 128);

    const bank_bytes: u64 = @as(u64, @intCast(e_dim)) * @as(u64, @intCast(r_dim)) * @as(u64, @intCast(c_dim)) * 2;
    const can_nax_direct = (n_pairs > 256 and naxSupported(s) and (dt == .bfloat16 or dt == .float16) and e_dim <= 1024 and tier <= 2);
    const use_nax = (can_nax_direct or (n_pairs > 256 and info_bank_deq.ctx != null and bank_bytes <= 1536 * 1024 * 1024));

    var pr_tmp: mlx.mlx_array = .{};
    defer if (pr_tmp.ctx != null) {
        _ = mlx.mlx_array_free(pr_tmp);
    };
    const pr = if (pr_cached.ctx != null) pr_cached else blk: {
        pr_tmp = u32Vec(&.{ @intCast(c_dim), n_stages, 1, k_top, r_experts, if (xin_per_pair) 1 else 0 });
        break :blk pr_tmp;
    };
    const rot_sh = [_]c_int{ n_pairs, c_dim };

    // Prefill fast path: M5 NAX fused dequant+matmul (zero temp bank) or portable MSL 3.0 sorted dequant + mlx_gather_mm
    if (use_nax) {
        var ord_own = mlx.mlx_array{};
        defer if (ord_own.ctx != null) {
            _ = mlx.mlx_array_free(ord_own);
        };
        var inv_own = mlx.mlx_array{};
        defer if (inv_own.ctx != null) {
            _ = mlx.mlx_array_free(inv_own);
        };
        var idxs_own = mlx.mlx_array{};
        defer if (idxs_own.ctx != null) {
            _ = mlx.mlx_array_free(idxs_own);
        };
        const order = if (order_opt.ctx != null) order_opt else blk: {
            ord_own = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_argsort_axis(&ord_own, idx_flat, 0, s));
            break :blk ord_own;
        };
        const inv = if (inv_opt.ctx != null) inv_opt else blk: {
            inv_own = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_argsort_axis(&inv_own, order, 0, s));
            break :blk inv_own;
        };
        const idx_s = if (idx_s_opt.ctx != null) idx_s_opt else blk: {
            idxs_own = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_take_axis(&idxs_own, idx_flat, order, 0, s));
            break :blk idxs_own;
        };

        if (can_nax_direct) {
            const tl = try emitNaxTiles(idx_s, e_dim, n_pairs, 32, s);
            defer _ = mlx.mlx_array_free(tl[0]);
            defer _ = mlx.mlx_array_free(tl[1]);
            const info_nax = u32Vec(&.{ @intCast(r_dim), @intCast(c_dim) });
            defer _ = mlx.mlx_array_free(info_nax);
            const y_s2 = try moeProjNaxF(
                x_in,
                if (input_sorted and idx_s_opt.ctx != null) idx_s else idx_flat,
                order,
                tl[0],
                tl[1],
                tier,
                p0,
                p1_use,
                sc,
                cs,
                r_use,
                info_nax,
                pr,
                n_pairs,
                k_top,
                e_dim,
                r_dim,
                c_dim,
                n_stages,
                r_experts,
                xin_per_pair,
                input_sorted and idx_s_opt.ctx != null,
                s,
            );
            if (!unsort_out) return y_s2;
            defer _ = mlx.mlx_array_free(y_s2);
            var y_out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(y_out);
            try mlx.check(mlx.mlx_take_axis(&y_out, y_s2, inv, 0, s));
            return y_out;
        }

        const x_s = if (input_sorted and idx_s_opt.ctx != null)
            try runKernel(try compile(&k_er0, "wsq_k09", &.{ "X", "CS", "R", "IDX", "P" }, K_ER0), &.{ x_in, cs, r_use, idx_s, pr }, &rot_sh, dt, nb * 64, n_pairs, 64, s)
        else
            try runKernel(try compile(&k_er0s, "wsq_k30", &.{ "X", "CS", "R", "IDX", "ORD", "P" }, K_ER0_S), &.{ x_in, cs, r_use, idx_flat, order, pr }, &rot_sh, dt, nb * 64, n_pairs, 64, s);
        defer _ = mlx.mlx_array_free(x_s);

        const r_tot: c_int = e_dim * r_dim;
        const nw: c_int = @divExact(c_dim, 16);
        const tx: c_int = @min(nw, 64);
        const gx_d: c_int = @divTrunc(nw + tx - 1, tx) * tx;
        const w2d_sh = [_]c_int{ r_tot, c_dim };
        const w_deq2d = switch (tier) {
            0 => try runKernel(try compile(&k_d0, "wsq_k01", &.{ "P0", "S", "L0", "I" }, K_D0), &.{ p0, sc, lut0, info_bank_deq }, &w2d_sh, dt, gx_d, r_tot, tx, s),
            1 => try runKernel(try compile(&k_d1, "wsq_k02", &.{ "P0", "P1", "S", "L1", "I" }, K_D1), &.{ p0, p1_use, sc, lut1, info_bank_deq }, &w2d_sh, dt, gx_d, r_tot, tx, s),
            2 => try runKernel(try compile(&k_d2, "wsq_k03", &.{ "P0", "P1", "S", "L2", "I" }, K_D2), &.{ p0, p1_use, sc, lut2, info_bank_deq }, &w2d_sh, dt, gx_d, r_tot, tx, s),
            else => return error.E3,
        };
        defer _ = mlx.mlx_array_free(w_deq2d);

        var w_3d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_3d);
        const w3_sh = [_]c_int{ e_dim, r_dim, c_dim };
        try mlx.check(mlx.mlx_reshape(&w_3d, w_deq2d, &w3_sh, 3, s));

        var w_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_t);
        try mlx.check(mlx.mlx_swapaxes(&w_t, w_3d, 1, 2, s));

        var x_s3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_s3);
        const xs3_sh = [_]c_int{ n_pairs, 1, c_dim };
        try mlx.check(mlx.mlx_reshape(&x_s3, x_s, &xs3_sh, 3, s));

        var y_s3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_s3);
        try mlx.check(mlx.mlx_gather_mm(&y_s3, x_s3, w_t, .{}, idx_s, true, s));

        var y_s2 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_s2);
        const ys2_sh = [_]c_int{ n_pairs, r_dim };
        try mlx.check(mlx.mlx_reshape(&y_s2, y_s3, &ys2_sh, 2, s));
        if (!unsort_out) return y_s2;
        defer _ = mlx.mlx_array_free(y_s2);

        var y_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_out);
        try mlx.check(mlx.mlx_take_axis(&y_out, y_s2, inv, 0, s));
        return y_out;
    }

    const x_rot = try runKernelT(try compile(&k_er0h, "wsq_k10", &.{ "X", "CS", "R", "IDX", "P" }, K_ER0_H), &.{ x_in, cs, r_use, idx_flat, pr }, &rot_sh, .float16, dt, nb * 64, n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_rot);

    const rsg: c_int = 4;
    const tg: c_int = 64;
    const gx: c_int = @divTrunc(r_dim + rsg - 1, rsg) * tg;
    const out_sh = [_]c_int{ n_pairs, r_dim };

    return switch (tier) {
        0 => runKernel(try compile(&k_e0, "wsq_k11", &.{ "X", "P0", "S", "L0", "IDX", "I" }, K_E0), &.{ x_rot, p0, sc, lut0, idx_flat, info_gemv }, &out_sh, dt, gx, n_pairs, tg, s),
        1 => runKernel(try compile(&k_e1, "wsq_k12", &.{ "X", "P0", "P1", "S", "L1", "IDX", "I" }, K_E1), &.{ x_rot, p0, p1_use, sc, lut1, idx_flat, info_gemv }, &out_sh, dt, gx, n_pairs, tg, s),
        2 => runKernel(try compile(&k_e2, "wsq_k13", &.{ "X", "P0", "P1", "S", "L2", "IDX", "I" }, K_E2), &.{ x_rot, p0, p1_use, sc, lut2, idx_flat, info_gemv }, &out_sh, dt, gx, n_pairs, tg, s),
        else => error.E3,
    };
}

pub fn swigluAct(
    g_flat: mlx.mlx_array,
    u_flat: mlx.mlx_array,
    n_pairs: c_int,
    r_dim: c_int,
    info: mlx.mlx_array,
    lim_vec: mlx.mlx_array,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(g_flat);
    const k = try compile(&k_act, "wsq_k14", &.{ "G", "U", "I", "L" }, K_ACT);
    const tx: c_int = @min(r_dim, 256);
    const gx: c_int = @divTrunc(r_dim + tx - 1, tx) * tx;
    const out_sh = [_]c_int{ n_pairs, r_dim };
    return runKernel(k, &.{ g_flat, u_flat, info, lim_vec }, &out_sh, dt, gx, n_pairs, tx, s);
}

pub fn moeReduce(
    d_flat: mlx.mlx_array,
    scores_flat: mlx.mlx_array,
    n_tok: c_int,
    r_dim: c_int,
    info: mlx.mlx_array,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(d_flat);
    const k = try compile(&k_red, "wsq_k15", &.{ "D", "SC", "I" }, K_RED);
    const tx: c_int = @min(r_dim, 256);
    const gx: c_int = @divTrunc(r_dim + tx - 1, tx) * tx;
    const out_sh = [_]c_int{ n_tok, r_dim };
    return runKernel(k, &.{ d_flat, scores_flat, info }, &out_sh, dt, gx, n_tok, tx, s);
}

/// 4-dispatch fused parallel decode/verify MoE SwiGLU (K=8, matching gate/up tier, n_pairs <= 256).
pub fn moeSwigluParFused(
    x_in: mlx.mlx_array,
    idx_flat: mlx.mlx_array,
    scores_flat: mlx.mlx_array,
    gu_tier: u8,
    gp0: mlx.mlx_array,
    gp1: mlx.mlx_array,
    gsc: mlx.mlx_array,
    gcs: mlx.mlx_array,
    gr: mlx.mlx_array,
    up0: mlx.mlx_array,
    up1: mlx.mlx_array,
    usc: mlx.mlx_array,
    ucs: mlx.mlx_array,
    ur: mlx.mlx_array,
    g_pr: mlx.mlx_array,
    gu_info: mlx.mlx_array,
    act_lim: mlx.mlx_array,
    d_tier: u8,
    dp0: mlx.mlx_array,
    dp1: mlx.mlx_array,
    dsc: mlx.mlx_array,
    dcs: mlx.mlx_array,
    dr: mlx.mlx_array,
    d_pr: mlx.mlx_array,
    d_info: mlx.mlx_array,
    n_tok: c_int,
    n_pairs: c_int,
    gu_r_dim: c_int,
    gu_c_dim: c_int,
    d_r_dim: c_int,
    d_c_dim: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    try ensureLuts();
    const dt = mlx.mlx_array_dtype(x_in);
    const nb_gu = @divExact(gu_c_dim, 128);
    const nb_d = @divExact(d_c_dim, 128);

    // 1. Parallel gate + up rotation (1 dispatch -> half YG, YU)
    const krp = try compile2Hdr(&k_er0p, "wsq_k16", &.{ "X", "CSG", "RG", "CSU", "RU", "IDX", "P" }, &.{ "YG", "YU" }, K_ER0_PAR);
    const rot_gu_sh = [_]c_int{ n_pairs, gu_c_dim };
    const x_gu = try runKernel2T(krp, &.{ x_in, gcs, gr, ucs, ur, idx_flat, g_pr }, &rot_gu_sh, .float16, dt, nb_gu * 64, 2 * n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_gu[0]);
    defer _ = mlx.mlx_array_free(x_gu[1]);

    // 2. Parallel 2-SG fused gate + up + SwiGLU (4 rows/TG -> act_flat)
    const gx_gu: c_int = @divTrunc(gu_r_dim + 3, 4) * 64;
    const act_sh = [_]c_int{ n_pairs, gu_r_dim };
    const act_flat = switch (gu_tier) {
        0 => try runKernel(try compile(&k_gu0, "wsq_k17", &.{ "XG", "XU", "GP0", "GS", "UP0", "US", "L0", "IDX", "I", "LIM" }, K_GU0_PAR), &.{ x_gu[0], x_gu[1], gp0, gsc, up0, usc, lut0, idx_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        1 => try runKernel(try compile(&k_gu1, "wsq_k18", &.{ "XG", "XU", "GP0", "GP1", "GS", "UP0", "UP1", "US", "L1", "IDX", "I", "LIM" }, K_GU1_PAR), &.{ x_gu[0], x_gu[1], gp0, gp1, gsc, up0, up1, usc, lut1, idx_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        2 => try runKernel(try compile(&k_gu2, "wsq_k19", &.{ "XG", "XU", "GP0", "GP1", "GS", "UP0", "UP1", "US", "L2", "IDX", "I", "LIM" }, K_GU2_PAR), &.{ x_gu[0], x_gu[1], gp0, gp1, gsc, up0, up1, usc, lut2, idx_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        else => return error.E3,
    };
    defer _ = mlx.mlx_array_free(act_flat);

    // 3. Rotate act_flat for down_proj (1 dispatch -> half xrd)
    const krh = try compile(&k_er0h, "wsq_k10", &.{ "X", "CS", "R", "IDX", "P" }, K_ER0_H);
    const rot_d_sh = [_]c_int{ n_pairs, d_c_dim };
    const x_rd = try runKernelT(krh, &.{ act_flat, dcs, dr, idx_flat, d_pr }, &rot_d_sh, .float16, dt, nb_d * 64, n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_rd);

    // 4. Parallel 8-SG fused down + weighted top-K=8 reduction (4 rows/TG -> y_flat)
    const gx_d: c_int = @divTrunc(d_r_dim + 3, 4) * 256;
    const out_sh = [_]c_int{ n_tok, d_r_dim };
    return switch (d_tier) {
        0 => runKernel(try compile(&k_dr0, "wsq_k20", &.{ "X", "P0", "S", "L0", "IDX", "SC", "I" }, K_DR0_PAR), &.{ x_rd, dp0, dsc, lut0, idx_flat, scores_flat, d_info }, &out_sh, dt, gx_d, n_tok, 256, s),
        1 => runKernel(try compile(&k_dr1, "wsq_k21", &.{ "X", "P0", "P1", "S", "L1", "IDX", "SC", "I" }, K_DR1_PAR), &.{ x_rd, dp0, dp1, dsc, lut1, idx_flat, scores_flat, d_info }, &out_sh, dt, gx_d, n_tok, 256, s),
        2 => runKernel(try compile(&k_dr2, "wsq_k22", &.{ "X", "P0", "P1", "S", "L2", "IDX", "SC", "I" }, K_DR2_PAR), &.{ x_rd, dp0, dp1, dsc, lut2, idx_flat, scores_flat, d_info }, &out_sh, dt, gx_d, n_tok, 256, s),
        else => error.E3,
    };
}

/// Expert-grouped BM=4 MTP verify & medium-batch MoE SwiGLU (n_pairs = 32..256, E <= 256, K = 8).
pub fn moeSwigluGrouped4(
    x_in: mlx.mlx_array,
    idx_flat: mlx.mlx_array,
    scores_flat: mlx.mlx_array,
    e_vec: mlx.mlx_array,
    gu_tier: u8,
    gp0: mlx.mlx_array,
    gp1: mlx.mlx_array,
    gsc: mlx.mlx_array,
    gcs: mlx.mlx_array,
    gr: mlx.mlx_array,
    up0: mlx.mlx_array,
    up1: mlx.mlx_array,
    usc: mlx.mlx_array,
    ucs: mlx.mlx_array,
    ur: mlx.mlx_array,
    g_pr: mlx.mlx_array,
    gu_info: mlx.mlx_array,
    act_lim: mlx.mlx_array,
    d_tier: u8,
    dp0: mlx.mlx_array,
    dp1: mlx.mlx_array,
    dsc: mlx.mlx_array,
    dcs: mlx.mlx_array,
    dr: mlx.mlx_array,
    d_pr: mlx.mlx_array,
    d_info: mlx.mlx_array,
    red_info: mlx.mlx_array,
    n_tok: c_int,
    n_pairs: c_int,
    gu_r_dim: c_int,
    gu_c_dim: c_int,
    d_r_dim: c_int,
    d_c_dim: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    try ensureLuts();
    const dt = mlx.mlx_array_dtype(x_in);
    const nb_gu = @divExact(gu_c_dim, 128);
    const nb_d = @divExact(d_c_dim, 128);

    // 1. Group picks by expert into BM=4 tiles (1 TG of 256 threads)
    const kg = try compile2(&k_grp4, "wsq_k23", &.{ "IDX", "P" }, &.{ "TEXP", "TCNT", "TPICK" }, K_GRP4);
    const s_t = [_]c_int{n_pairs};
    const s_p = [_]c_int{n_pairs * 4};
    const grp = try runKernel3U32(kg, &.{ idx_flat, e_vec }, &s_t, &s_t, &s_p, 256, 1, 256, s);
    defer _ = mlx.mlx_array_free(grp[0]);
    defer _ = mlx.mlx_array_free(grp[1]);
    defer _ = mlx.mlx_array_free(grp[2]);

    // 2. Parallel gate + up rotation -> half YG, YU
    const krp = try compile2Hdr(&k_er0p, "wsq_k16", &.{ "X", "CSG", "RG", "CSU", "RU", "IDX", "P" }, &.{ "YG", "YU" }, K_ER0_PAR);
    const rot_gu_sh = [_]c_int{ n_pairs, gu_c_dim };
    const x_gu = try runKernel2T(krp, &.{ x_in, gcs, gr, ucs, ur, idx_flat, g_pr }, &rot_gu_sh, .float16, dt, nb_gu * 64, 2 * n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_gu[0]);
    defer _ = mlx.mlx_array_free(x_gu[1]);

    // 3. Expert-grouped fused gate + up + SwiGLU -> act_flat
    const gx_gu: c_int = @divTrunc(gu_r_dim + 1, 2) * 64;
    const act_sh = [_]c_int{ n_pairs, gu_r_dim };
    const act_flat = switch (gu_tier) {
        0 => try runKernel(try compile(&k_gu0g, "wsq_k24", &.{ "XG", "XU", "GP0", "GS", "UP0", "US", "L0", "TEXP", "TCNT", "TPICK", "I", "LIM" }, K_GU0_G4), &.{ x_gu[0], x_gu[1], gp0, gsc, up0, usc, lut0, grp[0], grp[1], grp[2], gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        1 => try runKernel(try compile(&k_gu1g, "wsq_k25", &.{ "XG", "XU", "GP0", "GP1", "GS", "UP0", "UP1", "US", "L1", "TEXP", "TCNT", "TPICK", "I", "LIM" }, K_GU1_G4), &.{ x_gu[0], x_gu[1], gp0, gp1, gsc, up0, up1, usc, lut1, grp[0], grp[1], grp[2], gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        2 => try runKernel(try compile(&k_gu2g, "wsq_k26", &.{ "XG", "XU", "GP0", "GP1", "GS", "UP0", "UP1", "US", "L2", "TEXP", "TCNT", "TPICK", "I", "LIM" }, K_GU2_G4), &.{ x_gu[0], x_gu[1], gp0, gp1, gsc, up0, up1, usc, lut2, grp[0], grp[1], grp[2], gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        else => return error.E3,
    };
    defer _ = mlx.mlx_array_free(act_flat);

    // 4. Rotate act_flat for down_proj -> half x_rd
    const krh = try compile(&k_er0h, "wsq_k10", &.{ "X", "CS", "R", "IDX", "P" }, K_ER0_H);
    const rot_d_sh = [_]c_int{ n_pairs, d_c_dim };
    const x_rd = try runKernelT(krh, &.{ act_flat, dcs, dr, idx_flat, d_pr }, &rot_d_sh, .float16, dt, nb_d * 64, n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_rd);

    // 5. Expert-grouped down_proj -> d_flat
    const gx_dn: c_int = @divTrunc(d_r_dim + 3, 4) * 64;
    const dn_sh = [_]c_int{ n_pairs, d_r_dim };
    const d_flat = switch (d_tier) {
        0 => try runKernel(try compile(&k_dn0g, "wsq_k27", &.{ "X", "P0", "S", "L0", "TEXP", "TCNT", "TPICK", "I" }, K_DN0_G4), &.{ x_rd, dp0, dsc, lut0, grp[0], grp[1], grp[2], d_info }, &dn_sh, dt, gx_dn, n_pairs, 64, s),
        1 => try runKernel(try compile(&k_dn1g, "wsq_k28", &.{ "X", "P0", "P1", "S", "L1", "TEXP", "TCNT", "TPICK", "I" }, K_DN1_G4), &.{ x_rd, dp0, dp1, dsc, lut1, grp[0], grp[1], grp[2], d_info }, &dn_sh, dt, gx_dn, n_pairs, 64, s),
        2 => try runKernel(try compile(&k_dn2g, "wsq_k29", &.{ "X", "P0", "P1", "S", "L2", "TEXP", "TCNT", "TPICK", "I" }, K_DN2_G4), &.{ x_rd, dp0, dp1, dsc, lut2, grp[0], grp[1], grp[2], d_info }, &dn_sh, dt, gx_dn, n_pairs, 64, s),
        else => return error.E3,
    };
    defer _ = mlx.mlx_array_free(d_flat);

    // 6. Weighted top-K=8 reduction -> y_flat
    return moeReduce(d_flat, scores_flat, n_tok, d_r_dim, red_info, s);
}

/// Packed-GU single-bank 4-dispatch fused decode for K=6 -> [n_tok, hidden] float32.
pub fn packedBankDecodeFused6(
    x_in: mlx.mlx_array,
    slot_flat: mlx.mlx_array,
    scores_flat: mlx.mlx_array,
    gu_tier: u8,
    gu_p0: mlx.mlx_array,
    gu_p1: mlx.mlx_array,
    gu_s: mlx.mlx_array,
    gu_cs: mlx.mlx_array,
    gu_r: mlx.mlx_array,
    d_tier: u8,
    d_p0: mlx.mlx_array,
    d_p1: mlx.mlx_array,
    d_s: mlx.mlx_array,
    d_cs: mlx.mlx_array,
    d_r: mlx.mlx_array,
    n_tok: c_int,
    n_pairs: c_int,
    hidden: c_int,
    inter: c_int,
    n_stages: u32,
    act_mode: u32,
    act_limit: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    try ensureLuts();
    const dt = mlx.mlx_array_dtype(x_in);
    const nb_h = @divExact(hidden, 128);
    const nb_i = @divExact(inter, 128);

    const g_pr = u32Vec(&.{ @intCast(hidden), n_stages, 1, 6, 2, 0 });
    defer _ = mlx.mlx_array_free(g_pr);
    const krp = try compile2Hdr(&k_er0pgu, "wsq_k38", &.{ "X", "CS", "R", "IDX", "P" }, &.{ "YG", "YU" }, K_ER0_PGU);
    const rot_gu_sh = [_]c_int{ n_pairs, hidden };
    const x_gu = try runKernel2T(krp, &.{ x_in, gu_cs, gu_r, slot_flat, g_pr }, &rot_gu_sh, .float16, dt, nb_h * 64, 2 * n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_gu[0]);
    defer _ = mlx.mlx_array_free(x_gu[1]);

    const gu_info = u32Vec(&.{ @intCast(inter), @intCast(hidden), act_mode });
    defer _ = mlx.mlx_array_free(gu_info);
    const act_lim = f32Vec(&.{act_limit});
    defer _ = mlx.mlx_array_free(act_lim);
    const gx_gu: c_int = @divTrunc(inter + 3, 4) * 64;
    const act_sh = [_]c_int{ n_pairs, inter };
    const act_flat = switch (gu_tier) {
        0 => try runKernel(try compile(&k_gu0pgu, "wsq_k39", &.{ "XG", "XU", "P0", "S", "L0", "IDX", "I", "LIM" }, K_GU0_PGU), &.{ x_gu[0], x_gu[1], gu_p0, gu_s, lut0, slot_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        1 => try runKernel(try compile(&k_gu1pgu, "wsq_k40", &.{ "XG", "XU", "P0", "P1", "S", "L1", "IDX", "I", "LIM" }, K_GU1_PGU), &.{ x_gu[0], x_gu[1], gu_p0, gu_p1, gu_s, lut1, slot_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        2 => try runKernel(try compile(&k_gu2pgu, "wsq_k41", &.{ "XG", "XU", "P0", "P1", "S", "L2", "IDX", "I", "LIM" }, K_GU2_PGU), &.{ x_gu[0], x_gu[1], gu_p0, gu_p1, gu_s, lut2, slot_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        else => return error.E3,
    };
    defer _ = mlx.mlx_array_free(act_flat);

    const d_pr = u32Vec(&.{ @intCast(inter), n_stages, 1, 6, 2, 1 });
    defer _ = mlx.mlx_array_free(d_pr);
    const krh = try compile(&k_er0h, "wsq_k10", &.{ "X", "CS", "R", "IDX", "P" }, K_ER0_H);
    const rot_d_sh = [_]c_int{ n_pairs, inter };
    const x_rd = try runKernelT(krh, &.{ act_flat, d_cs, d_r, slot_flat, d_pr }, &rot_d_sh, .float16, dt, nb_i * 64, n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_rd);

    const d_info = u32Vec(&.{ @intCast(hidden), @intCast(inter) });
    defer _ = mlx.mlx_array_free(d_info);
    const gx_d: c_int = @divTrunc(hidden + 3, 4) * 192;
    const out_sh = [_]c_int{ n_tok, hidden };
    return switch (d_tier) {
        0 => runKernelNoT(try compile(&k_dr0p6, "wsq_k42", &.{ "X", "P0", "S", "L0", "IDX", "SC", "I" }, K_DR0_PAR6), &.{ x_rd, d_p0, d_s, lut0, slot_flat, scores_flat, d_info }, &out_sh, .float32, gx_d, n_tok, 192, s),
        1 => runKernelNoT(try compile(&k_dr1p6, "wsq_k43", &.{ "X", "P0", "P1", "S", "L1", "IDX", "SC", "I" }, K_DR1_PAR6), &.{ x_rd, d_p0, d_p1, d_s, lut1, slot_flat, scores_flat, d_info }, &out_sh, .float32, gx_d, n_tok, 192, s),
        2 => runKernelNoT(try compile(&k_dr2p6, "wsq_k44", &.{ "X", "P0", "P1", "S", "L2", "IDX", "SC", "I" }, K_DR2_PAR6), &.{ x_rd, d_p0, d_p1, d_s, lut2, slot_flat, scores_flat, d_info }, &out_sh, .float32, gx_d, n_tok, 192, s),
        else => error.E3,
    };
}

/// Packed-GU single-bank pair outputs -> .{ d_out [n_pairs, hidden], inv_arr (valid iff sorted) }.
/// Automatically uses M5 BF16 NAX for large batches (n_pairs > 256) and fused packed decode for small batches.
pub fn packedBankPairs(
    x_pairs: mlx.mlx_array, // [n_pairs, hidden]
    slot_flat: mlx.mlx_array, // [n_pairs] uint32
    gu_tier: u8,
    gu_p0: mlx.mlx_array,
    gu_p1: mlx.mlx_array,
    gu_s: mlx.mlx_array,
    gu_cs: mlx.mlx_array,
    gu_r: mlx.mlx_array,
    d_tier: u8,
    d_p0: mlx.mlx_array,
    d_p1: mlx.mlx_array,
    d_s: mlx.mlx_array,
    d_cs: mlx.mlx_array,
    d_r: mlx.mlx_array,
    s_slots: c_int,
    n_pairs: c_int,
    hidden: c_int,
    inter: c_int,
    n_stages: u32,
    act_mode: u32,
    act_limit: f32,
    s: mlx.mlx_stream,
) !struct { d: mlx.mlx_array, inv: mlx.mlx_array } {
    try ensureLuts();
    const dt = mlx.mlx_array_dtype(x_pairs);
    const nb_h = @divExact(hidden, 128);
    const nb_i = @divExact(inter, 128);

    // M5 NAX fast path for prefill batches (n_pairs > 256, s_slots <= 512 so 2*s_slots <= 1024)
    if (n_pairs > 256 and (dt == .bfloat16 or dt == .float16) and naxSupported(s) and s_slots <= 512 and gu_tier <= 2 and d_tier <= 2) {
        var order_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(order_arr);
        var inv_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(inv_arr);
        var slot_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slot_s);
        try mlx.check(mlx.mlx_argsort_axis(&order_arr, slot_flat, 0, s));
        try mlx.check(mlx.mlx_argsort_axis(&inv_arr, order_arr, 0, s));
        try mlx.check(mlx.mlx_take_axis(&slot_s, slot_flat, order_arr, 0, s));

        const tl = try emitNaxTiles(slot_s, s_slots, n_pairs, 32, s);
        defer _ = mlx.mlx_array_free(tl[0]);
        defer _ = mlx.mlx_array_free(tl[1]);

        const pr_g = u32Vec(&.{ @intCast(hidden), n_stages, 1, 1, 2, 1, 2, 0 });
        defer _ = mlx.mlx_array_free(pr_g);
        const pr_u = u32Vec(&.{ @intCast(hidden), n_stages, 1, 1, 2, 1, 2, 1 });
        defer _ = mlx.mlx_array_free(pr_u);
        const pr_d = u32Vec(&.{ @intCast(inter), n_stages, 1, 1, 2, 1, 1, 0 });
        defer _ = mlx.mlx_array_free(pr_d);

        const info_g = u32Vec(&.{ @intCast(inter), @intCast(hidden), 2, 0 });
        defer _ = mlx.mlx_array_free(info_g);
        const info_u = u32Vec(&.{ @intCast(inter), @intCast(hidden), 2, 1 });
        defer _ = mlx.mlx_array_free(info_u);
        const info_d = u32Vec(&.{ @intCast(hidden), @intCast(inter), 1, 0 });
        defer _ = mlx.mlx_array_free(info_d);

        const g_flat = try moeProjNaxF(
            x_pairs, slot_flat, order_arr, tl[0], tl[1], gu_tier, gu_p0, gu_p1, gu_s, gu_cs, gu_r,
            info_g, pr_g, n_pairs, 1, s_slots, inter, hidden, n_stages, 2, true, false, s,
        );
        defer _ = mlx.mlx_array_free(g_flat);

        const u_flat = try moeProjNaxF(
            x_pairs, slot_flat, order_arr, tl[0], tl[1], gu_tier, gu_p0, gu_p1, gu_s, gu_cs, gu_r,
            info_u, pr_u, n_pairs, 1, s_slots, inter, hidden, n_stages, 2, true, false, s,
        );
        defer _ = mlx.mlx_array_free(u_flat);

        const act_info = u32Vec(&.{ @intCast(inter), act_mode });
        defer _ = mlx.mlx_array_free(act_info);
        const act_lim = f32Vec(&.{act_limit});
        defer _ = mlx.mlx_array_free(act_lim);
        const act_flat = try swigluAct(g_flat, u_flat, n_pairs, inter, act_info, act_lim, s);
        defer _ = mlx.mlx_array_free(act_flat);

        const d_sorted = try moeProjNaxF(
            act_flat, slot_s, order_arr, tl[0], tl[1], d_tier, d_p0, d_p1, d_s, d_cs, d_r,
            info_d, pr_d, n_pairs, 1, s_slots, hidden, inter, n_stages, 2, true, true, s,
        );
        return .{ .d = d_sorted, .inv = inv_arr };
    }

    // Small/medium batch OR non-NAX GPU path (M1-M4 fallback): fused packed GU + E* down (universal Metal 3.0+)
    const g_pr = u32Vec(&.{ @intCast(hidden), n_stages, 1, 1, 2, 1 });
    defer _ = mlx.mlx_array_free(g_pr);
    const krp = try compile2Hdr(&k_er0pgu, "wsq_k38", &.{ "X", "CS", "R", "IDX", "P" }, &.{ "YG", "YU" }, K_ER0_PGU);
    const rot_gu_sh = [_]c_int{ n_pairs, hidden };
    const x_gu = try runKernel2T(krp, &.{ x_pairs, gu_cs, gu_r, slot_flat, g_pr }, &rot_gu_sh, .float16, dt, nb_h * 64, 2 * n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_gu[0]);
    defer _ = mlx.mlx_array_free(x_gu[1]);

    const gu_info = u32Vec(&.{ @intCast(inter), @intCast(hidden), act_mode });
    defer _ = mlx.mlx_array_free(gu_info);
    const act_lim = f32Vec(&.{act_limit});
    defer _ = mlx.mlx_array_free(act_lim);
    const gx_gu: c_int = @divTrunc(inter + 3, 4) * 64;
    const act_sh = [_]c_int{ n_pairs, inter };
    const act_flat = switch (gu_tier) {
        0 => try runKernel(try compile(&k_gu0pgu, "wsq_k39", &.{ "XG", "XU", "P0", "S", "L0", "IDX", "I", "LIM" }, K_GU0_PGU), &.{ x_gu[0], x_gu[1], gu_p0, gu_s, lut0, slot_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        1 => try runKernel(try compile(&k_gu1pgu, "wsq_k40", &.{ "XG", "XU", "P0", "P1", "S", "L1", "IDX", "I", "LIM" }, K_GU1_PGU), &.{ x_gu[0], x_gu[1], gu_p0, gu_p1, gu_s, lut1, slot_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        2 => try runKernel(try compile(&k_gu2pgu, "wsq_k41", &.{ "XG", "XU", "P0", "P1", "S", "L2", "IDX", "I", "LIM" }, K_GU2_PGU), &.{ x_gu[0], x_gu[1], gu_p0, gu_p1, gu_s, lut2, slot_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        else => return error.E3,
    };
    defer _ = mlx.mlx_array_free(act_flat);

    const d_pr = u32Vec(&.{ @intCast(inter), n_stages, 1, 1, 2, 1 });
    defer _ = mlx.mlx_array_free(d_pr);
    const krh = try compile(&k_er0h, "wsq_k10", &.{ "X", "CS", "R", "IDX", "P" }, K_ER0_H);
    const rot_d_sh = [_]c_int{ n_pairs, inter };
    const x_rd = try runKernelT(krh, &.{ act_flat, d_cs, d_r, slot_flat, d_pr }, &rot_d_sh, .float16, dt, nb_i * 64, n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_rd);

    const d_info = u32Vec(&.{ @intCast(hidden), @intCast(inter), 4 });
    defer _ = mlx.mlx_array_free(d_info);
    const gx_d: c_int = @divTrunc(hidden + 3, 4) * 64;
    const out_sh = [_]c_int{ n_pairs, hidden };
    const d_flat = switch (d_tier) {
        0 => try runKernel(try compile(&k_e0, "wsq_k11", &.{ "X", "P0", "S", "L0", "IDX", "I" }, K_E0), &.{ x_rd, d_p0, d_s, lut0, slot_flat, d_info }, &out_sh, .float32, gx_d, n_pairs, 64, s),
        1 => try runKernel(try compile(&k_e1, "wsq_k12", &.{ "X", "P0", "P1", "S", "L1", "IDX", "I" }, K_E1), &.{ x_rd, d_p0, d_p1, d_s, lut1, slot_flat, d_info }, &out_sh, .float32, gx_d, n_pairs, 64, s),
        2 => try runKernel(try compile(&k_e2, "wsq_k13", &.{ "X", "P0", "P1", "S", "L2", "IDX", "I" }, K_E2), &.{ x_rd, d_p0, d_p1, d_s, lut2, slot_flat, d_info }, &out_sh, .float32, gx_d, n_pairs, 64, s),
        else => return error.E3,
    };
    return .{ .d = d_flat, .inv = .{} };
}

/// Deterministic weighted scatter-accumulate into [n_tok, hidden] float32.
pub fn accScatterF32(
    prev: mlx.mlx_array, // valid [n_tok, hidden] f32 if has_prev, else dummy [1] f32
    has_prev: bool,
    d_out: mlx.mlx_array, // [n_pairs, hidden]
    inv_arr: mlx.mlx_array, // valid [n_pairs] uint32 if use_inv, else dummy [1] uint32
    use_inv: bool,
    trows: mlx.mlx_array, // [n_tok, K+1] int32
    twts: mlx.mlx_array, // [n_tok, K] float32
    n_tok: c_int,
    hidden: c_int,
    top_k: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const outs = [_][*:0]const u8{"Y"};
    const k = try compile2(&k_accf32, "wsq_k45", &.{ "PREV", "D", "INV", "TROWS", "TWTS", "I" }, &outs, K_ACC_F32);
    const info = u32Vec(&.{ @intCast(hidden), if (use_inv) 1 else 0, if (has_prev) 1 else 0, top_k });
    defer _ = mlx.mlx_array_free(info);
    const tx: c_int = @min(hidden, 256);
    const gx: c_int = @divTrunc(hidden + tx - 1, tx) * tx;
    const out_sh = [_]c_int{ n_tok, hidden };
    return runKernelNoT(k, &.{ prev, d_out, inv_arr, trows, twts, info }, &out_sh, .float32, gx, n_tok, tx, s);
}

/// 3-Bank Packed-GU decode Stage 1 (Gate + Up + SwiGLU -> [n_pairs, inter] dt).
/// Enables overlapping GPU Gate/Up compute with NVMe Down reads!
pub fn packedBankDecodeGu3(
    x_in: mlx.mlx_array,
    slot_flat: mlx.mlx_array,
    gu_tier: u8,
    b0: *const [10]mlx.mlx_array,
    b1: *const [10]mlx.mlx_array,
    b2: *const [10]mlx.mlx_array,
    n_pairs: c_int,
    hidden: c_int,
    inter: c_int,
    n_stages: u32,
    act_mode: u32,
    act_limit: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    try ensureLuts();
    const dt = mlx.mlx_array_dtype(x_in);
    const nb_h = @divExact(hidden, 128);

    const g_pr = u32Vec(&.{ @intCast(hidden), n_stages, 1, 6, 2, 0 });
    defer _ = mlx.mlx_array_free(g_pr);
    const krp = try compile2Hdr(&k_er0pgu3, "wsq_k46", &.{ "X", "CS0", "R0", "CS1", "R1", "CS2", "R2", "IDX", "P" }, &.{ "YG", "YU" }, K_ER0_PGU3);
    const rot_gu_sh = [_]c_int{ n_pairs, hidden };
    const x_gu = try runKernel2T(krp, &.{ x_in, b0[3], b0[4], b1[3], b1[4], b2[3], b2[4], slot_flat, g_pr }, &rot_gu_sh, .float16, dt, nb_h * 64, 2 * n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_gu[0]);
    defer _ = mlx.mlx_array_free(x_gu[1]);

    const gu_info = u32Vec(&.{ @intCast(inter), @intCast(hidden), act_mode });
    defer _ = mlx.mlx_array_free(gu_info);
    const act_lim = f32Vec(&.{act_limit});
    defer _ = mlx.mlx_array_free(act_lim);
    const gx_gu: c_int = @divTrunc(inter + 3, 4) * 64;
    const act_sh = [_]c_int{ n_pairs, inter };
    return switch (gu_tier) {
        0 => runKernel(try compile(&k_gu0pgu3, "wsq_k47", &.{ "XG", "XU", "P0_0", "S0", "P0_1", "S1", "P0_2", "S2", "L0", "IDX", "I", "LIM" }, K_GU0_PGU3), &.{ x_gu[0], x_gu[1], b0[0], b0[2], b1[0], b1[2], b2[0], b2[2], lut0, slot_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        1 => runKernel(try compile(&k_gu1pgu3, "wsq_k48", &.{ "XG", "XU", "P0_0", "P1_0", "S0", "P0_1", "P1_1", "S1", "P0_2", "P1_2", "S2", "L1", "IDX", "I", "LIM" }, K_GU1_PGU3), &.{ x_gu[0], x_gu[1], b0[0], b0[1], b0[2], b1[0], b1[1], b1[2], b2[0], b2[1], b2[2], lut1, slot_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        2 => runKernel(try compile(&k_gu2pgu3, "wsq_k49", &.{ "XG", "XU", "P0_0", "P1_0", "S0", "P0_1", "P1_1", "S1", "P0_2", "P1_2", "S2", "L2", "IDX", "I", "LIM" }, K_GU2_PGU3), &.{ x_gu[0], x_gu[1], b0[0], b0[1], b0[2], b1[0], b1[1], b1[2], b2[0], b2[1], b2[2], lut2, slot_flat, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        else => error.E3,
    };
}

/// 3-Bank Packed-GU decode Stage 2 (Down rotate + 6-SG Fused Down + Weighted Reduction -> [n_tok, hidden] float32).
pub fn packedBankDecodeDown3(
    act_flat: mlx.mlx_array,
    slot_flat: mlx.mlx_array,
    scores_flat: mlx.mlx_array,
    d_tier: u8,
    b0: *const [10]mlx.mlx_array,
    b1: *const [10]mlx.mlx_array,
    b2: *const [10]mlx.mlx_array,
    n_tok: c_int,
    n_pairs: c_int,
    hidden: c_int,
    inter: c_int,
    n_stages: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    try ensureLuts();
    const dt = mlx.mlx_array_dtype(act_flat);
    const nb_i = @divExact(inter, 128);

    const d_pr = u32Vec(&.{ @intCast(inter), n_stages, 1, 6, 2, 1 });
    defer _ = mlx.mlx_array_free(d_pr);
    const krh = try compile(&k_er0h3, "wsq_k50", &.{ "X", "CS0", "R0", "CS1", "R1", "CS2", "R2", "IDX", "P" }, K_ER0_H3);
    const rot_d_sh = [_]c_int{ n_pairs, inter };
    const x_rd = try runKernelT(krh, &.{ act_flat, b0[8], b0[9], b1[8], b1[9], b2[8], b2[9], slot_flat, d_pr }, &rot_d_sh, .float16, dt, nb_i * 64, n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_rd);

    const d_info = u32Vec(&.{ @intCast(hidden), @intCast(inter) });
    defer _ = mlx.mlx_array_free(d_info);
    const gx_d: c_int = @divTrunc(hidden + 3, 4) * 192;
    const out_sh = [_]c_int{ n_tok, hidden };
    return switch (d_tier) {
        0 => runKernelNoT(try compile(&k_dr0p6_3, "wsq_k51", &.{ "X", "P0_0", "S0", "P0_1", "S1", "P0_2", "S2", "L0", "IDX", "SC", "I" }, K_DR0_PAR6_3), &.{ x_rd, b0[5], b0[7], b1[5], b1[7], b2[5], b2[7], lut0, slot_flat, scores_flat, d_info }, &out_sh, .float32, gx_d, n_tok, 192, s),
        1 => runKernelNoT(try compile(&k_dr1p6_3, "wsq_k52", &.{ "X", "P0_0", "P1_0", "S0", "P0_1", "P1_1", "S1", "P0_2", "P1_2", "S2", "L1", "IDX", "SC", "I" }, K_DR1_PAR6_3), &.{ x_rd, b0[5], b0[6], b0[7], b1[5], b1[6], b1[7], b2[5], b2[6], b2[7], lut1, slot_flat, scores_flat, d_info }, &out_sh, .float32, gx_d, n_tok, 192, s),
        2 => runKernelNoT(try compile(&k_dr2p6_3, "wsq_k53", &.{ "X", "P0_0", "P1_0", "S0", "P0_1", "P1_1", "S1", "P0_2", "P1_2", "S2", "L2", "IDX", "SC", "I" }, K_DR2_PAR6_3), &.{ x_rd, b0[5], b0[6], b0[7], b1[5], b1[6], b1[7], b2[5], b2[6], b2[7], lut2, slot_flat, scores_flat, d_info }, &out_sh, .float32, gx_d, n_tok, 192, s),
        else => error.E3,
    };
}

/// Pre-sorted single-bank prefill state handed from Gate/Up stage to Down stage (enables waitGu/waitDown overlap).
pub const PairsGuState = struct {
    act: mlx.mlx_array = .{},
    tiles: mlx.mlx_array = .{},
    tcnt: mlx.mlx_array = .{},
    use_nax: bool = false,

    pub fn deinit(self: *PairsGuState) void {
        if (self.act.ctx != null) _ = mlx.mlx_array_free(self.act);
        if (self.tiles.ctx != null) _ = mlx.mlx_array_free(self.tiles);
        if (self.tcnt.ctx != null) _ = mlx.mlx_array_free(self.tcnt);
        self.* = .{};
    }
};

/// Single-bank prefill Stage 1 on CPU-bucket-sorted pairs (ZERO GPU argsort, lower NAX cutoff >= 64).
pub fn packedBankPairsGuSorted(
    x_pairs: mlx.mlx_array, // [n_pairs, hidden] already ordered by slot_sorted
    slot_sorted: mlx.mlx_array, // [n_pairs] uint32 sorted non-decreasing
    gu_tier: u8,
    gu_p0: mlx.mlx_array,
    gu_p1: mlx.mlx_array,
    gu_s: mlx.mlx_array,
    gu_cs: mlx.mlx_array,
    gu_r: mlx.mlx_array,
    d_tier: u8,
    s_slots: c_int,
    n_pairs: c_int,
    n_unique_slots: c_int,
    hidden: c_int,
    inter: c_int,
    n_stages: u32,
    act_mode: u32,
    act_limit: f32,
    gu_shared_rot: bool,
    s: mlx.mlx_stream,
) !PairsGuState {
    try ensureLuts();
    const dt = mlx.mlx_array_dtype(x_pairs);
    const nb_h = @divExact(hidden, 128);

    const use_nax = (n_pairs >= 64 and (n_pairs >= 2 * n_unique_slots or n_pairs > 256) and
        (dt == .bfloat16 or dt == .float16) and naxSupported(s) and s_slots <= 1024 and gu_tier <= 2 and d_tier <= 2);

    if (use_nax) {
        const tl = try emitNaxTiles(slot_sorted, s_slots, n_pairs, 32, s);
        errdefer _ = mlx.mlx_array_free(tl[0]);
        errdefer _ = mlx.mlx_array_free(tl[1]);

        const pr_g = u32Vec(&.{ @intCast(hidden), n_stages, 1, 1, 2, 1, 2, 0 });
        defer _ = mlx.mlx_array_free(pr_g);
        const info_g = u32Vec(&.{ @intCast(inter), @intCast(hidden), 2, 0 });
        defer _ = mlx.mlx_array_free(info_g);
        const info_u = u32Vec(&.{ @intCast(inter), @intCast(hidden), 2, 1 });
        defer _ = mlx.mlx_array_free(info_u);

        const rot_sh = [_]c_int{ n_pairs, hidden };
        const xg_rot = try runKernel(try compile(&k_er0, "wsq_k09", &.{ "X", "CS", "R", "IDX", "P" }, K_ER0), &.{ x_pairs, gu_cs, gu_r, slot_sorted, pr_g }, &rot_sh, dt, nb_h * 64, n_pairs, 64, s);
        defer _ = mlx.mlx_array_free(xg_rot);

        const max_tiles: c_int = s_slots + @divTrunc(n_pairs + 31, 32);
        const n_blocks: c_int = @divTrunc(inter + 63, 64);
        const out_sh = [_]c_int{ n_pairs, inter };
        const g_flat = switch (gu_tier) {
            0 => try runKernel(try compileNax(&k_nax0, "wsq_k34", &.{ "X", "P0", "S", "L0", "TILES", "TCNT", "I" }, K_NAX_T0), &.{ xg_rot, gu_p0, gu_s, lut0, tl[0], tl[1], info_g }, &out_sh, dt, n_blocks * 64, max_tiles, 64, s),
            1 => try runKernel(try compileNax(&k_nax1, "wsq_k35", &.{ "X", "P0", "P1", "S", "L1", "TILES", "TCNT", "I" }, K_NAX_T1), &.{ xg_rot, gu_p0, gu_p1, gu_s, lut1, tl[0], tl[1], info_g }, &out_sh, dt, n_blocks * 64, max_tiles, 64, s),
            2 => try runKernel(try compileNax(&k_nax2, "wsq_k36", &.{ "X", "P0", "P1", "S", "L2", "TILES", "TCNT", "I" }, K_NAX_T2), &.{ xg_rot, gu_p0, gu_p1, gu_s, lut2, tl[0], tl[1], info_g }, &out_sh, dt, n_blocks * 64, max_tiles, 64, s),
            else => return error.E3,
        };
        defer _ = mlx.mlx_array_free(g_flat);

        var xu_own: mlx.mlx_array = .{};
        defer if (xu_own.ctx != null) {
            _ = mlx.mlx_array_free(xu_own);
        };
        const xu_rot = if (gu_shared_rot) xg_rot else blk: {
            const pr_u = u32Vec(&.{ @intCast(hidden), n_stages, 1, 1, 2, 1, 2, 1 });
            defer _ = mlx.mlx_array_free(pr_u);
            xu_own = try runKernel(try compile(&k_er0, "wsq_k09", &.{ "X", "CS", "R", "IDX", "P" }, K_ER0), &.{ x_pairs, gu_cs, gu_r, slot_sorted, pr_u }, &rot_sh, dt, nb_h * 64, n_pairs, 64, s);
            break :blk xu_own;
        };
        const u_flat = switch (gu_tier) {
            0 => try runKernel(try compileNax(&k_nax0, "wsq_k34", &.{ "X", "P0", "S", "L0", "TILES", "TCNT", "I" }, K_NAX_T0), &.{ xu_rot, gu_p0, gu_s, lut0, tl[0], tl[1], info_u }, &out_sh, dt, n_blocks * 64, max_tiles, 64, s),
            1 => try runKernel(try compileNax(&k_nax1, "wsq_k35", &.{ "X", "P0", "P1", "S", "L1", "TILES", "TCNT", "I" }, K_NAX_T1), &.{ xu_rot, gu_p0, gu_p1, gu_s, lut1, tl[0], tl[1], info_u }, &out_sh, dt, n_blocks * 64, max_tiles, 64, s),
            2 => try runKernel(try compileNax(&k_nax2, "wsq_k36", &.{ "X", "P0", "P1", "S", "L2", "TILES", "TCNT", "I" }, K_NAX_T2), &.{ xu_rot, gu_p0, gu_p1, gu_s, lut2, tl[0], tl[1], info_u }, &out_sh, dt, n_blocks * 64, max_tiles, 64, s),
            else => return error.E3,
        };
        defer _ = mlx.mlx_array_free(u_flat);

        const act_info = u32Vec(&.{ @intCast(inter), act_mode });
        defer _ = mlx.mlx_array_free(act_info);
        const act_lim = f32Vec(&.{act_limit});
        defer _ = mlx.mlx_array_free(act_lim);
        const act_flat = try swigluAct(g_flat, u_flat, n_pairs, inter, act_info, act_lim, s);
        return .{ .act = act_flat, .tiles = tl[0], .tcnt = tl[1], .use_nax = true };
    }

    const g_pr = u32Vec(&.{ @intCast(hidden), n_stages, 1, 1, 2, 1 });
    defer _ = mlx.mlx_array_free(g_pr);
    const krp = try compile2Hdr(&k_er0pgu, "wsq_k38", &.{ "X", "CS", "R", "IDX", "P" }, &.{ "YG", "YU" }, K_ER0_PGU);
    const rot_gu_sh = [_]c_int{ n_pairs, hidden };
    const x_gu = try runKernel2T(krp, &.{ x_pairs, gu_cs, gu_r, slot_sorted, g_pr }, &rot_gu_sh, .float16, dt, nb_h * 64, 2 * n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_gu[0]);
    defer _ = mlx.mlx_array_free(x_gu[1]);

    const gu_info = u32Vec(&.{ @intCast(inter), @intCast(hidden), act_mode });
    defer _ = mlx.mlx_array_free(gu_info);
    const act_lim = f32Vec(&.{act_limit});
    defer _ = mlx.mlx_array_free(act_lim);
    const gx_gu: c_int = @divTrunc(inter + 3, 4) * 64;
    const act_sh = [_]c_int{ n_pairs, inter };
    const act_flat = switch (gu_tier) {
        0 => try runKernel(try compile(&k_gu0pgu, "wsq_k39", &.{ "XG", "XU", "P0", "S", "L0", "IDX", "I", "LIM" }, K_GU0_PGU), &.{ x_gu[0], x_gu[1], gu_p0, gu_s, lut0, slot_sorted, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        1 => try runKernel(try compile(&k_gu1pgu, "wsq_k40", &.{ "XG", "XU", "P0", "P1", "S", "L1", "IDX", "I", "LIM" }, K_GU1_PGU), &.{ x_gu[0], x_gu[1], gu_p0, gu_p1, gu_s, lut1, slot_sorted, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        2 => try runKernel(try compile(&k_gu2pgu, "wsq_k41", &.{ "XG", "XU", "P0", "P1", "S", "L2", "IDX", "I", "LIM" }, K_GU2_PGU), &.{ x_gu[0], x_gu[1], gu_p0, gu_p1, gu_s, lut2, slot_sorted, gu_info, act_lim }, &act_sh, dt, gx_gu, n_pairs, 64, s),
        else => return error.E3,
    };
    return .{ .act = act_flat, .use_nax = false };
}

/// Single-bank prefill Stage 2 on CPU-bucket-sorted pairs -> d_out [n_pairs, hidden].
pub fn packedBankPairsDownSorted(
    gu_st: *const PairsGuState,
    slot_sorted: mlx.mlx_array,
    d_tier: u8,
    d_p0: mlx.mlx_array,
    d_p1: mlx.mlx_array,
    d_s: mlx.mlx_array,
    d_cs: mlx.mlx_array,
    d_r: mlx.mlx_array,
    s_slots: c_int,
    n_pairs: c_int,
    hidden: c_int,
    inter: c_int,
    n_stages: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    try ensureLuts();
    const dt = mlx.mlx_array_dtype(gu_st.act);
    const nb_i = @divExact(inter, 128);

    if (gu_st.use_nax) {
        const pr_d = u32Vec(&.{ @intCast(inter), n_stages, 1, 1, 2, 1, 1, 0 });
        defer _ = mlx.mlx_array_free(pr_d);
        const info_d = u32Vec(&.{ @intCast(hidden), @intCast(inter), 1, 0 });
        defer _ = mlx.mlx_array_free(info_d);
        return moeProjNaxF(
            gu_st.act, slot_sorted, slot_sorted, gu_st.tiles, gu_st.tcnt, d_tier, d_p0, d_p1, d_s, d_cs, d_r,
            info_d, pr_d, n_pairs, 1, s_slots, hidden, inter, n_stages, 2, true, true, s,
        );
    }

    const d_pr = u32Vec(&.{ @intCast(inter), n_stages, 1, 1, 2, 1 });
    defer _ = mlx.mlx_array_free(d_pr);
    const krh = try compile(&k_er0h, "wsq_k10", &.{ "X", "CS", "R", "IDX", "P" }, K_ER0_H);
    const rot_d_sh = [_]c_int{ n_pairs, inter };
    const x_rd = try runKernelT(krh, &.{ gu_st.act, d_cs, d_r, slot_sorted, d_pr }, &rot_d_sh, .float16, dt, nb_i * 64, n_pairs, 64, s);
    defer _ = mlx.mlx_array_free(x_rd);

    const d_info = u32Vec(&.{ @intCast(hidden), @intCast(inter), 4 });
    defer _ = mlx.mlx_array_free(d_info);
    const gx_d: c_int = @divTrunc(hidden + 3, 4) * 64;
    const out_sh = [_]c_int{ n_pairs, hidden };
    return switch (d_tier) {
        0 => runKernel(try compile(&k_e0, "wsq_k11", &.{ "X", "P0", "S", "L0", "IDX", "I" }, K_E0), &.{ x_rd, d_p0, d_s, lut0, slot_sorted, d_info }, &out_sh, .float32, gx_d, n_pairs, 64, s),
        1 => runKernel(try compile(&k_e1, "wsq_k12", &.{ "X", "P0", "P1", "S", "L1", "IDX", "I" }, K_E1), &.{ x_rd, d_p0, d_p1, d_s, lut1, slot_sorted, d_info }, &out_sh, .float32, gx_d, n_pairs, 64, s),
        2 => runKernel(try compile(&k_e2, "wsq_k13", &.{ "X", "P0", "P1", "S", "L2", "IDX", "I" }, K_E2), &.{ x_rd, d_p0, d_p1, d_s, lut2, slot_sorted, d_info }, &out_sh, .float32, gx_d, n_pairs, 64, s),
        else => error.E3,
    };
}
