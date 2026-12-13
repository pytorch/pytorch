# mypy: allow-untyped-defs
"""Bounded-workspace CPU FlexAttention forward and backward templates."""

import contextlib
import math
from unittest.mock import patch

from ..utils import parallel_num_threads
from ..virtualized import V
from .cpp_flex_attention_template import CppFlexAttentionTemplate
from .cpp_template import CppTemplate


SOURCE = r"""
{{template.header().getvalue()}}
#include <ATen/Parallel.h>
#include <ATen/native/CPUBlas.h>
#include <vector>
#include <cmath>
#include <limits>
extern "C"
{{kernel.def_kernel(inputs=inputs, outputs={"packed": output})}}
{
  using scalar_t = {{kernel.dtype(query)}};
  using accum_t = {{kernel.dtype(output)}};
  constexpr int64_t TILE = {{tile}}, QTILE = {{q_tile}};
  constexpr accum_t LN2 = 0.69314718055994530942;
  const int64_t B = {{kernel.size(query, 0)}}, H = {{kernel.size(query, 1)}};
  const int64_t M = {{kernel.size(query, 2)}}, D = {{kernel.size(query, 3)}};
  const int64_t BK = {{kernel.size(key, 0)}}, HK = {{kernel.size(key, 1)}};
  const int64_t N = {{kernel.size(key, 2)}}, DV = {{kernel.size(value, 3)}};
  const int64_t QSIZE = B*H*M*D, KSIZE = BK*HK*N*D;
  auto qp = {{template.ptr(kernel, query)}}, kp = {{template.ptr(kernel, key)}}, vp = {{template.ptr(kernel, value)}};
  auto result = {{template.ptr(kernel, output)}};
  auto qi = [&](int64_t b, int64_t h, int64_t m, int64_t d) {
    return b*{{kernel.stride(query, 0)}} + h*{{kernel.stride(query, 1)}} + m*{{kernel.stride(query, 2)}} + d*{{kernel.stride(query, 3)}};
  };
  auto ki = [&](int64_t b, int64_t h, int64_t n, int64_t d) {
    return b*{{kernel.stride(key, 0)}} + h*{{kernel.stride(key, 1)}} + n*{{kernel.stride(key, 2)}} + d*{{kernel.stride(key, 3)}};
  };
  auto vi = [&](int64_t b, int64_t h, int64_t n, int64_t d) {
    return b*{{kernel.stride(value, 0)}} + h*{{kernel.stride(value, 1)}} + n*{{kernel.stride(value, 2)}} + d*{{kernel.stride(value, 3)}};
  };
  // A tile lies entirely inside one sparse block. Full blocks need no mask_mod.
  auto block_kind = [&](int64_t b, int64_t h, int64_t m, int64_t n) {
    const int64_t mb = b % {{kernel.size(counts, 0)}}, mh = h % {{kernel.size(counts, 1)}};
    const int64_t row = m / {{q_block}}, col = n / {{kv_block}};
    auto count = {{template.ptr(kernel, counts)}}[mb*{{kernel.stride(counts, 0)}} + mh*{{kernel.stride(counts, 1)}} + row*{{kernel.stride(counts, 2)}}];
    const int64_t base = mb*{{kernel.stride(indices, 0)}} + mh*{{kernel.stride(indices, 1)}} + row*{{kernel.stride(indices, 2)}};
    for (int64_t j=0; j<count; ++j)
      if ({{template.ptr(kernel, indices)}}[base+j*{{kernel.stride(indices, 3)}}] == col) return 1;
{% if full_counts is not none %}
    count = {{template.ptr(kernel, full_counts)}}[mb*{{kernel.stride(full_counts, 0)}} + mh*{{kernel.stride(full_counts, 1)}} + row*{{kernel.stride(full_counts, 2)}}];
    const int64_t full_base = mb*{{kernel.stride(full_indices, 0)}} + mh*{{kernel.stride(full_indices, 1)}} + row*{{kernel.stride(full_indices, 2)}};
    for (int64_t j=0; j<count; ++j)
      if ({{template.ptr(kernel, full_indices)}}[full_base+j*{{kernel.stride(full_indices, 3)}}] == col) return 2;
{% endif %}
    return 0;
  };
  const int64_t blas_left_size=std::max(QTILE*std::max(D,DV),TILE*QTILE);
  const int64_t blas_size=blas_left_size+TILE*std::max(D,DV);
  // BRGEMM is exported for generated CPU kernels. Transpose/scale only the
  // small operand tiles that need it, using workspace private to each worker.
  auto mm = [&](bool ta,bool tb,int64_t rows,int64_t cols,int64_t inner,
                const accum_t* a,int64_t lda,const accum_t* b,int64_t ldb,
                accum_t* c,int64_t ldc,accum_t alpha,accum_t beta,accum_t* workspace) {
    if (ta || alpha != 1) {
      for (int64_t i=0;i<rows;++i)
      for (int64_t k=0;k<inner;++k) workspace[i*inner+k]=alpha*a[ta?k*lda+i:i*lda+k];
      a=workspace;lda=inner;
    }
    if (tb) {
      auto packed=workspace+blas_left_size;
      for (int64_t k=0;k<inner;++k)
      for (int64_t j=0;j<cols;++j) packed[k*cols+j]=b[j*ldb+k];
      b=packed;ldb=cols;
    }
    at::native::cpublas::brgemm(rows,cols,inner,lda,ldb,ldc,beta!=0,a,b,c,false);
  };
  const int64_t scratch_size=(D+DV)*(TILE+QTILE);
  // Pack the key tile across columns for CPU BLAS. Reuse each packed tile
  // across the query rows, keeping the temporary matrices independent of
  // the full query and key sequence lengths.
  auto scores = [&](int64_t b, int64_t h, int64_t m, int64_t n,
                    int64_t cur_qSplitSize, int64_t cur_kvSplitSize,
                    accum_t* raw, accum_t* modified, bool* allowed, accum_t* scratch, accum_t* blas) {
    const int64_t kb = BK == 1 ? 0 : b, kh = h / (H/HK);
    int64_t positions[TILE], queries[QTILE];
    for (int64_t j=0; j<cur_kvSplitSize; ++j) positions[j]=n+j;
    for (int64_t i=0; i<cur_qSplitSize; ++i) queries[i]=m+i;
    std::fill(allowed, allowed+cur_qSplitSize*cur_kvSplitSize, true);
    for (int64_t d=0; d<D; ++d) {
      #pragma omp simd
      for (int64_t j=0; j<cur_kvSplitSize; ++j)
        scratch[d*TILE+j]=accum_t(kp[ki(kb,kh,n+j,d)]);
    }
    auto packed_q=scratch+(D+DV)*TILE;
    for (int64_t i=0;i<cur_qSplitSize;++i)
    for (int64_t d=0;d<D;++d) packed_q[i*D+d]=accum_t(qp[qi(b,h,m+i,d)]);
    mm(false,false,cur_qSplitSize,cur_kvSplitSize,D,packed_q,D,scratch,TILE,
       raw,cur_kvSplitSize,accum_t({{scale}}),0,blas);
    auto in_ptr0 = raw;
    auto in_ptr1 = &b; auto in_ptr2 = &h; auto in_ptr3 = queries; auto in_ptr4 = positions;
    {{template.mod_code("score", "modified", kernel)}}
    if (block_kind(b,h,m,n) == 1) {
      {{template.mod_code("mask", "allowed", kernel)}}
    }
    for (int64_t i=0; i<cur_qSplitSize*cur_kvSplitSize; ++i)
      if (!allowed[i]) modified[i] = -std::numeric_limits<accum_t>::infinity();
  };
  const int64_t MT=(M+QTILE-1)/QTILE;
{% if not backward %}
  // Each query row owns its output and performs an online softmax over KV tiles.
  at::parallel_for(0, B*H*MT, 1, [&](int64_t begin, int64_t end) {
    std::vector<accum_t> numerator(QTILE*DV), scratch(scratch_size), blas(blas_size);
    accum_t raw[QTILE*TILE], modified[QTILE*TILE], maximum[QTILE], sum[QTILE];
    bool allowed[QTILE*TILE];
    for (int64_t t=begin; t<end; ++t) {
      const int64_t m=(t%MT)*QTILE,h=(t/MT)%H,b=t/(MT*H),kb=BK==1?0:b,kh=h/(H/HK);
      const int64_t rows=std::min(QTILE,M-m);
      std::fill(numerator.begin(), numerator.end(), accum_t(0));
      std::fill(maximum,maximum+rows,-std::numeric_limits<accum_t>::infinity());
      std::fill(sum,sum+rows,accum_t(0));
      for (int64_t n=0; n<N; n+=TILE) {
        if (!block_kind(b,h,m,n)) continue;
        const int64_t width=std::min(TILE,N-n);
        scores(b,h,m,n,rows,width,raw,modified,allowed,scratch.data(),blas.data());
        for (int64_t i=0;i<rows;++i) {
          accum_t next=maximum[i];
          for (int64_t j=0;j<width;++j) next=std::max(next,modified[i*width+j]);
          if (next == -std::numeric_limits<accum_t>::infinity()) {
            std::fill(raw+i*width,raw+(i+1)*width,accum_t(0));
            continue;
          }
          const accum_t correction=std::exp(maximum[i]-next);
          sum[i] *= correction;
          #pragma omp simd
          for (int64_t d=0;d<DV;++d) numerator[i*DV+d] *= correction;
          at::vec::map<accum_t>(
              [next](at::vec::Vectorized<accum_t> x) {
                return (x-at::vec::Vectorized<accum_t>(next)).exp_u20();
              }, raw+i*width, modified+i*width, width);
          for (int64_t j=0;j<width;++j) {
            const accum_t p=raw[i*width+j];
            sum[i] += p;
          }
          maximum[i]=next;
        }
        auto packed_v=scratch.data()+D*TILE;
        for (int64_t d=0;d<DV;++d)
        for (int64_t j=0;j<width;++j) packed_v[d*TILE+j]=accum_t(vp[vi(kb,kh,n+j,d)]);
        mm(false,true,rows,DV,width,raw,width,packed_v,TILE,numerator.data(),DV,1,1,blas.data());
      }
      for (int64_t i=0;i<rows;++i) {
        const int64_t r=(b*H+h)*M+m+i;
        for (int64_t d=0;d<DV;++d) result[r*DV+d] = sum[i]==0 ? 0 : numerator[i*DV+d]/sum[i];
        result[B*H*M*DV+r] = sum[i]==0 ? -std::numeric_limits<accum_t>::infinity() : (maximum[i]+std::log(sum[i]))/LN2;
      }
    }
    at::native::cpublas::brgemm_release(false);
  });
{% else %}
  auto op = {{template.ptr(kernel, out)}};
  auto gp = {{template.ptr(kernel, grad_out)}};
  auto lp = {{template.ptr(kernel, lse)}};
  auto glp = {{template.ptr(kernel, grad_lse)}};
  auto oi = [&](int64_t b,int64_t h,int64_t m,int64_t d) {
    return b*{{kernel.stride(out,0)}}+h*{{kernel.stride(out,1)}}+m*{{kernel.stride(out,2)}}+d*{{kernel.stride(out,3)}};
  };
  auto gi = [&](int64_t b,int64_t h,int64_t m,int64_t d) {
    return b*{{kernel.stride(grad_out,0)}}+h*{{kernel.stride(grad_out,1)}}+m*{{kernel.stride(grad_out,2)}}+d*{{kernel.stride(grad_out,3)}};
  };
  auto li = [&](int64_t b,int64_t h,int64_t m) {
    return b*{{kernel.stride(lse,0)}}+h*{{kernel.stride(lse,1)}}+m*{{kernel.stride(lse,2)}};
  };
  auto gli = [&](int64_t b,int64_t h,int64_t m) {
    return b*{{kernel.stride(grad_lse,0)}}+h*{{kernel.stride(grad_lse,1)}}+m*{{kernel.stride(grad_lse,2)}};
  };
  std::vector<accum_t> delta(B*H*M);
  auto derivative = [&](int64_t b,int64_t h,int64_t m,int64_t n,
                        int64_t cur_qSplitSize,int64_t cur_kvSplitSize,
                        accum_t* raw,accum_t* modified,accum_t* probability,accum_t* dscore,accum_t* scratch,accum_t* blas) {
    bool allowed[QTILE*TILE]; accum_t dpost[QTILE*TILE];
    int64_t positions[TILE],queries[QTILE];
    scores(b,h,m,n,cur_qSplitSize,cur_kvSplitSize,raw,modified,allowed,scratch,blas);
    const int64_t kb=BK==1?0:b,kh=h/(H/HK);
    for (int64_t j=0;j<cur_kvSplitSize;++j) positions[j]=n+j;
    accum_t* packed_v=scratch+D*TILE;
    accum_t* packed_grad=scratch+(D+DV)*TILE+QTILE*D;
    for (int64_t d=0;d<DV;++d)
    for (int64_t j=0;j<cur_kvSplitSize;++j) packed_v[d*TILE+j]=accum_t(vp[vi(kb,kh,n+j,d)]);
    for (int64_t i=0;i<cur_qSplitSize;++i)
    for (int64_t d=0;d<DV;++d) packed_grad[i*DV+d]=accum_t(gp[gi(b,h,m+i,d)]);
    mm(false,false,cur_qSplitSize,cur_kvSplitSize,DV,packed_grad,DV,packed_v,TILE,
       dpost,cur_kvSplitSize,1,0,blas);
    for (int64_t i=0;i<cur_qSplitSize;++i) {
      queries[i]=m+i;
      const int64_t r=(b*H+h)*M+m+i;
      const accum_t logsum=accum_t(lp[li(b,h,m+i)])*LN2;
      auto prob=probability+i*cur_kvSplitSize;
      if (logsum == -std::numeric_limits<accum_t>::infinity()) {
        std::fill(prob,prob+cur_kvSplitSize,accum_t(0));
      } else {
        at::vec::map<accum_t>(
            [logsum](at::vec::Vectorized<accum_t> x) {
              return (x-at::vec::Vectorized<accum_t>(logsum)).exp_u20();
            }, prob, modified+i*cur_kvSplitSize, cur_kvSplitSize);
      }
      const accum_t correction=-delta[r]+accum_t(glp[gli(b,h,m+i)])/LN2;
      for (int64_t j=0;j<cur_kvSplitSize;++j)
        dpost[i*cur_kvSplitSize+j] = prob[j]*(dpost[i*cur_kvSplitSize+j]+correction);
    }
    auto in_ptr0=raw; auto in_ptr1=&b; auto in_ptr2=&h; auto in_ptr3=queries; auto in_ptr4=positions;
    auto in_ptr5=dpost;
    {{template.mod_code("joint", "dscore", kernel)}}
    for (int64_t i=0;i<cur_qSplitSize*cur_kvSplitSize;++i)
      dscore[i] = allowed[i] ? dscore[i]*accum_t({{scale}}) : 0;
  };
  // dQ and dK/dV have separate owners. Recomputing tiles avoids atomics and
  // per-thread sequence-sized gradient copies, including for GQA/broadcasting.
  at::parallel_for(0,B*H*MT,1,[&](int64_t begin,int64_t end) {
    accum_t raw[QTILE*TILE],modified[QTILE*TILE],probability[QTILE*TILE],dscore[QTILE*TILE];
    std::vector<accum_t> dq(QTILE*D),scratch(scratch_size),blas(blas_size);
    for (int64_t t=begin;t<end;++t) {
      const int64_t m=(t%MT)*QTILE,h=(t/MT)%H,b=t/(MT*H),kb=BK==1?0:b,kh=h/(H/HK);
      const int64_t rows=std::min(QTILE,M-m);
      for (int64_t i=0;i<rows;++i) {
        accum_t correction=0;
        for (int64_t d=0;d<DV;++d) correction += accum_t(op[oi(b,h,m+i,d)])*accum_t(gp[gi(b,h,m+i,d)]);
        delta[(b*H+h)*M+m+i]=correction;
      }
      std::fill(dq.begin(),dq.end(),accum_t(0));
      for (int64_t n=0;n<N;n+=TILE) {
        if (!block_kind(b,h,m,n)) continue;
        const int64_t width=std::min(TILE,N-n);
        derivative(b,h,m,n,rows,width,raw,modified,probability,dscore,scratch.data(),blas.data());
        mm(false,true,rows,D,width,dscore,width,scratch.data(),TILE,dq.data(),D,1,1,blas.data());
      }
      for (int64_t i=0;i<rows;++i)
      for (int64_t d=0;d<D;++d) result[((b*H+h)*M+m+i)*D+d]=dq[i*D+d];
    }
    at::native::cpublas::brgemm_release(false);
  });
  const int64_t NT=(N+TILE-1)/TILE;
  at::parallel_for(0,BK*HK*NT,1,[&](int64_t begin,int64_t end) {
    accum_t raw[QTILE*TILE],modified[QTILE*TILE],probability[QTILE*TILE],dscore[QTILE*TILE];
    std::vector<accum_t> dk(TILE*D),dv(TILE*DV),scratch(scratch_size),blas(blas_size);
    for (int64_t t=begin;t<end;++t) {
      const int64_t n=(t%NT)*TILE,kh=(t/NT)%HK,kb=t/(NT*HK),width=std::min(TILE,N-n);
      std::fill(dk.begin(),dk.end(),accum_t(0)); std::fill(dv.begin(),dv.end(),accum_t(0));
      for (int64_t b=(BK==1?0:kb); b<(BK==1?B:kb+1); ++b)
      for (int64_t h=kh*(H/HK); h<(kh+1)*(H/HK); ++h)
      for (int64_t m=0;m<M;m+=QTILE) {
        if (!block_kind(b,h,m,n)) continue;
        const int64_t rows=std::min(QTILE,M-m);
        derivative(b,h,m,n,rows,width,raw,modified,probability,dscore,scratch.data(),blas.data());
        auto packed_q=scratch.data()+(D+DV)*TILE;
        auto packed_grad=packed_q+QTILE*D;
        mm(true,false,width,D,rows,dscore,width,packed_q,D,dk.data(),D,1,1,blas.data());
        mm(true,false,width,DV,rows,probability,width,packed_grad,DV,dv.data(),DV,1,1,blas.data());
      }
      for (int64_t j=0;j<width;++j) {
        for (int64_t d=0;d<D;++d) result[QSIZE+((kb*HK+kh)*N+n+j)*D+d]=dk[j*D+d];
        for (int64_t d=0;d<DV;++d) result[QSIZE+KSIZE+((kb*HK+kh)*N+n+j)*DV+d]=dv[j*DV+d];
      }
    }
    at::native::cpublas::brgemm_release(false);
  });
{% endif %}
}
"""


class CppFlexAttentionTrainingTemplate(CppFlexAttentionTemplate):
    """Emit tiled CPU attention kernels with exclusive gradient-output owners."""

    supports_epilogue_fusion = False

    def __init__(
        self,
        inputs,
        layout,
        graphs,
        fake_buffers,
        block_vars,
        scale,
        q_block,
        kv_block,
        tile,
        backward,
        score_captures,
        mask_captures,
    ):
        CppTemplate.__init__(
            self,
            "flex_attention_cpu_backward"
            if backward
            else "flex_attention_cpu_training",
            list(inputs.values()),
            layout,
            parallel_num_threads(),
        )
        self.inputs = inputs
        self.graphs = graphs
        self.fake_buffers = fake_buffers
        self.block_vars = block_vars
        self.scale, self.q_block, self.kv_block = scale, q_block, kv_block
        self.tile, self.backward = tile, backward
        self.score_captures, self.mask_captures = score_captures, mask_captures
        self.extra_sizevars = []
        self.has_other_buffer = True
        self.other_ptr_data = {}
        self.graph_names = {
            key: V.graph.register_buffer(buf)
            for key, buf in graphs.items()
            if buf is not None
        }

    def ptr(self, kernel, node):
        from .cpp_utils import cexpr_index

        name = node.get_name()
        arg = (
            kernel.args.output(name)
            if name in kernel.args.output_buffers
            else kernel.args.input(name)
        )
        index = node.get_layout().as_fixed().make_indexer()([0] * len(node.get_size()))
        return f"({arg} + {cexpr_index(kernel.rename_indexing(index))})"

    def mod_code(self, kind, destination, kernel):
        buffer = self.graphs.get(kind)
        if buffer is None:
            value = "in_ptr0[j]" if kind == "score" else "0"
            return f"for (int64_t j=0;j<cur_qSplitSize*cur_kvSplitSize;++j) {destination}[j]={value};"
        captures = self.mask_captures if kind == "mask" else self.score_captures
        self.other_ptr_data = (
            {"in_ptr5": ("in_ptr5", "grad_score_mod")} if kind == "joint" else {}
        )
        declarations = []
        for i, buf in enumerate(captures):
            pointer = f"in_ptr{i + 6}"
            self.other_ptr_data[pointer] = (pointer, buf.get_name())
            declarations.append(
                f"auto {pointer} = {kernel.args.input(buf.get_name())};"
            )
        name = self.graph_names[kind]
        idx = name.removeprefix("buf")
        code = self.modification(buffer, name, idx)
        return (
            "{\n"
            + "\n".join(declarations)
            + f"\nauto out_ptr{idx} = {destination};\n"
            + code
            + "\n}"
        )

    def render(self, kernel, template_buffer_node=None, epilogue_nodes=None, **kwargs):
        output = (
            self.output_node if template_buffer_node is None else template_buffer_node
        )
        options = dict(full_counts=None, full_indices=None)
        options.update(self.inputs)
        options.update(
            template=self,
            kernel=kernel,
            output=output,
            inputs=self.inputs,
            backward=self.backward,
            scale=self.scale,
            q_block=self.q_block,
            kv_block=self.kv_block,
            tile=self.tile,
            q_tile=math.gcd(32, self.q_block),
        )
        with contextlib.ExitStack() as stack:
            for buf in self.fake_buffers:
                stack.enter_context(
                    patch.object(V.graph, "get_dtype", self._fake_get_dtype(buf))
                )
            return self._template_from_string(SOURCE).render(**options)
