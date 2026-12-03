; Device helpers for the NVSHMEM Triton functions in _nvshmem_nccl_triton.py.
; Triton links this module ahead of NCCL's libnccl_device.bc, which defines the
; ncclIr* functions. Unlike Triton, LLVM IR can allocate the opaque ncclIr*
; storage on the stack.

target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

; Device address of the ShmemDeviceState (ShmemDeviceState.hpp), written into
; each CUmodule by _nvshmemx_cumodule_init.
@torch_nvshmem_state = addrspace(1) externally_initialized global i64 0, align 8

@no_route_msg = private unnamed_addr addrspace(1) constant [176 x i8] c"NVSHMEM (NCCL): address 0x%llx has no load/store mapping on PE %d. Rendezvous the tensor on a group of all ranks first; peers outside the NVLink domain are not supported yet.\0A\00", align 1
@no_barrier_msg = private unnamed_addr addrspace(1) constant [125 x i8] c"NVSHMEM (NCCL): barrier_all needs a tensor rendezvoused on a group of all ranks first, with all ranks in one NVLink domain.\0A\00", align 1
@bad_team_msg = private unnamed_addr addrspace(1) constant [93 x i8] c"NVSHMEM (NCCL): team %lld is not supported; Triton collectives take NVSHMEM_TEAM_WORLD (0).\0A\00", align 1

@file = private unnamed_addr addrspace(1) constant [24 x i8] c"_nvshmem_nccl_triton.ll\00", align 1
@func = private unnamed_addr addrspace(1) constant [8 x i8] c"nvshmem\00", align 1
@assert_msg = private unnamed_addr addrspace(1) constant [37 x i8] c"see the NVSHMEM (NCCL) message above\00", align 1

declare i32 @vprintf(ptr, ptr)
; Unlike a trap, a failed device assert gets the printf buffer flushed.
declare void @__assertfail(ptr, ptr, i32, ptr, i64) noreturn
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()

declare void @ncclIrCoopInitCta(ptr)
declare i32 @ncclIrDevCommNRanks(ptr)
declare i32 @ncclIrDevCommLsaSize(ptr)
declare void @ncclIrLsaBarrierSessionInitLsa(ptr, ptr, ptr, i32, i1)
declare void @ncclIrLsaBarrierSessionSync(ptr, ptr, i32)
declare void @ncclIrLsaBarrierSessionDestroy(ptr)

define i64 @torch_nvshmem_state_ptr() #0 {
  %state = load i64, ptr addrspace(1) @torch_nvshmem_state, align 8
  ret i64 %state
}

; Orders the calling thread's memory accesses at system scope.
define i32 @torch_nvshmem_fence() #0 {
  fence seq_cst
  ret i32 0
}

define private void @report_and_abort(ptr addrspace(1) %fmt, i64 %a, i32 %b) #1 {
entry:
  %args = alloca { i64, i32 }, align 8
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %first = icmp eq i32 %tid, 0
  br i1 %first, label %print, label %abort

print:
  store i64 %a, ptr %args, align 8
  %b_slot = getelementptr inbounds { i64, i32 }, ptr %args, i32 0, i32 1
  store i32 %b, ptr %b_slot, align 8
  %fmt_generic = addrspacecast ptr addrspace(1) %fmt to ptr
  %unused = call i32 @vprintf(ptr %fmt_generic, ptr %args)
  br label %abort

abort:
  %msg = addrspacecast ptr addrspace(1) @assert_msg to ptr
  %file = addrspacecast ptr addrspace(1) @file to ptr
  %func = addrspacecast ptr addrspace(1) @func to ptr
  call void @__assertfail(ptr %msg, ptr %file, i32 0, ptr %func, i64 1)
  unreachable
}

define i32 @torch_nvshmem_no_route(i64 %addr, i32 %pe) #0 {
  call void @report_and_abort(ptr addrspace(1) @no_route_msg, i64 %addr, i32 %pe)
  unreachable
}

define i32 @torch_nvshmem_bad_team(i64 %team) #0 {
  call void @report_and_abort(ptr addrspace(1) @bad_team_msg, i64 %team, i32 0)
  unreachable
}

; Barrier across all ranks for the calling CTA, on the device comm's LSA
; barrier slot ctaid.x % num_barriers. Every thread of the CTA must call it.
define i32 @torch_nvshmem_barrier_all(i64 %state) #0 {
entry:
  %coop = alloca [3 x i64], align 8
  %session = alloca [10 x i64], align 8
  %world_size_addr = add i64 %state, 4
  %world_size_ptr = inttoptr i64 %world_size_addr to ptr
  %world_size = load i32, ptr %world_size_ptr, align 4
  %devcomm_addr = add i64 %state, 24
  %devcomm = inttoptr i64 %devcomm_addr to ptr
  %has_world = icmp sgt i32 %world_size, 0
  br i1 %has_world, label %check_lsa, label %fail

check_lsa:
  %nranks = call i32 @ncclIrDevCommNRanks(ptr %devcomm)
  %lsa_size = call i32 @ncclIrDevCommLsaSize(ptr %devcomm)
  %all_lsa = icmp eq i32 %nranks, %lsa_size
  br i1 %all_lsa, label %lsa, label %fail

lsa:
  %num_barriers_addr = add i64 %state, 12
  %num_barriers_ptr = inttoptr i64 %num_barriers_addr to ptr
  %num_barriers = load i32, ptr %num_barriers_ptr, align 4
  %cta = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %slot = urem i32 %cta, %num_barriers
  call void @ncclIrCoopInitCta(ptr %coop)
  call void @ncclIrLsaBarrierSessionInitLsa(ptr %session, ptr %coop, ptr %devcomm, i32 %slot, i1 false)
  ; 4 is cuda::memory_order_acq_rel.
  call void @ncclIrLsaBarrierSessionSync(ptr %session, ptr %coop, i32 4)
  call void @ncclIrLsaBarrierSessionDestroy(ptr %session)
  ret i32 0

fail:
  call void @report_and_abort(ptr addrspace(1) @no_barrier_msg, i64 0, i32 0)
  unreachable
}

attributes #0 = { alwaysinline nounwind }
attributes #1 = { cold noinline noreturn nounwind }
