#pragma once

// Include host APIs across NVSHMEM header layouts without device
// implementations.
#if __has_include(<c_api/nvshmem_version.h>)
#include <c_api/nvshmem_version.h>
#else
#include <non_abi/nvshmem_version.h>
#endif

// NVSHMEM 3.9.1 moved the host headers; use its public host-only entry point.
#if (                                                                     \
    NVSHMEM_VENDOR_MAJOR_VERSION * 10000 +                                \
    NVSHMEM_VENDOR_MINOR_VERSION * 100 + NVSHMEM_VENDOR_PATCH_VERSION) >= \
    30901
#include <nvshmem_host.h>
#else
// Older packages, including NVSHMEM 3.2.5, do not install nvshmem_host.h.
#include <host/nvshmem_api.h>
#include <host/nvshmemx_api.h>
#endif
