#pragma once

#include <Python.h>

#include <torch/csrc/dynamo/framelocals_mapping.h>

#ifdef __cplusplus

#include <c10/util/SmallVector.h>
#include <torch/csrc/dynamo/utils.h>
#include <torch/csrc/utils/pybind.h>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>

namespace py = pybind11;

extern "C" {

#else

#include <stdbool.h>

#endif

enum FrameAction {
  DEFAULT, // look through the cache, compile if not found
  SKIP, // eager
  RUN_ONLY, // look through the cache, run eager if not found
};

typedef struct FrameExecStrategy {
  enum FrameAction cur_action; // action to take for current frame
  enum FrameAction recursive_action; // action to take for recursive frames
} FrameExecStrategy;

// Points to the extra scratch space on the code object
extern Py_ssize_t extra_index;

// function to call when cache lookup errors
extern PyObject* guard_error_hook;

typedef PyObject FrameState;
typedef struct CacheEntry CacheEntry;

// ExtraState encapsulates CacheEntry and FrameState. ExtraState is the highest
// level of abstraction of what is stored on the extra code object. Previously,
// we saved different parts on different extra indexes.  We prefer this way
// because of cleaner abstraction and faster SetExtra access.
//
// Everything that reads or writes an ExtraState does so under a critical
// section on its code object, inside extra_state.cpp.  An ExtraState* never
// leaves that file, so the API below is keyed on the code object, or on a
// cached guard manager, which holds a weak reference to its code object.

#ifdef __cplusplus

typedef struct VISIBILITY_HIDDEN PrecompileEntry {
  py::object guard_manager;
  py::object code;
  void* root_mgr;

  PrecompileEntry(py::object gm, py::object c);
} PrecompileEntry;

struct VISIBILITY_HIDDEN CacheRegions {
  // Per-compile cache map: isolate_recompiles_id -> list of CacheEntry.
  // id -1 is the default (non-isolated) bucket. id >= 0 are isolated compiles.
  std::unordered_map<int64_t, std::list<CacheEntry>> cache_entry_map;
  FrameExecStrategy strategy{DEFAULT, DEFAULT};
  std::unordered_map<int64_t, FrameExecStrategy> region_strategy_map;
};

struct VISIBILITY_HIDDEN ShapesSpecCache {
  // Keep the identity key alive for as long as the code object caches it.
  py::object spec;
  CacheRegions regions;

  explicit ShapesSpecCache(PyObject* spec);
};

typedef struct VISIBILITY_HIDDEN ExtraState {
  using ShapesSpecCaches = std::unordered_map<PyObject*, ShapesSpecCache>;

  std::list<PrecompileEntry> precompile_entries;
  CacheRegions unscoped;
  std::unique_ptr<ShapesSpecCaches> shapes_spec_caches;
  // Total cache entries across all compile scopes for the accumulated limit.
  size_t total_cache_entry_count{0};
  // Frame state to detect dynamic shape dims.
  py::dict frame_state;

  void move_to_front(CacheEntry* cache_entry);
  void move_to_back(CacheEntry* cache_entry);
} ExtraState;

#else

typedef struct ExtraState ExtraState;
typedef struct PrecompileEntry PrecompileEntry;

#endif

// This is passed as freefunc to _PyEval_RequestCodeExtraIndex. This acts as a
// deleter for the object on extra scratch space. This function is called
// internally in _PyCode_SetExtra and also during the code deallocation.

// Destroys the extra state by deleting cache_entry, frame state and finally
// freeing the constructed extra state.

// Developer note - You should not call this function directly. This is called
// directly inside set_extra_state. If you are in a situation trying to call
// this function, consider if set_extra_state should be called.
void destroy_extra_state(void* obj);

// Clears the existing object sitting on the extra scratch spance and sets it
// up with the new state.  The old state is destroyed after the slot has been
// cleared and the critical section released, since destroying cache entries
// runs Python.

// Ownership contract
// args
//  - extra_state: Stolen
// return
//  - there is no return, but the extra_state is stolen, so it becomes
//  set_extra_state responsibility to clean it up. It will be deleted during
//  the reset_code, when the set_extra_state is called with NULL.

// Invariant - Don't set the extra state for the extra state that is already on
// the code object. Otherwise, we will first free up the old extra state
// (which is also the new extra state) and write something invalid on the
// scratch space.
void set_extra_state(PyCodeObject* code, ExtraState* extra_state);

// Extracts the backend fn from the callback.
PyObject* get_backend(PyObject* callback);

#ifdef __cplusplus

} // extern "C"

struct FrameCacheKey {
  int64_t isolate_recompiles_id;
  PyObject* shapes_spec; // Borrowed from the active compile context, or null.
};

// One cache entry, copied out under the code object's critical section so that
// its guards can run without it.  Guard evaluation detaches the thread, which
// suspends any critical section, so walking the live list across it is unsafe.
struct CacheCandidate {
  // Keeps root_mgr alive.
  py::object guard_manager;
  // Keeps diff_guard_root_mgr alive.  Only copied under
  // skip_guard_eval_unsafe, the one mode that reads it.
  py::object diff_guard_root;
  // Only set when the entry's backend is not the frame's backend by identity
  // and an equality check is needed.
  py::object backend;
  // Keeps the code alive for guard_error_hook, even if the entry is reset.
  py::object code;
  void* root_mgr{nullptr};
  void* diff_guard_root_mgr{nullptr};
  FrameCacheKey key{-1, nullptr};
  // The entry's serial, to find it again on a hit.
  uint64_t serial{0};
  // Position within its bucket, for guard_error_hook.
  size_t index{0};
  size_t bucket_size{0};
  bool backend_is_frame_backend{false};
};

struct PrecompileCandidate {
  py::object guard_manager;
  py::object code;
  void* root_mgr{nullptr};
};

struct CacheSnapshot {
  // Whether lookup visited a frame-cache bucket, for guard_complete_hook.
  bool has_relevant_entries{false};
  c10::SmallVector<PrecompileCandidate, 1> precompile_entries;
  // The region's entries, followed by any unscoped fallbacks.
  c10::SmallVector<CacheCandidate, 8> entries;
};

// The outcome of a lookup.  code is null after a guard error (with the Python
// error set), None on a miss, and the cached code on a hit.  Both are owned,
// so a concurrent torch._dynamo.reset() cannot free them under the caller.
struct CacheLookupResult {
  py::object code;
  std::string trace_annotation;
};

// What the Dynamo callback is handed.  cache_entry is None or an owned copy of
// the front entry, as the callback runs Python that can reset the cache.
struct CompileInputs {
  py::object cache_entry = py::none();
  py::object frame_state;
};

// Returns false when the code object has no cache state and create is false.
// Otherwise installs a state if needed and returns the region's strategy:
// global SKIP actions override the region strategy, other global actions are
// not inherited.
bool get_frame_exec_strategy(
    PyCodeObject* code,
    FrameCacheKey key,
    bool create,
    FrameExecStrategy* strategy);

// Sets the strategy for every frame of this code object.
void set_code_exec_strategy(PyCodeObject* code, FrameExecStrategy strategy);

// Copies what a lookup needs out of the code object's cache.  A code object
// with no cache state yields an empty snapshot.
CacheSnapshot snapshot_cache(
    PyCodeObject* code,
    FrameCacheKey key,
    PyObject* backend,
    bool is_skip_guard_eval_unsafe);

// Try to resolve a cache lookup without materializing frame locals or running
// guard managers. Returns true when the lookup is complete (hit or miss), and
// false when the caller must fall back to lookup().
bool try_lookup_without_guard_eval(
    PyCodeObject* code,
    const CacheSnapshot& snapshot,
    PyObject* backend,
    bool is_skip_guard_eval_unsafe,
    CacheLookupResult* result);

// Runs the snapshot's guards, then re-enters the critical section to fetch the
// hit and move it to the front.  An entry that was invalidated or reset after
// the snapshot is skipped.
void lookup(
    PyCodeObject* code,
    const CacheSnapshot& snapshot,
    FrameLocalsMapping* f_locals,
    PyObject* backend,
    bool is_skip_guard_eval_unsafe,
    CacheLookupResult* result);

CompileInputs get_compile_inputs(PyCodeObject* code, FrameCacheKey key);

// Applies the callback's result under one critical section: the new strategy
// when apply_to_code, and a cache entry for guarded_code unless it is None.
// Returns the new entry's code, or None.
CacheLookupResult record_compile_result(
    PyCodeObject* code,
    FrameCacheKey key,
    bool apply_to_code,
    FrameExecStrategy new_strategy,
    PyObject* guarded_code,
    PyObject* backend);

// These return copies that hold their own references, so they stay valid after
// torch._dynamo.reset() frees the cached entries.  Copies of the same entry
// compare equal.
py::list _debug_get_cache_entry_list(const py::handle& code_obj);
// Returns the entries owned by a region in the requested ShapesSpec scope.
py::list _get_cache_entries_for_region(
    const py::handle& code_obj,
    int64_t isolate_recompiles_id,
    const py::handle& shapes_spec);
size_t _get_total_cache_entry_count(const py::handle& code_obj);
void _reset_precompile_entries(const py::handle& code_obj);
void _load_precompile_entry(
    const py::handle& code_obj,
    py::object guard_manager,
    py::object dynamo_code);
py::list _debug_get_precompile_entries(const py::handle& code_obj);
bool _set_lru_cache(py::object boolean);

// These find a guard manager's entry under the lock, and do nothing if its code
// object or the entry is gone.  Invalidating replaces the entry's guard manager
// with deleted_guard_manager and returns whether there was an entry.
bool _invalidate_cache_entry(
    const py::handle& guard_manager,
    py::object deleted_guard_manager);
void _update_diff_guard_root_manager(const py::handle& guard_manager);

#endif
