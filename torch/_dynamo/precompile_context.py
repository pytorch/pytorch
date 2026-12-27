"""
Classes and implementations related to precompile
"""

import copy
import json
import logging
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import torch
from torch._dynamo.aot_compile_types import SerializableCallable
from torch._dynamo.package import (
    _BackendId,
    _DynamoCacheEntry,
    DynamoCache,
    PrecompileCacheEntry,
)


T = TypeVar("T")
logger = logging.getLogger(__name__)


@dataclass
class BackendCacheArtifact(Generic[T]):
    """
    Represents a single serializable backend artifact from a dynamo backend.
    Each BackendCacheArtifact has a key associated with it along with some
    serializable content.

    Example implementation:

    class MyPrecompileCacheArtifact(BackendCacheArtifact[MySerializableType]):
        my_field: int

        def after_deserialization(self) -> MySerializableType:
            result = pickle.loads(self.content)
            # Do some extra work post deserialization
            result.my_post_deserialization_function(self.my_field)
            return result
    """

    key: str
    content: Any

    @abstractmethod
    def after_deserialization(self) -> T:
        """
        Code to be run after reading raw byte contents from disk.
        Generally converts self.content from raw bytes back into its original form.
        """
        ...

    def edit_contents(self, edit_fn: Callable[..., Any]) -> None:
        """
        Edit the contents of the artifact.
        """
        self.content = edit_fn(self.content)


class EagerCacheArtifact(BackendCacheArtifact[Any]):
    """
    The eager backend's compiled function. A GraphModule's forward is held as
    GraphPickler bytes, which carry the graph node by node. GraphModule's own
    pickling keeps the generated source and retraces it at load, where a call
    with no Proxy argument (torch.zeros, _set_grad_enabled) runs instead of
    being recorded.
    """

    def __init__(self, key: str, content: Any) -> None:
        gm = getattr(content, "__self__", None)
        if isinstance(gm, torch.fx.GraphModule) and content == gm.forward:
            from torch.fx._graph_pickler import GraphPickler, Options

            # A served graph has no use for the fake tensors in its nodes' meta.
            # Dynamo graphs call ops GraphPickler has no name for (allow_in_graph
            # functions, numpy wrappers), and the artifact has to load where dill
            # is not installed.
            options = Options(
                ops_filter=None,
                node_metadata_key_filter=lambda key: key == "stack_trace",
                pickle_unnamed_ops=True,
                use_dill=False,
            )
            content = GraphPickler.dumps(gm, options)
        super().__init__(key, content)

    def after_deserialization(self) -> Any:
        if not isinstance(self.content, bytes):
            return self.content
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx._graph_pickler import GraphPickler
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        # GraphPickler restores the graph's ShapeEnv into the mode's.
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        gm = GraphPickler.loads(self.content, fake_mode)
        if not isinstance(gm, torch.fx.GraphModule):
            raise AssertionError(f"Expected torch.fx.GraphModule, got {type(gm)}")
        for submodule in gm.modules():
            if isinstance(submodule, torch.fx.GraphModule):
                submodule.recompile()
        return gm.forward


class SerializableCallableCacheArtifact(BackendCacheArtifact[Any]):
    """
    A custom backend's compiled function that serializes itself: a
    SerializableCallable, held as its class and the bytes its
    serialize_compile_artifacts returned.
    """

    def __init__(self, key: str, compiled_fn: SerializableCallable) -> None:
        cls = type(compiled_fn)
        # pyrefly: ignore [abstract-method-call]
        data = cls.serialize_compile_artifacts(compiled_fn)
        super().__init__(key, (cls, data))

    def after_deserialization(self) -> Any:
        cls, data = self.content
        return cls.deserialize_compile_artifacts(data)


class BypassDynamoCacheEntry(Exception):
    pass


class PrecompileContext:
    """
    Process-global record of what precompile compiled: the dynamo cache entries,
    keyed by their CompilePackage's source id, and the backend artifacts they
    name (BundledAOTAutogradCacheArtifact, EagerCacheArtifact), keyed by backend
    id. create_cache_entries() stitches each dynamo cache entry together with
    its backend artifacts into a PrecompileCacheEntry, and save_to_dynamo_cache()
    writes those to DynamoCache.
    """

    # Protected by the compile_lock
    # _backend_artifacts_by_key organizes results by the key of each artifact.
    # Each object here must be serializable
    _backend_artifacts_by_key: dict[_BackendId, BackendCacheArtifact[Any]] = {}

    _dynamo_cache_entries: dict[str, _DynamoCacheEntry] = {}

    @classmethod
    def clear(cls) -> None:
        cls._backend_artifacts_by_key.clear()
        cls._dynamo_cache_entries.clear()

    @classmethod
    def record_artifact(
        cls,
        artifact: BackendCacheArtifact[Any],
    ) -> None:
        """
        Records a backend artifact to be used with dynamo cache entries
        """
        # Temporarily disable all dispatch modes (including FakeTensorMode) during
        # deepcopy to avoid issues with cloning fake tensors (e.g., device mesh
        # with meta tensors that fail when cloning due to device mismatches)
        from torch.utils._mode_utils import no_dispatch

        with no_dispatch():
            cls._backend_artifacts_by_key[_BackendId(artifact.key)] = copy.deepcopy(
                artifact
            )

    @classmethod
    def record_artifacts(cls, artifacts: Iterable[Any]) -> None:
        """
        Records each backend artifact of a loaded cache entry, in order, and
        raises on the first one that is not a BackendCacheArtifact.
        """
        for artifact in artifacts:
            if not isinstance(artifact, BackendCacheArtifact):
                raise AssertionError(
                    f"Expected BackendCacheArtifact, got {type(artifact)}"
                )
            cls.record_artifact(artifact)

    @classmethod
    def record_dynamo_cache_entry(
        cls, cache_entry: _DynamoCacheEntry, key: str
    ) -> None:
        cls._dynamo_cache_entries[key] = cache_entry

    @classmethod
    def edit_artifact(cls, key: str, edit_fn: Callable[..., Any]) -> None:
        """
        Edit the content of an existing artifact
        """
        artifact = cls._backend_artifacts_by_key.get(_BackendId(key))
        if artifact is None:
            raise AssertionError(f"Key {key} not found in artifacts")
        artifact.edit_contents(edit_fn)

    @classmethod
    def serialize_artifact_by_key(cls, key: str) -> BackendCacheArtifact[Any] | None:
        """
        Return the backend cache artifact with the associated key
        """
        return cls._backend_artifacts_by_key.get(_BackendId(key))

    @classmethod
    def backend_artifacts_for(
        cls, cache_entry: _DynamoCacheEntry
    ) -> dict[_BackendId, BackendCacheArtifact[Any]]:
        """
        Return the recorded artifact of every backend cache_entry names. Unlike
        create_cache_entries, which bypasses an entry whose backend is missing,
        this raises.
        """
        artifacts: dict[_BackendId, BackendCacheArtifact[Any]] = {}
        for backend_id in cache_entry.backend_ids:
            artifact = cls.serialize_artifact_by_key(backend_id)
            if artifact is None:
                raise RuntimeError(
                    f"Backend {backend_id} is not found in the given backends"
                )
            if not isinstance(artifact, BackendCacheArtifact):
                raise AssertionError(
                    f"Expected BackendCacheArtifact, got {type(artifact)}"
                )
            artifacts[backend_id] = artifact
        return artifacts

    @classmethod
    def take_artifact(cls, key: str) -> BackendCacheArtifact[Any] | None:
        """
        Remove and return the backend cache artifact with the associated key, so
        a capture that owns it does not leave it behind in the process-global list.
        Ownership moves to the caller: serialize_artifact_by_key no longer finds it.
        """
        return cls._backend_artifacts_by_key.pop(_BackendId(key), None)

    @staticmethod
    def dump_debug_info(
        dynamo_entries: dict[str, _DynamoCacheEntry],
        backend_artifacts: dict[_BackendId, BackendCacheArtifact[Any]],
    ) -> dict[str, Any]:
        """
        Return a JSON serializable debug dump of all entries in the precompile context.
        create_cache_entries logs it as a structured trace artifact and returns it.
        """
        debug_info: defaultdict[str, list[Any]] = defaultdict(list)
        for key, cache_entry in dynamo_entries.items():
            info = cache_entry.debug_info()
            info["key"] = key
            debug_info["dynamo"].append(info)

        for artifact in backend_artifacts.values():
            debug_info["backends"].append(artifact.key)

        return debug_info

    @classmethod
    def save_to_dynamo_cache(cls) -> dict[str, Any]:
        precompile_cache_entries, debug_info = cls.create_cache_entries()
        for key, entry in precompile_cache_entries.items():
            DynamoCache.write(entry, key)
        return debug_info

    @classmethod
    def create_cache_entries(
        cls,
    ) -> tuple[dict[str, PrecompileCacheEntry], dict[str, Any]]:
        """
        Grabs all the cache entries in the precompile context and
        stitches them together into full PrecompileCacheEntries.
        """
        dynamo_entries = cls._dynamo_cache_entries
        backend_artifacts = cls._backend_artifacts_by_key

        debug_info = cls.dump_debug_info(dynamo_entries, backend_artifacts)
        debug_str = json.dumps(
            {"num_entries": len(dynamo_entries), "artifacts": debug_info}
        )
        torch._logging.trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "dynamo_cache_entries",
                "encoding": "json",
            },
            payload_fn=lambda: debug_str,
            expect_trace_id=False,
        )

        precompile_cache_entries = {}

        for key, cache_entry in dynamo_entries.items():
            try:
                precompile_cache_entries[key] = PrecompileCacheEntry.from_cache_entry(
                    cache_entry, backend_artifacts
                )
            except Exception as e:
                logger.warning("Failed to create cache entry %s", key, exc_info=True)
                data = json.dumps({"key": key, "error": str(e)})
                torch._logging.trace_structured(
                    "artifact",
                    metadata_fn=lambda: {
                        "name": "dynamo_cache_exception",
                        "encoding": "json",
                    },
                    payload_fn=lambda: data,
                )
        return precompile_cache_entries, debug_info
