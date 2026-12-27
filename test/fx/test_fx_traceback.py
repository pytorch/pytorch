# Owner(s): ["module: fx"]

import queue
import threading
from unittest.mock import patch

import torch
import torch.fx.traceback as fx_traceback
from torch._functorch.aot_autograd import aot_export_module
from torch.export import default_decompositions
from torch.fx.traceback import get_graph_provenance_json, NodeSource, NodeSourceAction
from torch.testing._internal.common_utils import (
    HardwareClassification,
    raise_on_run_directly,
    TestCase,
)


CREATE_STR = NodeSourceAction.CREATE.name.lower()


class TestFXNodeSource(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_node_source_shallow_copies_provenance_list(self):
        ancestor = NodeSource(
            node=None,
            pass_name="ancestor_pass",
            action=NodeSourceAction.CREATE,
        )
        original_provenance = [ancestor]
        node = torch.fx.Graph().placeholder("x")
        node.meta["from_node"] = original_provenance

        node_source = NodeSource(
            node=node,
            pass_name="current_pass",
            action=NodeSourceAction.CREATE,
        )
        original_provenance.append(
            NodeSource(
                node=None,
                pass_name="later_pass",
                action=NodeSourceAction.CREATE,
            )
        )

        self.assertIsNot(node_source.from_node, original_provenance)
        self.assertEqual(node_source.from_node, [ancestor])
        self.assertIs(node_source.from_node[0], ancestor)
        self.assertEqual(
            node_source.to_dict()["from_node"],
            [
                {
                    "name": "",
                    "target": "",
                    "graph_id": -1,
                    "graph_uid": -1,
                    "pass_name": "ancestor_pass",
                    "action": CREATE_STR,
                    "from_node": [],
                }
            ],
        )

    def test_graph_uid_is_not_reused(self):
        x = torch.fx.Graph().placeholder("x")
        y = torch.fx.Graph().placeholder("y")
        # Give both graphs the same id(), as when one is allocated at the address
        # of another that was freed.
        with patch.object(torch.fx.traceback, "id", lambda graph: 0, create=True):
            source_x, source_y = NodeSource(x), NodeSource(y)
        self.assertEqual(source_x.graph_id, source_y.graph_id)
        self.assertNotEqual(source_x.graph_uid, source_y.graph_uid)
        same_graph = NodeSource(x.graph.placeholder("z"))
        self.assertEqual(source_x.graph_uid, same_graph.graph_uid)

        # Records serialized before graph_uid existed match no graph.
        old_format = source_x.to_dict().copy()
        del old_format["graph_uid"]
        self.assertEqual(NodeSource._from_dict(old_format).graph_uid, -1)

    def test_node_source(self):
        node_source = NodeSource(
            node=None, pass_name="test_pass", action=NodeSourceAction.CREATE
        )
        self.assertExpectedInline(
            node_source.print_readable().strip(),
            """(name=, pass_name=test_pass, action=create, graph_id=-1)""",
        )
        dummy_source_dict = {
            "name": "",
            "target": "",
            "pass_name": "test_pass",
            "action": CREATE_STR,
            "graph_id": -1,
            "graph_uid": -1,
            "from_node": [],
        }
        self.assertEqual(
            node_source.to_dict(),
            dummy_source_dict,
        )

        self.assertEqual(node_source, NodeSource._from_dict(node_source.to_dict()))

        # Dummy node
        node = torch.fx.Node(
            graph=torch.fx.Graph(),
            name="add",
            op="call_function",
            target=torch.ops.aten.add.Tensor,  # type: ignore[attr-defined]
            args=(torch.tensor(3), torch.tensor(4)),
            kwargs={},
        )
        node.meta["from_node"] = [node_source]

        graph_id = id(node.graph)
        node_source = NodeSource(
            node=node, pass_name="test_pass", action=NodeSourceAction.CREATE
        )
        self.assertExpectedInline(
            node_source.print_readable().strip(),
            f"""\
(name=add, pass_name=test_pass, action=create, graph_id={graph_id})
    (name=, pass_name=test_pass, action=create, graph_id=-1)""",
        )
        self.assertEqual(
            node_source.to_dict(),
            {
                "name": "add",
                "target": "aten.add.Tensor",
                "pass_name": "test_pass",
                "action": CREATE_STR,
                "graph_id": graph_id,
                "graph_uid": torch.fx.traceback._graph_uid(node.graph),
                "from_node": [dummy_source_dict],
            },
        )

        # Test two node sources are same
        node_source1 = NodeSource(
            node=None, pass_name="test_pass", action=NodeSourceAction.CREATE
        )
        node_source2 = NodeSource(
            node=None, pass_name="test_pass", action=NodeSourceAction.CREATE
        )
        self.assertEqual(node_source1, node_source2)

        # Test hash function - equivalent objects should have same hash
        self.assertEqual(hash(node_source1), hash(node_source2))

        # Test two node sources are not same
        node_source3 = NodeSource(
            node=None, pass_name="test_pass_1", action=NodeSourceAction.CREATE
        )
        node_source4 = NodeSource(
            node=None, pass_name="test_pass_2", action=NodeSourceAction.CREATE
        )
        self.assertNotEqual(node_source3, node_source4)

        # Test hash function - different objects should have different hash
        self.assertNotEqual(hash(node_source3), hash(node_source4))

        # Test that equivalent NodeSource objects can be used in sets and dicts
        node_set = {node_source1, node_source2}
        self.assertEqual(len(node_set), 1)  # Should only contain one unique element

        node_dict = {node_source1: "value1", node_source2: "value2"}
        self.assertEqual(len(node_dict), 1)  # Should only contain one key
        self.assertEqual(node_dict[node_source1], "value2")  # Last value should win

        # Test with more complex NodeSource objects
        node_source_with_node = NodeSource(
            node=node, pass_name="test_pass", action=NodeSourceAction.CREATE
        )
        node_source_with_node_copy = NodeSource(
            node=node, pass_name="test_pass", action=NodeSourceAction.CREATE
        )

        # These should be equal and have same hash
        self.assertEqual(node_source_with_node, node_source_with_node_copy)
        self.assertEqual(hash(node_source_with_node), hash(node_source_with_node_copy))

        # Test with different actions
        node_source_replace = NodeSource(
            node=None, pass_name="test_pass", action=NodeSourceAction.REPLACE
        )
        node_source_create = NodeSource(
            node=None, pass_name="test_pass", action=NodeSourceAction.CREATE
        )

        # These should be different and have different hashes
        self.assertNotEqual(node_source_replace, node_source_create)
        self.assertNotEqual(hash(node_source_replace), hash(node_source_create))

    def test_graph_provenance(self):
        def check_node_source(node_source_dict, name, pass_name, action):
            self.assertEqual(node_source_dict["name"], name)
            self.assertEqual(node_source_dict["pass_name"], pass_name)
            self.assertEqual(node_source_dict["action"], action)

        def get_first_node_source_and_check(node_source_dict):
            """
            Get the first node source from the from_node list.
            """
            self.assertEqual(len(node_source_dict["from_node"]), 1)
            return node_source_dict["from_node"][0]

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(10, 16)
                self.relu = torch.nn.ReLU()
                self.fc2 = torch.nn.Linear(16, 1)
                self.sigmoid = torch.nn.Sigmoid()

            def forward(self, x):
                x = self.fc1(x)
                x = self.relu(x)
                x = self.fc2(x)
                x = self.sigmoid(x)
                return (x,)

        model = Model()
        example_inputs = (torch.randn(8, 10),)
        ep = torch.export.export(model, example_inputs, strict=True)

        decomposed_ep = ep.run_decompositions(default_decompositions())
        # node decomposed from same ancestor node should have same from_node info
        for node in decomposed_ep.graph.nodes:
            if node.op not in {"placeholder", "output"}:
                if "from_node" not in node.meta:
                    raise AssertionError(
                        f"Expected 'from_node' in node.meta for node {node.name}"
                    )

        node_name_to_from_node = {
            node.name: node.meta["from_node"]
            for node in decomposed_ep.graph.nodes
            if node.op not in {"placeholder", "output"}
        }
        same_ancestor_nodes = {
            "permute": "addmm",
            "addmm": "permute",
            "permute_1": "addmm_1",
            "addmm_1": "permute_1",
        }

        for node_name_1 in node_name_to_from_node:
            for node_name_2 in node_name_to_from_node:
                if node_name_2 in {
                    node_name_1,
                    same_ancestor_nodes.get(node_name_1),
                }:
                    self.assertEqual(
                        node_name_to_from_node[node_name_1],
                        node_name_to_from_node[node_name_2],
                    )
                    self.assertEqual(
                        [
                            NodeSource._from_dict(ns.to_dict())
                            for ns in node_name_to_from_node[node_name_1]
                        ],
                        node_name_to_from_node[node_name_2],
                    )
                else:
                    self.assertNotEqual(
                        node_name_to_from_node[node_name_1],
                        node_name_to_from_node[node_name_2],
                    )
                    self.assertNotEqual(
                        [
                            NodeSource._from_dict(ns.to_dict())
                            for ns in node_name_to_from_node[node_name_1]
                        ],
                        node_name_to_from_node[node_name_2],
                    )

        gm = ep.module()
        provenance = get_graph_provenance_json(gm.graph)
        self.assertEqual(
            set(provenance.keys()), {"relu", "linear", "sigmoid", "linear_1"}
        )

        # Check node "linear" is created from node "x" in PropagateUnbackedSymInts
        key_provenance = provenance["linear"][0]["from_node"]
        self.assertEqual(len(key_provenance), 1)
        key_provenance = key_provenance[0]
        check_node_source(
            key_provenance,
            "x",
            "Interpreter_PropagateUnbackedSymInts",
            CREATE_STR,
        )

        # Check node "x" is then created from another node "x" in FlattenInputOutputSignature
        key_provenance = get_first_node_source_and_check(key_provenance)
        check_node_source(
            key_provenance,
            "x",
            "Interpreter_DynamoGraphTransformer",
            CREATE_STR,
        )

        gm, graph_signature = aot_export_module(
            gm,
            example_inputs,
            trace_joint=False,
        )

        provenance = get_graph_provenance_json(gm.graph)

        self.assertEqual(
            set(provenance.keys()), {"t", "addmm", "relu", "t_1", "addmm_1", "sigmoid"}
        )
        for key in ["t", "addmm"]:
            # The node provenance hierarchy should be:
            # t -> linear -> x -> x
            #
            # x -> y means x is created from y

            key_provenance = provenance[key]
            self.assertEqual(len(key_provenance), 1)
            key_provenance = key_provenance[0]

            # Check node "t" and "addmm" is created from node "linear" in PropagateUnbackedSymInts
            check_node_source(
                key_provenance,
                "linear",
                "Interpreter_PropagateUnbackedSymInts",
                CREATE_STR,
            )

            # Check node "linear" is then created from node "x" in PropagateUnbackedSymInts
            key_provenance = get_first_node_source_and_check(key_provenance)[
                "from_node"
            ][0]
            check_node_source(
                key_provenance,
                "x",
                "Interpreter_PropagateUnbackedSymInts",
                CREATE_STR,
            )

            # Check node "x" is then created from another node "x" in FlattenInputOutputSignature
            key_provenance = get_first_node_source_and_check(key_provenance)
            check_node_source(
                key_provenance,
                "x",
                "Interpreter_DynamoGraphTransformer",
                CREATE_STR,
            )


class TestFXTracebackThreadLocalState(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_caller_trace_avoids_native_tls_lookup(self):
        with fx_traceback.preserve_node_meta():
            with (
                patch.object(
                    torch._C,
                    "_is_key_in_tls",
                    side_effect=AssertionError("native TLS lookup"),
                ),
                patch.object(
                    torch._C,
                    "_get_obj_in_tls",
                    side_effect=AssertionError("native TLS lookup"),
                ),
            ):
                torch.fx.symbolic_trace(lambda x: x + 1)
                self.assertTrue(fx_traceback.has_preserved_node_meta())

    def test_preserve_node_state_is_thread_local(self):
        graph = torch.fx.Graph()
        replay_node = graph.placeholder("x")
        ready = threading.Event()
        release = threading.Event()
        observed = queue.Queue()
        errors = queue.Queue()

        def owner_thread():
            try:
                with (
                    fx_traceback.preserve_node_meta(),
                    fx_traceback._preserve_node_seq_nr(),
                    fx_traceback.set_current_replay_node(replay_node),
                    fx_traceback.annotate({"owner": "thread-a"}),
                ):
                    fx_traceback.set_stack_trace(["stack-from-thread-a"])
                    ready.set()
                    if not release.wait(timeout=5):
                        raise AssertionError("timed out waiting for observer")
            except Exception as e:
                errors.put(e)
                release.set()

        def observer_thread():
            try:
                if not ready.wait(timeout=5):
                    raise AssertionError("timed out waiting for owner")
                observed.put(
                    {
                        "has_preserved_node_meta": (
                            fx_traceback.has_preserved_node_meta()
                        ),
                        "is_preserving_node_seq_nr": (
                            fx_traceback._is_preserving_node_seq_nr()
                        ),
                        "current_meta": dict(fx_traceback.get_current_meta()),
                        "direct_current_meta": dict(fx_traceback.current_meta),
                        "current_replay_node": fx_traceback.get_current_replay_node(),
                    }
                )
            except Exception as e:
                errors.put(e)
            finally:
                release.set()

        threads = [
            threading.Thread(target=owner_thread),
            threading.Thread(target=observer_thread),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive())

        if not errors.empty():
            raise errors.get()

        self.assertEqual(
            observed.get_nowait(),
            {
                "has_preserved_node_meta": False,
                "is_preserving_node_seq_nr": False,
                "current_meta": {},
                "direct_current_meta": {},
                "current_replay_node": None,
            },
        )

    def test_preserve_node_contexts_restore_current_thread(self):
        saved_meta = fx_traceback.current_meta.copy()
        fx_traceback.current_meta.clear()
        try:
            self.assertFalse(fx_traceback.has_preserved_node_meta())
            self.assertFalse(bool(fx_traceback.should_preserve_node_meta))
            self.assertFalse(fx_traceback._is_preserving_node_seq_nr())
            fx_traceback.set_stack_trace(["ignored"])
            self.assertNotIn("stack_trace", fx_traceback.current_meta)

            with fx_traceback.preserve_node_meta():
                self.assertTrue(fx_traceback.has_preserved_node_meta())
                self.assertTrue(bool(fx_traceback.should_preserve_node_meta))
                fx_traceback.set_stack_trace(["outer"])
                self.assertEqual(fx_traceback.format_stack(), ["outer"])

                with fx_traceback.annotate({"outer": 1}):
                    self.assertEqual(
                        fx_traceback.get_current_meta()["custom"], {"outer": 1}
                    )
                    with fx_traceback.annotate({"inner": 2}):
                        self.assertEqual(
                            fx_traceback.get_current_meta()["custom"],
                            {"outer": 1, "inner": 2},
                        )
                    self.assertEqual(
                        fx_traceback.get_current_meta()["custom"], {"outer": 1}
                    )
                self.assertNotIn("custom", fx_traceback.current_meta)

                with fx_traceback._preserve_node_seq_nr():
                    self.assertTrue(fx_traceback._is_preserving_node_seq_nr())
                    with fx_traceback._preserve_node_seq_nr(False):
                        self.assertFalse(fx_traceback._is_preserving_node_seq_nr())
                    self.assertTrue(fx_traceback._is_preserving_node_seq_nr())
                self.assertFalse(fx_traceback._is_preserving_node_seq_nr())

                with fx_traceback.preserve_node_meta(False):
                    self.assertFalse(fx_traceback.has_preserved_node_meta())
                    self.assertFalse(bool(fx_traceback.should_preserve_node_meta))
                    fx_traceback.set_stack_trace(["inner"])
                    self.assertEqual(
                        fx_traceback.get_current_meta()["stack_trace"], "outer"
                    )
                self.assertTrue(fx_traceback.has_preserved_node_meta())
                self.assertEqual(fx_traceback.format_stack(), ["outer"])

            self.assertFalse(fx_traceback.has_preserved_node_meta())
            self.assertFalse(fx_traceback._is_preserving_node_seq_nr())
            self.assertNotIn("stack_trace", fx_traceback.current_meta)

            graph = torch.fx.Graph()
            replay_node = graph.placeholder("x")
            other_replay_node = graph.placeholder("y")
            with fx_traceback.set_current_replay_node(replay_node):
                self.assertIs(fx_traceback.get_current_replay_node(), replay_node)
                with fx_traceback.set_current_replay_node(other_replay_node):
                    self.assertIs(
                        fx_traceback.get_current_replay_node(), other_replay_node
                    )
                self.assertIs(fx_traceback.get_current_replay_node(), replay_node)
            self.assertIsNone(fx_traceback.get_current_replay_node())
        finally:
            fx_traceback.current_meta.clear()
            fx_traceback.current_meta.update(saved_meta)


if __name__ == "__main__":
    raise_on_run_directly("test/test_fx.py")
