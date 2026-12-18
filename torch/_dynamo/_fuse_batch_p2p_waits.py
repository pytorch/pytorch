"""
Graph finalizer that fuses the waits of a traced ``dist.batch_isend_irecv``.

``CollectiveFunctionRewriteVariable`` rewrites ``dist.batch_isend_irecv`` into a
single ``_c10d_functional.batch_p2p_ops`` call, and each returned work object is
later waited on separately. When those per-output ``wait_tensor`` nodes form a
contiguous run, ``_fuse_batch_p2p_waits`` replaces them with one
``wait_tensors`` call, placed no later than the first use of an ``irecv``
buffer, and points those uses at its outputs.
"""

import operator

import torch


def _fuse_batch_p2p_waits(gm: torch.fx.GraphModule) -> None:
    from torch.distributed._functional_collectives import wait_tensor

    batch_targets = {
        torch.ops._c10d_functional.batch_p2p_ops,
        torch.ops._c10d_functional.batch_p2p_ops.default,
    }
    wait_targets = {
        wait_tensor,
        torch.ops._c10d_functional.wait_tensor,
        torch.ops._c10d_functional.wait_tensor.default,
    }
    graph = gm.graph
    changed = False

    for batch in list(graph.nodes):
        if batch.target not in batch_targets:
            continue

        outputs: dict[int, torch.fx.Node] = {}
        for user in batch.users:
            if (
                user.target is not operator.getitem
                or len(user.args) != 2
                or not isinstance(user.args[1], int)
            ):
                outputs.clear()
                break
            outputs[user.args[1]] = user
        if (
            not outputs
            or len(outputs) != len(batch.users)
            or sorted(outputs) != list(range(len(outputs)))
        ):
            continue

        waits: list[torch.fx.Node] = []
        for output in (outputs[i] for i in range(len(outputs))):
            output_waits = [
                user for user in output.users if user.target in wait_targets
            ]
            if len(output.users) != 1 or len(output_waits) != 1:
                waits.clear()
                break
            wait = output_waits[0]
            if wait.users:
                waits.clear()
                break
            waits.append(wait)
        if not waits:
            continue

        nodes = list(graph.nodes)
        positions = {node: i for i, node in enumerate(nodes)}
        first = min(waits, key=positions.__getitem__)
        last = max(waits, key=positions.__getitem__)
        between = nodes[positions[first] : positions[last] + 1]
        if any(node not in waits for node in between):
            continue

        op_list = batch.args[0]
        tensors = batch.args[3]
        has_static_inputs = (
            isinstance(op_list, (list, tuple))
            and isinstance(tensors, (list, tuple))
            and len(op_list) == len(tensors) == len(outputs)
        )
        insert_before = first
        if has_static_inputs:
            for op, tensor in zip(op_list, tensors):
                if op != "irecv" or not isinstance(tensor, torch.fx.Node):
                    continue
                for user in tensor.users:
                    if (
                        user is not batch
                        and positions[batch]
                        < positions.get(user, -1)
                        < positions[insert_before]
                    ):
                        insert_before = user

        with graph.inserting_before(insert_before):
            wait_tensors = graph.call_function(
                torch.ops._c10d_functional.wait_tensors.default,
                args=([outputs[i] for i in range(len(outputs))],),
            )

        if has_static_inputs:
            for i, (op, tensor) in enumerate(zip(op_list, tensors)):
                if op != "irecv" or not isinstance(tensor, torch.fx.Node):
                    continue
                users = [
                    user
                    for user in tensor.users
                    if user is not batch and positions.get(user, -1) > positions[batch]
                ]
                if not users:
                    continue
                with graph.inserting_after(wait_tensors):
                    waited = graph.call_function(
                        operator.getitem, args=(wait_tensors, i)
                    )
                for user in users:
                    user.replace_input_with(tensor, waited)
        for wait in waits:
            graph.erase_node(wait)
        changed = True

    if changed:
        graph.lint()
        gm.recompile()
