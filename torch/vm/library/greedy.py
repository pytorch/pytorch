"""Greedy decoding with early exit as a loop over tensors of fixed size: the
loop driver of this library.

``Greedy(model, stop_ids, max_new_tokens, pad_id)`` is called like the loop
it stands for (the prompts go through the model once, then one token per
sequence and step, the most likely one; a sequence that produces a stop
token leaves the batch; the loop ends when none is left or after
``max_new_tokens``) and returns what that loop returns: the new tokens of
every sequence, ``pad_id`` behind a sequence's last token, and how many each
got. ``model``, ``stop_ids``, ``max_new_tokens`` and ``pad_id`` are
attributes a caller may set; with ``follow=generator`` they are read from
that object (an existing generator with these attributes) on every call.

    from torch.vm.library import greedy, plain
    decode = greedy.Greedy(model, stops, 48, pad, decoder=plain.Gpt2())
    fast = torch.vm(lambda prompts: decode(prompts), passes=...)
    tokens, lengths = fast(prompts)

(``torch.vm.library.greedy_decode.generator`` puts the driver, the pass list
and the kernels together.)

What is different is how the loop is laid out, so that a region has the same
shapes at every step, for every batch size and prompt length of a bucket:

- the batch does not shrink: a finished sequence stays in its row and is
  masked out of the results (the rows of a causal language model do not see
  each other);
- the key-value cache has a fixed number of slots and is written in place;
- batch, prompt length and number of new tokens are padded up to buckets
  (padding rows never run; padding positions sit behind the real ones, where
  a causal model's real positions do not see them, and their slots are
  written over by the new tokens);
- the loop's state (the tokens chosen, the lengths, which rows run, the
  step) lives in tensors that are written in place: no Python number that
  changes from step to step enters the functions that do the work, the
  tensors stay where they are (a lowering reads and writes them at fixed
  addresses), and the result is read from them once, at the end of a call;
- ``steps_per_run`` steps are one call of the step function (one region
  run), and whether a row still runs is read once, behind them: the early
  exit is read every ``steps_per_run`` steps;
- the prompts but for their last token go through the model's blocks
  ``prompt_chunk`` positions at a time, as many chunks as the longest prompt
  needs; the last prompt token is the first step's input, so the loop is
  steps from its first token on;
- ``row_buckets``: once the rows that still run fit into the next smaller
  bucket they move into its tensors (their cache rows, their tokens so far,
  the loop's state), and the steps behind that have that bucket's shapes: a
  region variant per bucket, not per batch size;
- ``running_rows="mask"``: the step's kernels are handed which rows run
  (``torch.vm.library.rows``: the state's ``alive`` tensor is declared, and
  the kernels of that module leave the other rows out): one variant serves
  every count.
- ``moves=False``: a batch stays in the bucket it starts in (the row
  buckets are then sizes for batches of few prompts, whose prompt pass
  and steps have fewer rows; with the kernels for running rows a move
  gains little, and it is a read of the device in front of every call of
  the step function);
- ``ahead=True`` (no moves: one row bucket, or ``moves=False``): the driver does not wait
  for the device between two calls of the step function. Whether a row
  still runs is written to the state behind a call's steps, copied to
  pinned memory behind them, and read once the NEXT call's steps are queued
  (an event behind the copy is waited for, not the stream): the device
  always has the next steps to go on with. The steps queued behind the
  last row's end write nothing for any sequence; no call is queued beyond
  the ``max_new_tokens``.
- ``first_from_prompt=True`` (a decoder with ``chunk_logits``): where the
  prompt's last chunk holds the last prompt position and the prompts fill
  at least half of the state's rows, the first token is chosen from that
  chunk's own pass and the loop goes on behind the prompt; else (and
  without the knob) the last prompt token is the first step's input and
  that position is computed by a step, with every row of the batch
  running: the dearest step of a call. (The chunk chooses for every row of
  the state, a step costs by the rows that run: for a few prompts in a
  large state the step is the cheaper of the two.)

Where the layout does not apply (the decoder refuses the model, gradients
are enabled, the positions would pass the model's limit, the stop tokens are
no 1-D tensor of the prompts' device, a bucket's tensors are in use by
another call) the loop runs as it is written: ``follow(prompts)``, else the
decoder's ``stock`` loop. ``report()`` says how often, and why.

A decoder is what the driver asks of a model family (``plain.Gpt2``,
``tiny.TinyDecoder``): ``refuses(model)`` (a reason, or None),
``limit(model)`` (positions), ``dtype(model)``, ``cache(model, rows, slots,
device)``, ``tensors(cache)`` (its tensors, rows first), ``seek(cache,
position)`` (the next input goes to this slot), ``blocks(model, tokens,
cache, allowed, positions)`` (a chunk of the prompts into the cache),
``logits(model, tokens, cache, allowed, positions)`` (a step: the logits of
the last position) and ``stock(model, prompts, stop_ids, max_new_tokens,
pad_id)``; for ``first_from_prompt`` also ``chunk_logits(model, tokens,
cache, allowed, positions, at)`` (``blocks``, and the logits of the chunk's
position ``at``, a 0-d index tensor).
"""

import types
from typing import Any

import torch


__all__ = ["Greedy"]


CATALOG = [
    {
        "name": "torch.vm.library.greedy.Greedy",
        "needs": "a decoding loop whose batch shrinks and whose cache grows, as regions of fixed shapes: static state, several steps per region run, the exit read every few steps",
        "knobs": {
            "steps_per_run": "decode steps per call of the step function, 1 to 64; whether a row still runs is read behind each call (4; with the kernels for running rows 8 gave 10,663 new tokens/s against 10,136 at 4, built in 95 s against 65 s)",
            "row_buckets": "row counts with tensors of their own, 1 to 1024 each; running rows move into the next smaller one ((16, 8, 1))",
            "start_rows": "no batch starts in a bucket of fewer rows, 1 to 1024 (8)",
            "running_rows": "None, or 'mask': the state's alive tensor is declared to torch.vm.library.rows (None)",
            "moves": "running rows move into the next smaller bucket once they fit (True); False: a batch stays where it starts",
            "first_from_prompt": "the first token is chosen from the prompt's last chunk where that chunk holds the last prompt position and the prompts fill at least half of the state's rows; no step computes that position a second time (False; DistilGPT2, 16 prompts of 32 tokens: that step runs every row, and the recipe is 1 to 2.7% faster without it)",
            "ahead": "the next call of the step function is queued before the exit of the one before is read (one row bucket or moves=False; False)",
            "prompt_chunk": "prompt positions per pass through the blocks; divides length_bucket; 0: one piece (32)",
            "chunk_rows": "a state of fewer rows takes its prompts in one piece, 1 to 1024 (16)",
            "length_bucket": "prompt lengths and numbers of new tokens are padded up to multiples of it, 1 to 4096 (64)",
            "stop_bucket": "stop sets are padded up to multiples of it, 1 to 4096 (16)",
        },
        "regime": "DistilGPT2 on one H100, 16 prompts of 32 tokens, up to 48 new tokens, early exit: 8,902 new tokens/s with row_buckets=(16, 8, 1) where the same loop tuned by hand for this model gives 8,914 (side by side, alternating); its regions are built in 110 to 139 s",
        "guard": "runs the loop as written, with the reason in report(), where the decoder refuses the model, gradients are enabled, positions would pass the model's limit or a bucket is in use; a knob out of its range raises ValueError",
        "example": "library_greedy buckets",
    },
]


def _round_up(n: int, bucket: int) -> int:
    return max(bucket, -(-n // bucket) * bucket)


def _whole(name: str, value: Any, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(
            f"{name} is a whole number from {low} to {high}; got {value!r}"
        )
    return value


class _State:
    """The tensors of one bucket of sizes: the padded inputs, the loop's
    state and the cache."""

    def __init__(self, decoder, model, rows, prompt, new, stops, device, spare, chunk):
        self.rows, self.prompt, self.new, self.stops = rows, prompt, new, stops
        # SPARE steps may run behind the last one (the steps between two
        # reads of how many rows run): they write nothing for any sequence,
        # into slots and columns of their own.
        self.slots = prompt + new + spare
        long = {"dtype": torch.long, "device": device}
        self.prompts = torch.zeros(rows, prompt, **long)
        self.stop_ids = torch.full((stops,), -1, **long)
        self.tokens = torch.zeros(rows, new + spare, **long)
        self.lengths = torch.zeros(rows, **long)
        self.alive = torch.zeros(rows, dtype=torch.bool, device=device)
        # The token each row chose last: the next step's input.
        self.token = torch.zeros(rows, **long)
        # The token the prompt's last chunk chose (``first_from_prompt``).
        self.first = torch.zeros(rows, **long)
        self.step = torch.zeros((), **long)  # how many tokens have been chosen
        self.limit = torch.zeros((), **long)  # how many may be
        self.prompt_length = torch.zeros((), **long)
        self.pad = torch.zeros((), **long)
        self.row_index = torch.arange(rows, device=device)
        # Which row of a larger state each row came from (a move).
        self.origin = torch.arange(rows, device=device)
        self.slot_index = torch.arange(self.slots, device=device)
        self.cache = decoder.cache(model, rows, self.slots, device)
        self.busy = False  # a call is decoding in these tensors
        self.chunk = chunk
        self.chunk_tokens = torch.zeros(rows, chunk, **long)
        self.chunk_offset = torch.zeros((), **long)
        self.chunk_index = torch.arange(chunk, device=device)
        # For report(): the steps made by the calls that started here.
        self.made = torch.zeros((), **long)
        # Whether any row runs behind the last call of the step function,
        # for a driver that reads it later (``ahead``); ``ready`` is a
        # tensor of the host that is always True; ``notes`` is how the
        # host reads ``flag`` without waiting for what is queued behind it.
        self.flag = torch.zeros((), dtype=torch.bool, device=device)
        self.ready = torch.ones((), dtype=torch.bool)
        self.notes: Any = None


def _choose(st: _State, logits: torch.Tensor) -> None:
    """One step of the loop's bookkeeping on the logits of the last
    position: the token, the results, which rows go on."""
    token = logits.argmax(-1)
    alive = st.alive
    chosen = torch.where(alive, token, st.pad)[:, None]
    st.tokens.index_copy_(1, st.step.reshape(1), chosen)
    st.lengths.add_(alive)
    st.step.add_(1)
    # torch.isin, with sizes that do not come from the data.
    stopped = (token[:, None] == st.stop_ids[None, :]).any(1)
    st.alive.logical_and_(stopped.logical_not_()).logical_and_(st.step < st.limit)
    st.token.copy_(token)


def _seat(decoder: Any, st: _State) -> None:
    """The loop's start behind the prompt's chunks: the last prompt token is
    the first step's input, at the last prompt position, and the cache goes
    on there (that slot and those of the padding are written over)."""
    last = st.prompt_length - 1
    decoder.seek(st.cache, last)
    st.token.copy_(st.prompts.index_select(1, last.reshape(1))[:, 0])


def _prompt_chunk(decoder: Any, model: Any, st: _State) -> torch.Tensor:
    """One chunk of the prompts through the model's blocks into the cache:
    the positions from ``chunk_offset`` on. Behind it the loop is seated
    (right behind the last chunk)."""
    decoder.seek(st.cache, st.chunk_offset)
    position = st.chunk_offset + st.chunk_index
    # A position sees the slots up to its own: those of the chunks before
    # it and of this one.
    sees = (st.slot_index[None, :] <= position[:, None])[None, None]
    allowed = sees.expand(st.rows, 1, st.chunk, st.slots)
    positions = position[None, :].expand(st.rows, st.chunk)
    decoder.blocks(model, st.chunk_tokens, st.cache, allowed, positions)
    _seat(decoder, st)
    return st.chunk_offset >= 0


def _prompt_chunk_first(decoder: Any, model: Any, st: _State) -> torch.Tensor:
    """``_prompt_chunk`` for the chunk that holds the last prompt position:
    the first token is chosen from the logits of that position (into
    ``st.first``; the loop's state is written elsewhere), and the cache goes
    on behind the prompt: no step computes that position a second time."""
    decoder.seek(st.cache, st.chunk_offset)
    position = st.chunk_offset + st.chunk_index
    sees = (st.slot_index[None, :] <= position[:, None])[None, None]
    allowed = sees.expand(st.rows, 1, st.chunk, st.slots)
    positions = position[None, :].expand(st.rows, st.chunk)
    at = st.prompt_length - 1 - st.chunk_offset
    logits = decoder.chunk_logits(
        model, st.chunk_tokens, st.cache, allowed, positions, at
    )
    st.first.copy_(logits.argmax(-1))
    decoder.seek(st.cache, st.prompt_length)
    return st.chunk_offset >= 0


def _first_choice(st: _State) -> None:
    """The loop's bookkeeping for the token the prompt's last chunk chose:
    what ``_choose`` does behind a step."""
    token, alive = st.first, st.alive
    chosen = torch.where(alive, token, st.pad)[:, None]
    st.tokens.index_copy_(1, st.step.reshape(1), chosen)
    st.lengths.add_(alive)
    st.step.add_(1)
    stopped = (token[:, None] == st.stop_ids[None, :]).any(1)
    st.alive.logical_and_(stopped.logical_not_()).logical_and_(st.step < st.limit)
    st.token.copy_(token)


def _step(decoder: Any, model: Any, st: _State) -> None:
    """One step: the tokens chosen last through the model, and the next."""
    position = st.prompt_length + st.step - 1
    sees = (st.slot_index <= position)[None, None, None, :]
    allowed = sees.expand(st.rows, 1, 1, st.slots)
    positions = position.expand(st.rows, 1)
    logits = decoder.logits(model, st.token[:, None], st.cache, allowed, positions)
    _choose(st, logits)


def _steps(decoder: Any, model: Any, st: _State, count: int) -> torch.Tensor:
    """COUNT steps; whether any row still runs behind them."""
    for _ in range(count):
        _step(decoder, model, st)
    return st.alive.any()


class _Notes:
    """Values read off a device without holding it up. ``take(i, flag)``
    queues a copy of ``flag`` (a bool of the device) to pinned memory
    behind the work queued so far, and an event behind the copy;
    ``read(i)`` waits for that event (not for what was queued behind it)
    and returns the value. On the host there is nothing to wait for: the
    copy is the value."""

    def __init__(self, count: int, device: torch.device) -> None:
        self.cuda = device.type == "cuda"
        self.device = device
        self.host = torch.zeros(count, dtype=torch.bool)
        if self.cuda:
            self.host = self.host.pin_memory()
        self.slots = [self.host[i] for i in range(count)]
        self.events = [torch.cuda.Event() for _ in range(count)] if self.cuda else []
        self.count = count

    def take(self, i: int, flag: torch.Tensor) -> None:
        self.slots[i].copy_(flag, non_blocking=True)
        if self.cuda:
            # Behind the copy: on the stream of the flag's device, which
            # need not be the current device's.
            self.events[i].record(torch.cuda.current_stream(self.device))

    def read(self, i: int) -> bool:
        if self.cuda:
            self.events[i].synchronize()
        return bool(self.slots[i])


def _steps_unread(decoder: Any, model: Any, st: _State, count: int) -> torch.Tensor:
    """COUNT steps; whether any row still runs behind them is also written
    to the state (``st.flag``), for a caller that goes on without the
    device and reads it later."""
    for _ in range(count):
        _step(decoder, model, st)
    more = st.alive.any()
    st.flag.copy_(more)
    return more


def _move(decoder: Any, st: _State, small: _State) -> torch.Tensor:
    """The rows of ST that still run (at most as many as SMALL has rows)
    into the first rows of SMALL, a state of fewer rows and the same
    lengths: their cache rows, their tokens so far and the loop's state.
    Rows of SMALL beyond them hold finished rows of ST, which no step
    writes to."""
    order = torch.argsort(st.alive.long(), descending=True, stable=True)
    order = order[: small.rows]
    small.origin.copy_(order)
    for to, of in zip(decoder.tensors(small.cache), decoder.tensors(st.cache)):
        to.copy_(of.index_select(0, order))
    small.alive.copy_(st.alive.index_select(0, order))
    small.token.copy_(st.token.index_select(0, order))
    small.lengths.copy_(st.lengths.index_select(0, order))
    small.tokens.copy_(st.tokens.index_select(0, order))
    small.stop_ids.copy_(st.stop_ids)
    small.step.copy_(st.step)
    small.limit.copy_(st.limit)
    small.prompt_length.copy_(st.prompt_length)
    small.pad.copy_(st.pad)
    decoder.seek(small.cache, small.prompt_length + small.step - 1)
    return small.alive.any()


def _back(st: _State, small: _State) -> torch.Tensor:
    """The rows that ``_move`` took out of ST, as SMALL has them now, back
    into their rows of ST."""
    st.tokens.index_copy_(0, small.origin, small.tokens)
    st.lengths.index_copy_(0, small.origin, small.lengths)
    st.step.copy_(small.step)
    return st.lengths.sum()


class Greedy:
    """decode = Greedy(model, stop_ids, max_new_tokens, pad_id, decoder=...);
    tokens, lengths = decode(prompts). See the module for the knobs."""

    def __init__(
        self,
        model: Any = None,
        stop_ids: torch.Tensor | None = None,
        max_new_tokens: int | None = None,
        pad_id: int = 0,
        *,
        follow: Any = None,
        decoder: Any = None,
        steps_per_run: int = 4,
        row_buckets: tuple[int, ...] = (16, 8, 1),
        start_rows: int = 8,
        running_rows: str | None = None,
        prompt_chunk: int = 32,
        chunk_rows: int = 16,
        length_bucket: int = 64,
        stop_bucket: int = 16,
        ahead: bool = False,
        moves: bool = True,
        first_from_prompt: bool = False,
    ) -> None:
        if decoder is None:
            raise TypeError(
                "Greedy needs decoder=: what it asks of the model's family (torch.vm.library.plain.Gpt2(), torch.vm.library.tiny.TinyDecoder())"
            )
        if follow is None:
            follow = types.SimpleNamespace(
                model=model,
                stop_ids=stop_ids,
                max_new_tokens=max_new_tokens,
                pad_id=pad_id,
            )
            self._stock = None
        else:
            self._stock = follow
        self._settings = follow
        self.decoder = decoder
        self.steps_per_run = _whole("steps_per_run", steps_per_run, 1, 64)
        if (
            not isinstance(row_buckets, (tuple, list))
            or not row_buckets
            or len(set(row_buckets)) != len(row_buckets)
        ):
            raise ValueError(
                f"row_buckets is a tuple of distinct row counts, each from 1 to 1024; got {row_buckets!r}"
            )
        for rows in row_buckets:
            _whole("a row bucket", rows, 1, 1024)
        self.row_buckets = tuple(sorted(row_buckets, reverse=True))
        self.start_rows = _whole("start_rows", start_rows, 1, 1024)
        if running_rows not in (None, "mask"):
            raise ValueError(f"running_rows is None or 'mask'; got {running_rows!r}")
        self.running_rows = running_rows
        if type(ahead) is not bool:
            raise ValueError(f"ahead is True or False; got {ahead!r}")
        if type(moves) is not bool:
            raise ValueError(f"moves is True or False; got {moves!r}")
        if type(first_from_prompt) is not bool:
            raise ValueError(
                f"first_from_prompt is True or False; got {first_from_prompt!r}"
            )
        if first_from_prompt and not hasattr(decoder, "chunk_logits"):
            raise ValueError(
                "first_from_prompt needs a decoder with chunk_logits (the logits of one position of a prompt chunk)"
            )
        self.first_from_prompt = first_from_prompt
        self.moves = moves and len(row_buckets) > 1
        # Without moves nothing has to be read between two calls of the
        # step function but the exit.
        self.ahead = ahead and not self.moves
        self.length_bucket = _whole("length_bucket", length_bucket, 1, 4096)
        self.stop_bucket = _whole("stop_bucket", stop_bucket, 1, 4096)
        _whole("prompt_chunk", prompt_chunk, 0, length_bucket)
        if prompt_chunk and length_bucket % prompt_chunk:
            raise ValueError(
                f"prompt_chunk divides length_bucket ({length_bucket}), or is 0 (one piece); got {prompt_chunk!r}"
            )
        self.prompt_chunk = prompt_chunk
        self.chunk_rows = _whole("chunk_rows", chunk_rows, 1, 1024)
        # A batch starts in the smallest bucket of at least start_rows rows
        # that holds it; where no bucket is that large, in the largest.
        starts = [r for r in self.row_buckets if r >= self.start_rows]
        self._starts = tuple(sorted(starts or self.row_buckets[:1]))
        self._states: dict[Any, Any] = {}
        self._counts = dict.fromkeys(
            ("calls", "stock_calls", "pieces", "chunk_runs", "moves"), 0
        )
        self._why_stock: dict[str, int] = {}

    model = property(
        lambda self: self._settings.model,
        lambda self, value: setattr(self._settings, "model", value),
    )
    stop_ids = property(
        lambda self: self._settings.stop_ids,
        lambda self, value: setattr(self._settings, "stop_ids", value),
    )
    max_new_tokens = property(
        lambda self: self._settings.max_new_tokens,
        lambda self, value: setattr(self._settings, "max_new_tokens", value),
    )
    pad_id = property(
        lambda self: self._settings.pad_id,
        lambda self, value: setattr(self._settings, "pad_id", value),
    )

    def report(self) -> dict[str, Any]:
        """What the driver did so far: calls, calls that ran the loop as
        written and why, pieces of batches above the largest bucket, runs of
        the chunk function, moves into a smaller bucket, steps made and runs
        of the step function (from the steps), and the states (rows, prompt
        positions, new tokens, stop tokens) with the positions of a chunk."""
        states = sorted((*key[:4], st.chunk) for key, st in self._states.items())
        steps = sum(int(st.made) for st in self._states.values())
        return {
            **self._counts,
            "steps": steps,
            "step_runs": steps // self.steps_per_run,
            "why_stock": dict(self._why_stock),
            "states": states,
            "steps_per_run": self.steps_per_run,
            "row_buckets": self.row_buckets,
            "running_rows": self.running_rows,
        }

    def _refuses(self, model, prompts, new, stop_ids) -> str | None:
        if torch.is_grad_enabled():
            return "gradients are enabled"
        why = self.decoder.refuses(model)
        if why is not None:
            return why
        if not isinstance(prompts, torch.Tensor) or prompts.dim() != 2:
            return "the prompts are no 2-D tensor"
        if prompts.dtype != torch.long or 0 in prompts.shape:
            return "the prompts are empty or no int64 tensor"
        if type(new) is not int or new < 1:
            return "max_new_tokens is no whole number above 0"
        if not isinstance(stop_ids, torch.Tensor) or stop_ids.dim() != 1:
            return "stop_ids is no 1-D tensor"
        if stop_ids.dtype != torch.long or stop_ids.device != prompts.device:
            return "stop_ids is no int64 tensor on the prompts' device"
        size = self.length_bucket
        ends = (
            _round_up(prompts.shape[1], size)
            + _round_up(new, size)
            + self.steps_per_run
        )
        if ends > self.decoder.limit(model):
            return "the positions would pass the model's limit"
        return None

    def _state_of(self, model, key):
        """The state of a bucket (rows, prompt positions, new tokens, stop
        tokens, device, model, dtype), made at its first use."""
        st = self._states.get(key)
        if st is None:
            rows, prompt = key[0], key[1]
            pieces = self.prompt_chunk and rows >= self.chunk_rows
            chunk = self.prompt_chunk if pieces else prompt
            # The state's tensors are written in place by later calls, under
            # whatever mode those run in.
            with torch.inference_mode(False), torch.no_grad():
                st = _State(self.decoder, model, *key[:5], self.steps_per_run, chunk)
            if self.ahead:
                # One read per call of the step function at most.
                runs = -(-(st.new + self.steps_per_run) // self.steps_per_run)
                st.notes = _Notes(runs, st.flag.device)
            if self.running_rows == "mask":
                from torch.vm.library import rows as rows_library

                unread = (st.token, *self.decoder.tensors(st.cache))
                rows_library.declare(st.alive, unread=unread)
            self._states[key] = st
        return st

    def __call__(self, prompts):
        settings = self._settings
        model, new, stop_ids = (
            settings.model,
            settings.max_new_tokens,
            settings.stop_ids,
        )
        self._counts["calls"] += 1
        why = self._refuses(model, prompts, new, stop_ids)
        if why is None:
            batch, top = prompts.shape[0], self.row_buckets[0]
            if batch > top:
                # A batch above the largest bucket: in pieces of that size.
                self._counts["pieces"] += -(-batch // top)
                parts = [
                    self._piece(prompts[i : i + top]) for i in range(0, batch, top)
                ]
                return torch.cat([p[0] for p in parts]), torch.cat(
                    [p[1] for p in parts]
                )
            return self._piece(prompts)
        return self._as_written(prompts, why)

    def _as_written(self, prompts, why):
        self._counts["stock_calls"] += 1
        self._why_stock[why] = self._why_stock.get(why, 0) + 1
        if self._stock is not None:
            return self._stock(prompts)
        s = self._settings
        return self.decoder.stock(
            s.model, prompts, s.stop_ids, s.max_new_tokens, s.pad_id
        )

    def _piece(self, prompts):
        settings = self._settings
        model, new, stop_ids = (
            settings.model,
            settings.max_new_tokens,
            settings.stop_ids,
        )
        batch = prompts.shape[0]
        rows = next((r for r in self._starts if r >= batch), self.row_buckets[0])
        key = (
            rows,
            _round_up(prompts.shape[1], self.length_bucket),
            _round_up(new, self.length_bucket),
            _round_up(stop_ids.shape[0], self.stop_bucket),
            prompts.device,
            model,
            self.decoder.dtype(model),
        )
        st = self._state_of(model, key)
        if st.busy:
            # A call from inside a call, or from another thread.
            return self._as_written(prompts, "the bucket's tensors are in use")
        st.busy = True
        try:
            if st.notes is None:
                return self._decode_into(st, settings, model, prompts, new, stop_ids)
            return self._decode_into_ahead(st, settings, model, prompts, new, stop_ids)
        finally:
            st.busy = False

    def _decode_into(self, st, settings, model, prompts, new, stop_ids):
        rows, length = prompts.shape
        stops = stop_ids.shape[0]
        st.prompts[:rows, :length] = prompts
        st.stop_ids.fill_(-1)
        st.stop_ids[:stops] = stop_ids
        st.tokens.fill_(settings.pad_id)
        st.pad.fill_(settings.pad_id)
        st.lengths.zero_()
        st.step.zero_()
        st.prompt_length.fill_(length)
        st.limit.fill_(new)
        torch.lt(st.row_index, rows, out=st.alive)
        # What follows has the same shapes for every call of the bucket;
        # what is above has the caller's.
        tokens, lengths = st.tokens[:rows, :new], st.lengths[:rows]
        first = self._chunks(model, st, length, rows)
        if first:
            self._first(st)
        self._loop(model, st)
        st.made.add_(st.step)
        if first:
            # The steps made: the chunk's token is none of them.
            st.made.sub_(1)
        # The caller's own tensors: the rows and steps of this call out of
        # the bucket's, read once.
        return tokens.clone(), lengths.clone()

    def _decode_into_ahead(self, st, settings, model, prompts, new, stop_ids):
        """``_decode_into`` for a driver that does not wait for the device
        (``ahead``): the prompt's chunks are queued first (they read the
        prompts and their length only), and the loop's state is written
        while they run."""
        rows, length = prompts.shape
        stops = stop_ids.shape[0]
        st.prompts[:rows, :length] = prompts
        st.prompt_length.fill_(length)
        first = self._chunks(model, st, length, rows)
        st.stop_ids.fill_(-1)
        st.stop_ids[:stops] = stop_ids
        st.tokens.fill_(settings.pad_id)
        st.pad.fill_(settings.pad_id)
        st.lengths.zero_()
        st.step.zero_()
        st.limit.fill_(new)
        torch.lt(st.row_index, rows, out=st.alive)
        tokens, lengths = st.tokens[:rows, :new], st.lengths[:rows]
        if first:
            # The first token is chosen: one step less to queue.
            self._first(st)
        self._loop_ahead(model, st, new - first)
        st.made.add_(st.step)
        if first:
            st.made.sub_(1)
        return tokens.clone(), lengths.clone()

    def _chunks(self, model, st, length, batch):
        """The prompts but for their last token through the blocks, as many
        chunks as LENGTH needs, each from a frame of its own. Returns
        whether the last chunk chose the first token (``first_from_prompt``,
        where the last prompt position is in that chunk and the BATCH
        prompts fill at least half of the state's rows)."""
        offset, first = 0, False
        chooses = self.first_from_prompt and 2 * batch >= st.rows
        while offset < length - 1:
            st.chunk_offset.fill_(offset)
            st.chunk_tokens.copy_(st.prompts[:, offset : offset + st.chunk])
            first = chooses and offset + st.chunk >= length
            if first:
                self._chunk_first(model, st)
            elif st.notes is None:
                self._chunk(model, st)
            else:
                self._chunk_unread(model, st)
            offset += st.chunk
            self._counts["chunk_runs"] += 1
        if offset == 0:
            # A prompt of one token: nothing goes in front of the first step.
            _seat(self.decoder, st)
        return first

    def _chunk_first(self, model, st):
        """The chunk that chooses the first token, not waited for (see
        ``_chunk_unread``)."""
        _prompt_chunk_first(self.decoder, model, st)
        return bool(st.ready)

    def _first(self, st):
        """The first token's bookkeeping, from a frame of its own."""
        _first_choice(st)
        return bool(st.ready)

    def _chunk(self, model, st):
        """One chunk. The read at its end keeps this call out of what a
        compiler makes of the caller's frames, whose numbers (the prompt's
        length, where a chunk starts) differ from call to call."""
        return bool(_prompt_chunk(self.decoder, model, st))

    def _chunk_unread(self, model, st):
        """One chunk, not waited for: the read at its end (which keeps this
        call out of what a compiler makes of the caller's frames) is of a
        tensor of the host."""
        _prompt_chunk(self.decoder, model, st)
        return bool(st.ready)

    def _unread(self, model, st):
        """The next steps, not waited for (see ``_chunk_unread``): what
        they hand out is dropped, the state has it (``st.flag``)."""
        _steps_unread(self.decoder, model, st, self.steps_per_run)
        return bool(st.ready)

    def _loop_ahead(self, model, st, new):
        """The steps, with the device kept busy: a call of the step
        function is queued, then the exit of the call BEFORE it is read
        (``_Notes``). At most as many calls as NEW tokens need: behind
        them no row runs (the state counts the steps), so the last one
        needs no read, and no step is queued that would pass the state's
        spare columns and slots."""
        notes = st.notes
        runs = min(-(-new // self.steps_per_run), notes.count)
        for i in range(runs):
            self._unread(model, st)
            notes.take(i, st.flag)
            if i and not notes.read(i - 1):
                break

    def _loop(self, model, st):
        """The steps. Nothing that is another object or another number from
        call to call or from step to step is in the frames below: the state
        counts the steps, and a sequence does not run once it has its
        ``max_new_tokens``. In front of the next steps, the rows that still
        run move into the next smaller bucket where they fit; at the end the
        moved rows are written back, the last move first."""
        moved = []
        try:
            while True:
                if self.moves and st.rows > self.row_buckets[-1]:
                    small = self._smaller(model, st)
                    if small is not None:
                        self._moved(st, small)
                        moved.append((st, small))
                        st = small
                if not self._more(model, st):
                    break
        finally:
            while moved:
                big, small = moved.pop()
                _back(big, small)
                small.busy = False

    def _smaller(self, model, st):
        """The state of the next smaller row bucket, taken for this call,
        where it holds the rows of ST that still run and its tensors are
        free; else None."""
        running = int(st.alive.sum())
        rows = next(r for r in self.row_buckets if r < st.rows)
        if running == 0 or running > rows:
            return None
        key = (rows, st.prompt, st.new, st.stops, st.row_index.device, model)
        small = self._state_of(model, (*key, self.decoder.dtype(model)))
        if small.busy:
            return None
        small.busy = True
        self._counts["moves"] += 1
        return small

    def _moved(self, st, small):
        """The rows that still run, moved from ST into SMALL (called from
        the loop's frame, like the steps)."""
        return bool(_move(self.decoder, st, small))

    def _more(self, model, st):
        """The next steps; whether any row still runs behind them."""
        return bool(_steps(self.decoder, model, st, self.steps_per_run))
