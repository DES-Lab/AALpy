# Cache structures storing membership queries and their outputs, used to avoid redundant queries to the SUL.
from typing import Any


class NonDeterminismError(Exception):
    """
    Raised when the system under learning answers the same input sequence with different outputs, i.e., when it
    behaves non-deterministically with respect to previously observed (cached) behaviour.

    Learning algorithms in AALpy assume a deterministic SUL, so learning cannot continue past this point. Raising a
    regular exception (instead of SystemExit) allows the caller to catch it, e.g. to retry, log, or report it.

    :param tuple prefix: Input sequence up to and including the input at which the conflict was detected.
    :param tuple expected: Output sequence previously observed (cached) for `prefix`.
    :param tuple observed: Output sequence just received from the SUL for `prefix`.
    """

    def __init__(self, prefix: tuple, expected: tuple, observed: tuple) -> None:
        # all constructor arguments are passed to Exception so that the error can be pickled
        # (e.g. when it crosses a process boundary)
        super().__init__(prefix, expected, observed)
        self.prefix = prefix
        self.expected = expected
        self.observed = observed

    def __str__(self) -> str:
        return f'Non-determinism detected.\n' \
               f'Error inserting: {self.prefix}\n' \
               f'Conflict detected: {self.expected[-1]} vs {self.observed[-1]}\n' \
               f'Expected Output: {self.expected}\n' \
               f'Received output: {self.observed}'


class Node:
    """
    Single node of a CacheTree.
    """
    __slots__ = ['value', 'children']

    def __init__(self, value: Any = None) -> None:
        """
        Creates a cache tree node.

        :param Any value: Output value associated with the node.
        """
        self.value = value
        self.children: dict[Any, 'Node'] = {}


class CacheTree:
    """
    Tree in which all membership queries and corresponding outputs/values are stored. Membership queries update the tree
    and while updating, check if determinism is maintained.
    Root node corresponds to the initial state, and from that point on, for every new input/output pair, a new child is
    created where the output is the value of the child, and the input is the transition leading from the parent to the
    child.
    """

    def __init__(self) -> None:
        """
        Creates an empty cache tree.
        """
        self.root_node = Node()
        self.curr_node: Node | None = None
        self.inputs: tuple = ()
        self.outputs: tuple = ()

    def reset(self) -> None:
        """
        Resets the current node and recorded inputs/outputs to the root of the cache tree.
        """
        self.curr_node = self.root_node
        self.inputs = ()
        self.outputs = ()

    def step_in_cache(self, inp: Any, out: Any) -> None:
        """
        Preform a step in the cache. If output exist for the current state, and is not the same as `out`, raise
        a NonDeterminismError.

        :param Any inp: Input.
        :param Any out: Output.
        :raises NonDeterminismError: If `out` conflicts with the cached output for the current input sequence.
        """
        self.inputs += (inp,)
        self.outputs += (out,)
        if inp is None:
            self.root_node.value = out
            return

        if inp not in self.curr_node.children.keys():
            node = Node(out)
            self.curr_node.children[inp] = node
        else:
            node = self.curr_node.children[inp]
            if node.value != out:
                expected_seq = self.outputs[:-1] + (node.value,)
                raise NonDeterminismError(self.inputs, expected_seq, self.outputs)
        self.curr_node = node

    def in_cache(self, input_seq: tuple) -> tuple | None:
        """
        Check if the result of the membership query for input_seq is cached is in the tree. If it is, return the
        corresponding output sequence.

        :param tuple input_seq: Corresponds to the membership query.
        :return tuple | None: Outputs associated with inputs if it is in the query, None otherwise.
        """
        curr_node = self.root_node

        output_seq = ()
        for letter in input_seq:
            if letter in curr_node.children.keys():
                curr_node = curr_node.children[letter]
                output_seq += (curr_node.value,)
            else:
                return None

        return output_seq

    def add_to_cache(self, input_sequence: tuple, output_sequence: tuple) -> None:
        """
        Add input-output sequence to cache.

        :param tuple input_sequence: Sequence of inputs.
        :param tuple output_sequence: Sequence of outputs corresponding to the inputs.
        """
        self.reset()
        for i, o in zip(input_sequence, output_sequence):
            self.step_in_cache(i, o)


class CacheDict:
    """
    Dictionary in which all membership queries and corresponding outputs/values are stored. Membership queries update
    the tree and while updating, check if determinism is maintained.
    Root node corresponds to the initial state, and from that point on, for every new input/output pair, a new child is
    created where the output is the value of the child, and the input is the transition leading from the parent to the
    child.
    """

    def __init__(self) -> None:
        """
        Creates an empty cache dictionary.
        """
        self.cache_dict: dict[tuple, Any] = dict()
        self.inputs: tuple = ()

    def reset(self) -> None:
        """
        Resets the recorded inputs.
        """
        self.inputs = ()
        pass

    def step_in_cache(self, inp: Any, out: Any) -> Any | None:
        """
        Preform a step in the cache. If output exist for the current state, and is not the same as `out`, raise
        a NonDeterminismError.

        :param Any inp: Input.
        :param Any out: Output.
        :raises NonDeterminismError: If `out` conflicts with the cached output for the current input sequence.
        :return Any | None: The cached output for the empty input sequence if inp is None, otherwise None.
        """

        if inp is None:
            return self.cache_dict[()]

        self.inputs += (inp,)

        if self.inputs not in self.cache_dict.keys():
            self.cache_dict[self.inputs] = out
        else:
            cache_output = self.cache_dict[self.inputs]
            if cache_output != out:
                expected_seq = self.get_output_sequence(self.inputs)
                received_seq = expected_seq[:-1] + (out,)
                raise NonDeterminismError(self.inputs, expected_seq, received_seq)

    def in_cache(self, input_seq: tuple) -> tuple | None:
        """
        Check if the result of the membership query for input_seq is cached is in the tree. If it is, return the
        corresponding output sequence.

        :param tuple input_seq: Corresponds to the membership query.
        :return tuple | None: Outputs associated with inputs if it is in the query, None otherwise.
        """
        if input_seq in self.cache_dict.keys():
            return self.get_output_sequence(input_seq)
        return None

    def add_to_cache(self, input_sequence: tuple, output_sequence: tuple) -> None:
        """
        Add input-output sequence to cache.

        :param tuple input_sequence: Sequence of inputs.
        :param tuple output_sequence: Sequence of outputs corresponding to the inputs.
        """
        for i in range(1, len(input_sequence) + 1):
            self.cache_dict[input_sequence[:i]] = output_sequence[i-1]

    def get_output_sequence(self, input_seq: tuple) -> tuple:
        """
        Reconstructs the output sequence for a cached input sequence.

        :param tuple input_seq: Input sequence whose outputs shall be retrieved.
        :return tuple: The output sequence corresponding to input_seq.
        """
        return tuple(self.cache_dict[input_seq[:i]] for i in range(1, len(input_seq) + 1))
