# Resetless hW active automata learning algorithm (Groz et al.), plus its top-level entry point run_hW.
import time
from collections.abc import Callable
from collections import deque
from typing import Any

from aalpy.automata import MealyState, MealyMachine, MooreState, MooreMachine
from aalpy.base import Automaton, SUL
from aalpy.utils.HelperFunctions import all_suffixes, print_learning_info
from .hW_datastructures import ModelState, HomingSequenceIndex
from .resetless_oracles import hWOracle, find_counterexample_in_trace


class hW:
    """Adaptation of hW resetless inference (Groz et al.) capable of learning Mealy and Moore machines, as well as DFAs.

    States are identified by their responses to the characterization set W after an
    application of the homing sequence h; both h and W are refined on the fly.

    Optimizations:
    - all query answers are cached, and answers are additionally mined from the
      already-observed trace (_mine_h_w_response), so nothing is asked twice
    - homing is skipped whenever the SUL's current state is still known, e.g. after
      cache hits or probes fully predicted by the conjecture (tracked_state)
    - h non-determinism is checked incrementally over the global trace, skipping
      self-overlapping h occurrences that would blow up the index quadratically
    - on h non-determinism, h is extended by the shortest diverging witness among
      all pairs that diverged in the same check
    """

    def __init__(self, input_al: list, sul: SUL,
                 automaton_type: str,
                 eq_oracle: hWOracle,
                 query_for_initial_state: bool = False,
                 H: tuple | None = None,
                 W: list | None = None) -> None:
        """
        Creates the hW learner and performs the initial SUL reset/W setup.

        :param list input_al: input alphabet.
        :param SUL sul: system under learning.
        :param str automaton_type: type of automaton to be learned, either 'mealy' or 'moore'.
        :param hWOracle eq_oracle: resetless equivalence oracle used during the learning rounds.
        :param bool query_for_initial_state: if True, query the SUL to identify the true initial state.
        :param tuple | None H: optional user-provided homing sequence.
        :param list | None W: optional user-provided characterization set.
        """

        assert automaton_type in ('mealy', 'moore')
        self.is_moore = automaton_type == 'moore'
        self.input_alphabet = input_al # to ensure determinism if passed as set
        self.sul = sul
        self.query_for_initial_state = query_for_initial_state

        self.homing_sequence = tuple(H) if H is not None else ()
        self.W = []
        self._user_provided_h = H is not None

        self.global_trace = []

        self.interrupt = False

        self.state_map = {}                # full W-profile -> ModelState
        self.h_response_map = {}           # h-response -> partial or complete ModelState
        self.dictionary = {}               # (h, h_response, alpha, x, w) -> (alpha_out, x_out, w_out)
        self.h_w_dictionary = {}           # (h, h_response, w) -> w_out
        self._conjecture_probe_seen = set()
        self._aut_state_by_hs = {}         # hs -> automaton state of the latest created model

        # incremental h-ND index over global_trace
        self.h_index = HomingSequenceIndex()

        # equivalence oracle used during the learning rounds
        self.oracle = eq_oracle
        self.oracle.learner = self

        # reset/initialize the SUL
        sul.pre()

        if W is not None:
            for w in W:
                self.add_to_W(tuple(w))
        if self.is_moore:
            self.add_to_W(())
        if self._user_provided_h:
            self.add_h_to_W()

    @staticmethod
    def _unwrap_output(output: Any) -> Any:
        """
        Unpack 1-element output tuples returned by some SULs.

        :param Any output: output as returned by the SUL.
        :return Any: unwrapped output.
        """
        if isinstance(output, tuple) and len(output) == 1:
            return output[0]
        return output

    def add_to_W(self, sequence: tuple, preserve_h: bool = True) -> bool:
        """
        Add a sequence to W and drop its proper prefixes (h and the Moore empty
        suffix are always kept).

        :param tuple sequence: sequence to add to W.
        :param bool preserve_h: if True, the current homing sequence is kept in W even if it is a proper prefix
            of sequence.
        :return bool: True if W changed.
        """
        sequence = tuple(sequence)
        if sequence in self.W:
            return False

        self.W.append(sequence)
        self.W = [
            w for w in self.W
            if w == sequence
            or (preserve_h and w == self.homing_sequence)
            or (self.is_moore and w == ())
            or sequence[:len(w)] != w
        ]
        return True

    def add_h_to_W(self) -> bool:
        """
        Ensure h (or an extension of it) is part of W.

        :return bool: True if W changed.
        """
        h = self.homing_sequence
        if h in self.W:
            return False
        if any(w[:len(h)] == h for w in self.W):
            return False
        return self.add_to_W(h, preserve_h=False)

    def step_wrapper(self, letter: Any) -> Any:
        """
        Single SUL step that is recorded in the global trace.

        :param Any letter: input executed on the SUL.
        :return Any: output observed after executing the input.
        """
        output = self._unwrap_output(self.sul.step(letter))
        self.global_trace.append((letter, output))
        self.sul.num_steps += 1
        return output

    def execute_homing_sequence(self) -> tuple:
        """
        Execute h, run the non-determinism check, and return the observed response.

        :return tuple: response observed for the homing sequence.
        """
        response = tuple(self.step_wrapper(i) for i in self.homing_sequence)
        # a deliberate homing execution must always enter the h-ND index, even if it
        # overlaps an incidental occurrence registered just before it
        forced = len(self.global_trace) if self.homing_sequence else None
        self.check_h_ND_consistency(forced_cont_start=forced)
        return response

    def execute_sequence(self, seq_under_test: tuple) -> tuple:
        """
        Execute a sequence and return its outputs. The empty sequence (Moore only)
        reads the current state output without moving the SUL.

        :param tuple seq_under_test: sequence to execute.
        :return tuple: outputs observed for the sequence.
        """
        if not seq_under_test and self.is_moore:
            return (self._unwrap_output(self.sul.step(None)),)
        return tuple(self.step_wrapper(i) for i in seq_under_test)

    def _add_shortest_new_suffix_to_W(self, sequence: tuple) -> bool:
        """
        Extend W with the shortest suffix of sequence not yet in W (the
        counterexample processing rule).

        :param tuple sequence: sequence whose suffixes are candidates for extending W.
        :return bool: True if W changed.
        """
        for s in sorted((tuple(s) for s in all_suffixes(sequence)), key=len):
            if self.add_to_W(s):
                return True
        return False

    def execute_conjecture_path(self, start_state: ModelState, path: tuple) -> tuple[ModelState, tuple] | None:
        """
        Walk path on the SUL while verifying outputs against the conjecture.
        On a mismatch, extend W with the failing prefix (or drop the stale transition
        data if the prefix is already in W) and return None.

        Adding the full prefix (instead of a suffix as for counterexamples) is
        deliberate: it benchmarks measurably better here, as the prefix starts at
        the very state pair that the conjecture confused.

        :param ModelState start_state: conjecture state the path starts from.
        :param tuple path: input sequence to walk.
        :return tuple[ModelState, tuple] | None: (reached state, observed outputs) on success, None on a mismatch.
        """
        state = start_state
        observed_outputs = []
        for pos, i in enumerate(path):
            observed_output = self.step_wrapper(i)
            observed_outputs.append(observed_output)
            if state.output_fun.get(i) != observed_output:
                if self.add_to_W(path[:pos + 1]):
                    self._reset_state_data()
                    self.interrupt = True
                else:
                    state.transitions.pop(i, None)
                    state.output_fun.pop(i, None)
                    state.learned_w_per_input[i].clear()
                    for key in list(state.transition_w_values):
                        if key[0] == i:
                            del state.transition_w_values[key]
                return None

            state = state.transitions[i]
        return state, tuple(observed_outputs)

    def create_daisy_hypothesis(self) -> Automaton:
        """
        Single-state hypothesis with self-loops; its first counterexample seeds h.

        :return Automaton: single-state Mealy or Moore machine.
        """
        if self.is_moore:
            state = MooreState('s0', output=self._unwrap_output(self.sul.step(None)))
        else:
            state = MealyState('s0')
        for i in self.input_alphabet:
            output = self.step_wrapper(i)
            state.transitions[i] = state
            if not self.is_moore:
                state.output_fun[i] = output

        machine_class = MooreMachine if self.is_moore else MealyMachine
        mm = machine_class(state, [state])
        mm.current_state = state
        return mm

    def _reset_state_data(self, reset_h_index: bool = False) -> None:
        """
        Discard the identified states. The h-ND index depends only on h, not on W,
        so W-driven resets keep it (preserving comparison progress and minable data).

        :param bool reset_h_index: if True, also reset the incremental h-ND index.
        """
        self.state_map.clear()
        self.h_response_map.clear()
        self._conjecture_probe_seen.clear()
        if reset_h_index:
            self.h_index.reset(len(self.global_trace))

    def _all_states(self) -> list:
        """
        All known states, complete and partial, without duplicates.

        :return list: list of ModelState instances.
        """
        seen = set()
        states = []
        for state in list(self.state_map.values()) + list(self.h_response_map.values()):
            if id(state) not in seen:
                seen.add(id(state))
                states.append(state)
        return states

    def check_h_ND_consistency(self, forced_cont_start: int | None = None) -> bool:
        """
        Detect non-determinism of h: two same-response h occurrences whose
        continuations agree on inputs but differ in outputs. On detection h is
        extended with the diverging input sequence and all state data is reset.

        :param int | None forced_cont_start: continuation start that must be registered in the h-ND index
            even if it would otherwise be skipped as self-overlapping.
        :return bool: True if h is still consistent, False if it was extended.
        """
        extension = self.h_index.scan(self.global_trace, self.homing_sequence, forced_cont_start)
        if extension is None:
            return True

        self.homing_sequence += extension
        self.interrupt = True
        self._reset_state_data(reset_h_index=True)
        self.add_h_to_W()
        return False

    def is_complete(self) -> bool:
        """
        True if every identified state has all transitions leading to identified states.

        :return bool: True if the conjecture is complete.
        """
        if not self.state_map:
            return False
        return all(
            i in state.transitions and state.transitions[i].hs in self.state_map
            for state in self.state_map.values()
            for i in self.input_alphabet
        )

    def _first_missing_transition_query(self, state: ModelState) -> tuple | None:
        """
        First (input, w) pair whose response is not yet known for this state.

        :param ModelState state: state to check.
        :return tuple | None: (input, w) pair, or None if all responses are known.
        """
        for i in self.input_alphabet:
            learned = state.learned_w_per_input[i]
            if len(learned) != len(self.W):
                for w in self.W:
                    if w not in learned:
                        return i, w
        return None

    def _reachable_state_paths(self, start_state: ModelState) -> list:
        """
        (state, shortest input path) pairs for all states reachable in the conjecture.

        :param ModelState start_state: state to start the search from.
        :return list: list of (ModelState, tuple) pairs.
        """
        queue = deque([(start_state, ())])
        visited = set()
        reachable = []

        while queue:
            state, path = queue.popleft()
            if state in visited:
                continue
            visited.add(state)
            reachable.append((state, path))

            for i, next_state in state.transitions.items():
                queue.append((next_state, path + (i,)))

        return reachable

    def find_reachable_incomplete_transition(self, start_state: ModelState) -> tuple | None:
        """
        Closest reachable state with an unknown (input, w) response.

        :param ModelState start_state: state to start the search from.
        :return tuple | None: (path, state, input, w), or None if everything reachable is complete.
        """
        queue = deque([(start_state, ())])
        visited = set()

        while queue:
            state, path = queue.popleft()
            if state in visited:
                continue
            visited.add(state)

            missing = self._first_missing_transition_query(state)
            if missing is not None:
                return path, state, missing[0], missing[1]

            for i, next_state in state.transitions.items():
                queue.append((next_state, path + (i,)))

        return None

    def _simulate_from_state(self, state: ModelState, sequence: tuple) -> tuple:
        """
        Outputs and end state of running sequence through the conjecture, or
        (None, ...) if the required data is not known yet.

        :param ModelState state: state to start simulating from.
        :param tuple sequence: sequence to simulate.
        :return tuple: (outputs, end_state), or (None, ...) if not known.
        """
        if not sequence and self.is_moore:
            state_out = state.state_w_values.get(())
            if state_out is None:
                return None, state
            return (state_out,), state
        outputs = []
        for i in sequence:
            if i not in state.output_fun or i not in state.transitions:
                return None, None
            outputs.append(state.output_fun[i])
            state = state.transitions[i]
        return tuple(outputs), state

    def _empty_suffix_response_after_h(self, h_response: tuple) -> tuple | None:
        """
        (Moore) The response to the empty suffix is the last output of h,
        so it comes for free with every homing.

        :param tuple h_response: response observed for the homing sequence.
        :return tuple | None: response to the empty suffix, or None if it cannot be derived for free.
        """
        if not self.is_moore or self.homing_sequence == ():
            return None
        return (h_response[-1],)

    def _mine_h_w_response(self, hs_response: tuple, w: tuple) -> tuple | None:
        """
        Recover the response to w after an h occurrence with hs_response from
        already-observed trace data, avoiding a fresh query.

        :param tuple hs_response: response observed for the homing sequence occurrence.
        :param tuple w: suffix whose response is being recovered.
        :return tuple | None: recovered response, or None if it could not be mined from the trace.
        """
        if not w:
            return None
        trace = self.global_trace
        w_len = len(w)
        for cont in self.h_index.continuation_starts(hs_response):
            if cont + w_len > len(trace):
                continue
            for k in range(w_len):
                if trace[cont + k][0] != w[k]:
                    break
            else:
                return tuple(trace[cont + k][1] for k in range(w_len))
        return None

    def _apply_conjecture_probe(self, current_state: ModelState, path: tuple, w: tuple, kind: str) -> bool:
        """
        Execute path + h + w on the SUL to expose a suspected inconsistency.
        `kind` distinguishes the check that requested the probe, so each probe runs
        at most once.

        :param ModelState current_state: conjecture state the probe starts from.
        :param tuple path: prefix path executed before homing.
        :param tuple w: suffix executed after homing.
        :param str kind: identifier of the check that requested the probe.
        :return bool: True if anything was executed.
        """
        key = (kind, current_state.hs, path, w, self.homing_sequence)
        if key in self._conjecture_probe_seen:
            return False
        self._conjecture_probe_seen.add(key)

        alpha_result = self.execute_conjecture_path(current_state, path)
        if self.interrupt or alpha_result is None:
            return True

        self.execute_homing_sequence()
        if self.interrupt:
            return True

        self.execute_sequence(w)
        self.check_h_ND_consistency()
        return True

    def check_conjecture_inconsistencies(self, current_state: ModelState) -> bool:
        """
        Look for internal inconsistencies of the conjecture: a state whose
        predicted responses after h disagree with the state mapped to that
        h-response, or two states that h cannot separate but W can. A probe is
        executed to expose the first inconsistency found.

        :param ModelState current_state: state the SUL is currently located at.
        :return bool: True if a probe was executed to expose an inconsistency.
        """
        states_after_h = []
        for state, path in self._reachable_state_paths(current_state):
            h_response, state_after_h = self._simulate_from_state(state, self.homing_sequence)
            if h_response is not None and state_after_h is not None:
                states_after_h.append((h_response, state_after_h, path))

        for h_response, state_after_h, path in states_after_h:
            mapped_state = self.h_response_map.get(h_response)
            if mapped_state is None or len(mapped_state.state_w_values) != len(self.W):
                continue

            for w in self.W:
                actual, _ = self._simulate_from_state(state_after_h, w)
                if actual is not None and mapped_state.state_w_values.get(w) != actual:
                    return self._apply_conjecture_probe(current_state, path, w, 'H')

        for i in range(len(states_after_h)):
            h_response, state_after_h, path = states_after_h[i]
            for j in range(i + 1, len(states_after_h)):
                other_h_response, other_after_h, other_path = states_after_h[j]
                if h_response != other_h_response or state_after_h is other_after_h:
                    continue

                for w in self.W:
                    out1, _ = self._simulate_from_state(state_after_h, w)
                    out2, _ = self._simulate_from_state(other_after_h, w)
                    if out1 is None or out2 is None or out1 == out2:
                        continue

                    if self._apply_conjecture_probe(current_state, path, w, 'h1'):
                        return True
                    if self._apply_conjecture_probe(current_state, other_path, w, 'h2'):
                        return True

        return False

    def _w_profile(self, w_values: dict) -> tuple:
        """
        Canonical hashable profile of a state's W responses.

        :param dict w_values: mapping of W suffixes to observed responses.
        :return tuple: sorted (suffix, response) pairs.
        """
        return tuple(sorted(w_values.items()))

    def _state_for_w_values(self, w_values: dict) -> ModelState:
        """
        State matching these W responses; checked against identified states first,
        then against partially identified ones. Created and registered if not found.

        :param dict w_values: mapping of W suffixes to observed responses.
        :return ModelState: matching (or newly created) state.
        """
        profile = self._w_profile(w_values)
        matched = self.state_map.get(profile)
        if matched is None:
            for candidate in self.h_response_map.values():
                if candidate.state_w_values == w_values:
                    matched = candidate
                    break
        if matched is not None:
            return matched

        state = ModelState(profile)
        state.state_w_values = dict(w_values)
        self.state_map[profile] = state
        return state

    def _merge_states(self, canonical: ModelState, duplicate: ModelState) -> None:
        """
        Fold everything learned about duplicate into canonical and redirect all
        references to it.

        :param ModelState canonical: state that survives the merge.
        :param ModelState duplicate: state whose data is merged into canonical and discarded.
        """
        for (i, w), out in duplicate.transition_w_values.items():
            canonical.transition_w_values.setdefault((i, w), out)
        for i, learned in duplicate.learned_w_per_input.items():
            canonical.learned_w_per_input[i].update(learned)
        for i, out in duplicate.output_fun.items():
            canonical.output_fun.setdefault(i, out)
        for i, trans in duplicate.transitions.items():
            canonical.transitions.setdefault(i, trans)

        for state in self._all_states():
            for i, target in list(state.transitions.items()):
                if target is duplicate:
                    state.transitions[i] = canonical

        for h_response, state in list(self.h_response_map.items()):
            if state is duplicate:
                self.h_response_map[h_response] = canonical

    def _complete_h_response_state(self, h_response: tuple, state: ModelState) -> ModelState:
        """
        Re-key a state identified by its h-response to its full W-profile,
        merging it with an existing state if the profile is already known.

        :param tuple h_response: h-response the state was previously keyed by.
        :param ModelState state: state being completed.
        :return ModelState: the resulting (possibly merged) state.
        """
        profile = self._w_profile(state.state_w_values)
        existing = self.state_map.get(profile)

        if existing is None:
            state.hs = profile
            self.state_map[profile] = state
            self.h_response_map[h_response] = state
            return state

        if existing is not state:
            self._merge_states(existing, state)
            self.h_response_map[h_response] = existing
        return existing

    def update_model_transition(self, state: ModelState, i: Any) -> None:
        """
        Set state's i-transition once the responses to every w in W are known.

        :param ModelState state: state whose transition is updated.
        :param Any i: input whose transition is updated.
        """
        learned = state.learned_w_per_input[i]
        if len(learned) != len(self.W):
            return
        w_for_input = {w: state.transition_w_values[(i, w)] for w in learned}
        state.transitions[i] = self._state_for_w_values(w_for_input)

    def _partition_signature(self, state: ModelState, block_of: dict) -> tuple:
        """
        Refinement signature: state output (Moore) or transition outputs (Mealy),
        plus the current block of each successor.

        :param ModelState state: state to compute the signature for.
        :param dict block_of: mapping of state hs to current block index.
        :return tuple: refinement signature.
        """
        signature = [state.state_w_values.get(())] if self.is_moore else []
        for i in self.input_alphabet:
            successor = state.transitions.get(i)
            block = block_of.get(successor.hs) if successor is not None else None
            if self.is_moore:
                signature.append((i, block))
            else:
                signature.append((i, state.output_fun.get(i), block))
        return tuple(signature)

    def _state_partitions(self) -> dict:
        """
        Group equivalent identified states into blocks via partition refinement.

        :return dict: mapping of state hs to block index.
        """
        states = [s for s in self.state_map.values() if len(s.state_w_values) == len(self.W)]

        block_of = {}
        while True:
            signatures = {}
            next_block_of = {}
            for state in states:
                signature = self._partition_signature(state, block_of)
                next_block_of[state.hs] = signatures.setdefault(signature, len(signatures))
            if next_block_of == block_of:
                return block_of
            block_of = next_block_of

    def create_model(self, current_hs: tuple) -> Automaton:
        """
        Build a Moore/Mealy machine from the state blocks, starting (and keeping
        only states reachable) from the state identified by current_hs.

        :param tuple current_hs: hs of the state the resulting model should start from.
        :return Automaton: constructed Mealy or Moore machine.
        """
        block_of = self._state_partitions()

        # one automaton state per block, built from the block's first member
        block_states = {}
        for hs, block in block_of.items():
            if block in block_states:
                continue
            model_state = self.state_map[hs]
            state_id = f's{len(block_states)}'
            if self.is_moore:
                raw_out = model_state.state_w_values.get(())
                state_output = raw_out[0] if isinstance(raw_out, tuple) and len(raw_out) == 1 else raw_out
                aut_state = MooreState(state_id, output=state_output)
            else:
                aut_state = MealyState(state_id)
            aut_state.prefix = hs
            block_states[block] = aut_state

        self._aut_state_by_hs = {hs: block_states[block] for hs, block in block_of.items()}

        for hs, block in block_of.items():
            if block_states[block].prefix != hs:
                continue  # transitions are taken from the block representative only
            state = self.state_map[hs]
            automata_state = block_states[block]
            for i, successor in state.transitions.items():
                target_block = block_of.get(successor.hs)
                if target_block is not None:
                    automata_state.transitions[i] = block_states[target_block]
                    if not self.is_moore:
                        automata_state.output_fun[i] = state.output_fun[i]

        start_state = self._aut_state_by_hs.get(current_hs)
        if start_state is None:
            start_state = next(iter(block_states.values()))

        # keep only states reachable from the start state
        reachable_states = []
        queue = deque([start_state])
        seen = set()
        while queue:
            state = queue.popleft()
            if state in seen:
                continue
            seen.add(state)
            reachable_states.append(state)
            queue.extend(state.transitions.values())

        # close still-unknown transitions with self-loops
        for s in reachable_states:
            for i in self.input_alphabet:
                if i not in s.transitions:
                    s.transitions[i] = s
                    if not self.is_moore:
                        s.output_fun.setdefault(i, None)

        machine_class = MooreMachine if self.is_moore else MealyMachine
        mm = machine_class(start_state, reachable_states)
        mm.current_state = start_state
        return mm

    def _track_through_conjecture(self, target: Any, x: Any, w: tuple, w_response: tuple) -> Any | None:
        """
        Follow the conjecture from target through x and w.

        :param Any target: conjecture state the probe started from.
        :param Any x: input executed right after target.
        :param tuple w: suffix executed after x.
        :param tuple w_response: outputs observed for w.
        :return Any | None: the state the SUL is in after the probe, or None if any transition along the way is
            unknown or a recorded output disagrees with the observed w_response.
        """
        state = target.transitions.get(x)
        if state is None:
            return None
        for idx, inp in enumerate(w):
            next_state = state.transitions.get(inp)
            if next_state is None or state.output_fun.get(inp) != w_response[idx]:
                return None
            state = next_state
        return state

    def create_hypothesis(self) -> Automaton:
        """
        Main learning loop: localize via h, identify the current state's W
        responses, then learn outgoing transitions of reachable states until the
        conjecture is complete and consistent.

        :return Automaton: the constructed hypothesis.
        """

        # When the SUL's current state is known (nothing was executed since the last
        # localization, or the conjecture fully predicts the probe just executed),
        # the next iteration skips the homing sequence entirely.
        tracked_state = None
        while True:
            if tracked_state is not None:
                current_state = tracked_state
                hs_response = current_state.hs  # profile stands in for the h-response in cache keys
                tracked_state = None
            else:
                hs_response = self.execute_homing_sequence()

                if self.interrupt:
                    self.interrupt = False
                    continue

                current_state = self.h_response_map.get(hs_response)
                if current_state is None:
                    current_state = ModelState(hs_response)
                    self.h_response_map[hs_response] = current_state

            if len(current_state.state_w_values) != len(self.W):
                # identify the current state: resolve as many w responses as possible
                # without moving the SUL (cache, Moore shortcut, trace mining) and
                # execute at most one w query per homing
                executed_query = False
                for w in self.W:
                    if w in current_state.state_w_values:
                        continue
                    dict_key = (self.homing_sequence, hs_response, w)
                    w_response = self.h_w_dictionary.get(dict_key)
                    if w_response is None and w == ():
                        w_response = self._empty_suffix_response_after_h(hs_response)
                    if w_response is None:
                        w_response = self._mine_h_w_response(hs_response, w)
                    if w_response is None:
                        w_response = self.execute_sequence(w)
                        executed_query = True
                        if self.interrupt:
                            break
                    self.h_w_dictionary[dict_key] = w_response
                    current_state.state_w_values[w] = w_response
                    if executed_query:
                        break
                if not self.interrupt and len(current_state.state_w_values) == len(self.W):
                    current_state = self._complete_h_response_state(hs_response, current_state)
                    if not executed_query:
                        # completed without moving the SUL: still located at this state
                        tracked_state = current_state
            else:
                reachable_incomplete = self.find_reachable_incomplete_transition(current_state)
                if reachable_incomplete is None:
                    if self.check_conjecture_inconsistencies(current_state):
                        self.interrupt = False
                        continue
                    if self.is_complete():
                        break
                    return self.create_model(current_state.hs)

                alpha, target, x, w = reachable_incomplete

                dict_key = (self.homing_sequence, hs_response, alpha, x, w)
                cached = self.dictionary.get(dict_key)
                if cached is None:
                    alpha_result = self.execute_conjecture_path(current_state, alpha)
                    if self.interrupt:
                        self.interrupt = False
                        continue
                    if alpha_result is None:
                        continue

                    reached_after_alpha, alpha_response = alpha_result
                    if reached_after_alpha is not target:
                        target = reached_after_alpha

                    output = self.step_wrapper(x)
                    if self.is_moore and w == ():
                        w_response = (output,)
                    else:
                        w_response = self.execute_sequence(w)

                    if not self.interrupt:
                        self.dictionary[dict_key] = (alpha_response, output, w_response)
                else:
                    _, output, w_response = cached
                    # answered from cache, the SUL did not move
                    tracked_state = current_state

                if self.interrupt:
                    self.interrupt = False
                    tracked_state = None
                    continue

                target.transition_w_values[(x, w)] = w_response
                target.learned_w_per_input[x].add(w)
                target.output_fun[x] = output

                self.update_model_transition(target, x)

                if tracked_state is None:
                    tracked_state = self._track_through_conjecture(target, x, w, w_response)

        return self.create_model(current_state.hs)

    def main_loop(self, print_level: int = 2,
                  on_hypothesis: Callable[[Automaton, int], None] | None = None) -> tuple[Automaton, dict]:
        """
        Outer loop: bootstrap h, alternate hypothesis construction with equivalence
        checks from the configured oracle, refine W from counterexamples, and assemble
        the result.

        :param int print_level: 0 - None, 1 - just results, 2 - current round and hypothesis size, 3 - educational/debug.
        :param Callable[[Automaton, int], None] | None on_hypothesis: Optional callback, called as
            on_hypothesis(hypothesis, learning_round) right before each equivalence query (Default value = None).
        :return tuple[Automaton, dict]: the learned hypothesis and a dict with learning statistics.
        """
        start_time = time.time()
        eq_query_time = 0

        if not self._user_provided_h:
            # the initial h is the last input of the first counterexample to the
            # daisy hypothesis, found with the configured equivalence oracle
            initial_model = self.create_daisy_hypothesis()

            if on_hypothesis is not None:
                on_hypothesis(initial_model, 0)

            eq_start = time.time()
            counter_example = self.oracle.find_cex(initial_model)
            eq_query_time += time.time() - eq_start

            last_cex_input = (counter_example[-1],)
            self.homing_sequence = last_cex_input
            if self.is_moore:
                self.add_to_W(())
            self.add_to_W(last_cex_input)

        learning_rounds = 0
        while True:
            learning_rounds += 1

            hypothesis = self.create_hypothesis()

            if print_level > 1:
                print(f'Hypothesis {learning_rounds}: {hypothesis.size} states.')

            if on_hypothesis is not None:
                on_hypothesis(hypothesis, learning_rounds)

            eq_start = time.time()
            counter_example = self.oracle.find_cex(hypothesis)
            if counter_example is None:
                # backstop at zero SUL cost: the observed trace may refute a
                # hypothesis that the oracle failed to disprove
                counter_example = find_counterexample_in_trace(self, hypothesis)
            eq_query_time += time.time() - eq_start

            if counter_example is None:
                break

            # extend W with the shortest new suffix of the counterexample
            added_suffix = self._add_shortest_new_suffix_to_W(counter_example)

            if not added_suffix and not self.add_to_W(self.homing_sequence + tuple(counter_example)):
                # the counterexample distinguishes states that (h, W) could not
                # separate, so the recorded identification data must be wrong:
                # refine h, which also invalidates all cached query answers
                self.homing_sequence += tuple(counter_example)
                self.add_h_to_W()
                self._reset_state_data(reset_h_index=True)
                self.interrupt = False
                continue

            self.add_h_to_W()
            self._reset_state_data()
            self.interrupt = False

        # finalize initial reset cleanup
        self.sul.post()

        queries_before_initial_state = self.sul.num_queries

        if self.query_for_initial_state:
            # find the model state matching the SUL's reset behavior, by W responses
            # first and by h-response as a fallback
            initial_w_values = {w: tuple(self.sul.query(w)) for w in self.W}
            initial_model_state = next(
                (ms for ms in self.state_map.values() if ms.state_w_values == initial_w_values), None)
            if initial_model_state is None:
                initial_hs_response = tuple(self.sul.query(self.homing_sequence))
                initial_model_state = next(
                    (ms for ms in self.state_map.values()
                     if self._simulate_from_state(ms, self.homing_sequence)[0] == initial_hs_response), None)
            if initial_model_state is not None:
                candidate = self._aut_state_by_hs.get(initial_model_state.hs)
                if candidate is not None and candidate in hypothesis.states:
                    hypothesis.initial_state = candidate

        total_time = round(time.time() - start_time, 2)
        eq_query_time = round(eq_query_time, 2)
        learning_time = round(total_time - eq_query_time, 2)

        info = {
            'learning_rounds': learning_rounds,
            'automaton_size': hypothesis.size,
            'queries_learning': self.sul.num_queries,
            'queries_eq_oracle': 0, # oracle does not reset
            'steps_learning': self.sul.num_steps,
            'steps_eq_oracle': self.oracle.num_steps,
            'learning_time': learning_time,
            'eq_oracle_time': eq_query_time,
            'total_time': total_time,
            'homing_sequence': self.homing_sequence,
            'characterization_set': self.W,
        }

        if self.query_for_initial_state:
            info['queries_initial_state'] = self.sul.num_queries - queries_before_initial_state

        if print_level > 0:
            print_learning_info(info)

        return hypothesis, info


def run_hW(alphabet: list, sul: SUL, eq_oracle: hWOracle, automaton_type: str,
           query_for_initial_state: bool = True,
           provided_homing_sequence: tuple | None = None,
           provided_characterization_set: list | None = None,
           return_data: bool = False,
           print_level: int = 2,
           on_hypothesis: Callable[[Automaton, int], None] | None = None) -> Automaton | tuple[Automaton, dict]:
    """
    Executes the hW resetless learning algorithm.
    Algorithm description can be found in "hW-inference: A heuristic approach to retrieve models through
    black box testing" by Groz et al.

    The implementation does not strictly follow all aspects of the described algorithm, but relies on in for the most
    part.

    :param list alphabet: input alphabet
    :param SUL sul: system under learning
    :param hWOracle eq_oracle: resetless equivalence oracle (an hWOracle instance) used during the learning rounds,
        e.g. RandomhWOracle(num_testing_steps, reset_testing_counter) or
        RandomWphWOracle(random_walk_length, num_test_origin_states). All testing-budget configuration lives
        on the oracle itself.
    :param str automaton_type: type of automaton to be learned. Either 'mealy', 'moore', or 'dfa'. For 'moore' and
        'dfa' the algorithm treats outputs as state properties (Moore semantics). 'dfa' additionally casts the
        final Moore machine to a Dfa, treating True/False outputs as accepting/rejecting states.
    :param bool query_for_initial_state: if True, query the SUL to identify the true initial state
        (Default value = True)
    :param tuple | None provided_homing_sequence: optional user-provided homing sequence. If supplied, hW starts
        with this sequence instead of deriving an initial one from the daisy hypothesis counterexample.
        (Default value = None)
    :param list | None provided_characterization_set: optional user-provided characterization set. If supplied, hW
        starts with these suffixes instead of an empty characterization set. For Moore machines and DFAs, the
        empty suffix is added automatically. (Default value = None)
    :param bool return_data: if True, return a (hypothesis, info) tuple instead of just the hypothesis
        (Default value = False)
    :param int print_level: 0 - None, 1 - just results, 2 - current round and hypothesis size, 3 - educational/debug
        (Default value = 2)
    :param Callable[[Automaton, int], None] | None on_hypothesis: Optional callback, called as
        on_hypothesis(hypothesis, learning_round) right before each equivalence query (Default value = None).
    :return Automaton | tuple[Automaton, dict]: learned automaton of type automaton_type (or (automaton, info dict)
        if return_data is True)
    """
    assert print_level in [0, 1, 2, 3]
    assert automaton_type in ('mealy', 'moore', 'dfa')

    # DFAs are learned as Moore machines and cast to a Dfa afterwards
    hw = hW(
        input_al=alphabet,
        sul=sul,
        automaton_type='moore' if automaton_type == 'dfa' else automaton_type,
        eq_oracle=eq_oracle,
        query_for_initial_state=query_for_initial_state,
        H=provided_homing_sequence,
        W=provided_characterization_set,
    )

    hypothesis, info = hw.main_loop(print_level=print_level, on_hypothesis=on_hypothesis)

    if automaton_type == 'dfa':
        hypothesis = MooreMachine.to_dfa(hypothesis)

    if return_data:
        return hypothesis, info

    return hypothesis
