import random
import threading
import time
import unittest
from copy import deepcopy

from aalpy.base import NonDeterminismError, Oracle
from aalpy.learning_algs import run_KV, run_Lsharp, run_Lstar
from aalpy.oracles import (BBCEqOracle, BreadthFirstExplorationEqOracle, KWayStateCoverageEqOracle,
                           KWayTransitionCoverageEqOracle, PacOracle, ParallelOracleWrapper,
                           PerfectKnowledgeEqOracle, ProvidedSequencesOracleWrapper, RandomWalkEqOracle,
                           RandomWMethodEqOracle, RandomWordEqOracle, RandomWpMethodEqOracle, StatePrefixEqOracle,
                           TransitionFocusOracle, WMethodEqOracle, WpMethodEqOracle)
from aalpy.SULs import AutomatonSUL
from aalpy.utils import bisimilar, generate_random_deterministic_automata, generate_random_sevpa

STATES = 6


def random_model(automaton_type='mealy', seed=1, num_states=STATES):
    random.seed(seed)
    return generate_random_deterministic_automata(automaton_type, num_states=num_states, input_alphabet_size=3,
                                                  output_alphabet_size=3, num_accepting_states=2)


class CountingSUL(AutomatonSUL):
    """A separate copy of a model. Records the queries it executed, and can take some time for each."""

    def __init__(self, model, delay=lambda: 0):
        super().__init__(deepcopy(model))
        self.executed = []
        self.delay = delay

    def query(self, word):
        self.executed.append(tuple(word))
        time.sleep(self.delay())
        return super().query(word)


class FixedTests(Oracle):
    """Chooses each of the given tests once, whatever the hypothesis is."""

    def __init__(self, alphabet, sul, tests):
        super().__init__(alphabet, sul)
        self.tests = list(tests)

    def find_cex(self, hypothesis):
        while self.tests:
            self.reset_hyp_and_sul(hypothesis)
            for letter in self.tests.pop(0):
                self.sul.step(letter)
                hypothesis.step(letter)
            self.sul.post()
        return None


class ParallelOracleWrapperTests(unittest.TestCase):

    def test_learns_the_right_model_with_every_supported_oracle(self):
        oracles = {
            'random_w': lambda a, s: RandomWMethodEqOracle(a, s, walks_per_state=60, walk_len=10),
            'random_wp': lambda a, s: RandomWpMethodEqOracle(a, s, num_tests=600),
            'w': lambda a, s: WMethodEqOracle(a, s, STATES),
            'wp': lambda a, s: WpMethodEqOracle(a, s, STATES),
            'random_word': lambda a, s: RandomWordEqOracle(a, s, num_walks=400),
            'random_walk': lambda a, s: RandomWalkEqOracle(a, s, num_steps=5000),
            'state_prefix': lambda a, s: StatePrefixEqOracle(a, s, walks_per_state=60, walk_len=15),
            'breadth_first': lambda a, s: BreadthFirstExplorationEqOracle(a, s, depth=6),
            'k_way_states': lambda a, s: KWayStateCoverageEqOracle(a, s, random_walk_len=30),
            'k_way_transitions': lambda a, s: KWayTransitionCoverageEqOracle(a, s),
            'transition_focus': lambda a, s: TransitionFocusOracle(a, s, num_random_walks=400),
            'pac': lambda a, s: PacOracle(a, s, epsilon=0.01, delta=0.01),
        }
        for name, make in oracles.items():
            for learn in (run_KV, run_Lsharp, run_Lstar):
                with self.subTest(oracle=name, algorithm=learn.__name__):
                    model = random_model()
                    alphabet, suls = model.get_input_alphabet(), [CountingSUL(model) for _ in range(4)]
                    oracle = ParallelOracleWrapper(make(alphabet, suls[0]), suls)
                    learned = learn(alphabet, suls[0], oracle, 'mealy', print_level=0)
                    self.assertTrue(bisimilar(model, learned))

    def test_learns_every_deterministic_model_type(self):
        for automaton_type in ('dfa', 'moore', 'mealy'):
            for seed in range(20):
                with self.subTest(automaton_type=automaton_type, seed=seed):
                    model = random_model(automaton_type, seed, num_states=10)
                    alphabet, suls = model.get_input_alphabet(), [CountingSUL(model) for _ in range(3)]
                    oracle = ParallelOracleWrapper(RandomWMethodEqOracle(alphabet, suls[0], 100, 15), suls)
                    learned = run_KV(alphabet, suls[0], oracle, automaton_type, print_level=0)
                    self.assertTrue(bisimilar(model, learned))

    def test_learns_a_visibly_pushdown_automaton(self):
        def sevpa():  # deepcopy does not support Sevpa, so each copy is generated again
            random.seed(1)
            return generate_random_sevpa(num_states=3, internal_alphabet_size=2, call_alphabet_size=1,
                                         return_alphabet_size=1, acceptance_prob=0.5, return_transition_prob=0.5)

        model = sevpa()
        alphabet, suls = model.get_input_alphabet(), [AutomatonSUL(sevpa()) for _ in range(3)]
        inner = RandomWordEqOracle(alphabet.get_merged_alphabet(), suls[0], num_walks=1000, max_walk_len=15)
        learned = run_KV(alphabet, suls[0], ParallelOracleWrapper(inner, suls), 'vpa', print_level=0)
        for _ in range(200):
            word = tuple(random.choices(alphabet.get_merged_alphabet(), k=random.randint(1, 15)))
            self.assertEqual(AutomatonSUL(model).query(word), AutomatonSUL(learned).query(word))

    def test_returns_the_first_counterexample_in_the_order_of_the_tests(self):
        # The copies take random time, but the result has to be the one of the wrapped oracle on its own.
        for seed in range(20):
            model, hypothesis = random_model(seed=seed), random_model(seed=seed + 100)
            alphabet = model.get_input_alphabet()
            hypothesis.characterization_set = hypothesis.compute_characterization_set()
            random.seed(seed)
            expected = RandomWMethodEqOracle(alphabet, CountingSUL(model)).find_cex(hypothesis)
            delays = random.Random(seed)
            suls = [CountingSUL(model, lambda: delays.random() / 200) for _ in range(5)]
            random.seed(seed)
            cex = ParallelOracleWrapper(RandomWMethodEqOracle(alphabet, suls[0]), suls).find_cex(hypothesis)
            self.assertEqual(tuple(expected), cex)

    def test_a_test_that_failed_next_to_the_counterexample_is_compared_again(self):
        # Both tests fail at once, and the oracle never chooses one twice. The second is the next counterexample.
        model = random_model()
        hypothesis = deepcopy(model)
        a, b = [(i,) for i in model.get_input_alphabet()][:2]
        for wrong in (a, b):
            hypothesis.initial_state.output_fun[wrong[0]] = 'wrong'
        suls = [CountingSUL(model) for _ in range(2)]
        oracle = ParallelOracleWrapper(FixedTests(model.get_input_alphabet(), suls[0], [a, b]), suls)
        self.assertEqual(a, oracle.find_cex(hypothesis))
        repaired = deepcopy(hypothesis)
        repaired.initial_state.output_fun[a[0]] = model.initial_state.output_fun[a[0]]
        self.assertEqual(b, oracle.find_cex(repaired))
        self.assertIsNone(oracle.find_cex(deepcopy(model)))
        # the outputs of b were known, so it was not executed again
        self.assertEqual(2, sum(len(sul.executed) for sul in suls))

    def test_a_test_that_passed_after_the_counterexample_is_compared_with_the_next_hypothesis(self):
        # On its own, the oracle would have stopped at a and chosen b for the next hypothesis, which is wrong on b.
        model = random_model()
        a, b = [(i,) for i in model.get_input_alphabet()][:2]
        wrong_on_a, wrong_on_b = deepcopy(model), deepcopy(model)
        wrong_on_a.initial_state.output_fun[a[0]] = 'wrong'
        wrong_on_b.initial_state.output_fun[b[0]] = 'wrong'
        suls = [CountingSUL(model) for _ in range(2)]
        oracle = ParallelOracleWrapper(FixedTests(model.get_input_alphabet(), suls[0], [a, b]), suls)
        self.assertEqual(a, oracle.find_cex(wrong_on_a))
        self.assertEqual(b, oracle.find_cex(wrong_on_b))
        self.assertIsNone(oracle.find_cex(deepcopy(model)))
        self.assertEqual(2, sum(len(sul.executed) for sul in suls))

    def test_the_copies_run_at_the_same_time(self):
        # Every copy waits until all of them are running a test. On its own, one would wait forever.
        model = random_model()
        barrier = threading.Barrier(3, timeout=10)

        class Meeting(CountingSUL):
            def query(self, word):
                barrier.wait()
                return super().query(word)

        suls, alphabet = [Meeting(model) for _ in range(3)], model.get_input_alphabet()
        tests = [(i, j) for i in alphabet for j in alphabet]
        oracle = ParallelOracleWrapper(FixedTests(alphabet, CountingSUL(model), tests), suls)
        self.assertIsNone(oracle.find_cex(deepcopy(model)))
        self.assertEqual(9, oracle.num_queries)
        self.assertEqual(18, oracle.num_steps)

    def test_an_error_of_the_system_ends_the_search(self):
        model = random_model()

        class Broken(CountingSUL):
            def query(self, word):
                raise ConnectionError('gone')

        alphabet, sul = model.get_input_alphabet(), CountingSUL(model)
        inner = RandomWMethodEqOracle(alphabet, sul)
        with self.assertRaises(ConnectionError):
            ParallelOracleWrapper(inner, [sul, Broken(model)]).find_cex(deepcopy(model))
        self.assertIs(sul, inner.sul)

    def test_executed_tests_are_added_to_the_cache_of_the_learning_algorithm(self):
        # With the cache, a copy that contradicts earlier outputs is noticed during learning.
        model = random_model()

        class Disturbed(CountingSUL):
            def query(self, word):
                return ['disturbed'] * len(word)

        alphabet, sul = model.get_input_alphabet(), CountingSUL(model)
        oracle = ParallelOracleWrapper(RandomWMethodEqOracle(alphabet, sul), [CountingSUL(model), Disturbed(model)])
        with self.assertRaises(NonDeterminismError):
            run_KV(alphabet, sul, oracle, 'mealy', print_level=0)

    def test_a_counter_is_reset_after_a_counterexample_in_the_last_batch(self):
        # All three walks fit in one batch, so the oracle has none left when one of them fails.
        model, hypothesis = random_model(), random_model(seed=2)
        alphabet, suls = model.get_input_alphabet(), [CountingSUL(model) for _ in range(20)]
        for wrap in (lambda o: o, lambda o: ProvidedSequencesOracleWrapper(alphabet, suls[0], o, [])):
            oracle = ParallelOracleWrapper(wrap(RandomWordEqOracle(alphabet, suls[0], num_walks=3)), suls)
            self.assertIsNotNone(oracle.find_cex(hypothesis))
            before = oracle.num_queries
            self.assertIsNone(oracle.find_cex(deepcopy(model)))
            self.assertEqual(before + 3, oracle.num_queries)

    def test_pac_oracle_counts_every_equivalence_query(self):
        # The second and third counterexamples come from earlier tests, without asking the oracle. On its own, it
        # would have been asked, and its number of tests grows with every round.
        model, wrong = random_model(), random_model(seed=2)
        alphabet, suls = model.get_input_alphabet(), [CountingSUL(model) for _ in range(4)]
        for wrap in (lambda o: o, lambda o: ProvidedSequencesOracleWrapper(alphabet, suls[0], o, [])):
            pac = PacOracle(alphabet, suls[0])
            oracle = ParallelOracleWrapper(wrap(pac), suls)
            for _ in range(3):
                self.assertIsNotNone(oracle.find_cex(wrong))
            self.assertIsNone(oracle.find_cex(deepcopy(model)))
            self.assertEqual(4, pac.round)

    def test_executes_exactly_the_tests_of_the_wrapped_oracle(self):
        # 10 walks for each of the 10 states are 100 tests, whether or not the copies divide them evenly.
        model = random_model(num_states=10)
        alphabet = model.get_input_alphabet()
        for num_copies in (1, 3, 7, 10, 16, 150):
            with self.subTest(num_copies=num_copies):
                suls = [CountingSUL(model) for _ in range(num_copies)]
                inner = RandomWMethodEqOracle(alphabet, suls[0], walks_per_state=10, walk_len=5)
                oracle = ParallelOracleWrapper(inner, suls)
                self.assertIsNone(oracle.find_cex(deepcopy(model)))
                self.assertEqual(100, sum(len(sul.executed) for sul in suls))
                self.assertEqual(100, oracle.num_queries)
                self.assertEqual(100, inner.num_queries)

    def test_executes_the_same_steps_as_the_wrapped_oracle_on_its_own(self):
        # RandomWalkEqOracle ends its last walk without post, and a step budget does not end with a whole test.
        model = random_model()
        alphabet = model.get_input_alphabet()

        class StepRecorder(CountingSUL):
            def pre(self):
                super().pre()
                self.executed.append(())

            def step(self, letter):
                self.executed[-1] += (letter,)
                return super().step(letter)

        for seed in range(10):
            with self.subTest(seed=seed):
                random.seed(seed)
                alone = StepRecorder(model)
                RandomWalkEqOracle(alphabet, alone, num_steps=500).find_cex(deepcopy(model))
                alone.executed = [t for t in alone.executed if t]
                random.seed(seed)
                suls = [CountingSUL(model) for _ in range(4)]
                ParallelOracleWrapper(RandomWalkEqOracle(alphabet, suls[0], num_steps=500), suls).find_cex(
                    deepcopy(model))
                self.assertEqual(sorted(alone.executed), sorted(t for sul in suls for t in sul.executed))
                self.assertEqual(500, sum(len(t) for sul in suls for t in sul.executed))

    def test_provided_sequences_run_first_and_in_parallel(self):
        model = random_model()
        alphabet, suls = model.get_input_alphabet(), [CountingSUL(model) for _ in range(3)]
        provided = [(alphabet[0],) * n for n in (4, 5, 6)]
        inner = RandomWMethodEqOracle(alphabet, suls[0])
        oracle = ParallelOracleWrapper(ProvidedSequencesOracleWrapper(alphabet, suls[0], inner, list(provided)), suls)
        self.assertIsNone(oracle.find_cex(deepcopy(model)))
        self.assertEqual(sorted(provided), sorted(sul.executed[0] for sul in suls))

    def test_each_provided_sequence_is_executed_once(self):
        # The third sequence completes the batch in which the first one fails.
        model = random_model()
        alphabet, suls = model.get_input_alphabet(), [CountingSUL(model) for _ in range(3)]
        hypothesis = deepcopy(model)
        hypothesis.initial_state.output_fun[alphabet[0]] = 'wrong'
        provided = [(alphabet[0],) * n for n in (1, 2, 3, 4)]
        inner = ProvidedSequencesOracleWrapper(alphabet, suls[0], FixedTests(alphabet, suls[0], []), list(provided))
        oracle = ParallelOracleWrapper(inner, suls)
        self.assertEqual(provided[0], oracle.find_cex(hypothesis))
        self.assertIsNone(oracle.find_cex(deepcopy(model)))
        self.assertEqual(sorted(provided), sorted(t for sul in suls for t in sul.executed))

    def test_oracles_that_need_the_real_outputs_are_refused(self):
        model = random_model()
        alphabet, sul = model.get_input_alphabet(), CountingSUL(model)
        for oracle in (BBCEqOracle(RandomWMethodEqOracle(alphabet, sul), {}),
                       PerfectKnowledgeEqOracle(alphabet, sul, model)):
            with self.assertRaisesRegex(ValueError, 'cannot be executed in parallel'):
                ParallelOracleWrapper(oracle, [sul])


class VerifyParallelizationTests(unittest.TestCase):

    def verify(self, suls, model):
        alphabet = model.get_input_alphabet()
        ParallelOracleWrapper(RandomWMethodEqOracle(alphabet, suls[0]), suls).verify_parallelization()

    def test_independent_copies_pass(self):
        for seed in range(10):
            model = random_model(seed=seed)
            self.verify([CountingSUL(model) for _ in range(4)], model)

    def test_copies_that_share_their_state_are_found(self):
        # AutomatonSUL keeps its state in the automaton, so two of them on one automaton are not independent.
        model = random_model()
        sul = CountingSUL(model)
        for suls in ([sul, sul], [AutomatonSUL(model), AutomatonSUL(model)]):
            with self.assertRaisesRegex(RuntimeError, 'when another copy ran in between'):
                self.verify(suls, model)

    def test_copies_whose_reset_clears_shared_data_are_found(self):
        model = random_model()
        shared = {'inputs': 0}

        class SharedCounter(CountingSUL):
            def pre(self):
                shared['inputs'] = 0
                self.count = 0
                super().pre()

            def step(self, letter):
                shared['inputs'] += 1
                self.count += 1
                return 'ok' if shared['inputs'] == self.count else 'lost'

        with self.assertRaisesRegex(RuntimeError, 'when another copy ran in between'):
            self.verify([SharedCounter(model) for _ in range(3)], model)

    def test_copies_that_fail_only_at_the_same_time_are_found(self):
        model = random_model()
        port = threading.Lock()

        class OnePort(CountingSUL):
            def query(self, word):
                if not port.acquire(blocking=False):
                    return ['port in use'] * len(word)
                time.sleep(0.01)
                port.release()
                return super().query(word)

        with self.assertRaisesRegex(RuntimeError, 'on all copies at the same time'):
            self.verify([OnePort(model) for _ in range(3)], model)

    def test_copies_of_different_systems_are_found(self):
        with self.assertRaisesRegex(RuntimeError, 'one copy at a time'):
            self.verify([CountingSUL(random_model()), CountingSUL(random_model(seed=2))], random_model())

    def test_a_single_copy_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'At least two copies'):
            self.verify([CountingSUL(random_model())], random_model())


if __name__ == '__main__':
    unittest.main()
