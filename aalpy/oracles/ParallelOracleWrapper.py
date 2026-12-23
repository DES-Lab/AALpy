# Equivalence oracle wrapper that runs the tests of another oracle on several copies of the system in parallel.
import random
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from aalpy.base import Oracle, SUL
from aalpy.base.Automaton import Automaton
from aalpy.base.SUL import CacheSUL
from aalpy.oracles.BBCEqOracle import BBCEqOracle
from aalpy.oracles.CacheBasedEqOracle import CacheBasedEqOracle
from aalpy.oracles.PerfectKnowledgeEqOracle import PerfectKnowledgeEqOracle
from aalpy.oracles.UserInputEqOracle import UserInputEqOracle

# these need the real outputs of the system while they choose their tests
UNSUPPORTED_ORACLES = (BBCEqOracle, CacheBasedEqOracle, PerfectKnowledgeEqOracle, UserInputEqOracle)


class CounterexampleFound(Exception):
    """Ends the search of the wrapped oracle."""

    def __init__(self, cex: tuple) -> None:
        """
        Creates the exception.

        :param tuple cex: The counterexample.
        """
        super().__init__(cex)
        self.cex = cex


class CollectingSUL(SUL):
    """
    Replaces the system while the wrapped oracle chooses its tests. It answers like the hypothesis, so the oracle finds
    no difference and continues with the next test. Each completed test is passed on instead of being executed.
    """

    def __init__(self, hypothesis: Automaton, add_test: Callable[[tuple], None]) -> None:
        """
        Creates the replacement.

        :param Automaton hypothesis: Current hypothesis.
        :param Callable[[tuple], None] add_test: Receives each completed test.
        """
        super().__init__()
        # same states, but its own current state (copy() would rebuild the automaton, which fails for Sevpa)
        self.model = object.__new__(type(hypothesis))
        self.model.__dict__.update(hypothesis.__dict__)
        self.add_test = add_test
        self.test = []

    def pre(self) -> None:
        """
        Starts a new test.
        """
        self.model.reset_to_initial()
        self.test = []

    def step(self, letter: Any) -> Any:
        """
        Adds an input to the test.

        :param Any letter: Input chosen by the oracle.
        :return Any: Output of the hypothesis.
        """
        self.test.append(letter)
        return self.model.step(letter)

    def post(self) -> None:
        """
        Passes the completed test on.
        """
        test, self.test = self.test, []
        if test:
            self.add_test(tuple(test))


class ParallelOracleWrapper(Oracle):
    """
    Oracle wrapper which executes the tests of another oracle in parallel, one per copy of the system. The wrapped
    oracle only chooses the tests. The counterexample is the first failing test in the order in which they were chosen.

    The copies run in threads. This makes testing faster if the system mostly waits, e.g. for a network or another
    process. The copies must not influence each other, which verify_parallelization checks. Supports deterministic
    systems only.
    """

    def __init__(self, oracle: Oracle, suls: list) -> None:
        """
        Constructs the oracle wrapper.

        :param Oracle oracle: Oracle which chooses the tests.
        :param list suls: Independent copies of the system under learning. The one used for learning can be among them.
        """
        if isinstance(oracle, UNSUPPORTED_ORACLES):
            raise ValueError(f'{type(oracle).__name__} cannot be executed in parallel. '
                             f'To check properties, pass ParallelOracleWrapper to BBCEqOracle as its eq_oracle.')
        super().__init__(oracle.alphabet, oracle.sul)
        self.oracle = oracle
        self.suls = suls
        self.hypothesis = None
        self.batch = []  # tests waiting to be executed together
        self.pending_tests = []  # executed tests, with outputs, still to be compared with the next hypothesis

    def find_cex(self, hypothesis: Automaton) -> tuple | None:
        """
        Executes the tests of the wrapped oracle in parallel until one of them fails.

        :param Automaton hypothesis: Current hypothesis.
        :return tuple | None: Counterexample inputs, None if no counterexample is found.
        """
        self.hypothesis = hypothesis
        self.batch = []
        collector = CollectingSUL(hypothesis, self.add_test)
        self.oracle.sul = collector
        try:
            self.check_pending_tests()
            self.oracle.find_cex(hypothesis)
            collector.post()  # the last test, if the oracle ended it without post (e.g. RandomWalkEqOracle)
            self.run_batch()  # the last tests, which did not fill a batch
            return None
        except CounterexampleFound as found:
            if hasattr(self.oracle, 'reset_counter'):
                self.oracle.reset_counter()
            return found.cex
        finally:
            self.oracle.sul = self.sul

    def check_pending_tests(self) -> None:
        """
        Compares the previous counterexample, and the tests executed after it in the same batch, with the current
        hypothesis. On its own, the wrapped oracle would have stopped at the counterexample and chosen the following
        tests only for the current hypothesis. It takes them for passed, and may never choose them again. Their outputs
        are known, so the system is not queried again and the budget of the wrapped oracle is not exceeded. Tests that
        pass are done, tests that still fail are compared with the next hypothesis again.

        :raises CounterexampleFound: If one of them fails. Holds the counterexample of the first one. The wrapped oracle
            is told with skip_round, if it has one, that this round was answered without it.
        """
        self.pending_tests = [(test, outputs) for test, outputs in self.pending_tests
                              if self.compare_with_hypothesis(test, outputs) is not None]
        if self.pending_tests:
            # the wrapped oracle is not asked this time, but on its own it would have been, e.g. PacOracle counts it
            if hasattr(self.oracle, 'skip_round'):
                self.oracle.skip_round()
            raise CounterexampleFound(self.compare_with_hypothesis(*self.pending_tests[0]))

    def add_test(self, test: tuple) -> None:
        """
        Adds a test to the batch, and executes the batch once there is a test for each copy of the system.

        :param tuple test: Inputs of the test.
        """
        self.batch.append(test)
        if len(self.batch) == len(self.suls):
            self.run_batch()

    def run_batch(self) -> None:
        """
        Executes the batch and compares the outputs with the hypothesis.

        :raises CounterexampleFound: If a test failed. Holds the counterexample of the first one.
        """
        tests = self.batch
        self.batch = []
        executed = list(zip(tests, self.query_in_parallel(tests)))

        for test, outputs in executed:
            self.num_queries += 1
            self.num_steps += len(test)
            if isinstance(self.sul, CacheSUL):
                self.sul.cache.add_to_cache(test, outputs)

        for i, (test, outputs) in enumerate(executed):
            cex = self.compare_with_hypothesis(test, outputs)
            if cex is not None:
                # the following tests, passed or failed, are compared with the next hypothesis
                self.pending_tests.extend(executed[i:])
                raise CounterexampleFound(cex)

    def query_in_parallel(self, words: list) -> list:
        """
        Executes one word on each copy of the system at the same time.

        :param list words: At most as many words as there are copies.
        :return list: Outputs for each word.
        """
        with ThreadPoolExecutor(len(self.suls)) as pool:
            running = [pool.submit(sul.query, word) for sul, word in zip(self.suls, words)]
            return [query.result() for query in running]

    def compare_with_hypothesis(self, test: tuple, outputs: list) -> tuple | None:
        """
        Compares the outputs of the system with those of the hypothesis.

        :param tuple test: Inputs of the test.
        :param list outputs: Outputs of the system.
        :return tuple | None: The test up to the first different output, None if all outputs are equal.
        """
        self.hypothesis.reset_to_initial()
        for i, letter in enumerate(test):
            if self.hypothesis.step(letter) != outputs[i]:
                return test[:i + 1]
        return None

    def verify_parallelization(self, num_words: int = 5, word_length: int = 10) -> None:
        """
        Checks with random words that the copies of the system behave the same and do not influence each other. Should
        be called before learning. It can find a problem, but not prove that there is none.

        :param int num_words: Number of random words. Each takes 2 * len(suls) + 2 queries.
        :param int word_length: Length of each word.
        :raises RuntimeError: If a copy answers a word differently than the first copy on its own.
        """
        if len(self.suls) < 2:
            raise ValueError('At least two copies of the system are needed to verify the parallelization.')

        for _ in range(num_words):
            word = self.random_word(word_length)
            expected = self.suls[0].query(word)

            for sul in self.suls[1:]:
                self.require_same_outputs(word, expected, sul.query(word), 'one copy at a time')

            for outputs in self.query_in_parallel([word] * len(self.suls)):
                self.require_same_outputs(word, expected, outputs, 'on all copies at the same time')

            sul, other_sul = random.sample(self.suls, 2)
            outputs = self.query_with_interruption(sul, other_sul, word)
            self.require_same_outputs(word, expected, outputs, 'when another copy ran in between')

    def query_with_interruption(self, sul: SUL, other_sul: SUL, word: tuple) -> list:
        """
        Executes a word on one copy of the system. Before one of its steps, another copy executes a random word.

        :param SUL sul: Copy which executes the word.
        :param SUL other_sul: Copy which executes the random word.
        :param tuple word: Word to execute.
        :return list: Outputs for the word.
        """
        interrupted_step = random.randrange(len(word))
        outputs = []
        sul.pre()
        for i, letter in enumerate(word):
            if i == interrupted_step:
                other_sul.query(self.random_word(len(word)))
            outputs.append(sul.step(letter))
        sul.post()
        return outputs

    def random_word(self, length: int) -> tuple:
        """
        Chooses random inputs.

        :param int length: Length of the word.
        :return tuple: Random inputs.
        """
        return tuple(random.choices(self.alphabet, k=length))

    @staticmethod
    def require_same_outputs(word: tuple, expected: list, received: list, situation: str) -> None:
        """
        Compares the outputs of a word with those of the first copy.

        :param tuple word: Executed word.
        :param list expected: Outputs of the first copy on its own.
        :param list received: Outputs to compare.
        :param str situation: How the word was executed, for the error message.
        :raises RuntimeError: If the outputs differ.
        """
        if list(received) != list(expected):
            raise RuntimeError(f'The copies of the system are not independent, or the system is non-deterministic.\n'
                               f'Word: {word}\n'
                               f'Outputs of the first copy on its own: {expected}\n'
                               f'Outputs {situation}: {received}')
