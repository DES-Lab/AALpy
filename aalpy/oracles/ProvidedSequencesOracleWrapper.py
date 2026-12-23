# Equivalence oracle wrapper that first replays user-provided candidate counterexamples before delegating.
from aalpy.base import Oracle, SUL
from aalpy.base.Automaton import Automaton


class ProvidedSequencesOracleWrapper(Oracle):
    """
    Oracle wrapper which first executes provided sequences (possible counterexamples) and then switches to another
    oracle instance.
    """

    def __init__(self, alphabet: list, sul: SUL, oracle: Oracle, provided_counterexamples: list) -> None:
        """
        Constructs the oracle wrapper.

        :param list alphabet: Input alphabet.
        :param SUL sul: System under learning.
        :param Oracle oracle: Oracle which will be used once all provided counterexamples are used.
        :param list provided_counterexamples: List of input sequence lists, e.g. [[1,2,3], [2,3,1], ...] where
            1,2,3 are elements of the input alphabet.
        """
        self.oracle = oracle
        super().__init__(alphabet, sul)
        self.provided_counterexamples = provided_counterexamples

    # The learning algorithm replaces the SUL with a cached one. The wrapped oracle has to use the same.
    @property
    def sul(self) -> SUL:
        return self._sul
    @sul.setter
    def sul(self, value: SUL) -> None:
        self._sul = value
        self.oracle.sul = value

    def reset_counter(self) -> None:
        """
        Resets the count of tests of the wrapped oracle, if it keeps one.
        """
        if hasattr(self.oracle, 'reset_counter'):
            self.oracle.reset_counter()

    def skip_round(self) -> None:
        """
        Passes a round that was answered without this oracle on to the wrapped oracle, which is only asked once all
        provided sequences are used.
        """
        if not self.provided_counterexamples and hasattr(self.oracle, 'skip_round'):
            self.oracle.skip_round()

    def find_cex(self, hypothesis: Automaton) -> tuple | list | None:
        """
        Replays the remaining provided counterexamples, then delegates to the wrapped oracle.

        :param Automaton hypothesis: Current hypothesis.
        :return tuple | list | None: Counterexample inputs, None if no counterexample is found.
        """
        for provided_cex in self.provided_counterexamples.copy():
            inputs = []
            self.reset_hyp_and_sul(hypothesis)

            for i in provided_cex:
                inputs.append(i)
                out_sul = self.sul.step(i)
                out_hyp = hypothesis.step(i)
                self.num_steps += 1

                if out_sul != out_hyp:
                    self.sul.post()
                    return tuple(inputs)

            # removed before post, which can end the search (in ParallelOracleWrapper), so it is not executed again
            self.provided_counterexamples.remove(provided_cex)

            # cleanup after the test case
            self.sul.post()

        cex = self.oracle.find_cex(hypothesis)

        # to account for steps statistics from actual oracle
        if cex is None:
            self.num_queries += self.oracle.num_queries
            self.num_steps += self.oracle.num_steps

        return cex

