# Abstract base class for systems under learning (SULs), plus a caching SUL decorator.
from abc import ABC, abstractmethod
from typing import Any

from aalpy.base.CacheTree import CacheTree, CacheDict


class SUL(ABC):
    """
    System Under Learning (SUL) abstract class. Defines the interaction between the learning algorithm and the system
    under learning. All systems under learning have to implement this class, as it is
    passed to the learning algorithm and the equivalence oracle.
    """

    def __init__(self) -> None:
        """
        Creates a SUL with zeroed query/step counters.
        """
        self.num_queries = 0
        self.num_steps = 0
        self.num_cached_queries = 0

    def query(self, word: tuple) -> list:
        """
        Performs a membership query on the SUL. Before the query, pre() method is called and after the query post()
        method is called. Each letter in the word (input in the input sequence) is executed using the step method.

        :param tuple word: Membership query (word consisting of letters/inputs).
        :return list: List of outputs, where the i-th output corresponds to the output of the system after the
            i-th input.
        """
        self.pre()
        self.num_queries += 1
        # Empty string for DFA
        if len(word) == 0:
            out = [self.step(None)]
        else:
            out = []
            for letter in word:
                self.num_steps += 1
                out.append(self.step(letter))
        self.post()
        return out

    def io_query(self, word: tuple) -> list[tuple]:
        """
        Performs a membership query and pairs each input with its corresponding output.

        :param tuple word: Membership query (word consisting of letters/inputs).
        :return list[tuple]: List of (input, output) pairs.
        """
        return list(zip(word, self.query(word)))

    def adaptive_query(self, word: list, ads: Any) -> tuple[list, list]:
        """
        Performs an adaptive output query on the SUL. Before the query, pre() method is called and after the query post()
        method is called. The ADS is a tree like object, the next input depends on the previous input-output pairs. Each input is executed using the step method. Currently only implemented for Mealy machines

        :param list word: Membership query (word consisting of letters/inputs).
        :param Any ads: Adaptive distinguishing suffix.
        :return tuple[list, list]: The (possibly extended) word and the list of outputs received, where the i-th
            output corresponds to the output of the system after the i-th input.
        """
        self.pre()
        self.num_queries += 1

        outputs_received = []
        last_output = None

        for inp in word:
            self.num_steps += 1
            output = self.step(inp)
            outputs_received.append(output)

        while True:
            next_input = ads.next_input(last_output)
            if next_input is None:
                break
            if next_input is tuple(): # Relevant for DFA/Moore
                if outputs_received:
                    last_output = outputs_received[-1]
                else:
                    last_output = self.step(None)
            else:
                word.append(next_input)
                self.num_steps += 1
                output = self.step(next_input)
                outputs_received.append(output)
                last_output = output

        self.post()

        return word, outputs_received

    @abstractmethod
    def pre(self) -> None:
        """
        Resets the system. Called after post method in the equivalence query.
        """
        pass

    @abstractmethod
    def post(self) -> None:
        """
        Performs additional cleanup on the system in necessary. Called before pre method in the equivalence query.
        """
        pass

    @abstractmethod
    def step(self, letter: Any) -> Any:
        """
        Executes an action on the system under learning and returns its result.

        :param Any letter: Single input that is executed on the SUL.
        :return Any: Output received after executing the input.
        """
        pass


class CacheSUL(SUL):
    """
    System under learning that keeps a multiset of all queries in memory.
    This multiset/cache is encoded as a tree.
    """

    def __init__(self, sul: SUL, cache_type: str = 'tree') -> None:
        """
        Creates a caching wrapper around a SUL.

        :param SUL sul: The wrapped system under learning.
        :param str cache_type: Either 'tree' for a CacheTree or any other value for a CacheDict.
        """
        super().__init__()
        self.sul = sul
        self.cache = CacheTree() if cache_type == 'tree' else CacheDict()

    def __getattr__(self, name):
        # Forward attribute/method lookups that CacheSUL does not define to the wrapped SUL,
        # so wrappers like Wrapper(SUL) stay accessible through the cache (e.g. from an equivalence oracle)
        if name == 'sul':
            raise AttributeError(name)
        return getattr(self.sul, name)

    def query(self, word: tuple) -> list:
        """
        Performs a membership query on the SUL if and only if `word` is not a prefix of any trace in the cache.
        Before the query, pre() method is called and after the query post()
        method is called. Each letter in the word (input in the input sequence) is executed using the step method.

        :param tuple word: Membership query (word consisting of letters/inputs).
        :return list: List of outputs, where the i-th output corresponds to the output of the system after the
            i-th input.
        """
        cached_query = self.cache.in_cache(word)
        if cached_query:
            self.num_cached_queries += 1
            return list(cached_query)

        # get outputs using default query method
        out = self.sul.query(word)

        # add input/outputs to tree
        self.cache.reset()
        for i, o in zip(word, out):
            self.cache.step_in_cache(i, o)

        self.num_queries += 1
        self.num_steps += len(word)
        return out

    def adaptive_query(self, word: list, ads: Any) -> tuple[list, list]:
        """
        Performs an adaptive output query using the wrapped SUL's adaptive_query, so that a SUL overriding it is
        not bypassed, and adds the observed inputs/outputs to the cache (checking them for non-determinism).

        :param list word: Membership query (word consisting of letters/inputs).
        :param Any ads: Adaptive distinguishing suffix.
        :return tuple[list, list]: The (possibly extended) word and the list of outputs received, where the i-th
            output corresponds to the output of the system after the i-th input.
        """
        word, out = self.sul.adaptive_query(word, ads)

        # add input/outputs to tree
        self.cache.reset()
        for i, o in zip(word, out):
            self.cache.step_in_cache(i, o)

        self.num_queries += 1
        self.num_steps += len(word)
        return word, out

    def pre(self) -> None:
        """
        Reset the system under learning and current node in the cache tree.
        """
        self.cache.reset()
        self.sul.pre()

    def post(self) -> None:
        """
        Performs cleanup on the wrapped system under learning.
        """
        self.sul.post()

    def step(self, letter: Any) -> Any:
        """
        Executes an action on the system under learning, adds it to the cache and returns its result.

        :param Any letter: Single input that is executed on the SUL.
        :return Any: Output received after executing the input.
        """
        out = self.sul.step(letter)
        self.cache.step_in_cache(letter, out)
        return out
