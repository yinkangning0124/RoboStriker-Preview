from collections import Counter
from typing import List, Tuple, Dict, Iterable, Optional


class IntBPE:
    """
    BPE tokenizer for integer sequences.

    Usage example:
        corpus = [
            [1, 2, 3, 4],
            [1, 2, 3],
            [2, 3, 4, 4],
            [1, 2, 2, 3],
        ]

        tokenizer = IntBPE(
            target_vocab_size=256,
            min_pair_freq=2,
            max_token_length=75,
        )
        tokenizer.train(corpus)

        seq = [1, 2, 3, 4, 4]
        tokens = tokenizer.encode(seq, verbose=True)
        recovered = tokenizer.decode(tokens, verbose=True)
        assert recovered == seq

        vocab = tokenizer.get_vocab()
        # vocab[token_id] -> corresponding original integer sequence
    """

    def __init__(
        self,
        target_vocab_size: int,
        min_pair_freq: int = 2,
        max_token_length: int = 75,
    ):
        """
        Args:
            target_vocab_size: Target total vocabulary size, including base primitive tokens and BPE tokens.
            min_pair_freq: Minimum pair frequency. Pairs below this frequency are no longer merged.
            max_token_length: Maximum original integer-sequence length represented by a single BPE token.
        """
        self.target_vocab_size = int(target_vocab_size)
        self.min_pair_freq = int(min_pair_freq)
        self.max_token_length = int(max_token_length)

        # Attributes populated after training.
        self.base_tokens: List[int] = []                # Original primitive token set.
        self.merges: List[Tuple[Tuple[int, int], int]] = []  # [( (a,b), new_id ), ...]
        self.token_len: Dict[int, int] = {}            # token_id -> original length.

        # Caches used by encode/decode.
        self._pair2rank: Optional[Dict[Tuple[int, int], int]] = None
        self._pair2new: Optional[Dict[Tuple[int, int], int]] = None
        self._id2expansion: Optional[Dict[int, List[int]]] = None  # token_id -> primitive seq

        # Actual vocabulary size, computed after training.
        self.vocab_size: Optional[int] = None

    # -------------------- Public API -------------------- #

    def train(self, corpus: Iterable[List[int]]) -> None:
        """
        Train BPE on an integer-sequence corpus.

        corpus: Iterable of integer-sequence lists, such as [[1,2,3], [2,3,4], ...].
        """
        # 1) Collect the base token set.
        token_set = set()
        corpus_list: List[List[int]] = []
        for seq in corpus:
            if not seq:
                continue
            corpus_list.append(list(seq))
            token_set.update(seq)

        if not token_set:
            raise ValueError("Empty corpus: no tokens to train on.")

        self.base_tokens = sorted(token_set)
        base_vocab_size = len(self.base_tokens)

        if self.target_vocab_size < base_vocab_size:
            raise ValueError(
                f"target_vocab_size={self.target_vocab_size} < "
                f"base_vocab_size={base_vocab_size}; BPE cannot shrink the vocabulary "
                f"below the original primitive token count while remaining reversible."
            )

        max_merges = self.target_vocab_size - base_vocab_size

        # 2) Initialize the vocabulary and token lengths.
        vocab = self._build_vocab(corpus_list)
        self.token_len = {tok: 1 for tok in self.base_tokens}
        max_id = max(self.base_tokens)
        next_id = max_id + 1

        merges: List[Tuple[Tuple[int, int], int]] = []

        # 3) Iteratively perform merges.
        for _ in range(max_merges):
            pair_stats = self._get_pair_stats(vocab)
            if not pair_stats:
                break

            best_pair = None

            # Search from high to low frequency for the first pair satisfying frequency and max_token_length constraints.
            for pair, freq in pair_stats.most_common():
                if freq < self.min_pair_freq:
                    break
                a, b = pair
                la = self.token_len.get(a, 1)
                lb = self.token_len.get(b, 1)
                if la + lb <= self.max_token_length:
                    best_pair = pair
                    break

            if best_pair is None:
                # No more mergeable pairs.
                break

            a, b = best_pair
            new_id = next_id
            next_id += 1

            # New token length is the sum of child token lengths.
            self.token_len[new_id] = self.token_len[a] + self.token_len[b]

            # Perform the merge in the vocabulary.
            vocab = self._merge_vocab(vocab, best_pair, new_id)
            merges.append((best_pair, new_id))

        self.merges = merges
        self.vocab_size = base_vocab_size + len(self.merges)

        # Rebuild encode/decode caches after training.
        self._build_encode_cache()
        self._build_expansion_cache()

        print(
            f"[IntBPE] base_vocab={base_vocab_size}, "
            f"merges={len(self.merges)}, final_vocab={self.vocab_size}"
        )

    def encode(self, seq: List[int], verbose: bool = False) -> List[int]:
        """
        Encode an original integer sequence into a BPE token sequence.
        After training, decode(encode(seq)) == seq is guaranteed.
        """
        if not seq:
            return []

        if not self.merges:
            # If no merges were performed, return the original sequence directly.
            tokens = list(seq)
            if verbose:
                print(f"Raw: {seq}, token: {tokens}")
            return tokens

        if self._pair2rank is None or self._pair2new is None:
            self._build_encode_cache()

        tokens = list(seq)

        def get_pairs(tok_list: List[int]):
            return {(tok_list[i], tok_list[i + 1]) for i in range(len(tok_list) - 1)}

        pairs = get_pairs(tokens)

        while True:
            if not pairs:
                break

            best_pair = None
            best_rank = float("inf")

            # Find the pair with the smallest rank, meaning the earliest merge.
            for p in pairs:
                r = self._pair2rank.get(p, None)  # type: ignore[arg-type]
                if r is not None and r < best_rank:
                    best_pair, best_rank = p, r

            if best_pair is None:
                break

            new_id = self._pair2new[best_pair]  # type: ignore[index]
            a, b = best_pair

            new_tokens: List[int] = []
            i = 0
            L = len(tokens)
            while i < L:
                if i < L - 1 and tokens[i] == a and tokens[i + 1] == b:
                    new_tokens.append(new_id)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1

            tokens = new_tokens
            if len(tokens) == 1:
                break
            pairs = get_pairs(tokens)

        if verbose:
            print(f"Raw: {seq}, token: {tokens}")
        return tokens

    def decode(self, tokens: List[int], verbose: bool = False) -> List[int]:
        """
        Restore a BPE token sequence to the original integer sequence.
        """
        if not tokens:
            return []

        # If untrained or no merges were performed, tokens are primitive ids.
        if not self.merges and not self.base_tokens:
            if verbose:
                print(f"Raw: {tokens}, token: {tokens}")
            return list(tokens)

        if self._id2expansion is None:
            self._build_expansion_cache()

        out: List[int] = []
        for t in tokens:
            # Treat unseen tokens, such as tokens generated by another model, as primitive ids.
            seq = self._id2expansion.get(t, [t])
            out.extend(seq)

        if verbose:
            print(f"Raw: {out}, token: {tokens}")
        return out

    def get_vocab(self) -> Dict[int, List[int]]:
        """
        Get the complete vocabulary for the current BPE model.

        Returns:
            vocab: dict[token_id, List[int]]
                - key: token_id, including primitive tokens and BPE merge tokens.
                - value: Original integer sequence expanded from the token, as a primitive code sequence.
        """
        if self.vocab_size is None:
            raise ValueError("BPE has not been trained, so vocab cannot be retrieved.")

        if self._id2expansion is None:
            self._build_expansion_cache()

        # Return a copy to prevent callers from modifying the internal cache.
        return {tid: seq[:] for tid, seq in self._id2expansion.items()}

    # -------------------- Internal helper methods -------------------- #

    def _build_vocab(self, corpus: List[List[int]]) -> Counter:
        """
        Build a sequence vocabulary, treating each complete sequence as one word.
        """
        vocab = Counter()
        for seq in corpus:
            if not seq:
                continue
            vocab[tuple(seq)] += 1
        return vocab

    def _get_pair_stats(self, vocab: Counter) -> Counter:
        """
        Count the frequency of all adjacent pairs.
        """
        pairs = Counter()
        for tokens, freq in vocab.items():
            if len(tokens) < 2:
                continue
            for i in range(len(tokens) - 1):
                pairs[(tokens[i], tokens[i + 1])] += freq
        return pairs

    def _merge_vocab(
        self,
        vocab: Counter,
        pair: Tuple[int, int],
        new_id: int,
    ) -> Counter:
        """
        Perform one merge across the whole vocabulary, replacing all (a,b) pairs with new_id.
        """
        a, b = pair
        new_vocab = Counter()

        for tokens, freq in vocab.items():
            i = 0
            L = len(tokens)
            new_tokens = []
            while i < L:
                if i < L - 1 and tokens[i] == a and tokens[i + 1] == b:
                    new_tokens.append(new_id)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            new_vocab[tuple(new_tokens)] += freq

        return new_vocab

    def _build_encode_cache(self) -> None:
        """
        Build pair -> rank/new_id mappings from self.merges for encoding.
        """
        pair2rank: Dict[Tuple[int, int], int] = {}
        pair2new: Dict[Tuple[int, int], int] = {}
        for rank, (pair, new_id) in enumerate(self.merges):
            pair2rank[pair] = rank
            pair2new[pair] = new_id

        self._pair2rank = pair2rank
        self._pair2new = pair2new

    def _build_expansion_cache(self) -> None:
        """
        Build a non-recursive token_id -> primitive sequence expansion table from merges.
        """
        id2exp: Dict[int, List[int]] = {}

        # 1) Initialize all primitive tokens first.
        for t in self.base_tokens:
            id2exp[t] = [t]

        # 2) Expand new tokens in merge order.
        for pair, new_id in self.merges:
            a, b = pair
            seq_a = id2exp.get(a, [a])
            seq_b = id2exp.get(b, [b])
            id2exp[new_id] = seq_a + seq_b

        self._id2expansion = id2exp
