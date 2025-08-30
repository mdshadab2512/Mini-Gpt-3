
import regex as re
from collections import Counter
from multiprocessing import Pool, cpu_count
import pickle
from typing import Iterable, Iterator, List

def vocab_init(special_tokens):
    vocab = {i:bytes([i]) for i in range(256)}
    for token in special_tokens:
        b = token.encode("utf-8")
        vocab[len(vocab)] = b
    return vocab

def get_max_key(freq_item):
    max_key = None
    max_val = -1
    for k, v in freq_item.items():
        if v > max_val or (v == max_val and k > max_key):
            max_val = v
            max_key = k
    return max_key

def build_vocab(pre_token, vocab, max_vocab_length, special_tokens):
    freq_item = {}
    for key, value in pre_token.items():
       for i in range(len(key) - 1):
           pair = (key[i], key[i + 1])
           freq_item[pair] = freq_item.get(pair, 0) + value

    if not freq_item:
       return

    merged_pairs = []

    while len(vocab) < max_vocab_length:
        if not freq_item:
          break

        max_key = get_max_key(freq_item)
        freq_item.pop(max_key)
        merged_pairs.append(max_key)
        new_pre_token = {}

        for key, value in pre_token.items():
            key_list = list(key)
            i = 0
            while i < len(key_list) - 1:
                if (key_list[i], key_list[i + 1]) == max_key:
                    key_list[i] = b''.join(max_key)
                    key_list.pop(i + 1)

                    if i < len(key_list) - 1:
                        pair = (key_list[i], key_list[i + 1])
                        freq_item[pair] = freq_item.get(pair, 0) + value
                        if (max_key[1], key_list[i + 1]) in freq_item:
                            freq_item[(max_key[1], key_list[i + 1])] = freq_item.get((max_key[1], key_list[i + 1]), 0) - value

                    if i > 0:
                        pair = (key_list[i - 1], key_list[i])
                        freq_item[pair] = freq_item.get(pair, 0) + value
                        if (key_list[i - 1], max_key[0]) in freq_item:
                            freq_item[(key_list[i - 1], max_key[0])] = freq_item.get((key_list[i - 1], max_key[0]), 0) - value
                else:
                    i += 1

            new_pre_token[tuple(key_list)] = value

        pre_token = new_pre_token
        vocab[len(vocab)] = b''.join(max_key)

    return vocab, merged_pairs

def train_bpe_tokenizer(input_path: str, vocab_size: int, special_tokens: list[str]):
    special_tokens = sorted(special_tokens, key=len, reverse=True)
    vocab = vocab_init(special_tokens)

    with open(input_path, 'rb') as f:
        pre_tokenized_data = pickle.load(f)

    pre_token = pre_tokenized_data
    return build_vocab(pre_token, vocab, vocab_size, special_tokens)

class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = dict(vocab)
        self.merges = merges
        self.special_tokens = special_tokens or []

        if self.special_tokens:
            self.special_tokens = sorted(self.special_tokens, key=len, reverse=True)

        for token in self.special_tokens:
            byte_token = token.encode('utf-8')
            if byte_token not in self.vocab.values():
                self.vocab[len(self.vocab)] = byte_token

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        vocab = {}
        with open(vocab_filepath, 'r', encoding='utf-8') as vf:
            for line in vf:
                line = line.strip()
                if not line:
                    continue
                id_str, token_str = line.split('\t')
                vocab[int(id_str)] = token_str.encode('utf-8')

        merges = []
        with open(merges_filepath, 'r', encoding='utf-8') as mf:
            for line in mf:
                line = line.strip()
                if not line:
                    continue
                a, b = line.split()
                merges.append((a.encode('utf-8'), b.encode('utf-8')))

        return cls(vocab, merges, special_tokens)

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for line in iterable:
            token_ids = self.encode(line)
            for token_id in token_ids:
                yield token_id

    def encode(self, text: str) -> List[int]:
        inv_vocab = {v: k for k, v in self.vocab.items()}
        merges_dict = {pair: i for i, pair in enumerate(self.merges)}
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

        tokenizer = []
        specials = sorted(self.special_tokens, key=len, reverse=True)
        parts = re.split(f"({'|'.join(map(re.escape, specials))})", text)

        for part in parts:
            if not part:
                continue

            if part in specials:
                key = [part.encode('utf-8')]
            else:
                for match in re.finditer(PAT, part):
                    token = match.group(0).encode("utf-8")
                    key = [bytes([b]) for b in token]

                    while len(key) > 1:
                        merge_index = []
                        for j in range(len(key) - 1):
                            pair = (key[j], key[j + 1])
                            merge_index.append(merges_dict.get(pair, float('inf')))

                        if all(idx == float('inf') for idx in merge_index):
                            break

                        min_idx = merge_index.index(min(merge_index))
                        key[min_idx] = key[min_idx] + key[min_idx + 1]
                        key.pop(min_idx + 1)

                    for sub_token in key:
                        tokenizer.append(inv_vocab[sub_token])
                continue

            for sub_token in key:
                tokenizer.append(inv_vocab[sub_token])

        return tokenizer

    def decode(self, ids: List[int]) -> str:
        try:
            return b"".join([self.vocab[token] for token in ids]).decode("utf-8")
        except UnicodeDecodeError:
            decoded = []
            for token in ids:
                byte_val = self.vocab[token]
                try:
                    decoded.append(byte_val.decode("utf-8"))
                except UnicodeDecodeError:
                    decoded.append(byte_val.decode("utf-8", errors="replace"))
            return "".join(decoded)
