import regex as re
from collections import Counter
from multiprocessing import Pool, cpu_count
import os
import pickle
import sys

def pre_tokenizer(text):
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    counter = Counter()
    for match in re.finditer(PAT, text):
        token = match.group(0).encode("utf-8")
        key = tuple([bytes([b]) for b in token])
        counter[key] += 1
    return dict(counter)

def text_to_pre_tokenized(text_path, special_tokens=None):
    special_tokens = special_tokens or []
    with open(text_path, 'r', encoding='utf-8') as f:
        text = f.read()

    if special_tokens:
        escaped_tokens = [re.escape(token) for token in special_tokens]
        pattern = re.compile("|".join(escaped_tokens))
        segments = pattern.split(text)
    else:
        segments = [text]

    with Pool(processes=cpu_count()) as pool:
        all_tokenized_chunks = pool.map(pre_tokenizer, segments)

    merged_dict = {}
    for d in all_tokenized_chunks:
        for key, value in d.items():
            merged_dict[key] = merged_dict.get(key, 0) + value

    return merged_dict

def process_text_chunk_and_update(input_text_path, pre_tokenized_path, special_tokens):
    new_pre_tokenized = text_to_pre_tokenized(input_text_path, special_tokens)

    if os.path.exists(pre_tokenized_path):
        with open(pre_tokenized_path, 'rb') as f:
            existing_pre_tokenized = pickle.load(f)
    else:
        existing_pre_tokenized = {}

    for key, value in new_pre_tokenized.items():
        if key in existing_pre_tokenized:
            existing_pre_tokenized[key] += value
        else:
            existing_pre_tokenized[key] = value

    with open(pre_tokenized_path, 'wb') as f:
        pickle.dump(existing_pre_tokenized, f)

    return len(existing_pre_tokenized)

def main():
    if len(sys.argv) < 3:
        print("Usage: python script.py <input_text_path> <pre_tokenized_path>")
        sys.exit(1)

    input_text_path = sys.argv[1]
    pre_tokenized_path = sys.argv[2]
    special_tokens = ["<|endoftext|>", "<|pad|>"]
    total_tokens = process_text_chunk_and_update(input_text_path, pre_tokenized_path, special_tokens)
    print(f"Total unique tokens in pre-tokenized dictionary: {total_tokens}")

if __name__ == "__main__":
    main()
