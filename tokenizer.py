import json
import csv

class Tokenizer:
    def __init__(self):
        self.char2idx = {}
        self.idx2char = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.sos_token = "<SOS>"
        self.eos_token = "<EOS>"
        
    def build_vocab(self, dataset_path):
        chars = set()
        with open(dataset_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader) # Skip header
            for row in reader:
                nl, html = row
                chars.update(nl)
                chars.update(html)
        
        # Add special tokens
        special_tokens = [self.pad_token, self.sos_token, self.eos_token]
        unique_chars = sorted(list(chars))
        
        self.idx2char = {i: char for i, char in enumerate(special_tokens + unique_chars)}
        self.char2idx = {char: i for i, char in self.idx2char.items()}
        self.vocab_size = len(self.idx2char)
        print(f"Vocab size: {self.vocab_size}")

    def encode(self, text):
        return [self.char2idx[c] for c in text]

    def decode(self, indices):
        return "".join([self.idx2char[i] for i in indices if i not in [self.char2idx[self.pad_token], self.char2idx[self.sos_token], self.char2idx[self.eos_token]]])

    def save(self, path):
        with open(path, 'w') as f:
            json.dump({'char2idx': self.char2idx, 'idx2char': self.idx2char}, f)

    def load(self, path):
        with open(path, 'r') as f:
            data = json.load(f)
            self.char2idx = data['char2idx']
            self.idx2char = {int(k): v for k, v in data['idx2char'].items()}
            self.vocab_size = len(self.char2idx)

if __name__ == "__main__":
    t = Tokenizer()
    t.build_vocab("dataset.csv")
    t.save("vocab.json")
