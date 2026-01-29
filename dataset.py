import torch
from torch.utils.data import Dataset
import csv
from tokenizer import Tokenizer

class HTMLDataset(Dataset):
    def __init__(self, data_path, tokenizer_path, max_len=128, max_samples=None):
        self.data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for i, row in enumerate(reader):
                if max_samples is not None and i >= max_samples:
                    break
                self.data.append(row)
        
        self.tokenizer = Tokenizer()
        self.tokenizer.load(tokenizer_path)
        self.max_len = max_len

        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        nl, html = self.data[idx]
        
        # Tokenize
        src_indices = self.tokenizer.encode(nl)
        tgt_indices = self.tokenizer.encode(html)
        
        # Add special tokens
        # Src: [SOS] ... [EOS] (Optional for Encoder, usually just Pad)
        # Tgt: [SOS] ... [EOS]
        
        sos_idx = self.tokenizer.char2idx[self.tokenizer.sos_token]
        eos_idx = self.tokenizer.char2idx[self.tokenizer.eos_token]
        pad_idx = self.tokenizer.char2idx[self.tokenizer.pad_token]
        
        src_indices = src_indices[:self.max_len]
        tgt_indices = tgt_indices[:self.max_len-2] # space for sos and eos
        
        # Decoder Input: SOS + text
        decoder_input = [sos_idx] + tgt_indices
        
        # Decoder Target: text + EOS
        decoder_target = tgt_indices + [eos_idx]
        
        # Padding
        src_len = len(src_indices)
        src_padding = [pad_idx] * (self.max_len - src_len)
        src = src_indices + src_padding
        
        dec_len = len(decoder_input)
        dec_padding = [pad_idx] * (self.max_len - dec_len)
        decoder_input = decoder_input + dec_padding
        
        tar_len = len(decoder_target)
        tar_padding = [pad_idx] * (self.max_len - tar_len)
        decoder_target = decoder_target + tar_padding
        
        return {
            'src': torch.tensor(src, dtype=torch.long),
            'decoder_input': torch.tensor(decoder_input, dtype=torch.long),
            'decoder_target': torch.tensor(decoder_target, dtype=torch.long),
            'src_mask': (torch.tensor(src) != pad_idx).unsqueeze(0).unsqueeze(0), # (1, 1, seq_len)
            'tgt_mask': (torch.tensor(decoder_input) != pad_idx).unsqueeze(0).unsqueeze(0) # Simple mask, causal mask handled in model usually or here
        }

if __name__ == "__main__":
    # Test
    ds = HTMLDataset("dataset.csv", "vocab.json")
    item = ds[0]
    print("Src shape:", item['src'].shape)
    print("Dec Input shape:", item['decoder_input'].shape)
    print("Dec Target shape:", item['decoder_target'].shape)
