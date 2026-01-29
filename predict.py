import torch
from tokenizer import Tokenizer
from model import TransformerModel

class HTMLGenerator:
    def __init__(self, model_path='model.pth', vocab_path='vocab.json'):
        self.tokenizer = Tokenizer()
        self.tokenizer.load(vocab_path)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = TransformerModel(vocab_size=self.tokenizer.vocab_size).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
    def generate(self, text, max_len=128):
        # Tokenize source
        src_indices = self.tokenizer.encode(text)
        src_tensor = torch.tensor(src_indices).unsqueeze(1).to(self.device) # (Seq, 1)
        
        # Start with SOS
        sos_idx = self.tokenizer.char2idx[self.tokenizer.sos_token]
        eos_idx = self.tokenizer.char2idx[self.tokenizer.eos_token]
        
        tgt_indices = [sos_idx]
        
        for i in range(max_len):
            tgt_tensor = torch.tensor(tgt_indices).unsqueeze(1).to(self.device) # (Seq, 1)
            
            tgt_mask = self.model.generate_square_subsequent_mask(len(tgt_indices)).to(self.device)
            
            with torch.no_grad():
                output = self.model(src_tensor, tgt_tensor, tgt_mask=tgt_mask)
            
            # Get last token logits
            last_token_logits = output[-1, 0, :]
            predicted_token_idx = last_token_logits.argmax(dim=0).item()
            
            if predicted_token_idx == eos_idx:
                break
                
            tgt_indices.append(predicted_token_idx)
            
        return self.tokenizer.decode(tgt_indices)

if __name__ == "__main__":
    generator = HTMLGenerator()
    
    test_inputs = [
        "create a heading level 1 with text welcome",
        "add a red button with text click me",
        "create an input of type text with placeholder enter name",
        "make a paragraph with text hello world"
    ]
    
    for text in test_inputs:
        print(f"Input: {text}")
        print(f"Output: {generator.generate(text)}")
        print("-" * 20)
