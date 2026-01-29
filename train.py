import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import HTMLDataset
from model import TransformerModel
import time

def train():
    # Hyperparameters
    BATCH_SIZE = 32
    EPOCHS = 10
    LEARNING_RATE = 0.0001
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {DEVICE}")

    # Data
    dataset = HTMLDataset("dataset.csv", "vocab.json",max_samples=50000)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Model
    model = TransformerModel(vocab_size=dataset.tokenizer.vocab_size).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=dataset.tokenizer.char2idx[dataset.tokenizer.pad_token])
    
    model.train()
    
    for epoch in range(EPOCHS):
        start_time = time.time()
        total_loss = 0
        
        for i, batch in enumerate(dataloader):
            # Get data and move to device
            # Shape from dataset: (Batch, Seq_Len)
            src = batch['src'].to(DEVICE) # (N, S)
            tgt_input = batch['decoder_input'].to(DEVICE) # (N, T)
            tgt_output = batch['decoder_target'].to(DEVICE) # (N, T)
            
            # Transpose for Transformer (Seq_Len, Batch)
            src = src.transpose(0, 1) # (S, N)
            tgt_input = tgt_input.transpose(0, 1) # (T, N)
            tgt_output = tgt_output.transpose(0, 1) # (T, N)
            
            # Masks
            tgt_seq_len = tgt_input.size(0)
            tgt_mask = model.generate_square_subsequent_mask(tgt_seq_len).to(DEVICE)
            
            src_padding_mask = (src == dataset.tokenizer.char2idx[dataset.tokenizer.pad_token]).transpose(0, 1) # (N, S)
            tgt_padding_mask = (tgt_input == dataset.tokenizer.char2idx[dataset.tokenizer.pad_token]).transpose(0, 1) # (N, T)

            # Forward
            optimizer.zero_grad()
            output = model(
                src, tgt_input, 
                tgt_mask=tgt_mask,
                src_key_padding_mask=src_padding_mask,
                tgt_key_padding_mask=tgt_padding_mask
            ) 
            # Output: (T, N, Vocab)
            
            # Flatten for loss
            output = output.transpose(0, 1).reshape(-1, output.shape[-1]) # (N*T, Vocab)
            tgt_output = tgt_output.transpose(0, 1).reshape(-1) # (N*T)
            
            loss = criterion(output, tgt_output)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if i % 10 == 0:
                print(f"Epoch {epoch+1}, Batch {i}, Loss: {loss.item():.4f}")

            
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(dataloader):.4f}, Time: {time.time()-start_time:.1f}s")
        
    torch.save(model.state_dict(), "model.pth")
    print("Model saved to model.pth")

if __name__ == "__main__":
    train()
