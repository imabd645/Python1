# HTML Generation from Natural Language

This project trains a Transformer model to generate HTML code from natural language descriptions.

## Files
- `data_generator.py`: Generates synthetic dataset (`dataset.csv`).
- `tokenizer.py`: Builds vocabulary (`vocab.json`).
- `dataset.py`: PyTorch Dataset class.
- `model.py`: Transformer architecture.
- `train.py`: Training script.
- `predict.py`: Inference script.

## Instructions

1. **Generate Data**:
   ```powershell
   python data_generator.py
   python tokenizer.py
   ```

2. **Train**:
   ```powershell
   python train.py
   ```
   *Note: Default is 5 epochs on 500 samples.*

3. **Predict**:
   ```powershell
   python predict.py
   ```
   *Modify `test_inputs` in `predict.py` to try different prompts.*

## Requirements
- PyTorch
