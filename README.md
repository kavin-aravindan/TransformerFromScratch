To train, run python3 train.py
To test, run python3 test.py

Link to weights : https://www.kaggle.com/models/kavinaravindan/rpe_rope_weights

Change config file to use the hyperparameters you want:
- MAX_LEN: maximum sequence length for encoder and decoder during training.
- BATCH_SIZE: batch size for data loader. Eval always uses 1 as batch size
- MODEL_DIM: embedding dimension.
- N_HEADS: number of attention heads for all the multi head attention modules.
- NUM_ENC: number of encoder layers.
- NUM_DEC: number of decoder layers.
- POS_ENC: positional encoding strategy. Either 'rope' or 'rpe' for relative positional bias.
- STRATEGY: decoding strategy. Either 'greedy', 'topk', or 'beam'.