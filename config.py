CONFIG = {
  "MAX_TOKENS": 128,
  "BATCH_SIZE": 16,
  "MODEL_SIZE": 512,
  "N_HEADS": 8,
  "NUM_ENC": 6,
  "NUM_DEC": 6,
  "HIDDEN_DIM": 2048,

  "POS_ENC": 'rope', # "rope",
  "STRATEGY": 'beam', # 'topk', 'greedy'
  "NUM_EPOCHS": 8,
  "K" : 10,
  "B" : 4
}