import torch
from torch.utils.data import DataLoader
from utils import PosEncodings, MTLdata
from transformers import AutoTokenizer
from train import Transformer
import random
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from config import CONFIG


def extract_tokens_until_eos(ids, eos_id=2, pad_id=1, bos_id=0):
    out = []
    for t in ids:
        if t == eos_id:
            break
        if t in (pad_id, bos_id):
            continue
        out.append(int(t))
    return out


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
# load the data set
with open('EUbookshop.fi') as file:
    fi = [line.strip() for line in file]
with open('EUbookshop.en') as file:
    en = [line.strip() for line in file]
    
MAX_TOKENS = CONFIG['MAX_TOKENS']
BATCH_SIZE = CONFIG['BATCH_SIZE']
EMBED_SIZE = CONFIG['MODEL_SIZE']
NUM_HEADS = CONFIG['N_HEADS']
NUM_LAYER_ENC = CONFIG['NUM_ENC']
NUM_LAYER_DEC = CONFIG['NUM_DEC']

paired_data = list(zip(fi, en))
random.seed(42) 
random.shuffle(paired_data)
fi_shuffled, en_shuffled = zip(*paired_data)

fi = list(fi_shuffled)
en = list(en_shuffled)
    
tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")    
vocab_size = tokenizer.vocab_size
val_dataset = MTLdata(fi[90000:100000], en[90000:100000], tokenizer, tokenizer, MAX_TOKENS)    

test_dataloader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=True,
    num_workers=4
)

if CONFIG['POS_ENC'] == 'rpb':
    transformer = Transformer(EMBED_SIZE, NUM_HEADS, NUM_LAYER_ENC, NUM_LAYER_DEC, vocab_size, BATCH_SIZE, MAX_TOKENS, use_RoPE=False, use_RPB=True)
elif CONFIG['POS_ENC'] == 'rope':
    transformer = Transformer(EMBED_SIZE, NUM_HEADS, NUM_LAYER_ENC, NUM_LAYER_DEC, vocab_size, BATCH_SIZE, MAX_TOKENS, use_RoPE=True, use_RPB=False)
transformer.to(device)
if CONFIG['POS_ENC'] == 'rpe':
    transformer.load_state_dict(torch.load('transformer.pt', weights_only=True))
elif CONFIG['POS_ENC'] == 'rope':
    transformer.load_state_dict(torch.load('transformer_RoPE.pt', weights_only=True))


# encoder = Encoder(EMBED_SIZE, 8, 6)
# encoder = Encoder(EMBED_SIZE, NUM_HEADS, 6)
for batch in test_dataloader:
    for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)
    # print(batch['fi'].shape)
    print(batch['en'])
    # print(batch['fi_mask'])
    # print(batch['en_mask'].shape)
    # print(posencoder(batch['fi']).shape)
    gen_en = transformer(batch, train=False, decode=CONFIG['STRATEGY'])
    print(gen_en)
    decoded_list = tokenizer.batch_decode(batch['fi'], skip_special_tokens=True)
    print('decoded fin ', decoded_list[0])
    print()
    decoded_list = tokenizer.batch_decode(batch['en'], skip_special_tokens=True)
    print('decoded en ', decoded_list[0])
    print()
    decoded_list = tokenizer.batch_decode(gen_en, skip_special_tokens=True)
    print('generated en ', decoded_list[0])
    break

# bleu eval
transformer.eval()
with torch.no_grad():
    TEST_START = 80000
    TEST_END   = 90000   
    val_dataset = MTLdata(fi[TEST_START:TEST_END], en[TEST_START:TEST_END], tokenizer, tokenizer, MAX_TOKENS)
    val_loader  = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2)

    references, hypotheses = [], []

    for batch in tqdm(val_loader, desc="BLEU eval"):
        # move batch to device
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)

        # greedy generation
        gen_ids = transformer(batch, train=False, decode=CONFIG['STRATEGY'], k=CONFIG["K"], B=CONFIG["B"])[0].tolist()
        ref_ids = batch['en'][0].tolist()

        hyp_tok_ids = extract_tokens_until_eos(gen_ids)
        ref_tok_ids = extract_tokens_until_eos(ref_ids)

        # tokenize into words with tokenizer
        hyp_text = tokenizer.decode(hyp_tok_ids, skip_special_tokens=True)
        ref_text = tokenizer.decode(ref_tok_ids, skip_special_tokens=True)

        hyp_tokens = hyp_text.split()
        ref_tokens = ref_text.split()

        hypotheses.append(hyp_tokens)
        references.append([ref_tokens])   


    smoothie = SmoothingFunction().method4
    bleu = corpus_bleu(references, hypotheses, smoothing_function=smoothie) * 100
    print(f"[BLEU] corpus BLEU = {bleu:.2f}")
