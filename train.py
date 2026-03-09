import torch
from torch import nn
from utils import PosEncodings, MTLdata, TokenEmbedding
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import tqdm
import math
import random
from encoder import MultiHeadAttention, FFN, AddNorm, Encoder, EncoderBlock
from decoder import Decoder, DecoderBlock
from config import CONFIG
     
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Transformer(nn.Module):
    def __init__(self, dmodel, num_head, num_layers_enc, num_layers_dec, vocab_size, batch_size, max_tokens, p_drop=0.1, use_RoPE=True, use_RPB=False):
        super().__init__()
        self.encoder = Encoder(dmodel, num_head, num_layers_enc, max_tokens, use_RoPE=use_RoPE, use_RPB=use_RPB)
        self.decoder = Decoder(dmodel,num_head, num_layers_dec, max_tokens, use_RoPE=use_RoPE, use_RPB=use_RPB)
        self.emb_drop = nn.Dropout(p_drop)
        self.embedding = TokenEmbedding(vocab_size, dmodel)
        self.lin = nn.Linear(dmodel, vocab_size)    
        self.softmax = nn.Softmax(dim=-1)
        self.max_tokens = max_tokens
        
    def forward(self, batch, train=True, decode='greedy', k=10, B=3):
        if train:    
            # pass the finnish and english sentence to the pos encoder
            fi_enc = self.emb_drop(self.embedding(batch['fi']))
            en_enc = self.emb_drop(self.embedding(batch['en']))
            # pass the finnish encoding through the encoder layer and get out of that
            
            fi_pair = batch["fi_mask"].to(torch.bool)    
            en_pair = batch["en_mask"].to(torch.bool)    
            fi_valid = torch.diagonal(fi_pair, dim1=1, dim2=2)
            en_valid = torch.diagonal(en_pair, dim1=1, dim2=2) 
            
            B, t_enc = fi_enc.shape[0], fi_enc.shape[1]
            t_dec = en_enc.shape[1]
            
            enc_key_mask = fi_valid[:, None, :].expand(B, t_enc, t_enc)
            encoder_out = self.encoder(fi_enc, enc_key_mask)
            
            causal = torch.tril(torch.ones((t_dec, t_dec), dtype=torch.bool, device=device)).unsqueeze(0)
            
            dec_key_mask = en_valid[:, None, :].expand(B, t_dec, t_dec)
            self_attn_mask = causal & dec_key_mask
            
            cross_attn_mask = fi_valid[:, None, :].expand(B, t_dec, t_enc)
            decoder_out = self.decoder(en_enc, self_attn_mask, cross_attn_mask, encoder_out, encoder_out)
            
            logits = self.lin(decoder_out)
            return logits
            
        else:
            # TODO implement inference  
            # create (1, t, d) tensor with SOS token and padded. b=1 mostly 
            with torch.no_grad():
                fi_enc = self.embedding(batch['fi'])
                fi_pair   = batch["fi_mask"].to(torch.bool)                  
                enc_valid = torch.diagonal(fi_pair, dim1=1, dim2=2)         
                # enc key mask is of shape (1, t, t) 
                enc_key_mask = enc_valid[:, None, :].expand(1, fi_enc.shape[1], fi_enc.shape[1])
                encoder_out = self.encoder(fi_enc, enc_key_mask)         
                max_steps = self.max_tokens
                
                if decode=='beam':
                    beam_size = B
                    max_steps = self.max_tokens

                    beams = [torch.tensor([0], device=device, dtype=torch.long)]
                    beam_scores = torch.zeros(len(beams), device=device)  
                    finished = []  

                    t_enc = fi_enc.shape[1]

                    for step in range(max_steps):
                        # pad beams to same length into (B, T)
                        B = len(beams)
                        T = max(seq.numel() for seq in beams)
                        gen = torch.full((B, T), 1, device=device, dtype=torch.long)
                        for i, s in enumerate(beams):
                            gen[i, :s.numel()] = s

                        # embed & masks
                        gen_enc = self.embedding(gen)  
                        causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=device)).unsqueeze(0)  
                        dec_key_mask = torch.ones((B, T), dtype=torch.bool, device=device)
                        self_attn_mask = causal & dec_key_mask[:, None, :].expand(B, T, T)
                        cross_mask = enc_valid[:, None, :].expand(B, T, t_enc)  

                        # repeat encoder_out for beams
                        mem = encoder_out.expand(B, -1, -1)  

                        dec_out = self.decoder(gen_enc, self_attn_mask, cross_mask, mem, mem) 
                        logits = self.lin(dec_out)[:, -1, :]                                  
                        logprobs = torch.log_softmax(logits, dim=-1)                          

                        # expand beams
                        total = (beam_scores[:, None] + logprobs).view(-1)                    
                        topk_scores, topk_idx = torch.topk(total, k=min(beam_size, total.numel()))

                        V = logits.size(1)
                        new_beams, new_scores = [], []
                        any_continued = False

                        for s, idx in zip(topk_scores.tolist(), topk_idx.tolist()):
                            #  beam idx
                            b = idx // V         
                            # token idx
                            tok = idx % V        
                            prev = beams[b]

                            if tok == 2:
                                finished.append((s, torch.cat([prev, torch.tensor([2], device=device)])))
                            else:
                                any_continued = True
                                new_beams.append(torch.cat([prev, torch.tensor([tok], device=device)]))
                                new_scores.append(s)

                        if not any_continued:
                            break  

                        # prune to beam_size
                        order = torch.tensor(new_scores, device=device).argsort(descending=True)[:beam_size].tolist()
                        beams = [new_beams[i] for i in order]
                        beam_scores = torch.tensor([new_scores[i] for i in order], device=device)

                    # pick best finished; if none, best ongoing
                    if finished:
                        finished.sort(key=lambda x: x[0], reverse=True)
                        best = finished[0][1]
                    else:
                        i = int(torch.argmax(beam_scores))
                        best = beams[i]

                    gen = best.unsqueeze(0)  
                    return gen

                
                # (1,1) initially
                gen = torch.tensor([[0]], dtype=torch.long, device=device)  
                steps = 0
                while True:
                    T = gen.shape[1]
                    gen_enc = self.embedding(gen)
                    # causal is (1, T, T), where T is curr gen len
                    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=device)).unsqueeze(0)                                
                    dec_valid = torch.ones((1, T), dtype=torch.bool, device=device)
                    # make dec key mask (1, T, T)
                    dec_key_mask = dec_valid[:, None, :].expand(1, T, T)         
                    self_attn_mask = causal & dec_key_mask
                    
                    # cross mask has to be (1, T_dec, T_enc) -> (1, T, T_endc)
                    cross_mask = enc_valid[:, None, :].expand(1, T, enc_valid.size(1))   

                    dec_out = self.decoder(gen_enc, self_attn_mask, cross_mask, encoder_out, encoder_out)  
                    next_logits = self.lin(dec_out)[:, T - 1, :]    
                    if decode == 'topk':
                        k_vals, k_idx = torch.topk(next_logits, k, dim=-1)
                        # soft max the k_vals
                        normalized_k_vals = nn.functional.softmax(k_vals, dim=-1)
                        sample = torch.multinomial(normalized_k_vals, num_samples=1)
                        next_id = torch.gather(k_idx, -1, sample)
                    else:                    
                        next_id = torch.argmax(next_logits, dim=-1)  
                    
                    
                    if next_id.item() == 2:
                        break

                    # append token
                    gen = torch.cat([gen, next_id.view(1, 1)], dim=1)

                    steps += 1
                    if steps >= max_steps:
                        gen = torch.cat([gen, torch.tensor([[2]], device=device)], dim=1)
                        break
                
                return gen   
            return gen_en


if __name__ == '__main__':

    print(f"Using device: {device}")    

    with open('EUbookshop.fi') as file:
        fi = [line.strip() for line in file]
    with open('EUbookshop.en') as file:
        en = [line.strip() for line in file]
        
    paired_data = list(zip(fi, en))
    random.seed(42) 
    random.shuffle(paired_data)
    fi_shuffled, en_shuffled = zip(*paired_data)

    fi = list(fi_shuffled)
    en = list(en_shuffled)
        
    MAX_TOKENS = CONFIG['MAX_TOKENS']
    BATCH_SIZE = CONFIG['BATCH_SIZE']
    EMBED_SIZE = CONFIG['MODEL_SIZE']
    NUM_HEADS = CONFIG['N_HEADS']
    NUM_LAYER_ENC = CONFIG['NUM_ENC']
    NUM_LAYER_DEC = CONFIG['NUM_DEC']
        
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")    
    vocab_size = tokenizer.vocab_size
    print(vocab_size)
    train_dataset = MTLdata(fi[:80000], en[:80000], tokenizer, tokenizer, MAX_TOKENS)    

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4
    )     
            
    transformer = Transformer(EMBED_SIZE, NUM_HEADS, NUM_LAYER_ENC, NUM_LAYER_DEC, vocab_size, BATCH_SIZE, MAX_TOKENS)
    transformer.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=1, label_smoothing=0.1) 
    optimizer = optim.Adam(transformer.parameters(), lr=1e-5)

    EPOCHS = CONFIG['NUM_EPOCHS']
    PRINT_EVERY = 200

    epoch_losses = []  # plain mean over batches

    for epoch in range(EPOCHS):
        transformer.train()
        running_loss = 0.0                 
        epoch_loss_sum = 0.0               

        pbar = tqdm(train_dataloader, total=len(train_dataloader), desc=f"Epoch {epoch+1}")
        for i, batch in enumerate(pbar):
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            optimizer.zero_grad()
            outputs = transformer(batch)                    
            logits  = outputs[:, :-1, :].contiguous()
            targets = batch['en'][:, 1:].contiguous()
            loss    = criterion(logits.view(-1, vocab_size), targets.view(-1))

            loss.backward()
            optimizer.step()

            # accounting (unweighted)
            running_loss   += loss.item()
            epoch_loss_sum += loss.item()

            if (i + 1) % PRINT_EVERY == 0:
                print(f"[ep {epoch+1} | {i+1:5d}/{len(train_dataloader)}] "
                    f"loss={running_loss/PRINT_EVERY:.3f}")
                running_loss = 0.0

        epoch_avg = epoch_loss_sum / len(train_dataloader)
        epoch_losses.append(epoch_avg)
        print(f"[epoch {epoch+1} done] avg_loss={epoch_avg:.4f}")

    torch.save(transformer.state_dict(), 'transformer.pt')
    print('Finished Training')
            
        