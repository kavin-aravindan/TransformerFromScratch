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
torch.set_float32_matmul_precision('high')
     
           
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
        
    def forward(self, batch, train=True, decode='greedy', k=10, B=5):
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
                enc_key_mask = enc_valid[:, None, :].expand(1, fi.shape[1], fi.shape[1])
                encoder_out = self.encoder(fi_enc, enc_key_mask)         
                
                max_steps = (3 * MAX_TOKENS)
                
                # (1,1) initially
                gen = torch.tensor([[0]], dtype=torch.long, device=device)  
                steps = 0
                while True:
                    T = gen.shape[1]
                    gen_enc = self.embedding(gen)
                    # causal is (1, T, T), where T is curr gen len
                    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=device)).unsqueeze(0)                                
                    dec_valid    = torch.ones((1, T), dtype=torch.bool, device=device)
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
                        next_id = k_idx[sample]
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
                
            
            
            pad_mask_fi = batch['fi_mask']
            gen_en = torch.ones(batch['fi'].shape[1], dtype=torch.long, device=device)
            gen_en = gen_en.unsqueeze(0)
            # print('gen_en shape' , gen_en.shape)
            gen_en[0, 0] = 0
            gen_en_enc = self.embedding(gen_en)
            # print('causal shape', causal_mask.shape)
            with torch.no_grad():
                encoder_out = self.encoder(fi_enc, pad_mask_fi)
                pos = 1
                while True:
                    T = gen_en.shape[1]
                    causal = torch.tril(torch.ones((T, T), dtype=bool, device=device), 0).unsqueeze(0)

                    dec_valid = torch.zeros((1, T), dtype=bool, device=device)
                    dec_valid[:, :pos] = True
                    pad_pairs_dec = dec_valid[:, :, None] & dec_valid[:, None, :]
                    dec_mask = pad_pairs_dec & causal

                    # cross mask: decoder-valid times encoder-valid
                    enc_valid = torch.diagonal(pad_mask_fi, dim1=1, dim2=2)   
                    cross_mask = dec_valid[:, :, None] & enc_valid[:, None, :]

                    decoder_out = self.decoder(gen_en_enc, dec_mask, cross_mask, encoder_out, encoder_out)
                    next_logits = self.lin(decoder_out)[:, pos-1, :]
                    token = torch.argmax(self.softmax(next_logits), dim=-1)
                    if token.item() == 2 or pos >= self.max_tokens:
                        break
                    gen_en[:, pos] = token
                    pos += 1
                    gen_en_enc = self.embedding(gen_en)
                    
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
            
    transformer = Transformer(EMBED_SIZE, NUM_HEADS, NUM_LAYER_ENC, NUM_LAYER_DEC, vocab_size, BATCH_SIZE, MAX_TOKENS, use_RoPE=False, use_RPB=True)

    from lightning.pytorch import LightningModule, Trainer, seed_everything
    from lightning.pytorch.loggers import CSVLogger
    import torch.optim as optim

    target_tokens_per_step = 8192
    approx_tgt_len = MAX_TOKENS - 1
    accum_steps = max(1, target_tokens_per_step // (BATCH_SIZE * approx_tgt_len))
    print("accumulate_grad_batches =", accum_steps)

    class LitTransformer(LightningModule):
        def __init__(self, model: nn.Module, vocab_size: int, warmup: int = 4000, ignore_index: int = 1):
            super().__init__()
            self.model = model
            self.save_hyperparameters(ignore=['model'])
            # (5) label smoothing
            self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index, label_smoothing=0.1)

        def training_step(self, batch, batch_idx):
            outputs = self.model(batch)                    
            logits  = outputs[:, :-1, :].contiguous()
            targets = batch['en'][:, 1:].contiguous()
            loss    = self.criterion(logits.view(-1, self.hparams.vocab_size),
                                     targets.view(-1))
            self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
            return loss

        def configure_optimizers(self):
            # (3) AdamW with no-decay for LN/bias
            def param_groups_no_decay(model):
                decay, no_decay = [], []
                for n, p in model.named_parameters():
                    if not p.requires_grad:
                        continue
                    name = n.lower()
                    if n.endswith("bias") or "layernorm" in name or "layer_norm" in name:
                        no_decay.append(p)
                    else:
                        decay.append(p)
                return [
                    {"params": decay, "weight_decay": 0.01},
                    {"params": no_decay, "weight_decay": 0.0},
                ]

            optimizer = optim.AdamW(
                param_groups_no_decay(self.model),
                lr=1.0, betas=(0.9, 0.98), eps=1e-9 
            )

            # (4) Noam schedule, per-step
            warmup = int(self.hparams.warmup)
            d_model = EMBED_SIZE

            def noam_lambda(step_idx: int):
                s = max(step_idx, 1)
                return (d_model ** -0.5) * min(s ** -0.5, s * (warmup ** -1.5))

            scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: noam_lambda(step + 1))
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",  
                    "name": "noam"
                },
            }
        
    seed_everything(1337, workers=True)

    logger = CSVLogger("logs", name="rope")  

    lit_model = LitTransformer(
        model=transformer,         
        vocab_size=vocab_size,
        warmup=4000,       
        ignore_index=1
    )

    trainer = Trainer(
        max_epochs=CONFIG['NUM_EPOCHS'],
        accelerator="auto",
        devices="auto",
        deterministic=True,
        log_every_n_steps=50,
        enable_checkpointing=False,   
        logger=logger,
        accumulate_grad_batches=accum_steps,
    )

    trainer.fit(lit_model, train_dataloaders=train_dataloader)

    torch.save(lit_model.model.state_dict(), "transformer.pt")
    print('Finished Training')

            
        