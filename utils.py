import torch
from torch import nn
from transformers import AutoTokenizer
from torch.utils.data import Dataset

class MTLdata(Dataset):
    """
        Dataset for the task.
        pass fi and end as a list after reading the data
        use huggingface tokenizer for the tokenizezr
    """
    def __init__(self, fi, en, fi_tokenizer, en_tokenizer, max_len=512):
        self.fi = fi
        self.en = en
        self.fi_tokenizer = fi_tokenizer
        self.en_tokenizer = en_tokenizer
        self.max_len = max_len
        
    def __len__(self):
        return len(self.fi)
    
    def __getitem__(self, index):
        fi_str = self.fi[index]
        en_str = self.en[index]
        
        fi_enc = self.fi_tokenizer(fi_str, return_tensors='pt', padding='max_length', truncation=True, max_length=self.max_len)
        en_enc = self.en_tokenizer(en_str, return_tensors='pt', padding='max_length', truncation=True, max_length=self.max_len)
        
        # boolean tensor
        fi_mask = (fi_enc['input_ids'].squeeze() != 1)
        en_mask = (en_enc['input_ids'].squeeze() != 1)

        fi_mask = fi_mask.unsqueeze(-1) * fi_mask.unsqueeze(-1).T
        en_mask = en_mask.unsqueeze(-1) * en_mask.unsqueeze(-1).T
          
        return {
            'fi': fi_enc['input_ids'].squeeze(),
            'en': en_enc['input_ids'].squeeze(),
            'fi_mask': fi_mask,
            'en_mask': en_mask
        }

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
    def forward(self, x):
        return self.embed(x)
    

class PosEncodings(nn.Module):
    def __init__(self, max_tokens, strat='RoPE', embed_size=64, device=None):
        super().__init__()
        self.d = embed_size
        self.max_tokens = max_tokens
        
        theta_numerator = torch.arange(0, self.d, 2).float()
        theta = 1.0 / (10000 ** (theta_numerator / self.d))
        m = torch.arange(self.max_tokens)
        m_theta = torch.outer(m, theta).float()
        self.theta = m_theta.unsqueeze(0)
        
        cos_cached = torch.cos(m_theta).repeat_interleave(2, dim=-1)
        sin_cached = torch.sin(m_theta).repeat_interleave(2, dim=-1)
        self.register_buffer('rot_cos', cos_cached)
        self.register_buffer('rot_sin', sin_cached)
        
    def forward(self, x):

        *prefix, t, d = x.shape

        # make view shape conssitent for broadcasting 
        cos = self.rot_cos[:t, :d].view((1,) * len(prefix) + (t, d))
        sin = self.rot_sin[:t, :d].view((1,) * len(prefix) + (t, d))

        xr = x.view(*prefix, t, d // 2, 2)
        xr = torch.stack((-xr[..., 1], xr[..., 0]), dim=-1).flatten(start_dim=-2)  

        return x * cos + xr * sin
    
       
    
    
    