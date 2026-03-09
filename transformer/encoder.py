import torch
from torch import nn
from utils import PosEncodings, MTLdata, TokenEmbedding
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import tqdm
import math
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_float32_matmul_precision('high')


class MultiHeadAttention(nn.Module):
    def __init__(self, dmodel, num_heads, max_tokens, p_drop=0.1, use_RoPE=True, use_RPB=False, per_head_bias=True):
        super().__init__()
        self.dmodel = dmodel
        self.num_heads = num_heads
        self.max_tokens = max_tokens
        self.Wq = nn.Linear(self.dmodel, self.dmodel)
        self.Wk = nn.Linear(self.dmodel, self.dmodel)
        self.Wv = nn.Linear(self.dmodel, self.dmodel)
        self.Wo = nn.Linear(self.dmodel, self.dmodel)
        self.scale = 1.0/ math.sqrt(self.dmodel / self.num_heads)
        self.use_RoPE = use_RoPE
        self.use_RPB = use_RPB
        self.per_head_bias = per_head_bias
        if use_RoPE:
            self.rotary = PosEncodings(max_tokens, embed_size=dmodel//self.num_heads, device=device)
        self.softmax = nn.Softmax(dim=-1)
        self.attention_dropout = nn.Dropout(p_drop)
        self.projection_dropout = nn.Dropout(p_drop)
        if use_RPB:
            num_buckets = 2 * self.max_tokens + 1  
            if per_head_bias:
                self.rel_pos_bias = nn.Embedding(num_buckets, num_heads) 
            else:
                self.rel_pos_bias = nn.Embedding(num_buckets, 1) 
        
    def relative_position_indices(self, tq, tk):
        q_ids = torch.arange(tq, device=device)[:, None]          # (tq,1)
        k_ids = torch.arange(tk, device=device)[None, :]          # (1,tk)
        rel = k_ids - q_ids                                       # (tq, tk) in [-(tq-1)..(tk-1)]
        rel = torch.clamp(rel, min=-self.max_tokens, max=self.max_tokens)
        rel += self.max_tokens
        return rel.long()  
        
    def forward(self, x=None, mask=None, Q=None, K=None, V=None):
        # x is of shape (b, t, d)
        # Q,K,V are of shape (b,t,d) now and then reshape to (h,b,t,d//h)
        if Q is None:
            Q = self.Wq(x)
        else:
            Q = self.Wq(Q)
        if K is None:
            K = self.Wk(x)
        else:
            K = self.Wk(K)
        if V is None:
            V = self.Wv(x)
        else:
            V = self.Wv(V)
        Q = Q.view(Q.shape[0], Q.shape[1], self.num_heads, self.dmodel//self.num_heads)
        Q = Q.permute(2, 0, 1, 3)
        K = K.view(K.shape[0], K.shape[1], self.num_heads, self.dmodel//self.num_heads)
        K = K.permute(2, 0, 1, 3)
        V = V.view(V.shape[0], V.shape[1], self.num_heads, self.dmodel//self.num_heads)
        V = V.permute(2, 0, 1, 3)
        # Q,K,V should be of shape h, b, t, d//h
        # print("Q,K,V shape ", Q.shape)
        
        # rotate Q and K 
        
        if self.use_RoPE:
            Q = self.rotary(Q)
            K = self.rotary(K)
        
        # compute scaled QK, now the shape is (h, b, t, t)
        scaled_QK = (Q @ K.transpose(-1,-2)) * self.scale
        tq = Q.size(2)
        tk = K.size(2)
        if self.use_RPB:
            rel_idx = self.relative_position_indices(tq, tk)  
            # fetch bias per head
            if self.per_head_bias:
                # (tq, tk, h) -> (h, 1, tq, tk)
                bias = self.rel_pos_bias(rel_idx)             
                bias = bias.permute(2, 0, 1).unsqueeze(1)    
            else:
                # shared: (tq, tk, 1) -> (1,1,tq,tk) 
                bias = self.rel_pos_bias(rel_idx).permute(2,0,1).unsqueeze(0)

            scaled_QK = scaled_QK + bias
        # print("scaed QK shape ", scaled_QK.shape)
        
        # apply mask. mask should be (b,t,t)
        if mask is not None:
            scaled_QK = scaled_QK.masked_fill(mask.unsqueeze(0) == False, float('-inf'))
        # soft max
        # this should be (h,b,t, t)
        scaled_QK = self.softmax(scaled_QK)
        
        # apply attention drop
        scaled_QK = self.attention_dropout(scaled_QK)
        
        # out should be (h,b,t,d//h)
        out = scaled_QK @ V
        
        # permute to emulate concat 
        out = out.permute(1, 2, 0, 3).contiguous()
        out = out.view(out.shape[0], out.shape[1], self.dmodel)
        # print("out ", out.shape)
        return self.projection_dropout(self.Wo(out))
        
class FFN(nn.Module):
    def __init__(self, dmodel, p_drop=0.1):
        super().__init__()
        self.stack = nn.Sequential(
            nn.Linear(dmodel, 4 * dmodel),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(dmodel * 4, dmodel),
            nn.Dropout(p_drop)
        )
    
    def forward(self, x):
        return self.stack(x)
    
class AddNorm(nn.Module):
    def __init__(self, dmodel, p_drop=0.1):
        super().__init__()
        self.drop = nn.Dropout(p_drop)
        self.layernorm = nn.LayerNorm(dmodel)
    
    def forward(self, x, sub_x):
        return self.layernorm(x + self.drop(sub_x))
    
class EncoderBlock(nn.Module):
    def __init__(self, dmodel, num_heads, max_tokens, use_RoPE=True, use_RPB=False):
        super().__init__()
        self.mha = MultiHeadAttention(dmodel, num_heads, max_tokens, use_RoPE=use_RoPE, use_RPB=use_RPB)
        self.an1 = AddNorm(dmodel)
        self.ffn = FFN(dmodel)
        self.an2 = AddNorm(dmodel)
        
    def forward(self, x, mask):
        # mask here has to be the padding mask
        sub_x = self.mha(x, mask)
        inter_x = self.an1(x, sub_x)
        sub_x2 = self.ffn(inter_x)
        return self.an2(inter_x, sub_x2)
        
class Encoder(nn.Module):
    def __init__(self, dmodel, num_heads, num_layers, max_tokens, use_RoPE=True, use_RPB=False):
        super().__init__()
        layers = [EncoderBlock(dmodel, num_heads, max_tokens, use_RPB=use_RPB, use_RoPE=use_RoPE) for _ in range(num_layers)]
        self.blocks = nn.ModuleList(layers)
        
    def forward(self, x, mask):
        for block in self.blocks:
            x = block(x, mask)
        return x