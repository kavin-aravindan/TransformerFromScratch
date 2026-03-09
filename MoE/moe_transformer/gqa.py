import torch
import torch.nn as nn
import math


class GQA(nn.Module):
    def __init__(self, dmodel, qheads, kvheads, dropout):
        super().__init__()
        self.dmodel = dmodel
        self.qheads = qheads
        self.kvheads = kvheads
        self.dropout = dropout
        
        if qheads % kvheads != 0 or dmodel % qheads != 0 or dmodel % kvheads != 0:
            raise ValueError("check your head numbers")
        
        self.head_dim = dmodel // qheads
        self.kv_dim = self.head_dim * kvheads
        
        self.q_proj = nn.Linear(dmodel, dmodel)
        self.v_proj = nn.Linear(dmodel, self.kv_dim)
        self.k_proj = nn.Linear(dmodel, self.kv_dim)
        self.norm = nn.LayerNorm(dmodel)
        self.o_proj = nn.Linear(dmodel, dmodel)
    
    @staticmethod
    def sdpa(q, k, v, mask, dropout):
        b, q_heads, tq, head_dim = q.shape
        _, kv_heads, tk, kv_dim = k.shape 
        scale = 1 / math.sqrt(head_dim)
        
        #gqa stuff
        k = k.repeat_interleave(q_heads//kv_heads, -3)
        v = v.repeat_interleave(q_heads//kv_heads, -3)
        attn_wt = q @ k.transpose(-2, -1) * scale
        attn_wt = attn_wt + mask
        attn_wt = torch.softmax(attn_wt, dim=-1)
        attn_wt = torch.dropout(attn_wt, dropout, train=True)
        return attn_wt @ v
        
        
    def forward(self, q, k, v, attn_mask, pad_mask):
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)
        
        b, tq, _ = q.shape
        _, tk, _ = k.shape
        # q : (b, tq, d) -> (b, h, tq, hd)
        # kv : (b, tk, kv_dim) -> (b, kv_heads, tk, kv_dim)
        q = q.view(b, tq, self.qheads, self.head_dim).transpose(1, 2)
        k = k.view(b, tk, self.kvheads, self.head_dim).transpose(1, 2)
        v = v.view(b, tk, self.kvheads, self.head_dim).transpose(1, 2)
        
        if attn_mask is None:
            combined_mask_bool = pad_mask.unsqueeze(1)
        else:
            combined_mask_bool = attn_mask.unsqueeze(0) & pad_mask.unsqueeze(1)
        
        # Add a head dim (b, 1, tq, tk)
        combined_mask_bool = combined_mask_bool.unsqueeze(1)
        
        additive_mask = torch.zeros_like(combined_mask_bool, dtype=q.dtype, device=q.device)
        additive_mask.masked_fill_(combined_mask_bool.logical_not(), float('-inf'))
        
        x = self.sdpa(q, k, v, additive_mask, self.dropout)
        
        x = x.transpose(1, 2).contiguous().view(b, tq, self.dmodel)
        x = self.o_proj(x)
        return self.norm(x)
        