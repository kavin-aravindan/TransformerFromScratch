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


class DecoderBlock(nn.Module):
    def __init__(self, dmodel, num_heads, max_tokens, use_RoPE=True, use_RPB=False):
        super().__init__()
        self.mmha = MultiHeadAttention(dmodel, num_heads, max_tokens, use_RoPE=use_RoPE, use_RPB=use_RPB)
        self.an1 = AddNorm(dmodel)
        self.mha = MultiHeadAttention(dmodel, num_heads, max_tokens, use_RoPE=False, use_RPB=use_RPB)
        self.an2 = AddNorm(dmodel)
        self.ffn = FFN(dmodel)
        self.an3 = AddNorm(dmodel)
        
    def forward(self, x, mask, cross_mask, K_enc, V_enc):
        sub_x1 = self.mmha(x,mask)
        inter_x1 = self.an1(x, sub_x1)
        sub_x2 = self.mha(Q=inter_x1, mask=cross_mask, K=K_enc, V=V_enc)
        inter_x2 = self.an2(inter_x1, sub_x2)
        sub_x3 = self.ffn(inter_x2)
        return self.an3(inter_x2, sub_x3)
        
class Decoder(nn.Module):
    def __init__(self, dmodel, num_heads, num_layers, max_tokens, use_RoPE=True, use_RPB=False):
        super().__init__()
        layers = [DecoderBlock(dmodel, num_heads, max_tokens,use_RoPE=use_RoPE, use_RPB=use_RPB) for _ in range(num_layers)]
        self.blocks = nn.ModuleList(layers)
        
    def forward(self, x, mask, cross_mask, K_enc, V_enc):
        for block in self.blocks:
            x = block(x, mask, cross_mask, K_enc, V_enc)
        return x