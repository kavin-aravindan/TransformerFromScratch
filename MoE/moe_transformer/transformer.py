import torch
import torch.nn as nn
import torch.nn.functional as F


class EncoderBlock(nn.Module):
    def __init__(self, dmodel, num_heads, dropout, num_experts, k, router='topk'):
        super().__init__()
        self.mha = nn.MultiheadAttention(dmodel, num_heads, dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dmodel)
        self.norm2 = nn.LayerNorm(dmodel)
        self.ffn = MoE(dmodel, num_experts, k, router)
        
    def forward(self, x, attn_mask, pad_mask):
        #we're doing pre norm
        x_norm = self.norm1(x)
        attn_out, _ = self.mha(x_norm, x_norm, x_norm, attn_mask=attn_mask, key_padding_mask=pad_mask, need_weights=False)
        x = x + self.dropout(attn_out)
        x_norm = self.norm2(x)
        ffn = self.ffn(x_norm)
        return x + self.dropout(ffn)

class DecoderBlock(nn.Module):
    def __init__(self, dmodel, num_heads, dropout, num_experts, k, router='topk'):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dmodel, num_heads, dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dmodel, num_heads, dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dmodel)
        self.norm2 = nn.LayerNorm(dmodel)
        self.norm3 = nn.LayerNorm(dmodel)
        self.ffn = MoE(dmodel, num_experts, k, router)
        
    def forward(self, x, enc, target_mask, target_pad, enc_pad):
        x_norm = self.norm1(x)
        self_attn_out, _ = self.self_attn(x_norm, x_norm, x_norm, attn_mask=target_mask, key_padding_mask=target_pad, need_weights=False)
        x = x + self.dropout(self_attn_out)
        x_norm = self.norm2(x)
        cross_attn_out, _ = self.cross_attn(x_norm, enc, enc, attn_mask=None, key_padding_mask=enc_pad, need_weights=False)
        x = x + self.dropout(cross_attn_out)
        x_norm = self.norm3(x)
        ffn = self.ffn(x_norm)
        return x + self.dropout(ffn)

# input shapw is (b, t, dmodel)
class Encoder(nn.Module):
    def __init__(self, dmodel, num_heads, dropout, num_layers, num_experts, k, router='topk'):
        super().__init__()
        self.layers = nn.ModuleList([EncoderBlock(dmodel, num_heads, dropout, num_experts, k, router) for _ in range(num_layers)])

    def forward(self, x, attn_mask, pad_mask):
        for layer in self.layers:
            x = layer(x, attn_mask, pad_mask)
        return x

class Decoder(nn.Module):
    def __init__(self, dmodel, num_heads, dropout, num_layers, num_experts, k, router='topk'):
        super().__init__()
        self.layers = nn.ModuleList([DecoderBlock(dmodel, num_heads, dropout, num_experts, k, router) for _ in range(num_layers)])

    def forward(self, x, enc, target_mask, target_pad, enc_pad):
        for layer in self.layers:
            x = layer(x, enc, target_mask, target_pad, enc_pad)
        return x
    
class Transformer(nn.Module):
    def __init__(self, dmodel, num_heads, dropout, num_layers, num_experts, k, router='topk'):
        super().__init__()
        self.encoder = Encoder(dmodel, num_heads, dropout, num_layers, num_experts, k, router)
        self.decoder = Decoder(dmodel, num_heads, dropout, num_layers, num_experts, k, router)
    
    @staticmethod
    def _causal_mask(sz, device, dtype):
        if dtype is torch.bool:
            return torch.triu(torch.ones((sz, sz), dtype=torch.bool, device=device), diagonal=1)
        mask = torch.full((sz, sz), float("-inf"), device=device)
        return torch.triu(mask, diagonal=1)
    
    def forward(self, src, tgt, src_pad, tgt_pad, src_mask, tgt_mask):
        enc = self.encoder(src, src_mask, src_pad)
        
        if tgt_mask is None:
            tgt_mask = self._causal_mask(tgt.size(1), tgt.device, torch.bool)
            
        out = self.decoder(tgt, enc, tgt_mask, tgt_pad, src_pad)
        return out
    
    
class MoE(nn.Module):
    """
    The entire MoE layer with the k experts and the corresponding router.
    """
    def __init__(self, dmodel, num_experts, k, router='topk'):
        super().__init__()
        self.experts = nn.ModuleList([ExpertFFN(dmodel) for _ in range(num_experts)])
        if router == 'topk':
            self.router = TopKRouter(dmodel, num_experts, k)
        elif router == 'hash':
            self.router = HashRouter(dmodel, num_experts)
            if k != 1:
                print("[MoE] WARNING: HashRouter ignores k>1; forcing k=1")
                k = 1
        else:
            raise ValueError("Invalid router name")
        self.k = k
        self.num_experts = num_experts
        self.dmodel = dmodel
        self.register_buffer("_eps", torch.tensor(1e-9), persistent=False)
        # mutable fields set each forward:
        self.last_aux = None
        self.last_stats = None  
        
    def forward(self, x):
        original_shape = x.shape

        # Route
        probs, idx = self.router(x)              # probs: (B,T,E), idx: (B,T,K_actual)
        K = idx.size(-1)                         # <-- derive actual K from the router

        # Record aux+stats for logging/loss
        aux, stats = self._compute_aux_and_stats(probs, idx)
        self.last_aux = aux
        self.last_stats = stats

        # Flatten
        x_flat = x.reshape(-1, self.dmodel)              # (N,D) with N=B*T
        gate_flat = probs.reshape(-1, self.num_experts)  # (N,E)
        idx_flat  = idx.reshape(-1, K)                   # (N,K)

        out_flat = torch.zeros_like(x_flat)

        # Per-expert dispatch/accumulate
        for e, expert in enumerate(self.experts):
            chosen = (idx_flat == e).any(dim=-1)         # (N,)
            if not chosen.any():
                continue
            pos = chosen.nonzero(as_tuple=False).squeeze(1)   # (n_e,)
            x_e = x_flat.index_select(0, pos)                 # (n_e,D)
            w_e = gate_flat.index_select(0, pos)[:, e]        # (n_e,)
            out_e = expert(x_e) * w_e.unsqueeze(-1)           # gate-weighted
            out_flat.index_add_(0, pos, out_e)

        return out_flat.reshape(original_shape)

    
    def _compute_aux_and_stats(self, probs, idx):
        """
        probs: (B,T,E) masked softmax over experts (requires grad)
        idx  : (B,T,k) top-k expert indices (no grad)
        returns:
          aux   : scalar L_aux = E * sum_e f_e * P_e
          stats : dict of detached tensors for logging
        """
        B, T, E = probs.shape
        K = idx.size(-1)
        N = B * T

        p = probs.reshape(N, E)                                    # (N,E)
        # Average gate prob per expert (sum over tokens / N); sums to 1
        P_frac = p.sum(dim=0) / (N + self._eps)                    # (E,)

        # Fraction of assignments per expert from hard top-k (sum to 1 for top-k)
        with torch.no_grad():
            onehot = F.one_hot(idx.reshape(N, K), num_classes=E).sum(dim=1)  # (N,E)
            assignments_per_e = onehot.sum(dim=0).to(p.dtype)                # (E,)
            f_frac = assignments_per_e / (N * K + self._eps)                 # (E,)

        # Exact GShard/Switch product form (grad flows via P_frac)
        aux = self.num_experts * (P_frac * f_frac).sum()

        stats = {
            "counts": assignments_per_e.detach(),                 # hard assignment counts per expert
            "imp_sum": p.sum(dim=0).detach(),                     # sum of probs per expert
            "imp_frac": P_frac.detach(),                          # avg prob per expert
            "load_frac": f_frac.detach(),                         # fraction of assignments per expert
            "tokens": torch.tensor(float(N), device=p.device),
            "assignments": torch.tensor(float(N * K), device=p.device),
        }
        return aux, stats

class ExpertFFN(nn.Module):
    """
    MLP layer for each expert
    """
    
    def __init__(self, dmodel, dropout=0.1):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dmodel, 4 * dmodel),
            nn.ReLU(),
            nn.Linear(4 * dmodel, dmodel),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.ffn(x)

class TopKRouter(nn.Module):
    """
    A router/gating algo which uses topK
    """
    def __init__(self, dmodel, num_experts, k):
        super().__init__()
        self.k = k
        self.linear = nn.Linear(dmodel, num_experts)
        
    def forward(self, x):
        # input the forward from mha
        logits = self.linear(x)
        topk, idx = logits.topk(self.k, dim=-1)
        infs = torch.full_like(logits, float('-inf'))
        logits = infs.scatter(-1, idx, topk)
        return F.softmax(logits, dim=-1), idx
    
class HashRouter(nn.Module):
    def __init__(self, dmodel, num_experts):
        super().__init__()
        self.num_experts = num_experts
        
    def forward(self, x):
        B, T, _ = x.shape
        N = B * T
        device = x.device
        tok_ids = torch.arange(N, device=device)
        exp_ids = (tok_ids % self.num_experts).view(B, T, 1).long()   
        probs = F.one_hot(exp_ids.squeeze(-1), num_classes=self.num_experts).to(x.dtype)  
        return probs, exp_ids   
