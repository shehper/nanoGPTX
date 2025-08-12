import jax
import jax.numpy as jnp
from dataclasses import dataclass
import flax.linen as nn
from functools import partial

# jit requires all arguments to be hashable. 
# freezing dataclass so that it can be passed to a jittable function.
@dataclass(frozen=True)
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster

class FlaxMLP(nn.Module):
    config: GPTConfig

    def setup(self):
        self.c_fc = nn.Dense(4 * self.config.n_embd, use_bias=self.config.bias)
        self.c_proj = nn.Dense(self.config.n_embd, use_bias=self.config.bias)
        self.dropout = nn.Dropout(rate=self.config.dropout)

    def __call__(self, x, train):
        x = self.c_fc(x)
        x = nn.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x, deterministic=not train)
        return x


class FlaxAttention(nn.Module):
    config: GPTConfig

    def setup(self):
        assert self.config.n_embd % self.config.n_head == 0
        self.c_attn = nn.Dense(3 * self.config.n_embd, use_bias=self.config.bias)
        self.c_proj = nn.Dense(self.config.n_embd, use_bias=self.config.bias)

        self.attn_dropout = nn.Dropout(rate=self.config.dropout)
        self.resid_dropout = nn.Dropout(rate=self.config.dropout)

    def __call__(self, x, train, idx=None):
        B, T, C = x.shape
        q, k, v = jnp.split(self.c_attn(x), 3, axis=-1) # (B, T, C)

        def _split_heads(z):
            # z: (B, T, C) --> (B, T, nh, hs) --> (B, nh, T, hs)
            return jnp.reshape(z, (B, T, self.config.n_head, C // self.config.n_head)).swapaxes(1, 2) 
        
        q, k, v = _split_heads(q), _split_heads(k), _split_heads(v) # (B, nh, T, hs)

        attn_scores = q @ k.swapaxes(2, 3) / jnp.sqrt(C // self.config.n_head) # (B, nh, T, T)

        q_indices = jnp.arange(T)[None, :, None] # (1, T, 1)
        k_indices = jnp.arange(T)[None, None, :] # (1, 1, T)
        causal_mask = k_indices <= q_indices # (1, T, T

        attn_scores = jnp.where(causal_mask[:, None, :, :], # (_, 1, T, T); _ is B or 1
                                attn_scores,
                                -jnp.inf
                                )

        attn_probs = jax.nn.softmax(attn_scores, axis=-1)
        attn_probs = self.attn_dropout(attn_probs, deterministic=not train)
        y = attn_probs @ v # (B, nh, T, T) @ (B, nh, T, hs) = (B, nh, T, hs)
        y = y.swapaxes(1, 2).reshape(B, T, C) # (B, nh, T, hs) --> (B, T, nh, hs) --> (B, T, C)
        y = self.resid_dropout(y, deterministic=not train)
        return y


class FlaxBlock(nn.Module):
    config: GPTConfig

    def setup(self):
        self.ln_1 = nn.LayerNorm(epsilon=1e-5, use_bias=self.config.bias, feature_axes=-1,)
        self.attn = FlaxAttention(config=self.config)
        self.ln_2 = nn.LayerNorm(epsilon=1e-5, use_bias=self.config.bias, feature_axes=-1,)
        self.mlp = FlaxMLP(config=self.config)

    def __call__(self, x, train, idx=None):
        x = x + self.attn(self.ln_1(x), train, idx=idx)
        x = x + self.mlp(self.ln_2(x), train)
        return x
    
class FlaxGPT(nn.Module):
    config: GPTConfig

    def setup(self):
        self.wte = nn.Embed(self.config.vocab_size, self.config.n_embd)
        self.wpe = nn.Embed(self.config.block_size, self.config.n_embd)
        self.dropout = nn.Dropout(self.config.dropout)
        self.blocks = [FlaxBlock(config=self.config) for _ in range(self.config.n_layer)]
        self.ln_f = nn.LayerNorm(epsilon=1e-5, use_bias=self.config.bias, feature_axes=-1)

    def __call__(self, idx, train):
        _, t = idx.shape

        pos = jnp.arange(0, t, dtype=jnp.int32)

        tok_emb = self.wte(idx)
        pos_emb = self.wpe(pos)
        x = self.dropout(tok_emb + pos_emb, deterministic=not train)

        for block in self.blocks:
            x = block(x, train=train, idx=idx)
        
        x = self.ln_f(x)

        # unembed with tied weights
        logits = x @ self.wte.embedding.T
        
        return logits 
    
    @staticmethod
    @partial(jax.jit, static_argnames=('apply_fn', 'config', 'max_new_tokens', 'top_k'))
    def generate(params, apply_fn, config, rng_key, idx, max_new_tokens, temperature=1.0, top_k=None):
        """ 
        This method is not fully compute-efficient. It performs forward pass on an entire context-window
        of shape (batch_size, config.block_size), which is padded with zeros and then picks the logit at the
        position idx.shape[1] + i in ith iteration. Performing forward pass on all tokens requires much 
        larger matmuls and hence potentially longer wall-time. A solution is to implement KV-cache. I leave that
        for now but should probably implement it before training large models.

        Another thing to implement is to stop generation when a stop-token is encountered.
        """
        b, prompt_len = idx.shape
        t_f = prompt_len + max_new_tokens 

        # pre-allocate memory for all output tokens 
        all_tokens = jnp.zeros((b, t_f), dtype=jnp.int32) # (B, t_f)
        all_tokens = all_tokens.at[:, :prompt_len].set(idx) # (B, t_f)

        def body_fun(i, carry):
            """The body of the generation loop."""
            key, current_tokens = carry
            
            # Define current_pos to be the position we are about to fill.
            # If current_pos > config.block_size, we only take last config.block_size
            # elements in the context. This is done by defining window_start to be 
            # max(0, current_pos - config.block_size). 

            current_pos = prompt_len + i 
            window_start = jnp.maximum(0, current_pos - config.block_size)
            context = jax.lax.dynamic_slice(
                current_tokens, (0, window_start), (b, config.block_size)
            )

            # apply model to context of shape (B, T).
            logits = apply_fn({'params': params}, context, train=False)

            # as context may have been padded with zeros, pick the index of 
            # the relevant logit. If window_start is 0, it's just current_pos - 1.
            # If window_start is positive, it's config.block_size - 1.
            logit_index = current_pos - window_start - 1
            logits = logits[:, logit_index, :] / temperature # (B, V)

            # sample the next token and update update_tokens at current_pos
            if top_k is not None:
                top_k_vals, _ = jax.lax.top_k(logits, k=top_k) # (B, k)
                threshold = top_k_vals[:, -1] # (B, )
                logits = jnp.where(logits < threshold[:, None], -jnp.inf, logits) # (B, V)

            key, subkey = jax.random.split(key)
            next_token = jax.random.categorical(subkey, logits, axis=-1) # Shape: (B,)
            updated_tokens = current_tokens.at[:, current_pos].set(next_token) # (B, t_f)
            
            return (key, updated_tokens)

        initial_carry = (rng_key, all_tokens)
        _, final_tokens = jax.lax.fori_loop(0, max_new_tokens, body_fun, initial_carry)

        return final_tokens