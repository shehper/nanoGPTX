import os
import pickle
import jax.numpy as jnp
from functools import partial
import numpy as np
import jax
from model import GPTConfig, FlaxGPT
import optax
from flax.training.train_state import TrainState
import time

# -----------------------------------------------------------------------------
# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
out_dir = 'out'
eval_interval = 2000
log_interval = 1
eval_iters = 200
eval_only = False # if True, script exits right after the first eval
always_save_checkpoint = True # if True, always save a checkpoint after each eval
init_from = 'scratch' # 'scratch' or 'resume' or 'gpt2*'
# wandb logging
wandb_log = False # disabled by default
wandb_project = 'owt'
wandb_run_name = 'gpt2' # 'run' + str(time.time())
# data
dataset = 'openwebtext'
gradient_accumulation_steps = 5 * 8 # used to simulate larger batch sizes
batch_size = 12 # if gradient_accumulation_steps > 1, this is the micro-batch size
block_size = 1024
# model
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0 # for pretraining 0 is good, for finetuning try 0.1+
bias = False # do we use bias inside LayerNorm and Linear layers?
# adamw optimizer
learning_rate = 6e-4 # max learning rate
max_iters = 600000 # total number of training iterations
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0 # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
decay_lr = True # whether to decay the learning rate
warmup_iters = 2000 # how many steps to warm up for
lr_decay_iters = 600000 # should be ~= max_iters per Chinchilla
min_lr = 6e-5 # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# DDP settings
# backend = 'nccl' # 'nccl', 'gloo', etc.
# system
# device = 'cuda' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks
# dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
# compile = True # use PyTorch 2.0 to compile the model to be faster
verbose = True

# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read()) # overrides from command line or config file
config = {k: globals()[k] for k in config_keys} # will be useful for logging
# -----------------------------------------------------------------------------

# get vocab size
data_dir = os.path.join('data', dataset)
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")


# load data from disk 
train_data = jnp.array(np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r'))
val_data = jnp.array(np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r'))


# dataloader
def get_batch(key, data, batch_size, block_size):
    # sample indices
    ix = jax.random.randint(key, (batch_size,), 0, len(data) - block_size)
    
    # create index arrays for x and y, broadcasting from (N,) to (N, 1) to get (N, B)
    x_indices = ix[:, None] + jnp.arange(block_size)
    y_indices = ix[:, None] + jnp.arange(1, block_size + 1)
    
    # gather data
    x = data[x_indices]
    y = data[y_indices]
    
    return x, y


@partial(jax.jit, static_argnames=("batch_size", "block_size"))
def get_train_batch(key, batch_size, block_size):
    return get_batch(key, train_data, batch_size, block_size)


@partial(jax.jit, static_argnames=("batch_size", "block_size"))
def get_val_batch(key, batch_size, block_size):
    return get_batch(key, val_data, batch_size, block_size)


def calculate_loss(params, state, x, y, train=False, rngs=jax.random.PRNGKey(0)):
    # honestly it looks a little ugly to be passing both 
    # params and state when state.params is params.
    # But it seems to be unavoidable so that you can use jax.grad()
    logits = state.apply_fn(params, x, train=train, rngs=rngs)
    loss = (optax.softmax_cross_entropy_with_integer_labels(
        logits.reshape(-1, logits.shape[-1]), 
        y.reshape(-1))
        ).mean()
    return loss 

value_and_grad_fn = jax.value_and_grad(calculate_loss)

@jax.jit
def train_step(state, x, y, key):
    loss, grads = value_and_grad_fn(state.params, state, x, y, train=True, rngs=key)
    state = state.apply_gradients(grads=grads)
    return state, loss

def estimate_loss(key, state, batch_size, block_size):
    out = {}
    # estimate training loss
    train_losses = jnp.zeros(eval_iters)
    for k in range(eval_iters):
        key1, key2, key = jax.random.split(key, num=3)
        x, y = get_train_batch(key1, batch_size, block_size)
        loss = calculate_loss(state.params, state, x, y, train=False, rngs=key2)
        train_losses = train_losses.at[k].set(loss) 
    out["train"] = train_losses.mean()

    # estimate validation loss
    val_losses = jnp.zeros(eval_iters)
    for k in range(eval_iters):
        key1, key2, key = jax.random.split(key, num=3)
        x, y = get_val_batch(key1, batch_size, block_size)
        loss = calculate_loss(state.params, state, x, y, train=False, rngs=key2)
        val_losses = val_losses.at[k].set(loss) 
    out["val"] = val_losses.mean()
    
    return out

def training_loop(state, key, batch_size, block_size, max_iters, verbose):
    losses = [0] * max_iters
    t0 = time.time()
    for iter_num in range(max_iters):
        data_key, train_key, key = jax.random.split(key, num=3)
        x, y = get_train_batch(data_key, batch_size=batch_size, block_size=block_size)
        state, loss = train_step(state, x, y, train_key)
        losses[iter_num] = loss
        if iter_num % 200 == 0:
            out = estimate_loss(key, state, batch_size, block_size)
            print(f"iter {iter_num}: train loss: {out['train']:.4f}, val loss: {out['val']:.4f}")

        if verbose:
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            if iter_num % 10 == 0:
                print(f"iter {iter_num}: loss {loss:.4f}, time {dt*1000:.2f}ms")
    
    return state, losses

if __name__ == "__main__":

    # seed
    rng_key = jax.random.PRNGKey(seed=1337)
    

    # network and optimizer
    config = GPTConfig(
        block_size=block_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        dropout=dropout,
        vocab_size=meta_vocab_size,
    )

    print(f"initializing network..")
    flax_gpt = FlaxGPT(config=config)
    init_key, data_key, rng_key= jax.random.split(rng_key, num=3)
    x, _ = get_train_batch(data_key, batch_size, config.block_size)
    net_params = flax_gpt.init(init_key, x, train=True)

    # training state
    print(f"defining trainstate, which initializes optimizer..")
    state = TrainState.create( 
        apply_fn=flax_gpt.apply,
        params=net_params, 
        tx=optax.adam(learning_rate=learning_rate),
    )

    # compile
    print(f"compiling dataloader and train step..")
    compile_time_start = time.time()
    data_key, train_key, rng_key = jax.random.split(rng_key, num=3)
    x, y = get_train_batch(data_key, batch_size=batch_size, block_size=block_size)
    _, _ = train_step(state, x, y, train_key)    
    print(f"it takes {(time.time() - compile_time_start):.2f} sec to compile")

    # loop
    print(f"training loop..")
    start_time = time.time()
    final_state, losses = training_loop(state, rng_key, batch_size=batch_size, block_size=config.block_size, max_iters=max_iters, verbose=verbose)
    print(f"time: {time.time() - start_time}")