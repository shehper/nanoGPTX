An implementation of nanoGPT in JAX. 

This repository uses the JAX ecosystem (Flax Linen, Optax, Orbax) to implement a simple Transformer, similar to nanoGPT. 

Some of the code (such as configurator.py, config files and data preparation files) are borrowed from nanoGPT. The main differences lie in model.py and train.py.

It trains comparably to the original nanoGPT on Shakespare character dataset.

Some TODOs at the moment:
- When training on Shakespare character dataset, time per iteration is ~2x slower than nanoGPT (in its slowest format, i.e. no FlashAttention, no torch.compile and no mixed precision training.). I don't fully understand yet why this is the case. Profiling using XProf seems like the next natural step.
- `bench.py` and `sample.py` need to be implemented.
- I wish to include `generate_with_kv_cache` method to `FlaxGPT` in addition to its `generate` method for faster inference.
- I wish to implement DDP and FSDP in the codebase.
- I wish to benchmark and profile (using XProf) training and inference of GPT-2 small on a v4-8 TPU node. I wish to understand how close we can get to the theoretically optimal training time. How many communications can we overlap with computations?