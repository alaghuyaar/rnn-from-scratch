# RNN From Scratch (NumPy)

A minimal implementation of a vanilla RNN — forward propagation, 
BPTT (backpropagation through time), and gradient descent — built 
using only NumPy, no deep learning frameworks.

## What this demonstrates
- Word-level tokenization, vocab indexing, padding, and embeddings from scratch
- Forward pass through an RNN cell (tanh activation)
- Binary classification output layer (sigmoid + BCE loss)
- Manual backpropagation through time, including gradient accumulation across timesteps
- Full training loop (SGD, per-example updates) and inference

## Toy dataset
3 sentences, binary sentiment labels — small enough to hand-verify gradients.

## Known limitations
- No `<UNK>` token handling — predicting on out-of-vocab words will fail
- Single training example per gradient update (no batching)
- Not optimized for performance — this is a learning exercise, not a production RNN

## Usage
Run the notebook top to bottom. Training loss and prediction results are printed inline.