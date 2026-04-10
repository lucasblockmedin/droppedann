# Intro

Dropped a neural net is a puzzle set up by Jane Street. I discovered this puzzle existed through their article on a solution for problem 1 that I saw on HackerNews, which is super interesting — you can find it [here](https://blog.janestreet.com/can-you-reverse-engineer-our-neural-network/). I was very impressed by the results and it made me think about neural nets in a way I had not really done before. The idea of encoding a function into a neural net seemed crazy to me at the time, but it makes so much more sense now.

I thought the idea was amazing and it would definitely help me develop a better intuition on neural nets, so I decided to take a crack at their [second problem](https://huggingface.co/spaces/jane-street/droppedaneuralnet)!

This new problem gives us the following:
- A zip containing input data (`X`), model predictions (`y_pred`) and ground truths (`y_true`)
- 97 `.pth` files — the pieces of our neural network

After training a model, they dropped it, breaking all the pieces, and now we have to put it back together. Alongside the zip file, we get the model's architecture: 48 residual blocks and one final layer, defined by the following Pytorch code.

```python
class Block(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.out = nn.Linear(hidden_dim, in_dim)

    def forward(self, x):
        residual = x
        x = self.inp(x)
        x = self.activation(x)
        x = self.out(x)
        return residual + x

class LastLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.layer = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.layer(x)
```

After reading the problem, I did not really have any intuitions on how to put it back together. So I just started looking around at the files, loading them with torch and inspecting the weights and the shapes.
This gave me the first intuition and helped me establish the structure of how I thought I could solve this. There were three distinct shapes: a final layer (48, 1) and then either inputs (96, 48) or outputs (48, 96) for each block.

So I broke down my problem in 3 phases:
- Identify the type of layer that each of them is: 1 final, 48 in, 48 outs
- Couple layers to form blocks
- Order blocks to rebuild the model

Pretty happy with having established a plan, I thought the approach seemed sound and got started with phase one.

# Phase 1 - Separating the layers in groups

To be fair this was the easiest part of the puzzle, just load the weights, get their shape and put them into one group or another. There is nothing that interesting to say here.

```python
shapes = []
block_inp_indices, block_inp_layers = [], []
block_outp_indices, block_outp_layers = [], []
pieces_dir = './pieces'

for i in range(97):
    p = torch.load(f'{pieces_dir}/piece_{i}.pth', map_location='cpu', weights_only=True)
    w, b = p['weight'], p['bias']
    shapes.append((i, tuple(w.shape), tuple(b.shape)))

    if w.shape[0] == 1 or w.shape[1] == 1:
        print(f'>>> piece_{i}: weight {w.shape}, bias {b.shape}  <-- output dim 1')
        last_layer = p

    elif w.shape[0] == 48:
        block_outp_indices.append(i)
        block_outp_layers.append(p)
    else:
        block_inp_indices.append(i)
        block_inp_layers.append(p)

print('block_inp_indices', block_inp_indices)
print('block_outp_indices', block_outp_indices)
# block_inp_layers / block_outp_layers hold the same order as the index lists
```

# Phase 2 - Pairing the layers to form blocks

Here, my first intuition was that because of back propagation there would probably be a relation between the weights of an input and output layer within the same block during training, gradients flow through both layers together, so their weights should end up correlated. So I proceeded to plot the correlation between the weights.

```python
import numpy as np
import matplotlib.pyplot as plt

n = 48
# 48×48 correlation: inp_k vs out_m (using out.T to match shape (96, 48))
C = np.zeros((n, n))
for k in range(n):
    for m in range(n):
        inp_w = block_inp_layers[k]['weight']   # (96, 48)
        out_w = block_outp_layers[m]['weight']   # (48, 96)
        c = np.corrcoef(inp_w.flatten().numpy(), out_w.T.flatten().numpy())[0, 1]
        C[k, m] = c if not np.isnan(c) else 0

plt.figure(figsize=(10, 8))
plt.imshow(C, aspect='auto', cmap='RdBu_r', vmin=-0.5, vmax=0.5)
plt.colorbar(label='correlation')
plt.xlabel('out index')
plt.ylabel('inp index')
plt.title('inp vs out.T weight correlation')
plt.tight_layout()
plt.show()
```

And this gave a very clear image that paired every layer to a single other layer, forming our blocks.

![48×48 matrix of Pearson correlations between each block inp weight (flattened) and each block out weight transposed (flattened), matching the plot above.](images/inp_out_correlation_matrix.png)


```python
n = 48
best_out_for_inp = np.argmax(np.abs(C), axis=1)

in_dim, hidden_dim = 48, 96
block_list = []
for k in range(n):
    m = int(best_out_for_inp[k])
    block = Block(in_dim, hidden_dim)
    block.inp.load_state_dict(block_inp_layers[k])
    block.out.load_state_dict(block_outp_layers[m])
    block_list.append(block)
```

At this point, the correlation between layers seemed like such a clear indicator that I was convinced I had found my blocks, so I moved on to the last phase ordering my blocks.



# Phase 3 - Ordering the blocks

My first intuition for this part was to use the fact that the blocks of our network are residual blocks, the output of the block is x + f(x) where f is the linear(activation(linear(x))). Therefore, I would expect each block to slowly nudge our representations towards the one that when the last layer is applied would match the model's predictions.
So I decided on the following plan, at each step I would test all the blocks still available, apply the last layer to all outputs and select the one that gave the lowest MSE against `y_pred` over all the dataset. This way I would slowly add the blocks that better fit at that place in the model, effectively building it again.

So my first attempt was naively that, just reorder them one by one, using the last layer to get predictions from the representation and seeing if we were getting closer.

```python
last_lin = LastLayer(in_dim, 1)
last_lin.layer.load_state_dict(last_layer)
last_lin.eval()

def last_layer_score(h):
    with torch.no_grad():
        preds = last_lin(h).squeeze()
    return ((preds - y_pred) ** 2).mean().item()

remaining_ll = list(range(len(block_list)))
order_last_layer = []
current_X_ll = X.clone()

baseline_ll = last_layer_score(current_X_ll)
print(f"Baseline MSE (raw input, last layer): {baseline_ll:.6f}")

for step in range(len(block_list)):
    best_score = float("inf")
    best_idx = None

    for idx in remaining_ll:
        with torch.no_grad():
            h = block_list[idx](current_X_ll)
        score = last_layer_score(h)

        if score < best_score:
            best_score = score
            best_idx = idx

    order_last_layer.append(best_idx)
    remaining_ll.remove(best_idx)

    with torch.no_grad():
        current_X_ll = block_list[best_idx](current_X_ll)

    print(f"Step {step}: block {best_idx}, last-layer MSE={best_score:.6f}")

print(f"\nFinal order (last layer): {order_last_layer}")
```

Results start high, go down for a bit and go back up again. At this point I thought the greedy approach was probably the problem, the last layer was trained on the final block's output, so applying it to intermediate representations does not really guarantee that picking the locally best block at each step leads to the globally correct order.

Therefore, I decided to explore an alternative approach. My idea was to instead of the last layer use a linear probe. That way I could continue on the same idea: as I put my blocks in the correct order I would have better and better representations for my probe to use to try and predict.

```python
from sklearn.linear_model import RidgeCV

def probe_score(X, y):
    probe = RidgeCV(alphas=[1e-3, 1e-1, 1, 10, 100])
    probe.fit(X.numpy(), y.numpy())
    preds = probe.predict(X.numpy())
    return ((preds - y.numpy()) ** 2).mean()

# Greedy ordering
remaining = list(range(len(block_list)))
order = []
current_X = X.clone()

baseline = probe_score(current_X, y_pred)
print(f"Baseline MSE (raw input): {baseline:.6f}")

for step in range(len(block_list)):
    best_score = float("inf")
    best_idx = None

    for idx in remaining:
        with torch.no_grad():
            X_candidate = block_list[idx](current_X)
        score = probe_score(X_candidate, y_pred)

        if score < best_score:
            best_score = score
            best_idx = idx

    order.append(best_idx)
    remaining.remove(best_idx)

    with torch.no_grad():
        current_X = block_list[best_idx](current_X)

    print(f"Step {step}: block {best_idx}, probe MSE={best_score:.6f}")

print(f"\nFinal order: {order}")
```

This version looked much better in the beginning, but similarly to the other one at a certain point it started diverging, ending up around the same MSE as it started. So neither of the two greedy ideas worked. My guess was that picking the best block at each step was just wrong. The effect of the residuals is not that straightforward, and a locally optimal choice can push the representation in a direction that makes later blocks worse.

However, at this step I also started doubting everything I had done prior. What if the blocks were not correctly built and whatever I did could never get the blocks in order because it was just not the right blocks? The correlation results seemed obvious, but what if I missed something? Or what if my intuition with the residuals was just wrong?

In a bit of an exploratory approach, to try and convince myself that the blocks were fine I decided to see if I could explore a fixed number of random assemblies of blocks and see how much the MSE would change.

```python
# I made the mistake of not setting a seed, so it might not reproduce exactly what I had :(

import random

best_mse = float("inf")
best_order = None

for trial in range(10000):
    perm = list(range(len(block_list)))
    random.shuffle(perm)

    with torch.no_grad():
        h = X.clone()
        for idx in perm:
            h = block_list[idx](h)
        preds = final_layer(h).squeeze()

    mse = ((preds - y_pred) ** 2).mean().item()

    if mse < best_mse:
        best_mse = mse
        best_order = perm.copy()
        print(f"Trial {trial}: MSE={mse:.6f}")

print(f"\nBest MSE: {best_mse:.6f}")
print(f"Best order: {best_order}")
```

My original random order was sitting around 0.77. And one of the random orderings in this function gave 0.55. With 48! possible permutations, going from 0.77 to 0.55 in just 10k random trials seemed like too big of a difference for it to be random noise from incorrectly paired layers. This gave me confidence that my blocks had to be correctly built, and I was just not finding the way to order them.

At this point I hesitated between two approaches: one that seemed more principled stay on my idea of using a probe but do it with a beam search or one that seemed more brute force but was simpler to set up. The latter was to take the best ordering that we got from the random search and then apply first-choice hill climbing, swapping pairs of blocks and keeping any swap that improves the MSE. I went with hill climbing mostly because the random search already gave me a reasonable starting point, and the approach was much simpler to implement. This could only work by assuming that there was a sense of structure in the search space, which makes sense here because each residual block only makes a small perturbation to the representation so swapping two blocks produces a relatively small change in MSE rather than a catastrophic one. The only risk was getting stuck in a local minimum.

```python
def evaluate_order(order_indices, X_data, y_target):
    """Passes data through the blocks in the given order and returns MSE."""
    with torch.no_grad():
        h = X_data.clone()
        for idx in order_indices:
            h = block_list[idx](h)
        preds = final_layer(h).squeeze()
        mse = ((preds - y_target) ** 2).mean().item()
    return mse

current_order = best_order

best_mse = evaluate_order(current_order, X, y_pred)
print(f"Starting MSE: {best_mse:.6f}")

iteration = 0
improved = True

# 2. Hill Climbing Loop
while improved:
    improved = False
    iteration += 1
    print(f"--- Iteration {iteration} ---")
    
    # Generate all possible pairs of indices to swap: (0, 1), (0, 2)...
    N = len(current_order)
    swap_candidates = [(i, j) for i in range(N) for j in range(i + 1, N)]
    
    # Shuffle the candidates so we don't always search left-to-right
    random.shuffle(swap_candidates)
    
    for i, j in swap_candidates:
        # Create a test sequence with the swapped blocks
        test_order = current_order.copy()
        test_order[i], test_order[j] = test_order[j], test_order[i]
        
        # Evaluate the new sequence against the EXACT target (y_pred)
        test_mse = evaluate_order(test_order, X, y_pred)
        
        if test_mse < best_mse:
            # We found a better sequence! Accept the swap.
            current_order = test_order
            best_mse = test_mse
            improved = True
            
            print(f"Swapped pos {i} and {j} -> New Best MSE: {best_mse:.8f}")
            
            # First-Choice Hill Climbing: break out of the inner loop 
            # and restart the search from this new, better baseline.
            break 

print("\nHill climbing converged!")
print(f"Final Best MSE: {best_mse:.8f}")
print(f"Final Order: {current_order}")
```

And this approach converged to 0! Therefore solving the puzzle. I just had to convert the block indices back to the original piece file indices to get the ordering the Hugging Face space expected and submit my results :)

While I was writing this, I also realised that i had not set a seed for my random search and first best order, so I ran the notebook again, only to find out that many times I just get stuck in local optimas. And in some very lucky way, I hit a config on the first try of setting it up that worked (my following attemts all converged at very low MSE which makes me thing that it might be a matter of only a few blocks). But that will teach me to set seeds when i do something. But some ideas that I might explore to make sure we always converge are: sampling from a variety of starts and running multiple climbs, occasionaly accept swaps that are worse with a decreasing probability to try and escape local optimas.

(Just in case, here is the sha256 of my answer 093be1cf2d24094db903cbc3e8d33d306ebca49c6accaa264e44b0b675e7d9c4). and you can find the code solutions in my github, in particular notebook 4 can be executed to get the solution (sometimes).