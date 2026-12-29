[TOC]

---

## I. Core idea

HoliTom’s “Holistic” approach involves compressing and covering the entire reasoning chain, rather than only dealing with a specific point in it.

1. **Temporal Merging**: Combining time-related redundancies before the LLM.
2. **Spatial Merging**: Continuously compresses spatial redundancy before the LLM.
3. **Inner-LLM Merging**: Combining low-attention tokens in the middle layer of the LLM.

![HoliTom framework](../assets/images/AIE/holitom-framework.png)

In the first two steps, all LLM layers are used to process shorter sequences. In the third step, the internal semantics of the LLM are utilized to further compress the data.

---

## II. Global Redundancy-Aware Temporal Merging

Assume that there are $N_v$ tokens per frame. When the feature similarity between two adjacent frames at position $k$ exceeds the threshold $\tau$, it is considered that this position is continuously redundant.

For segment $[t_s,t_e)$, tokens that meet the threshold for each pair of adjacent frames within the segment can only be merged from subsequent frames at the first occurrence of such tokens.

Number of tokens that can be cut:

$$
g(t_s,t_e)=
\left(\sum_{k=1}^{N_v}
\prod_{m=t_s}^{t_e-2}
\mathbb{I}(\operatorname{sim}(h_{m,k},h_{m+1,k})>\tau)
\right)(t_e-t_s-1)
$$

HoliTom does not use a fixed segment length. Instead, it maximizes the total number of mergeable tokens across all contiguous segments:

$$
\max_{K,\{t_i\}}\sum_{i=1}^{K}g(t_i,t_{i+1})
$$

This is a standard dynamic programming problem:

$$
dp[i]=\max_{1\leq j<i}\{dp[j]+g(j,i)\}
$$

Also note:

$$
prev[i]=\arg\max_{1\leq j<i}\{dp[j]+g(j,i)\}
$$

Finally, by following the path from $B+1$ along `prev`, we can obtain the global optimal segmentation.

??? example "Why is dynamic programming superior to the greedy approach?"

    Suppose in the first 6 frames:

    - $[1,4)$ can cut 30 tokens.
    - $[4,7)$ can cut 28 tokens.
    - Choosing $[1,7)$ directly would prune only 45 tokens.

    If we are greedy and try to obtain the longest segment, we will get 45; through dynamic programming and comparing the starting points of all the final segments, we can choose two segments, and thus obtain $30+28=58$.

---

## III. Spatial Merging

After the time period is merged, the tokens are divided into two categories. HoliTom uses different methods to handle them:

### 1. Temporally nonredundant tokens

Calculating attention within the visual tower:

$$
A=\operatorname{Softmax}\left(\frac{QK^T}{\sqrt d}\right)
$$

Average the attention values received for each token, and select the tokens with higher scores. These tokens correspond to regions that have changed or are significantly different. It is safer to keep them rather than re-clustering them.

### 2. Temporally redundant tokens

For redundant tokens that have been merged into the first frame of a segment, use DPC-KNN:

$$
\gamma_i=\rho_i\delta_i
$$

The token with a high value $\gamma_i$ is selected as the cluster center, while the remaining tokens are assigned to the nearest center and averaged together. The compressed result is reassembled in the original spatial order, with efforts made to preserve the positional relationships between the tokens.

---

## IV. Inner-LLM Merging

In the $K$ layer of the LLM, attention is applied to the visual tokens, with emphasis given to the last input token.

1. The $R\%$ with the lowest attention value will be used as the token to be merged.
2. For each token that needs to be merged, find the most similar token in the set of candidates.
3. Instead of discarding them directly, the features are averaged and then stored in the corresponding tokens.

If the pending merged collection corresponding to the token $v_r$ is set to $V_m$:

$$
v'_r=\operatorname{Mean}(v_r,V_m)
$$

Compared to pure pruning, low-attention tokens no longer occupy separate positions in the sequence. However, their information can still be incorporated into subsequent layers through merging with other tokens.

```python
scores = last_token_attention[visual_slice]
merge_idx = scores.argsort()[:num_merge]
keep_idx = scores.argsort()[num_merge:]

target = cosine_similarity(tokens[merge_idx], tokens[keep_idx]).argmax(-1)
tokens[keep_idx] = grouped_mean(tokens[keep_idx], tokens[merge_idx], target)
tokens = tokens[keep_idx]
```

---

## V. Characteristics and limitations

| Properties | Description |
| ---- | ---- |
| Global segmentation | Dynamic programming to maximize the temporal redundancy of the entire video |
| Three-stage compression | It covers both the front of the LLM and the interior parts of the LLM. |
| The main approach is integration. | Try to transfer the information related to tokens with low importance to the reserved tokens. |
| Location awareness | After merging, organize the tokens in the original order. |

The paper reports that the system achieves an average performance of 99.1% with only 6.9% of FLOPs being consumed. It also reduces the TTFT cost and improves the decoding throughput. The actual benefits for different hardware and models still need to be measured separately.

Limitations:

- The time synchronization is still determined based on the fixed spatial position. This results in unnatural movements during rapid translations, zooms, and camera movements.
- Global dynamic programming is more complex than threshold scanning.
- Inner-LLM Merging requires modifications to the intermediate layer’s token management and position management mechanisms.
- The attention of the last token may not necessarily fully represent all the semantics within the complex problem.

---

## VI. Resources

- [Paper: HoliTom](https://arxiv.org/abs/2505.21334)
- [Official Repository](https://github.com/cokeshao/HoliTom)
