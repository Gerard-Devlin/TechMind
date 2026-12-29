[TOC]

---

## I. Core idea/thought

PruneVid believes that there are two different types of redundancy in videos:

- The background and other **static areas** appear repeatedly over time.
- Similar patches within the same frame create **spatial redundancy**.

Therefore, it first performs spatio-temporal merging outside of the LLM, then enters the LLM. It uses the attention mechanism from the problem-to-vision tokens for further selection, and also synchronously compresses the KV Cache.

![PruneVid framework](../assets/images/AIE/prunevid-framework.png)

---

## II. Spatial-Temporal Token Merging

### 1. Video segmentation

Average pooling for all tokens in the $t$ frame, resulting in the frame features:

$$
f^{(t)}=\frac{1}{N_v}\sum_{i=1}^{N_v}X_v^{(t)}(i)
$$

Using DPC-KNN, the video is divided into several consecutive segments based on frame features. The scenes within each segment are similar, while there are clear differences in content between different segments.

### 2. Static and Dynamic Tokens

Within the same segment, calculate the cosine similarity between tokens located at the fixed spatial position $i$:

$$
s_i^{(t,t')}=\frac{X_v^{(t)}(i)^TX_v^{(t')}(i)}
{\|X_v^{(t)}(i)\|\|X_v^{(t')}(i)\|}
$$

Calculate the average similarity again:

$$
\bar{s}_i=\frac{2}{|\mathcal{T}_b|(|\mathcal{T}_b|-1)}
\sum_{t<t'}s_i^{(t,t')}
$$

If it is $\bar{s}_i\geq\tau$, the position is considered a static token; otherwise, it is considered a dynamic token.

### 3. Time merging and space merging

The static token is averaged over time in the segment:

$$
\tilde{X}_v^{(b)}(i)=\frac{1}{|\mathcal{T}_b|}
\sum_{t\in\mathcal{T}_b}X_v^{(t)}(i)
$$

Dynamic tokens do not undergo time averaging to avoid erasing changes in the data. Subsequently, DPC-KNN is used for spatial clustering of both static and dynamic tokens, and the average value within each cluster is used to represent the entire cluster.

??? example "Why should static and dynamic areas be separated?"

    Assume that the desktop remains completely stationary during the 8 frames, but the person’s hand moves from the left side to the right side.

    - The desktop token allows for the combination of 8 repetitions into just 1 occurrence.
    - If the hand token is averaged across frames directly, the movement trajectory will become a blurred feature.
    - PruneVid only applies time averaging to static positions, while dynamic positions still retain frame-by-frame changes.

---

## III. LLM-Guided Token Selection

The spatial-temporal merger can only identify visual redundancy, but cannot determine what specific features are required for the current problem. PruneVid reads the question into the attention sub-matrix of visual tokens at the $M$ layer of the LLM:

$$
A_{qv}^{(M)}\in\mathbb{R}^{N_q\times N'_v}
$$

For each visual token, take the maximum value of attention across all question tokens:

$$
a_v(j)=\max_{1\leq i\leq N_q}A_{qv}^{(M)}(i,j)
$$

Then keep the one with the highest score: $\alpha\%$

$$
\mathcal{S}=\operatorname{TopK}(a_v,\lceil\alpha N'_v\rceil)
$$

Using the maximum value rather than the average value is because a certain keyword in the problem may be strongly associated with only a few visual regions. After averaging, this local but critical correlation can be diluted.

---

## IV. Compress the KV Cache

If only the hidden status is deleted, but the keys and values of all visual tokens in the previous $M$ layer are retained, the decoding process will still consume additional memory. PruneVid uses the same index $\mathcal{S}$ to crop the cache:

$$
\tilde{K}_v^{(l)}=K_v^{(l)}[\mathcal{S},:],\qquad
\tilde{V}_v^{(l)}=V_v^{(l)}[\mathcal{S},:]
$$

The core process can be written as:

```text
video tokens
    ↓ DPC-KNN Time Segmentation
Decouple static/dynamic tokens
    ↓ Time merging + Spatial clustering
merged visual tokens
    ↓ Run the LLM at level M before proceeding
question-to-visual attention
    ↓ Top-K selection
selected tokens + compressed KV cache
    ↓ Run the remaining L-M layers
answer
```

---

## V. Characteristics and limitations

| Properties | Description |
| ---- | ---- |
| Two-stage compression | First, handle visual redundancy, and then retain information related to the problem. |
| Decouple static and dynamic components | Avoid using the action token as a duplicate background merge. |
| KV Cache Synchronization Culling | Both Prefill and Decode can benefit from this approach. |
| Training-free | There is no need to retrain the main model. |

Limitations:

- DPC-KNN and two-level clustering introduce additional latency.
- Fixed-position cameras are not very effective at handling situations where there is significant movement, zooming in or out, or changes in the camera’s position.
- The compression result depends on certain factors; new issues may require re-execution of the LLM-based selection process.
- When the selection layer $M$ is too shallow, the semantic information is insufficient; when it is too deep, a lot of computational resources are spent upfront.

---

## VI. Resources

- [Paper: PruneVid](https://arxiv.org/abs/2412.16117)
- [Official Repository](https://github.com/Visual-AI/PruneVid)
