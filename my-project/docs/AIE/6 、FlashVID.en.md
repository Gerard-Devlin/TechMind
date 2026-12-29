[TOC]

---

## I. Core issue

In many cases, the merging method only compares the fixed spatial positions of adjacent frames. However, after an object moves, tokens with the same semantics may appear in different positions. Spatial redundancy and temporal redundancy are not independent of each other.

FlashVID uses two complementary modules:

- **ADTS**: First, retain important and diverse representative tokens.
- **TSTM**: Organize the remaining tokens into a cross-frame redundant tree, and then aggregate them.

![FlashVID framework](../assets/images/AIE/flashvid-framework.png)

It is a type of Training-free Before-LLM Compression: After the compression is completed, the original LLM does not need to be modified.

---

## II. Attention and Diversity-based Token Selection

If we only focus on selecting tokens, it’s easy to concentrate on a few prominent areas. On the other hand, if we strive for diversity in features, we might end up retaining unimportant background information. ADTS combines both approaches.

### 1. Intra-frame diversity

Calculating the cosine distance between pairs of tokens for the $f$ frame:

$$
D^{(f)}=1-\cos(E_v^{(f)},E_v^{(f)})
$$

The goal of the Max-Min Diversity Problem is to minimize the minimum distance between the selected tokens, thereby avoiding wasting resources on similar regions.

### 2. CLS Attention: Calibration

If the visual encoder does not have an explicit CLS token, then the following steps will be performed first:

$$
A=\operatorname{Softmax}\left(\frac{QK^T}{\sqrt d}\right)
$$

Then, the attention received from other tokens in the same frame is averaged to obtain a CLS-equivalent score. This score is used to highlight the important areas within a single frame.

### 3. Event correlation calibration

First, perform global average pooling on each frame:

$$
f_v=\operatorname{GAP}(E_v)\in\mathbb{R}^{F\times d}
$$

Then calculate the average correlation between each token and the entire video event:

$$
\bar{S}_e=\frac{1}{F}\sum_{i=1}^{F}(E_vf_v^T)[:,:,i]
$$

The final selection set is:

$$
\mathcal{I}=\operatorname{MMDP}(D,A_{\text{CLS}},\bar{S}_e)
$$

Therefore, a token is retained, perhaps because it is sufficiently distinctive, relevant to the entire event, or can complement the visual elements that are missing from the selected set.

---

## III. Tree-based Spatiotemporal Token Merging

The tokens selected by ADTS are retained directly. For the remaining tokens, TSTM establishes connections between adjacent frames.

The video feature is denoted as $E_v\in\mathbb{R}^{F\times N_v\times d}$. The fully connected cosine similarity matrix between adjacent frames is:

$$
S^{(f)}=\cos(E_v^{(f)},E_v^{(f+1)})
\in\mathbb{R}^{N_v\times N_v}
$$

For each token in the $f$th frame, find the most similar token from the previous frame:

$$
p^*=\arg\max_{p\in\mathcal{R}^{(f-1)}}\operatorname{sim}(r_i^{(f)},p)
$$

If the similarity exceeds the threshold $T_\tau$, a parent-child relationship will be established between the two. After continuous execution, tokens that are semantically similar but may have different spatial positions will form a tree of temporal and spatial redundancy.

![FlashVID TSTM](../assets/images/AIE/flashvid-tstm.png)

Each tree is ultimately aggregated into a single “token”.

$$
c^{(i)}=\operatorname{Agg}(\mathcal{T}^{(i)})
$$

The final compression result consists of two parts:

$$
\hat{X}=\underbrace{\mathcal{C}}_{\text{Tree aggregation results}}
\cup
\underbrace{\left(\bigcup_{f=1}^{F}\mathcal{I}^{(f)}\right)}_{\text{ADTS Keep it as it is}}
$$

---

## IV. Core implementation

```python
# Stage 1: ADTS
for frame in frames:
    distance = pairwise_cosine_distance(frame.tokens)
    attention = received_attention(frame)
    relevance = event_relevance(frame, frames)
    important[frame] = calibrated_max_min_select(
        distance, attention, relevance, budget
    )
    remaining[frame] = frame.tokens - important[frame]

# Stage 2: TSTM
forest = make_singleton_trees(remaining)
for f in range(1, num_frames):
    similarity = cosine_matrix(remaining[f], remaining[f - 1])
    parent = similarity.argmax(dim=-1)
    for token, p in zip(remaining[f], parent):
        if similarity[token, p] >= threshold:
            forest.connect(token, remaining[f - 1][p])

merged = [tree.mean() for tree in forest]
compressed = concat_in_order(important, merged)
```

??? example "How do redundant trees form in moving objects?"

    The spatial positions of the three vehicles in three frames are respectively left, middle, and right. If the positions are fixed, the three vehicles will be considered as different tokens.

    TSTM compares the current token with **all** the candidate tokens of the previous frame.

    ```text
    frame 1: car@left
                  ↑
    frame 2: car@center
                  ↑
    frame 3: car@right
    ```

    Although the three tokens have different coordinates, their semantic similarity is high enough, so they will be grouped into the same “tree” structure. Eventually, they will be combined into a single spatio-temporal representation.

---

## V. Characteristics and limitations

| Properties | Description |
| ---- | ---- |
| Joint modeling of space and time | No requirement for similar tokens to be located in the same spatial coordinates. |
| Choose and merge complementary options | ADTS protects important information, while TSTM compresses the remaining redundant data. |
| Event-awareness | Consider the context of the entire video as well as salience within each frame |
| Before-LLM | It causes minimal interference to the LLM’s core components, and all layers can benefit from it. |

According to the paper, under a 10% visual token retention rate, LLaVA-OneVision maintains 99.1% of its original average performance. At the same computational budget, Qwen2.5-VL can handle more frames. This number depends on the model used in the paper, the number of frames, and the evaluation settings.

Limitations:

- The comparison between adjacent frames requires a similarity calculation at the $N_v^2$ level.
- If the threshold is too low, tokens with different semantics will be combined into the same tree. If the threshold is too high, the compression will be insufficient.
- Tree aggregation will weaken the precision of the timing of events; compensation must be provided through the retention tokens.
- The method does not rely on specific problems; it is suitable for reuse of visual representations. However, it does not dynamically change the selection results based on specific issues.

---

## VI. Resources

- [Paper: FlashVID](https://arxiv.org/abs/2602.08024)
- [OpenReview](https://openreview.net/forum?id=H6rDX4w6Al)
- [Official Repository](https://github.com/Fanziyang-v/FlashVID)
