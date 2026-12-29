[TOC]

---

## I. Core issue

In many cases, the merging method only compares the fixed spatial positions of adjacent frames. However, after an object moves, tokens with the same semantics may appear in different positions. Spatial redundancy and temporal redundancy are not independent of each other.

FlashVID uses two complementary modules:

- **ADTS**: First, retain important and diverse representative tokens.
- **TSTM**: Organize the remaining tokens into a cross-frame redundant tree, and then aggregate them.

![FlashVID framework](../assets/images/AIE/flashvid-framework.png)

It is a training-free, before-LLM compression method: the original LLM requires no modification after compression.

---

## II. Attention and Diversity-based Token Selection

Selecting tokens by attention alone tends to concentrate them in a few salient regions. Pursuing feature diversity alone can retain unimportant background. ADTS combines both criteria.

### 1. Intra-frame diversity

Compute the pairwise cosine distances between tokens in frame $f$:

$$
D^{(f)}=1-\cos(E_v^{(f)},E_v^{(f)})
$$

The Max-Min Diversity Problem seeks to maximize the minimum pairwise distance among the selected tokens, so that the budget is not spent on similar regions.

### 2. CLS Attention: Calibration

If the visual encoder has no explicit CLS token, first compute:

$$
A=\operatorname{Softmax}\left(\frac{QK^T}{\sqrt d}\right)
$$

Then average the attention each token receives from other tokens in the same frame to obtain a CLS-equivalent score. This score highlights important regions within each frame.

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

If the similarity exceeds the threshold $T_\tau$, connect the two tokens with a parent-child edge. Repeating this process for the frames groups semantically similar tokens, even when they occupy different spatial positions, into a tree representing spatiotemporal redundancy.

![FlashVID TSTM](../assets/images/AIE/flashvid-tstm.png)

Each tree is ultimately aggregated into a single “token”.

$$
c^{(i)}=\operatorname{Agg}(\mathcal{T}^{(i)})
$$

The final compression result consists of two parts:

$$
\hat{X}=\underbrace{\mathcal{C}}_{\text{Tree aggregation results}}
\cup
\underbrace{\left(\bigcup_{f=1}^{F}\mathcal{I}^{(f)}\right)}_{\text{Tokens kept unchanged by ADTS}}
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

??? example "How do redundant trees form when an object moves?"

    A car appears at the left, center, and right of three consecutive frames. Comparing only fixed spatial positions would treat these appearances as different tokens.

    TSTM compares the current token with **all** the candidate tokens of the previous frame.

    ```text
    frame 1: car@left
                  ↑
    frame 2: car@center
                  ↑
    frame 3: car@right
    ```

    Although the three tokens have different coordinates, their semantic similarity is high enough to link them into the same tree. They are eventually merged into one spatiotemporal representation.

---

## V. Characteristics and limitations

| Property | Description |
| ---- | ---- |
| Joint spatiotemporal modeling | Similar tokens do not need to occupy the same spatial coordinates. |
| Complementary selection and merging | ADTS protects important information, while TSTM compresses the remaining redundancy. |
| Event awareness | Considers both salience within each frame and the context of the entire video. |
| Before-LLM | Makes minimal changes to the LLM’s core components, and every layer benefits from the reduced sequence length. |

According to the paper, at a 10% visual-token retention rate, LLaVA-OneVision retains 99.1% of its original average performance. At the same computational budget, Qwen2.5-VL can process more frames. These results depend on the model, frame count, and evaluation settings used in the paper.

Limitations:

- Comparing adjacent frames requires a pairwise similarity computation that scales as $O(N_v^2)$.
- If the threshold is too low, semantically different tokens can enter the same tree. If it is too high, too little compression occurs.
- Tree aggregation can blur when an event occurs, so retained tokens must compensate for the lost temporal detail.
- The method is question-independent, which makes compressed visual representations reusable. However, it does not adapt token selection dynamically to a particular question.

---

## VI. Resources

- [Paper: FlashVID](https://arxiv.org/abs/2602.08024)
- [OpenReview](https://openreview.net/forum?id=H6rDX4w6Al)
- [Official Repository](https://github.com/Fanziyang-v/FlashVID)
