[TOC]

---

## I. Core idea/thought

The goal of FastVID is to compress the video tokens before the LLM, while still preserving two key elements:

1. **Temporal Context**: The order of frames and the progression of the scene must remain undisturbed.
2. **Visual Context**: It’s important to retain both the overall structure of the content and the most prominent details.

It consists of two modules:

- **DySeg**: Dynamically divides continuous time segments based on video complexity.
- **STPrune**: Density spatio-temporal pruning is performed within each segment.

STPrune is further divided into:

- **DTM**: Density-based Token Merging, maintaining a global visual context.
- **ATS**: Attention-based Token Selection – retains significant details.

---

## II. Dynamic Temporal Segmentation

Fixed-length segmentation may result in two scenarios being combined into the same segment. While direct clustering can identify similar frames, it may also disrupt the chronological order of events. DySeg only identifies boundaries between adjacent frames.

![FastVID Dynamic Time Segmentation](../assets/images/AIE/fastvid-dyseg.png)

Let $f_i$ be the global feature of the $i$th frame. The transfer similarity between adjacent frames is:

$$
t_i=\cos(f_i,f_{i+1}),\qquad i=1,2,\ldots,F-1
$$

DySeg uses two sets of boundaries:

$$
S_1=\operatorname{argmin}_{c-1}\{t_i\}
$$

$$
S_2=\{i\mid t_i<\tau\}
$$

$$
\boxed{S=S_1\cup S_2}
$$

- $S_1$ ensures that at least $c$ segments will be generated.
- $S_2$ detected significant scene changes whose similarity is below the threshold.
- For simple videos, the boundary is usually determined by $S_1$. For more complex videos, $S_2$ automatically generates more segments.

??? example "Determining the boundaries of segments dynamically"

    Assume the similarity between 6 frames is:

    $$
    T=[0.94,\ 0.91,\ 0.42,\ 0.89,\ 0.35]
    $$

    Minimum number of segments: $c=2$, threshold: $\tau=0.5$:

    - $S_1=\{5\}$, because $0.35$ is the smallest.
    - $S_2=\{3,5\}$, because $0.42$ and $0.35$ are less than the threshold.
    - With $S=\{3,5\}$, the video is split into $[1,2,3]$, $[4,5]$, and $[6]$.

---

## III. Density-based Token Merging

For a segment containing $P$ frames, with $N$ tokens per frame, if the total retention rate is $r$, then STPrune will retain $rPN$ tokens:

$$
\underbrace{drPN}_{DTM}+\underbrace{(1-d)rPN}_{ATS}=rPN
$$

DTM samples an anchor frame every $p$ frames, and then identifies the density peak tokens from the anchor frame.

For token $v_i$, the local density is:

$$
\rho_i=\exp\left(-\frac{1}{k}\sum_{v_j\in\operatorname{kNN}(v_i)}d(v_i,v_j)^2\right)
$$

The nearest distance to a higher density of tokens is:

$$
\delta_i=
\begin{cases}
\min_{j:\rho_j>\rho_i}d(v_i,v_j), & \exists j:\rho_j>\rho_i\\
\max_jd(v_i,v_j), & \text{otherwise}
\end{cases}
$$

Ultimately, use $\rho_i\delta_i$ to select the anchor:

- $\rho_i$ High: There are many similar tokens nearby, indicating they are representative.
- $\delta_i$ is high in density: it is located far from other high-density areas, which helps in distinguishing it from other areas.

The remaining tokens are assigned to the nearest anchor based on cosine similarity. For anchor $a$ and its member $b_1,\ldots,b_n$:

$$
a^*=\beta a+\frac{1-\beta}{n}\sum_{i=1}^{n}b_i
$$

![FastVID DTM](../assets/images/AIE/fastvid-dtm.png)

DTM updates the anchor at the original location, rather than reassembling the cluster centers. This makes it easier to retain the spatio-temporal relationships that are useful for RoPE.

---

## IV. Attention-based Token Selection

DTM is good at preserving the overall context, but small, but significant regions may not be considered as density peaks. ATS uses the CLS Attention of the visual encoder to selectively identify the most significant $(1-d)rN$ tokens per frame.

For SigLIP that does not default to outputting CLS data, FastVID re-attaches the pre-trained SigLIP Head to capture CLS Attention. Then, the Attention Map undergoes the same pooling process as visual tokens.

The core process is as follows:

```text
Adjacent frames global features
    ↓ DySeg
Highly redundant segments arranged in chronological order
    ├─ DTM: Density peak anchor + similar tokens merged
    └─ ATS: CLS Attention Top-K
             ↓
       Formed in the original order to create a compressed sequence.
             ↓
            LLM
```

---

## V. Characteristics and limitations

| Properties | Description |
| ---- | ---- |
| Retention time sequence | Only pruning occurs within continuous segments; no arbitrary clustering is performed across different time periods. |
| Density peak sampling | At the same time, consider representativeness and discrimination ability. |
| The whole and the details complement each other. | DTM saves the context, while ATS saves the prominent areas. |
| Before-LLM | Easy to integrate with FlashAttention, KV Cache, and multi-round conversations |

The paper reports the following results when using LLaVA-OneVision-7B: 90.3% of video tokens were removed, the FLOPs were reduced to 8.3, and Prefill acceleration reached 7.1 times higher. At the same time, the average accuracy remained at 98.0%. These results are only applicable to the model and evaluation settings used in this paper.

Limitations:

- Based on the global features of adjacent frames, local instantaneous events may not be sufficient to trigger segmentation.
- DTM requires KNN, a distance matrix, and allocation operations. The end-to-end efficiency of the process determines its overall effectiveness.
- ATS relies on the attention mechanism of the visual encoder; for SigLIP, an additional head is required for integration.
- There is no issue related to compression and not being able to read the data. The same visual representation can be reused, but it’s not possible to adjust the budget for specific issues.

---

## VI. Resources

- [Paper: FastVID](https://arxiv.org/abs/2503.11187)
- [Official Repository](https://github.com/LunarShen/FastVID)
