[TOC]

---

## I. How VLLM Processes a Video

A video LLM (VLLM) typically has three components:

```mermaid
flowchart LR
    V[Video frame] --> E[Vision Encoder]
    E --> P[Projector]
    P --> T[Visual Tokens]
    Q[Question] --> X[Tokenizer]
    X --> L[Text Tokens]
    T --> M[LLM]
    L --> M
    M --> A[Answer]
```

1. **Visual encoding** splits each frame into patches and encodes them as visual tokens.
2. **Modality alignment** uses a projector to map visual features into the LLM’s embedding space.
3. During **prefill**, the LLM processes the visual and question tokens together and builds the KV cache.
4. During **decoding**, the model uses the KV cache to generate the answer one token at a time.

If the video contains $F$ frames, and each frame generates $N_v$ tokens, then the total number of original visual tokens is:

$$
n_v=F\times N_v
$$

Longer videos and higher resolutions produce more visual tokens, so $n_v$ grows accordingly. The full input to the LLM also includes the system prompt and the question:

$$
n=n_{sys}+n_v+n_q
$$

Visual tokens typically account for the majority of the data, so the main bottleneck in VLLM isn’t the generation of answers, but rather the **prefilling of long visual sequences**.

---

## II. Why is it necessary to compress visual tokens?

If the LLM has $L$ layers, the hidden dimension is $d$, and the intermediate dimension of the FFN is $m$. When processing sequences of length $n$, the computational cost can be approximated as:

$$
\boxed{\text{FLOPs}=L(4nd^2+2n^2d+2ndm)}
$$

The individual terms come from:

- $4nd^2$ comes from the linear projection in attention.
- $2n^2d$ is calculated based on the attention matrix. It increases with the square of the sequence length.
- $2ndm$ comes from the FFN.

Reducing the number of visual tokens has three benefits:

| Benefits | Reasons |
| ---- | ---- |
| Faster prefill. | Each layer processes fewer tokens. |
| Lower memory use | The KV cache stores fewer visual keys and values. |
| More frames can be read. | With the same token budget, it’s possible to cover longer videos. |

Videos contain substantial redundancy: the same background appears across frames, adjacent patches may represent the same object, and large regions may be irrelevant to the question. Effective compression keeps useful information while spending fewer tokens on each frame:

> Spend fewer tokens while preserving temporal order, key details, and the information the question requires.

---

## III. Where does the compression take place?

| Approach | Where compression happens | Advantages | Disadvantages |
| ---- | -------- | ---- | ---- |
| Before-LLM | Before the tokens enter the LLM | Every LLM layer benefits from the speedup, and the method integrates easily with KV caches and FlashAttention. | Compression must be decided without the LLM’s deeper semantic understanding. |
| Inner-LLM | At intermediate LLM layers | Visual tokens can be compressed using attention influenced by the question. | The early layers still process the entire sequence. |
| Hybrid | Before the LLM and at intermediate layers | Reduces early computation while keeping compression relevant to the question | Implementation and cache management are more complex. |

??? example "Handling 6,272 visual tokens with three approaches"

    Assuming a 32-frame video, with each frame generating 196 tokens, the total number of tokens would be:

    $$
    32\times196=6272
    $$

    - Before-LLM retains 20% of the visual tokens, so every layer processes only about 1,254 visual tokens.
    - The Inner-LLM retains 20% of the tokens after the 3rd layer. The first 3 layers still need to process all 6,272 tokens.
    - The hybrid approach can retain 40% of the tokens before the LLM, then compress them to 20% at an intermediate layer.

    Thus, the same final retention rate does not imply the same actual computation.

---

## IV. Selection, pruning, and merging

### 1. Token Selection

Calculate an importance score for each token, and only retain the Top-K:

$$
\mathcal{S}=\operatorname{TopK}(s_1,s_2,\ldots,s_n)
$$

The score can be derived from CLS Attention, Problem-to-Visual Attention, Event Correlation, or Feature Density.

The advantage of this method is its speed. However, the downside is that the information stored in the tokens will be completely lost upon deletion.

### 2. Token Merging

First, assign each token to a semantically similar target token, then aggregate the tokens assigned to each target:

$$
v'_j=\operatorname{Agg}\{v_i\mid a(i)=j\}
$$

Merging preserves some of the information in the removed tokens, but it requires computing similarities and deciding which tokens belong to each target. If clustering is slow, its preprocessing cost can outweigh the time saved by compression.

### 3. Time and space redundancy

- **Spatial redundancy**: Patches that are adjacent to each other or semantically similar within the same frame.
- **Time redundancy**: Backgrounds and objects that appear repeatedly in consecutive frames.
- **Spacetime Coupling Redundancy**: The spatial position of an object changes after it moves, but its semantics remains the same.

Comparing adjacent frames based on fixed spatial coordinates only cannot handle objects that move; performing global clustering alone may also disrupt the original temporal sequence.

---

## V. Common Evaluation Metrics

| Metric | Meaning |
| ---- | ---- |
| Retention ratio | Fraction of visual tokens retained after compression |
| FLOPs | Theoretical floating-point operation count |
| TTFT | Time from the start of a request until the first token is generated |
| Prefill latency | Time spent processing the input and building the KV cache |
| Decode throughput | Number of tokens generated per second |
| Peak memory | Maximum memory used during inference |

A higher compression rate is not necessarily better. Evaluate a compression method on several factors:

1. Is compression itself fast enough?
2. Is the temporal order preserved?
3. Are small objects and brief events preserved?
4. Can the compressed visual tokens be reused across multiple dialogue turns?

---

## VI. Common Evaluation Datasets

| Dataset | Scale | Main content | Points to watch |
| ------ | ---- | -------- | ------ |
| [MVBench](https://arxiv.org/abs/2311.17005) | 20 types of video tasks | Action sequences, motion direction, object interactions, and state changes | Check whether fine-grained temporal information is lost. |
| [Video-MME](https://arxiv.org/abs/2405.21075) | 900 videos, 2,700 questions | Short, medium, and long videos ranging from 11 seconds to 1 hour | Both compared methods must use the same subtitle setting. |
| [LongVideoBench](https://arxiv.org/abs/2407.15754) | 3763 videos, 6678 multiple-choice questions | Information localization and reasoning in long videos | Focus on whether the sparse evidence has been compressed. |
| [MLVU](https://arxiv.org/abs/2406.04264) | Multiple long-video types and tasks | Films, surveillance footage, egocentric videos, animations, and games | Useful for checking stability across diverse scenarios. |
| [EgoSchema](https://arxiv.org/abs/2308.09126) | More than 5,000 five-choice questions | Behavior understanding in long egocentric videos | Pay attention to long-range causal relationships and behavioral cues. |

When comparing methods, keep the backbone, number of input frames, token budget, subtitle settings, and evaluation split consistent.

---

## VII. LMMs-Eval

[LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) is a unified multimodal evaluation framework, not a single dataset. It separates the model implementation from the evaluation logic, so that one model can run multiple tasks and multiple models can be evaluated on the same task.

```mermaid
flowchart LR
    C[CLI parameters] --> R[Model Registry]
    C --> T[Task YAML]
    R --> M[Model adapter]
    T --> D[Dataset]
    T --> P[Prompt and media preprocessing]
    M --> I[Model reasoning]
    D --> I
    P --> I
    I --> O[The answer is processed later.]
    O --> E[Metric aggregation]
    E --> J[JSON / JSONL Log Files]
```

### 1. Core Components

| Composition | Purpose |
| ---- | ---- |
| Model adapter | Loads a model and converts a unified request into the input format expected by that model. |
| Task YAML | Declares datasets, data splits, output types, and evaluation metrics. |
| `doc_to_messages` | Convert a sample into text, image, video, or audio message. |
| `process_results` | Parses the model output and computes the quantities needed for evaluation. |
| Metric aggregation | Aggregates metrics such as accuracy and combines results from multiple processes. |
| Sample log | Saves each sample’s input, output, and score for error analysis. |

Modern multimodal models use a chat interface. Each sample is converted into structured messages with specified roles and media types, then formatted with the model’s own chat template.

### 2. Minimal Working Command

```bash
python -m lmms_eval \
  --model qwen2_5_vl \
  --model_args pretrained=Qwen/Qwen2.5-VL-3B-Instruct \
  --tasks video_mme \
  --batch_size 1 \
  --limit 8
```

Common parameters:

| Parameters | Meaning |
| ---- | ---- |
| `--model` | Model adapter name |
| `--model_args` | Model parameters such as weight paths and device mappings |
| `--tasks` | One or more task names |
| `--batch_size` | Batch size used during evaluation |
| `--limit` | Run only a small subset of samples for a smoke test. |
| `--log_samples` | Save output per sample |
| `--output_path` | Directory for results and logs |

??? example "Evaluating a token compression method"

    Suppose LLaVA-OneVision exposes a compression parameter called `retention_ratio`. Keep all other settings identical:

    ```bash
    # Vanilla
    python -m lmms_eval \
      --model llava_onevision \
      --model_args pretrained=MODEL,retention_ratio=1.0 \
      --tasks mvbench,video_mme \
      --batch_size 1 \
      --log_samples \
      --output_path results/vanilla

    # Compressed
    python -m lmms_eval \
      --model llava_onevision \
      --model_args pretrained=MODEL,retention_ratio=0.1 \
      --tasks mvbench,video_mme \
      --batch_size 1 \
      --log_samples \
      --output_path results/compressed
    ```

    The two experiments differ only in retention ratio. Model weights, video decoding backend, frame sampling, prompts, task version, and random seeds must all stay the same across experiments.

### 3. Integrating a New Compression Method

When integrating compression methods such as FlashVID into LMMs-Eval, it is common to modify the visual feature paths in the model adapter:

```text
load video
    ↓
sample frames
    ↓
vision encoder
    ↓
compress_visual_tokens(...)   ← Integration method
    ↓
projector + LLM.generate(...)
```

In addition to each task score, log the following measurements:

- The number of original and compressed visual tokens.
- Time spent in the compression operation.
- Latency breakdown for the vision encoder, prefill, and decode stages.
- Peak memory usage and the number of generated tokens.
- The number of frames per sample, the duration of the video, and the retention rate.

Only then can we tell whether lower theoretical FLOPs translate into faster end-to-end inference.

!!! warning

    `--limit` is only for checking that the code runs and cannot support a conclusive comparison. A subset may change the task distribution. Formal comparisons should evaluate the same complete dataset and retain per-sample logs.

---

## VIII. Resources

- [VisionZip Paper](https://arxiv.org/abs/2412.04467)
- [PruneVid Paper](https://arxiv.org/abs/2412.16117)
- [FastVID Paper](https://arxiv.org/abs/2503.11187)
- [HoliTom Paper](https://arxiv.org/abs/2505.21334)
- [FlashVID Paper](https://arxiv.org/abs/2602.08024)
- [MVBench](https://arxiv.org/abs/2311.17005)
- [Video-MME](https://arxiv.org/abs/2405.21075)
- [LongVideoBench](https://arxiv.org/abs/2407.15754)
- [MLVU](https://arxiv.org/abs/2406.04264)
- [EgoSchema](https://arxiv.org/abs/2308.09126)
- [LMMs-Eval Official Repository](https://github.com/EvolvingLMMs-Lab/lmms-eval)
