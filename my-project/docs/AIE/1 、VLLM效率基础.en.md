[TOC]

---

## I. The VLLM Inference Pipeline

A VLLM typically has three components:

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

If the video contains $F$ frames, and each frame generates $N_v$ tokens, then the total number of original visual tokens would be:

$$
n_v=F\times N_v
$$

The longer the video, the higher the resolution, and the larger the $n_v$ will be. The actual input length also includes system prompts and questions:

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

Among them:

- $4nd^2$ comes from the linear projection in attention.
- $2n^2d$ is calculated based on the attention matrix. It increases with the square of the sequence length.
- $2ndm$ from FFN.

Reducing the number of visual tokens will also bring three benefits:

| Benefits | Reasons |
| ---- | ---- |
| Prefill is faster. | Fewer tokens are processed per layer. |
| Lower memory consumption | The KV cache stores fewer visual keys and values. |
| More frames can be read. | With the same token budget, it’s possible to cover longer videos. |

There is a lot of redundancy in the video: the same background appears repeatedly, adjacent patches may represent the same object, and large areas of the image may be irrelevant to the problem at hand. The key to compression isn’t simply reducing the number of frames; rather, it involves:

> Use fewer tokens to retain information related to sequence, key details, and issues that need to be addressed.

---

## III. Where does the compression take place?

| paradigm | Compressed position | Advantages | Disadvantages |
| ---- | -------- | ---- | ---- |
| Before-LLM | Before entering the LLM | All LLM layers benefit from acceleration, and they can be easily integrated with KV Cache and FlashAttention. | The deep semantic judgment of the LLM is still unknown during compression. |
| Inner-LLM | The intermediate layer of the LLM | Problems can be utilized in conjunction with visual tokens for attention management. | The previous layers still need to process the entire sequence. |
| Hybrid | Pre-LLMM and Intermediate Layers | Balancing cost reduction in the early stage with the relevance of issues | Implementing and managing caches is more complex. |

??? example "Three methods for handling 6272 visual tokens"

    Assuming a 32-frame video, with each frame generating 196 tokens, the total number of tokens would be:

    $$
    32\times196=6272
    $$

    - Before-LLM retains 20%, so each layer only processes approximately 1254 visual tokens.
    - The Inner-LLM retains 20% of the tokens after the 3rd layer. The first 3 layers still need to process all 6,272 tokens.
    - In the hybrid approach, 40% of the data can be retained, and then 20% of it is compressed at the intermediate layer.

    Therefore, the same final retention rate does not represent the same actual amount of computation.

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

First, find targets that have similar semantics for the token, and then aggregate them into a single target token:

$$
v'_j=\operatorname{Agg}\{v_i\mid a(i)=j\}
$$

Combining these elements allows for the preservation of some information from the compressed tokens. However, it is necessary to calculate the similarity between them and determine their relationships. If the clustering process itself is very slow, the time saved by compression might be offset by the preprocessing steps.

### 3. Time and space redundancy

- **Spatial redundancy**: Patches that are adjacent to each other or semantically similar within the same frame.
- **Time redundancy**: Backgrounds and objects that appear repeatedly in consecutive frames.
- **Spacetime Coupling Redundancy**: The spatial position of an object changes after it moves, but its semantics remains the same.

Comparing adjacent frames based on fixed spatial coordinates only cannot handle objects that move; performing global clustering alone may also disrupt the original temporal sequence.

---

## V. Common Evaluation Metrics

| Indicators | Meaning |
| ---- | ---- |
| Retention Ratio | The proportion of visual tokens retained after compression |
| FLOPs | Theoretical floating-point operations |
| TTFT | Time from the start of the request until the first token is generated |
| Prefill Latency | Time spent on processing the input data and establishing the KV Cache |
| Decode Throughput | Number of tokens generated per second |
| Peak Memory | The peak memory usage during the reasoning process |

A higher compression rate doesn’t necessarily mean it’s better. An effective method should be evaluated based on multiple factors:

1. Whether the compression itself is fast enough.
2. Is the chronological order still correct?
3. Whether small goals and instantaneous events are retained.
4. Can compressed visual tokens be reused during multiple rounds of dialogue?

---

## VI. Commonly evaluated datasets

| Data set | Scale | Main content | Points to note |
| ------ | ---- | -------- | ------ |
| [MVBench](https://arxiv.org/abs/2311.17005) | 20 types of video tasks | Action sequence, direction of movement, interaction between objects, and changes in state | Pay attention to whether the fine-grained time information is lost. |
| [Video-MME](https://arxiv.org/abs/2405.21075) | 900 videos, 2700 question-and-answer sessions | Covering short, medium, and long videos that last from 11 seconds to 1 hour. | During comparison, it’s necessary to ensure that both cases use subtitles. |
| [LongVideoBench](https://arxiv.org/abs/2407.15754) | 3763 videos, 6678 multiple-choice questions | Information localization and reasoning in long videos | Focus on whether the sparse evidence has been compressed. |
| [MLVU](https://arxiv.org/abs/2406.04264) | Multiple types of long videos, various tasks | Films, surveillance footage, first-person videos, animations, and games | Suitable for observing stability in various scenarios |
| [EgoSchema](https://arxiv.org/abs/2308.09126) | More than 5,000 five-choice questions | Behavior understanding in first-person long videos | Focus on observing long-term causal relationships and behavioral clues. |

When comparing different methods, the Backbone, number of input frames, Token Budget, subtitle settings, and the division of evaluation data must all be consistent.

---

## VII. LMMs-Eval

[LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) is a unified multi-modal evaluation framework, not a specific evaluation dataset. It separates the model implementation from the dataset evaluation logic, allowing the same model to run multiple tasks, and multiple models to be tested for the same task.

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

### 1. Core components

| Composition | Purpose |
| ---- | ---- |
| Model Adapter | Load model: Convert the unified request into the input format required by the model. |
| Task YAML | Declaring data sets, data partitioning, output types, and evaluation metrics |
| `doc_to_messages` | Convert a sample into text, image, video, or audio message. |
| `process_results` | Parse the answer from the model output and generate the required results for the metrics. |
| Metric Aggregation | Summarize metrics such as accuracy rate, and handle results from multiple processes. |
| Sample Log | Save the input, output, and score for each example to make errors easier to investigate |

Modern multimodal models prefer using the Chat interface. Task samples are converted into structured messages with specified roles and media types, and then encoded using the model’s own Chat Template.

### 2. Minimum command for execution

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
| `--batch_size` | Reasoning batch size |
| `--limit` | Only running some samples is sufficient for Smoke Testing. |
| `--log_samples` | Save output per sample |
| `--output_path` | Specify the results and log directory. |

??? example "Evaluating a Token compression method"

    Assuming that LLaVA-OneVision is connected to a compression ratio parameter `retention_ratio`, the following settings must be kept consistent:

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

    The two experiments only differed in the compression ratio. The model weights, video decoding backend, number of sampling frames, prompts, task version, and random seeds all need to remain consistent across the experiments.

### 3. Integrating a New Method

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

In addition to the task score, the following information should also be recorded in the same log:

- The number of original and compressed visual tokens.
- Compression operator time consumption.
- The segmenting time for Vision Encoder, Prefill, and Decode processes.
- Peak available memory and the number of tokens generated.
- The number of frames per sample, the duration of the video, and the retention rate.

Only in this way can we distinguish between “a decrease in theoretical FLOPs” and “a real improvement in overall inference speed”.

!!! warning

    `--limit` is only suitable for checking whether the code can run, and cannot be used as a definitive conclusion. Some samples may alter the task distribution. Formal comparisons should involve running the same complete data set, and logs for each sample should be retained.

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
