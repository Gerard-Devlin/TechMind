---
subtitle: Transformer
---

[TOC]

---

## I. Brief description

Enter a sequence, and the system will output another sequence. The length of the output sequence is determined by the model. In speech recognition, it’s even possible to perform translations without using text forms of the language at all!

Applications: Speech recognition, text-to-speech synthesis (TTS), chatbots, Natural Language Processing (considering converting Q&A into text using **seq2seq** models), syntactic analysis, multi-label classification, object detection, etc.

!!! info
    There is a difference between Muti-label Classification and Muti-class Classification. The former allows an object to have multiple labels, while the latter uses softmax for multiple classes.

---

## II. Transformer model

![transformer-3.png](../../assets/images/DL/transformer-3.png)


### 1. `Encoder`

After entering and activating the self-attention block, a residual connection is performed. Then, a normalization process is carried out (layer normalization, which can be applied to a single vector rather than the entire batch). After that, a Fully Connected Layer is added, and again a residual connection is established. Finally, another layer normalization is performed.

![transformer-1.png](../../assets/images/DL/transformer-1.png)

![transformer-2.png](../../assets/images/DL/transformer-2.png)

!!! warning
    But the original network architecture here isn’t the most optimal either.

---

### 2. `Decoder`  

__Process:__

A `special token` is used to indicate the start of the process. It’s represented using a one-hot vector, where the size of the vector corresponds to the number of characters in the dictionary (Chinese characters are represented by individual characters, while English words are represented by subwords). After passing through the decoder, the output from the decoder contains the probability of the most likely character. The decoder uses the output from the previous time point as the input for the next iteration (there may be errors due to propagation of errors). Finally, a `special token` is used to indicate the end of the process.

---

#### AT v.s. NAT

**Autoregressive**: Each prediction is based on the current input and the outputs generated previously.

- AT Decoder: Generates results step by step, with high quality but slower speed.
- NAT Decoder: Generates results in parallel, which is fast but may result in reduced quality.

![AT-NAT.png](../../assets/images/DL/AT-NAT.png)

---

Observation shows that the structure of the decoder is almost identical to that of the encoder, with the only difference being that the input passes through `Masked Multi-Head Attention`.

#### Masked self-attention

Masked Multi-Head Attention

- **Masking** prevents a token `i` from attending to a future token `j`. When `j > i`, the mask sets the attention score to `-inf`. After softmax, the weight is zero.

- **Causality**: This mechanism prevents future elements from affecting current elements, ensuring the causal relationship remains intact throughout the sequence generation process.

![masked-self-attention.png](../../assets/images/DL/masked-self-attention.png)


---

### 3. Encoder → Decoder

The **Cross-Attention** mechanism is also used in **LSTM encoder/decoder** architectures. It doesn’t only appear in Transformers.

|                | **Attention** | **Self-Attention** |
|----------------| ----------------------- | ------------------------------- |
| Source of the query | Target sequence (Decoder) | Enter the sequence itself (Encoder/Decoder) |
| Key/Value Source | Source sequence (Encoder) | Enter the sequence itself (Encoder/Decoder) |
| Focus area | The target sequence focuses on the source sequence. | All positions in the sequence are interconnected. |
| Main uses | Encoder-Decoder interaction | Calculating the semantic relationships within a sentence |

!!! warning
    `cross attention` can connect `decoder` to layers other than the final layer of `encoder`.

![cross-attention.png](../../assets/images/DL/cross-attention.png)


---



## III. Training

- The approach is similar to the one used for classification: the decoder generates a probability distribution based on softmax functions. The ground truth is represented by one-hot vectors. The goal is to minimize the cross-entropy function.
- What is fed to the decoder is the ground truth (Teacher forcing: using ground truth as input).
- **Model Evaluation**: Choose the model with a high BLEU score, rather than the one with a low loss.
- I used Teacher Forcing, which results in the decoder receiving only the correct answers. What should be done if the encoder doesn’t provide the correct answers in reality? (This leads to Exposure Bias): **Scheduled Sampling** is a method used for training **Sequence-to-Sequence (Seq2Seq) models**, primarily aimed at reducing **Exposure Bias** issues.
    - The core idea of **Scheduled Sampling** is as follows: during training, we don’t always use the Ground Truth. Instead, we **randomly select** a Ground Truth or the output generated by the model as the input for the next step. The scheduling is based on a random probability distribution.

!!! danger
    We do not train directly on **BLEU** because this discrete metric is **not differentiable**. To **optimize it anyway**, we can use **reinforcement learning**.

!!! tip
    1️⃣ Copy mechanism: For example, generating summaries, chatbots

    **Approach**: The model is allowed to **generate words from the vocabulary** (similar to standard Seq2Seq methods). It can also be allowed to **copy words directly from the source text** (using Attention to reference the source text). **Final decision**: The model dynamically determines whether to “generate” or “copy” words at each time step.

    ---

    2️⃣️ Guided attention: For example, in speech recognition, attention needs to be directed from left to right…

    The core goal is to **make the distribution of attention more regular and more in line with the natural alignment between input and output**, thereby avoiding issues such as attention drift, jumps, or excessive focus on incorrect parts.

    ---

    3️⃣ Beam Search

    In the **sequence generation task**, the goal is to generate the sequence with the highest probability:

    $$
    Y^* = \arg\max_Y P(Y | X)
    $$

    - **Greedy Search** only considers the token with the highest probability at each step. This approach may fail to find the globally optimal solution.
    - **Beam Search** avoids local optima by maintaining $k$ optimal candidate sequences (referred to as **beam width**), thereby improving the quality of translations.

---
## 🌟 HW05

<div class="grid cards" markdown>

- [:fontawesome-brands-git-alt: __HW05__ reference code -- “__Transformer__”](https://github.com/Gerard-Devlin/NTU-EE5184/tree/main/HW05)

</div>

---
