---
icon: simple/pytorch
---

[TOC]

---

## I. Quick reference

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
```

The following lines are examined independently. In the example, `x` and `y` represent tensors; when dealing with dimensions, the corresponding shape requirements must be met. Dimensions start from `0`, and `dim=-1` represents the last dimension.

### 1. Create

| Operation | Syntax | Description |
| --- | --- | --- |
| Create from data | `torch.tensor([1, 2, 3])` | Copy the data; the type is inferred by default. |
| Specified type | `torch.tensor([1, 2], dtype=torch.float32)` | Create a floating-point tensor |
| Create from NumPy | `torch.from_numpy(arr)` | Shares memory with the original array |
| Try to reuse the data as much as possible. | `torch.as_tensor(data)` | When conditions such as type and equipment allow, no replication is required. |
| All zeros / All ones | `torch.zeros(2, 3)` / `torch.ones(2, 3)` | The shape is `[2, 3]`. |
| Specify the filling value. | `torch.full((2, 3), 5.0)` | All elements are `5.0`. |
| Unit matrix | `torch.eye(3)` | The shape is `[3, 3]`. |
| Arithmetic sequence | `torch.arange(0, 10, 2)` | Left closed, right open. Result: `0, 2, 4, 6, 8` |
| equidistant points | `torch.linspace(0, 1, 5)` | It contains two ends, with a total of `5` points. |
| Uniform random numbers | `torch.rand(2, 3)` | Range: `[0, 1)` |
| Standard normal distribution | `torch.randn(2, 3)` | Mean: `0`, Variance: `1` |
| Random integer | `torch.randint(0, 10, (2, 3))` | Range: `[0, 10)` |
| Randomly arranged | `torch.randperm(5)` | Disrupted from `0` to `4` |
| Refer to tensor | `torch.zeros_like(x)` / `torch.randn_like(x)` | By default, shapes, types, and devices are inherited. The random normal distribution requires floating-point or complex number types. |
| Not initialized | `torch.empty(2, 3)` | The storage space is allocated, but the content is uncertain. |
| Random seed | `torch.manual_seed(42)` | Set the random number seed. |

### 2. Attr

| Operation | Syntax | Description |
| --- | --- | --- |
| Shape | `x.shape` / `x.size()` | such as `torch.Size([2, 3])` |
| The length of a certain dimension | `x.size(0)` | Dimension `0` length |
| Dimension | `x.ndim` / `x.dim()` | Number of axes in the shape |
| Number of elements | `x.numel()` | The product of the lengths in all dimensions |
| Data Types | `x.dtype` | such as `torch.float32` |
| The device where it is located | `x.device` | Such as `cpu`, `cuda:0` |
| Do you want to differentiate? | `x.requires_grad` | Is it necessary to track the gradient? |
| Is it continuous? | `x.is_contiguous()` | Is the memory layout contiguous? |
| Step length | `x.stride()` | The number of elements that are shifted along each axis |

### 3. Index

| Operation | Syntax | Description |
| --- | --- | --- |
| Select row/column | `x[0]` / `x[:, 0]` | For a two-dimensional tensor, take the first row and the first column respectively. |
| Slicing | `x[:, 1:3]` | Select the rows `1` and `2`. |
| Retention dimensions | `x[0:1]` | Take the first item, but do not delete the element in the `0` dimension. |
| Specify the subscript | `x[[0, 2]]` | Select the items `0` and `2`. |
| Boolean filtering | `x[x > 0]` | Obtain a one-dimensional tensor of all positive elements |
| Condition selection | `torch.where(x > 0, x, 0)` | Positive numbers are retained, while the rest are set to zero. |
| Non-zero subscripts | `torch.nonzero(x)` | Each row represents a set of non-zero element coordinates. |
| Select by axis | `torch.index_select(x, 0, idx)` | `idx` is a one-dimensional integer index. |
| Extract values line by line | `torch.gather(x, 1, idx)` | The number of rows for the two-dimensional `x` and `idx` is the same. Columns are taken based on the row index. |
| Mask filling | `x.masked_fill(mask, 0)` | For positions where the Boolean mask is true, set to `0`. |

!!! tip
    When multiple conditions are combined, use `&`, `|`, and `~`. Each comparison should be enclosed in parentheses, e.g., `(x > 0) & (x < 1)`. Do not use Python’s `and` or `or` for this purpose.

### 4. Reshaping

| Operation | Syntax | Description |
| --- | --- | --- |
| Change the shape | `x.reshape(2, -1)` | Automatically calculate for one-dimensional cases, with the total number of elements remaining unchanged. |
| View deformation | `x.view(2, -1)` | The original shape and strides must be compatible |
| Flatten | `x.flatten()` | Synthesize one-dimensional structures |
| Reserved batch | `x.flatten(1)` | Flattening starts from the `1` dimension |
| Increase in dimensions | `x.unsqueeze(0)` | Inserted in dimension `0` with length `1` |
| Delete single dimension | `x.squeeze(1)` | Only deleted when the length of the `1` dimension is `1`. |
| Exchange of two axes | `x.transpose(0, 1)` | Swap dimensions `0` and `1` |
| Adjusting the axis order | `x.permute(0, 2, 3, 1)` | The four-dimensional tensor has changed from `NCHW` to `NHWC`. |
| Continuous layout | `x.contiguous()` | Copy to contiguous memory if necessary. |
| Broadcast extension | `x.expand(4, -1)` | Expanded from `[1, D]` to `[4, D]`, shared storage |
| Copying duplicates | `x.repeat(4, 1)` | Repeat the two-dimensional tensor along the `0` dimension `4` times. |

### 5. Concatenation

| Operation | Syntax | Description |
| --- | --- | --- |
| Splice along the original axis | `torch.cat([x, y], dim=0)` | Except for the splicing axis, all other dimensions are the same. |
| Stack along the new axis | `torch.stack([x, y], dim=0)` | The shapes of the two tensors must be the same. |
| Divide by length | `x.split(2, dim=0)` | Each segment is `2` in length. The last segment can be shorter. |
| Divide according to the number of segments | `x.chunk(3, dim=0)` | The attempt is divided into `3` segments. Perhaps fewer segments will be returned. |
| Specify the number of segments | `torch.tensor_split(x, 3, dim=0)` | Divided into exactly `3` segments. Empty segments are allowed. |
| Remove one axis | `x.unbind(dim=0)` | Returning tuples; each item has one less dimension. |

### 6. Operation

| Operation | Syntax | Description |
| --- | --- | --- |
| Elementary operation | `x + y`, `x - y`, `x * y`, `x / y` | The shapes are identical or can be broadcasted together. |
| Power / Root | `x.square()` / `x.sqrt()` | Be careful when calculating the square root. The value range should be considered. |
| Index/Logarithm | `x.exp()` / `x.log()` | The real number logarithm requires positive input values. |
| Absolute value | `x.abs()` | Absolute value of each element |
| truncation range | `x.clamp(min=0, max=1)` | Limited to `[0, 1]` |
| Elementary-wise extreme values | `torch.maximum(x, y)` / `torch.minimum(x, y)` | Compare corresponding elements |
| Matrix multiplication | `x @ y` / `torch.matmul(x, y)` | Also supports vector and batch broadcasting. |
| 2D matrix multiplication | `torch.mm(x, y)` | `[M, K] @ [K, N] → [M, N]` |
| Batch matrix multiplication | `torch.bmm(x, y)` | `[B, M, K] @ [B, K, N]`; not broadcasting |
| Vector dot product | `torch.dot(x, y)` | Two identical one-dimensional tensors |
| Einstein's summation | `torch.einsum("bnd,bd->bn", x, y)` | Sum of the `d`s that appear repeatedly but are not present in the output |
| L2 norm | `torch.linalg.vector_norm(x, dim=-1)` | Calculate along the last dimension |
| Unitization | `F.normalize(x, dim=-1)` | Default to L2 norm normalization. |

### 7. Statistics

| Operation | Syntax | Description |
| --- | --- | --- |
| Summation / Average | `x.sum(dim=1)` / `x.mean(dim=1)` | The average value should be of floating-point or complex number type. |
| Retained axis | `x.sum(dim=1, keepdim=True)` | The reduced axis is retained with a length of `1`. |
| Global extremum | `x.max()` / `x.min()` | Returning a single extreme value |
| Axis-parallel extremum | `values, indices = x.max(dim=1)` | At the same time, return the index and the value. |
| Extreme value subscript | `x.argmax(dim=-1)` / `x.argmin(dim=-1)` | Commonly used to obtain predicted categories |
| Variance / Standard Deviation | `x.var(correction=0)` / `x.std(correction=0)` | `correction=0` divided by `N`, default value: `1` divided by `N-1` |
| Accumulate | `x.cumsum(dim=0)` | Sum over the specified axes |
| Sorting | `values, indices = x.sort(dim=-1)` | Ascending order by default |
| Sorting index | `x.argsort(dim=-1, descending=True)` | Return subscripts in descending order. |
| Top k items | `values, indices = x.topk(3, dim=-1)` | The last dimension has at least `3` elements. |
| Remove duplicates | `torch.unique(x)` | By default, all elements are deduplicated. |
| Any / All | `(x > 0).any()` / `(x > 0).all()` | Return a boolean tensor |
| Exact comparison | `torch.equal(x, y)` | Are the shape and elements identical? |
| Approximate comparison | `torch.allclose(x, y)` | Allow floating-point errors |
| Outlier | `torch.isnan(x)` / `torch.isfinite(x)` | Check each element individually. NaN / Finite values |
| Probability distribution | `torch.softmax(x, dim=-1)` | Normalize along the last dimension |
| Logarithmic probability | `torch.log_softmax(x, dim=-1)` | It’s more stable to use softmax first, then log. |

### 8. Conversion

| Operation | Syntax | Description |
| --- | --- | --- |
| Convert to floating-point / integer | `x.float()` / `x.long()` | Switched to `float32` / `int64` |
| Boolean transformation | `x.bool()` | Zero is false, while non-zero is true. |
| Specified type, device | `x.to(device=device, dtype=torch.float32)` | Capture the return value |
| Move to CPU | `x.cpu()` | Return the CPU tensor |
| Take a single value | `x.item()` | Applicable only to tensors with only one element. |
| Translate the list | `x.tolist()` | Convert to a Python scalar or nested list |
| Convert to NumPy | `x.detach().cpu().numpy()` | Conventional numerical tensor to array conversion |
| Copying | `x.clone()` | Independent storage, while still maintaining the derivative relationship. |
| Detach from the computation graph | `x.detach()` | No more tracking of gradients, but shared storage |
| Independent copies | `x.detach().clone()` | Independent storage, separated from the computation graph |

### 9. Training

| Operation | Syntax | Description |
| --- | --- | --- |
| Training/ Evaluation | `model.train()` / `model.eval()` | Behavior when switching layers such as Dropout and BatchNorm |
| Clear the gradient | `optimizer.zero_grad(set_to_none=True)` | Set the gradient to `None`. |
| Backpropagation | `loss.backward()` | Accumulate the gradient into the leaf tensor. |
| Update parameters | `optimizer.step()` | Update parameters based on gradients. |
| Disable gradient | `with torch.no_grad():` | No reverse computation graph is recorded. |
| Pure reasoning | `with torch.inference_mode():` | Additionally reduces tracking overhead |
| Freeze parameters | `model.requires_grad_(False)` | The model parameters no longer require gradient calculation. |
| View parameters | `model.named_parameters()` | Traverse parameter names and tensors |
| Gradient Cutting | `nn.utils.clip_grad_norm_(model.parameters(), 1.0)` | Used after “backward” and before “step”. |
| Save the weight values. | `torch.save(model.state_dict(), path)` | Save parameters and persistent buffers |

---

## II. Tensor

### 1. Shape

**Tensor** refers to a multidimensional array. Scalars, vectors, and matrices can all be represented using tensors.

| Data | Common shapes | Meaning |
| --- | --- | --- |
| Scalars | `[]` | Single value, such as loss |
| vector | `[D]` | `D` features |
| Form/Table | `[N, D]` | `N` samples, with `D` features per sample |
| Image | `[N, C, H, W]` | Batch, channel, height, width |
| sequence | `[B, L, D]` | Batch size, sequence length, feature dimensionality |

`dim` refers to the axis along which the operation is performed. For `[N, D]`, `dim=0` operates along the sample axis, while `dim=1` operates along the feature axis.

??? example "Summation"
    ```python
    x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])

    print(x.shape)                   # torch.Size([2, 3])
    print(x.sum(dim=0))               # tensor([5., 7., 9.])
    print(x.sum(dim=1))               # tensor([6., 15.])
    print(x.sum(dim=1, keepdim=True))  # tensor([[6.], [15.]])
    ```

### 2. Type

| Type | Common uses |
| --- | --- |
| `torch.float32` | Default floating-point calculations, model parameters |
| `torch.float16` / `torch.bfloat16` | Mixed-precision training and inference require supported devices and operators. |
| `torch.float64` | Higher-precision numerical calculations |
| `torch.int64`, which is `torch.long` | Category tags, index |
| `torch.bool` | Maskings, conditional filtering |

```python
x = torch.tensor([1, 2, 3])  # int64
x = x.float()               # float32
y = torch.tensor([0, 1, 2], dtype=torch.long)
```

The types of input features, model parameters, and labels must match the requirements of the operator. For example, fully connected layers typically accept floating-point inputs, and the category labels in cross-entropy calculations use `long`.

### 3. Device

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.randn(2, 3, device=device)
x = x.to("cpu")
```

`torch.cuda.is_available()` Check whether the current PyTorch environment supports CUDA. A graphics card alone is not enough; it’s also necessary to have the appropriate driver and a properly installed PyTorch.

The model and the inputs involved in the same computation should be placed on compatible devices. During training, both features and labels often need to be moved accordingly.

!!! tip
    `x.to(device)` will not directly modify the variable `x`; it should be written as `x = x.to(device)`. The `model.to(device)` of the model will modify the module itself.

### 4. Reshaping

**Reshape changes the shape. Permute changes the axis order.** To convert an image from `NCHW` to `NHWC`, reorder the axes. A reshape alone cannot do that.

```python
x = torch.arange(24).reshape(2, 3, 4)

a = x.reshape(2, 12)       # [2, 12]
b = x.permute(0, 2, 1)     # [2, 4, 3]
c = b.reshape(2, 12)       # Copies will be made if necessary.
d = b.contiguous().view(2, 12)
```

`view` can only return the view when the step length is compatible. `reshape` can also return the view, or it can be copied. `reshape` can be used when unsure about the memory layout, but don’t rely on it to ensure shared memory.

```python
x = torch.zeros(1, 3)
print(x.unsqueeze(1).shape)  # [1, 1, 3]
print(x.squeeze(0).shape)    # [3]
print(x.squeeze(1).shape)    # [1, 3]: The 1st dimension is not 1, so it won’t be deleted.
```

!!! warning
    `x.squeeze()` removes **every** dimension of size `1`. When the batch size is `1`, this can remove the batch dimension as well. It is usually safer to specify `dim` explicitly.

### 5. Broadcasting

During element-by-element operations, the alignment is done from the **rightmost side**. The corresponding dimensions must satisfy any of the following conditions:

- The lengths are the same;
- One of them has a length of `1`;
- If a certain side does not have this dimension, handle it according to `1`.

??? example "Offset"
    ```python
    x = torch.ones(2, 3)
    bias = torch.tensor([1., 2., 3.])

    print(x + bias)
    # tensor([[2., 3., 4.],
    #         [2., 3., 4.]])
    ```

    `[2, 3]` and `[3]` can be used for broadcasting; `[2, 3]` and `[2]` cannot be used, as the rightmost `3` is not compatible with `2`. If you want to assign a number to each row, you can change the latter to `[2, 1]`.

`expand` uses broadcast sharing for storage, while `repeat` actually copies data. When it’s necessary to modify various elements after the expansion, please proceed with `clone()` first.

### 6. Concatenation

??? example "cat and stack"
    ```python
    x = torch.zeros(2, 3)
    y = torch.ones(2, 3)

    print(torch.cat([x, y], dim=0).shape)    # [4, 3]
    print(torch.cat([x, y], dim=1).shape)    # [2, 6]
    print(torch.stack([x, y], dim=0).shape)  # [2, 2, 3]
    print(torch.stack([x, y], dim=1).shape)  # [2, 2, 3]
    ```

    Although the latter two have the same shape, their meanings for the axes are different: when `dim=0`, the first axis is either x or y; when `dim=1`, the second axis is either x or y.

### 7. Multiplication

```python
x = torch.tensor([[1., 2.], [3., 4.]])
y = torch.tensor([[5., 6.], [7., 8.]])

print(x * y)  # tensor([[5., 12.], [21., 32.]])
print(x @ y)  # tensor([[19., 22.], [43., 50.]])
```

- `*`: The product of corresponding positions can be broadcasted.
- `@`: Matrix multiplication requires that the inner dimensions match.
- Batch matrix multiplication: `[B, M, K] @ [B, K, N] → [B, M, N]`. Each batch is calculated separately.

### 8. Memory

`torch.tensor(data)` copies the data; `torch.from_numpy(arr)` shares the storage with a NumPy array. Basic slicing usually returns a view; modifying it will affect the original tensor.

??? example "Sharing and replication"
    ```python
    x = torch.tensor([1., 2., 3.])
    a = x[:2]
    b = x.clone()

    a[0] = 9
    print(x)  # tensor([9., 2., 3.])
    print(b)  # tensor([1., 2., 3.])
    ```

The operations with underlined text are typically **in-place operations**, such as `x.add_(1)`, `x.zero_()`. They will modify the original data; special attention should be paid when dealing with shared storage or automatic differentiation.

---

## III. Data

### 1. Dataset

`Dataset` is responsible for taking samples, while `DataLoader` is responsible for assembling the data, shuffling the order, and loading the data.

```python
class MyDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


dataset = MyDataset(
    [[1., 2.], [3., 4.], [5., 6.], [7., 8.]],
    [0, 1, 0, 1],
)
```

When a dataset already exists, you can directly use `TensorDataset(features, labels)`. If you need to read a file or perform custom preprocessing, then you can create your own dataset.

### 2. DataLoader

```python
loader = DataLoader(dataset, batch_size=2, shuffle=True)

for x, y in loader:
    print(x.shape, y.shape)  # [2, 2], [2]
```

| Parameters | Meaning |
| --- | --- |
| `batch_size` | Number of samples per batch |
| `shuffle` | Whether to scramble the data during each round. Training is usually enabled, while verification and testing are usually disabled. |
| `num_workers` | Number of sub-processes loading data. `0` indicates that it is loaded in the main process. |
| `drop_last` | Should the samples that are less than one batch be discarded? |
| `pin_memory` | Using locked memory, commonly used in conjunction with CUDA transmission. |
| `collate_fn` | How to combine multiple custom samples to form a single batch |

**1 epoch** = One round of traversing the training set; **1 step** usually refers to updating the parameters once. In regular training, the parameters are updated once per batch. However, this may not be the case when using gradient accumulation.

!!! tip
    By default, tensors are stacked along the new axis. If the sample length differs, an error will be reported. Sequences with varying lengths need to be padded in `collate_fn`, or should be kept as a list. When Windows uses multi-process loading, the entry is placed in `if __name__ == "__main__":`.

---

## IV. Model

### 1. Module

The network inherits from `nn.Module`, the layer is defined in `__init__`, and the computations are described in `forward`.

```python
class MyModel(nn.Module):
    def __init__(self, in_features=2, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


model = MyModel()
logits = model(torch.randn(4, 2))
print(logits.shape)  # [4, 2]
```

Use `model(x)` when calling, so that the hooks and other mechanisms of the module can function properly. The training parameters are passed by `model.parameters()` to the optimizer.

When multiple layers are dynamically combined into a list, use `nn.ModuleList`; when you need to register your own trainable tensors, use `nn.Parameter`.

### 2. Common layers

| layer | Syntax | Purpose |
| --- | --- | --- |
| Full connection | `nn.Linear(D, H)` | Last dimension `D → H`: calculate the linear transformation. |
| convolution | `nn.Conv2d(3, 32, 3, padding=1)` | Extract local spatial features |
| Embedding | `nn.Embedding(V, D)` | The integer mapping is represented as a `D`-dimensional vector. |
| Flatten | `nn.Flatten(start_dim=1)` | Keep the batch dimension and flatten the remaining dimensions |
| ReLU | `nn.ReLU()` | `max(0, x)` |
| Sigmoid | `nn.Sigmoid()` | Mapped to `(0, 1)` |
| GELU | `nn.GELU()` | Common activation functions in Transformers |
| Dropout | `nn.Dropout(p=0.2)` | Randomly set some elements to zero during training, and apply scaling accordingly. |
| BatchNorm | `nn.BatchNorm1d(H)` | Normalize by channel for `[N, H]` |
| LayerNorm | `nn.LayerNorm(H)` | For the last `H`-dimensional normalization |

The fully connected layer belongs to a linear transformation, **not an activation function**. Whether to add an activation function in the last layer depends on whether the loss function requires logits or probabilities.

### 3. Losses

| Tasks | losses | Enter the tags. |
| --- | --- | --- |
| Regression | `nn.MSELoss()` | Both the prediction and the labels are floating-point numbers; generally, their formats are the same. |
| Regression | `nn.L1Loss()` | Absolute error |
| Single label, multiple categories | `nn.CrossEntropyLoss()` | Common usage: logits `[N, C]`, category subscript `[N]` |
| Two-way classification / Multiple labels | `nn.BCEWithLogitsLoss()` | Logits have the same shape as floating-point labels. Labels are usually denoted as `0/1`. |

??? example "Cross entropy"
    ```python
    logits = torch.tensor([[2., 0., -1.], [0., 1., 3.]])
    labels = torch.tensor([0, 2], dtype=torch.long)

    loss = nn.CrossEntropyLoss()(logits, labels)
    pred = logits.argmax(dim=1)
    print(pred)  # tensor([0, 2])
    ```

    `CrossEntropyLoss` receives logits that have not been transformed using the softmax function. In the example above, the labels represent category indices, and one-hot encoding is not required. If probability labels are used, the shape, type, and meaning of the labels must also be adjusted accordingly.

    Likewise, do not apply sigmoid before `BCEWithLogitsLoss`. Apply it to the output only when you need probabilities.

!!! warning
    When the regression prediction is `[N, 1]` and the label is `[N]`, the result may be broadcast as `[N, N]`, rather than being compared one by one. Check the shape before calculating the loss.

### 4. Optimizer

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-2,
)
```

| optimizer | Common parameters |
| --- | --- |
| `SGD` | `lr`, `momentum`, `weight_decay` |
| `Adam` | `lr`, `betas`, `eps` |
| `AdamW` | `lr`, `betas`, `weight_decay`. Decoupling between weight decay and gradient update |

`lr` represents the learning rate, which needs to be adjusted based on the model, data, and batch size. The optimizer is responsible for updating the parameters, while the gradient is calculated by `backward()`.

---

## V. Differentiation

### 1. Computational graph

When there are tensors in the input that require differentiation, the derivative operations will be recorded in the computation graph.

```python
x = torch.tensor([1., 2., 3.], requires_grad=True)
loss = x.square().sum()
loss.backward()

print(loss.item())  # 14.0
print(x.grad)       # tensor([2., 4., 6.])
```

Here, it’s $L = \sum_i x_i^2$, so $\frac{\partial L}{\partial x_i} = 2x_i$.

- `requires_grad=True`: Tracking and derivative calculation.
- `backward()`: Calculated along the output direction, in the opposite direction of the diagram.
- `.grad`: This parameter is retained on leaf tensors that require gradient calculation, such as model parameters.
- When calling `backward()` with non-scalar output, it is necessary to provide a matching external gradient, or convert it to a scalar first.

### 2. Gradient accumulation

**The gradient is accumulated by default, and does not reset automatically.**

??? example "Differentiate repeatedly"
    ```python
    x = torch.tensor(2., requires_grad=True)

    (x * 3).backward()
    print(x.grad)  # tensor(3.)

    (x * 4).backward()  # Create a new computational graph.
    print(x.grad)      # tensor(7.)

    x.grad = None
    (x * 4).backward()
    print(x.grad)  # tensor(4.)
    ```

For regular training, the gradient is cleared before each batch. If you wish to accumulate the gradient over multiple batches, then update it after multiple batches have been processed. The scaling of the loss will be adjusted accordingly.

After one backpropagation, the intermediate caches in the graph will usually be released. In the next step of training, we can simply proceed with the forward pass again; there is no need to add `retain_graph=True` every time.

### 3. Reasoning/Inference

| Operation | Influence |
| --- | --- |
| `model.eval()` | The behavior when switching layers does not involve closing the gradient. |
| `torch.no_grad()` | Do not record the reverse computation graph to reduce memory overhead. |
| `torch.inference_mode()` | Suitable for pure reasoning, further reducing tracking overhead. |
| `x.detach()` | Allow a tensor to be detached from the computation graph while still sharing storage with the original tensor. |

```python
model.eval()
with torch.inference_mode():
    logits = model(torch.randn(4, 2))
    pred = logits.argmax(dim=1)
```

!!! tip
    Verification and inference usually require setting both `eval()` and the gradient cancellation feature. If the resulting tensor is also needed to participate in the subsequent gradient calculation, then `no_grad()` should be prioritized, as tensors created in the inference mode have additional restrictions.

---

## VI. Training

### 1. Loops

The following uses the same parameters as in the previous example: `MyModel` and `loader`.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MyModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for epoch in range(3):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        total_samples += y.size(0)

    print(f"Epoch {epoch + 1}: loss={total_loss / total_samples:.4f}")
```

**Cleanup step → Forward step → Loss calculation → Backward step → Update.**

The above is a regular single-label classification. The loss for each batch is calculated as the average of the samples in that batch. Therefore, this value is multiplied by the size of the batch before being accumulated. In this way, even when the size of the last batch is small, it will not be given the same weight as other batches.

### 2. Verification

The training set is used to update the parameters, while the validation set is used to select the model and adjust the parameters. The test set is used for the final evaluation. A regular validation cycle is different from cross-validation; in cross-validation, the division between training and validation sets is also rotated.

```python
@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total
```

It is also assumed here that the default average cross-entropy without any weighting or filtering is used, and the loader is not empty. If training continues after the verification, the `model.train()` needs to be reloaded.

### 3. Save

`state_dict` contains model parameters and persistent buffers, such as the statistics generated by BatchNorm. It does not include the implementation of the model itself.

```python
torch.save(model.state_dict(), "model.pth")

loaded_model = MyModel().to(device)
state = torch.load("model.pth", map_location=device, weights_only=True)
loaded_model.load_state_dict(state)
loaded_model.eval()
```

During loading, it is necessary to create structures that are identical to each other first. The value of `map_location` determines where the weights will be loaded, which facilitates switching between the CPU and GPU.

Continuing training after a break also requires saving the status of the optimizer, the number of iterations, etc.; if a scheduler or mixed-precision mode is used, the corresponding status should also be saved.

??? example "Breakpoint"
    ```python
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, "checkpoint.pth")

    checkpoint = torch.load(
        "checkpoint.pth", map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    start_epoch = checkpoint["epoch"] + 1
    ```

    Continue from `start_epoch`. To accurately reproduce the random process before the interruption, it’s necessary to preserve the state of the random number generator, etc.

---

## VII. Examples

??? example "MNIST"
    Use a two-layer fully connected network to recognize handwritten digits. It relies on `torch` and `torchvision`; save as a Python script for execution. The first run will download MNIST.

    The training set is split into `54000` training samples and `6000` validation samples. The best weights are saved based on the validation loss, and finally, the performance is evaluated on the test set.

    ```python title="mnist.py"
    from pathlib import Path

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, transforms


    class MNISTModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(28 * 28, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 10),
            )

        def forward(self, x):
            return self.net(x)


    def train_epoch(model, loader, criterion, optimizer, device):
        model.train()
        total_loss = 0.0
        total = 0

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        return total_loss / total


    @torch.inference_mode()
    def evaluate(model, loader, criterion, device):
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)

            total_loss += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        return total_loss / total, correct / total


    def main():
        torch.manual_seed(42)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint_path = Path("mnist_best.pth")

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])
        # ToTensor scales the pixels to the range [0, 1], and then maps them using (x - 0.5) / 0.5 to the range [-1, 1].
        # The 0.5 here represents the selected scaling parameter, not the actual mean and standard deviation of MNIST data.
        full_train = datasets.MNIST(
            "./data", train=True, download=True, transform=transform
        )
        test_set = datasets.MNIST(
            "./data", train=False, download=True, transform=transform
        )
        train_set, val_set = random_split(
            full_train, [54000, 6000],
            generator=torch.Generator().manual_seed(42),
        )

        train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=256, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

        model = MNISTModel().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        best_loss = float("inf")

        for epoch in range(5):
            train_loss = train_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)

            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(model.state_dict(), checkpoint_path)

            print(
                f"Epoch {epoch + 1}: train={train_loss:.4f}, "
                f"val={val_loss:.4f}, acc={val_acc:.2%}"
            )

        # Reconstruct the model, and select the weights that perform best in the validation set.
        best_model = MNISTModel().to(device)
        state = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
        best_model.load_state_dict(state)
        test_loss, test_acc = evaluate(
            best_model, test_loader, criterion, device
        )
        print(f"Test: loss={test_loss:.4f}, acc={test_acc:.2%}")

        # For individual images, the batch axis needs to be filled in: [1, 28, 28] → [1, 1, 28, 28].
        image, label = test_set[0]
        best_model.eval()
        with torch.inference_mode():
            logits = best_model(image.unsqueeze(0).to(device))
            prediction = logits.argmax(dim=1).item()
        print(f"Prediction: {prediction}, label: {label}")


    if __name__ == "__main__":
        main()
    ```

    When reviewing the code, check along the shape: `[N, 1, 28, 28] → [N, 784] → [N, 128] → [N, 10]`. The label is always `[N]`.

    When converting to own data, the main adjustments involve modifying the Dataset, preprocessing steps, input dimensions, and the number of categories. Using a fixed seed facilitates the verification of results, but this does not guarantee complete consistency across different devices and versions.

---
