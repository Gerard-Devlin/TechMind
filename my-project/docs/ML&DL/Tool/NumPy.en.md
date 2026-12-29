---
icon: simple/numpy
---

[TOC]

---

## I. Quick reference

```bash
python -m pip install numpy
```

```python
import numpy as np
```

The following lines can be checked individually. In the example, `a` and `b` represent arrays, while `axis=-1` indicates the last axis.

### 1. Create

| Operation | Syntax | Description |
| --- | --- | --- |
| Create from sequence | `np.array([1, 2, 3])` | Create arrays from a list or tuple |
| Specified type | `np.array([1, 2], dtype=np.float32)` | Created the `float32` array. |
| Try to reuse the data as much as possible. | `np.asarray(data)` | Avoid copying when the input is already a valid array. |
| All zeros / All ones | `np.zeros((2, 3))` / `np.ones((2, 3))` | The shape is `(2, 3)`. |
| Specify the filling value. | `np.full((2, 3), 5)` | All elements are `5`. |
| Unit matrix | `np.eye(3)` | The shape is `(3, 3)`. |
| Arithmetic sequence | `np.arange(0, 10, 2)` | Left closed, right open. Result: `0, 2, 4, 6, 8` |
| equidistant points | `np.linspace(0, 1, 5)` | It includes both ends, with a total of `5` points. |
| Grid coordinates | `np.meshgrid(x, y, indexing="xy")` | Generate the grid based on the coordinate axes. |
| Reference array | `np.zeros_like(a)` / `np.ones_like(a)` | Inherits shapes and types by default |
| Randomizer | `rng = np.random.default_rng(42)` | Recommended random number entry |
| Uniform random numbers | `rng.random((2, 3))` | Range: `[0, 1)` |
| Standard normal distribution | `rng.standard_normal((2, 3))` | Mean: `0`, Variance: `1` |
| Random integer | `rng.integers(0, 10, size=(2, 3))` | Range: `[0, 10)` |

!!! tip
    Floating-point arithmetic sequences are more suitable for use with `linspace`. `arange(0, 1, 0.1)` is affected by floating-point errors, so the number of elements and the value at the end may not be what you expect.

### 2. Attr

| Operation | Syntax | Description |
| --- | --- | --- |
| Shape | `a.shape` | Tuples composed of axis lengths |
| Dimension | `a.ndim` | Number of axes |
| Number of elements | `a.size` | The product of all axis lengths |
| Data Types | `a.dtype` | Such as `int64`, `float32` |
| Number of bytes per single element | `a.itemsize` | The number of bytes occupied by each element |
| Total number of bytes | `a.nbytes` | The number of bytes occupied by array data |
| Step length | `a.strides` | One byte across for each axis forward |
| Transpose | `a.T` | Invert all axes; swap rows and columns in a two-dimensional context |

### 3. Index

| Operation | Syntax | Description |
| --- | --- | --- |
| Select row/column | `a[0]` / `a[:, 0]` | For a two-dimensional array, it refers to the first row and first column. |
| Slicing | `a[:, 1:3]` | Select the rows `1` and `2`. |
| Retention dimensions | `a[0:1]` | Take the first item, but keep the `0` axis. |
| Reverse direction | `a[::-1]` | In reverse order along the first axis |
| Interval value | `a[::2]` | Take one every other one. |
| Specify the subscript | `a[[0, 2]]` | Fancy index. Select the item at `0` and `2`. |
| Itemized coordinates | `a[[0, 1], [2, 0]]` | Select `a[0, 2]` and `a[1, 0]`. |
| Boolean filtering | `a[a > 0]` | Return a one-dimensional array of all positive elements |
| Condition selection | `np.where(a > 0, a, 0)` | Positive numbers are retained, while the rest are set to zero. |
| Non-zero coordinates | `np.argwhere(a != 0)` | Each row is a set of coordinates. |
| Extract value based on axis | `np.take(a, indices, axis=0)` | Select multiple positions along the specified axis |
| Extract values line by line | `np.take_along_axis(a, idx, axis=1)` | `idx` matches the shape of the result. |

!!! tip
    When multiple conditions are combined, use `&`, `|`, and `~`. Each comparison should be enclosed in parentheses, e.g., `(a > 0) & (a < 1)`. Do not use Python’s `and` or `or` for this purpose.

### 4. Reshaping

| Operation | Syntax | Description |
| --- | --- | --- |
| Change the shape | `a.reshape(2, -1)` | Automatically calculate for one-dimensional cases, with the total number of elements remaining unchanged. |
| Flatten | `a.ravel()` | Return to the view as much as possible. |
| Copy and flatten | `a.flatten()` | It always returns a copy. |
| Increase in dimensions | `np.expand_dims(a, axis=0)` | Inserted a segment of length `1` at the `0` axis. |
| Abbreviation for adding dimensions | `a[:, None]` | Add one more axis at the end. |
| Delete single dimension | `np.squeeze(a, axis=1)` | The length of the `1` axis must be `1`. |
| Exchange of two axes | `np.swapaxes(a, 0, 1)` | Exchange the specified axis |
| Adjusting the axis order | `a.transpose(0, 2, 1)` | Specify the new axis order. |
| Moving axis | `np.moveaxis(a, 0, -1)` | Move the `0` axis to the end. |
| Broadcast view | `np.broadcast_to(a, (4, 3))` | Broadcast to the target shape. Usually, it’s read-only. |
| Repeat element by element | `np.repeat(a, 3, axis=0)` | Each element repeats along the axis. |
| Horizontally repeat the entire object | `np.tile(a, (2, 3))` | Flatten the entire array |

### 5. Concatenation

| Operation | Syntax | Description |
| --- | --- | --- |
| Splice along the original axis | `np.concatenate([a, b], axis=0)` | Except for the splicing axis, the other shapes are identical. |
| Stack along the new axis | `np.stack([a, b], axis=0)` | The shapes of the input arrays must be the same. |
| Longitudinal splicing | `np.vstack([a, b])` | Splicing of two-dimensional arrays along the rows |
| Lateral splicing | `np.hstack([a, b])` | Splicing of two-dimensional arrays along columns |
| Components of a column | `np.column_stack([x, y])` | Treat the one-dimensional array as a column |
| Average segmentation | `np.split(a, 3, axis=0)` | It must be able to divide equally. |
| Non-average segmentation | `np.array_split(a, 3, axis=0)` | Allow different lengths for each segment. |

### 6. Operation

| Operation | Syntax | Description |
| --- | --- | --- |
| Elementary operation | `a + b`, `a - b`, `a * b`, `a / b` | The shapes are identical or can be broadcasted together. |
| Divisible / Remainder | `a // b` / `a % b` | Calculate element by element |
| Power / Root | `a ** 2` / `np.sqrt(a)` | Please pay attention to the range of values for square root calculation. |
| Index/Logarithm | `np.exp(a)` / `np.log(a)` | The real number logarithm requires positive input values. |
| Absolute value | `np.abs(a)` | Absolute value of each element |
| truncation range | `np.clip(a, 0, 1)` | Limited to `[0, 1]` |
| Round off to the nearest whole number | `np.round(a, 2)` | Retain two decimal places |
| Elementary-wise extreme values | `np.maximum(a, b)` / `np.minimum(a, b)` | Compare corresponding elements |
| Matrix multiplication | `a @ b` / `np.matmul(a, b)` | It also supports batch broadcasting. |
| Vector dot product | `np.vdot(a, b)` | After flattening, the complex numbers are conjugated. The first parameter remains unchanged. |
| Outer product | `np.outer(a, b)` | The outer product of two vectors |
| Einstein summation | `np.einsum("bnd,bd->bn", a, b)` | Use index notation to specify multiplication and summation. |

### 7. Statistics

| Operation | Syntax | Description |
| --- | --- | --- |
| Summation / Average | `a.sum(axis=0)` / `a.mean(axis=0)` | Simplification along the specified axis |
| Retained axis | `a.mean(axis=0, keepdims=True)` | The reduced axis is retained with a length of `1`. |
| extreme value | `a.min(axis=0)` / `a.max(axis=0)` | Extract the extreme values along the specified axis |
| Extreme value subscript | `a.argmin(axis=0)` / `a.argmax(axis=0)` | Return to the location |
| Variance / Standard Deviation | `a.var(ddof=0)` / `a.std(ddof=0)` | Default divided by `N` |
| median | `np.median(a, axis=0)` | More robust towards outliers |
| Quantile | `np.quantile(a, [0.25, 0.5, 0.75])` | Calculate the specified cut-off point |
| Addition / Multiplication | `a.cumsum(axis=0)` / `a.cumprod(axis=0)` | Cumulative along the axis |
| Sorting | `np.sort(a, axis=-1)` | Returning the sorted replicas |
| Sorting index | `np.argsort(a, axis=-1)` | Returning the sorted original index |
| Top k items | `np.partition(a, k - 1)[:k]` | No guarantee for the first `k` items are ordered internally |
| Remove duplicates | `np.unique(a)` | The default return value is a sequence of unique values. |
| Counting | `values, counts = np.unique(a, return_counts=True)` | Unique values and their occurrences |
| Any / All | `(a > 0).any()` / `(a > 0).all()` | Logical reduction |

### 8. Judgment

| Operation | Syntax | Description |
| --- | --- | --- |
| Compare element by element | `a == b` | Return a boolean array |
| The arrays are completely identical. | `np.array_equal(a, b)` | The shape and elements are both the same. |
| The floating-point approximation is the same. | `np.allclose(a, b)` | Allow for relative and absolute errors |
| Whether it includes NaN. | `np.isnan(a)` | Check element by element |
| Is it a finite value? | `np.isfinite(a)` | Excluded: `NaN` and positive/negative infinity |
| Ignore NaN and calculate the mean value | `np.nanmean(a, axis=0)` | A warning will be issued and the result will be returned as NaN when all values are NaN. |
| Replace the abnormal value | `np.nan_to_num(a)` | Replace NaN and positive/negative infinity. |
| Collections include | `np.isin(a, values)` | Determine whether an element is present in the collection. |

### 9. Conversion

| Operation | Syntax | Description |
| --- | --- | --- |
| Change the type | `a.astype(np.float32)` | Normally, a new array is returned. |
| Translate the list | `a.tolist()` | Convert to a nested Python list. |
| Take the scalar value | `a.item()` | An array can only have one element. |
| Copying | `a.copy()` | Copying arrays and underlying data |
| Written to `.npy` | `np.save("data.npy", a)` | Save a single array |
| Read `.npy` | `np.load("data.npy", allow_pickle=False)` | Read a single array |
| Written to `.npz` | `np.savez_compressed("data.npz", x=a, y=b)` | Save multiple named arrays and compress them |
| Text writing | `np.savetxt("data.csv", a, delimiter=",")` | Save the two-dimensional numerical table of rules |
| Text reading | `np.loadtxt("data.csv", delimiter=",")` | Read the text value of the rule |

---

## II. Arrays

### 1. Shape

`ndarray` is a multi-dimensional array composed of elements of the same type. Scalars, vectors, and matrices are simply arrays with different dimensions.

| Data | Common shapes | Meaning |
| --- | --- | --- |
| Scalars | `()` | Single value |
| vector | `(D,)` | `D` elements |
| Form/Table | `(N, D)` | `N` rows, `D` columns |
| Image | `(H, W, C)` | Height, width, and channel |
| Batch | `(N, H, W, C)` | Batch, height, width, channel |

```python
a = np.array([[1, 2, 3], [4, 5, 6]])

print(a.shape)  # (2, 3)
print(a.ndim)   # 2
print(a.size)   # 6
```

The array must be a regular rectangular shape. Nested lists with rows of different lengths cannot directly form a regular numerical array. They should be filled in and saved separately, or explicitly used with `dtype=object`.

### 2. Type

| Type | Common uses |
| --- | --- |
| `np.bool_` | Masking, conditional judgment |
| `np.int32` / `np.int64` | Integer, category number |
| `np.float32` | Machine learning, memory-efficient numerical computing |
| `np.float64` | NumPy’s default floating-point type, used in general scientific computations |
| `np.complex64` / `np.complex128` | Complex number calculation |
| `np.str_` | Fixed-length Unicode string |

When performing mixed operations involving integers and floating-point numbers, NumPy will determine the result type based on the type conversion rules. When memory and precision are important, it is necessary to explicitly specify `dtype`.

```python
a = np.array([1, 2, 3], dtype=np.float32)
b = a.astype(np.float64)

print(a.dtype)  # float32
print(b.dtype)  # float64
```

!!! warning
    The range of integer types is limited, and overflow may occur. For example, the commonly used value `uint8` in images can only represent values between `0` and `255`. Before performing subtraction or multiplication, it’s necessary to convert the values to a wider integer or floating-point type.

### 3. Axis

`axis` refers to the axis that has been reduced or processed. The shape of a two-dimensional array is `(Okay, list/items)`:

- `axis=0`: Eliminate the row axis; calculate for each column.
- `axis=1`: Eliminate the column axes; calculate for each row separately.

??? example "mean value"
    ```python
    a = np.array([[1., 2., 3.], [4., 5., 6.]])

    print(a.mean())        # 3.5
    print(a.mean(axis=0))  # [2.5 3.5 4.5], average for each column
    print(a.mean(axis=1))  # [2.5.] The average for each row
    ```

    `keepdims=True` will retain the eliminated axis for a length of `1`, making it easier for subsequent broadcasts.

### 4. Copies

The memory behaviors of assignment, slicing, and fancy indexing are different:

| Operation | Results |
| --- | --- |
| `b = a` | Another variable name in the same array |
| `b = a[1:3]` | The basic slices are usually views, and the data is shared. |
| `b = a[[1, 3]]` | The fancy index returns a copy. |
| `b = a[a > 0]` | Boolean index returns a copy |
| `b = a.copy()` | Explicitly create independent copies |
| `b = a.reshape(...)` | It could be a view, or it could be a copy. |

??? example "view"
    ```python
    a = np.array([1, 2, 3, 4])
    view = a[1:3]
    copy = a[[1, 2]]

    view[0] = 99
    copy[1] = 88

    print(a)     # [ 1 99  3  4]
    print(copy)  # [ 2 88]
    ```

    You can use `np.shares_memory(a, b)` to check whether two arrays definitely share the same memory space. When you need to modify data without affecting the original array, simply use `copy()`.

---

## III. Index

### 1. Slicing

```python
a = np.arange(12).reshape(3, 4)

print(a[1, 2])    # 1st row, 2nd column
print(a[0])       # In the first line, the shape is (4,).
print(a[:, 0])    # In the first column, the shape is listed as (3,).
print(a[:2, 1:])  # The first two rows, column 1 to the end
print(a[..., -1]) # The last element of the last axis
```

Integer indices will eliminate the corresponding axes, while slicing will retain the axes. The shape of `a[0]` is `(4,)`, and the shape of `a[0:1]` is `(1, 4)`.

### 2. Fancy indexing

An integer array can select multiple positions at once.

```python
a = np.arange(12).reshape(3, 4)

rows = a[[2, 0]]
items = a[[0, 2], [1, 3]]  # [a[0, 1], a[2, 3]]
block = a[np.ix_([0, 2], [1, 3])]

print(rows.shape)   # (2, 4)
print(items.shape)  # (2,)
print(block.shape)  # (2, 2)
```

`a[[0, 2], [1, 3]]` refers to the coordinate extraction pair by pair. If you want to select the rectangular area formed by the combination of rows and columns, use `np.ix_`.

### 3. Mask

```python
a = np.array([-2, -1, 0, 1, 2])
mask = (a >= 0) & (a <= 1)

print(a[mask])               # [0 1]
print(np.where(mask, a, -1)) # [-1 -1  0  1 -1]
print(np.where(mask)[0])     # [2 3]
```

- `a[mask]`: Filtering element; the results usually become one-dimensional.
- `np.where(condition, x, y)`: Choose one from the two options at the same position. Keep the shape after broadcasting.
- `np.where(condition)` returns a tuple of indices, one per axis. For coordinates, `argwhere` is easier to read.

### 4. Assign value

```python
a = np.arange(6)
a[a % 2 == 0] = -1
print(a)  # [-1  1 -1  3 -1  5]
```

Boolean mask assignment will directly modify the original array. The right side can be a scalar value, or an array that matches the number of selected elements.

!!! warning
    Chain indexes tend to generate temporary copies. If you need to modify the original array, it’s better to perform the modification in one go, such as using `a[rows, cols] = value`.

---

## IV. Shape

### 1. Reshaping

```python
a = np.arange(24).reshape(2, 3, 4)

b = a.reshape(2, -1)       # (2, 12)
c = a.transpose(0, 2, 1)   # (2, 4, 3)
d = np.moveaxis(a, 0, -1)  # (3, 4, 2)
```

**Reshape changes the shape. Transpose changes the axis order.** To convert an image from `HWC` to `CHW`, use `a.transpose(2, 0, 1)`. A simple reshape will mix up the data.

`-1` appears at most once, and is automatically calculated by NumPy based on the total number of elements. `reshape` does not guarantee that data will be copied or shared; its memory behavior should not be relied upon.

### 2. Increase or decrease

```python
a = np.zeros((3, 4))

print(a[None, ...].shape)                     # (1, 3, 4)
print(a[..., None].shape)                     # (3, 4, 1)
print(np.expand_dims(a, axis=(0, -1)).shape)  # (1, 3, 4, 1)
```

`None` is equivalent to `np.newaxis`. `squeeze` only deletes the axis with length `1`:

```python
x = np.zeros((1, 3, 1))
print(np.squeeze(x).shape)          # (3,)
print(np.squeeze(x, axis=0).shape)  # (3, 1)
```

!!! warning
    Directly `squeeze()` will delete all axes with a length of `1`. If an axis has a specific meaning, specify `axis` clearly.

### 3. Concatenation

??? example "Splicing and Stacking"
    ```python
    a = np.zeros((2, 3))
    b = np.ones((2, 3))

    print(np.concatenate([a, b], axis=0).shape)  # (4, 3)
    print(np.concatenate([a, b], axis=1).shape)  # (2, 6)
    print(np.stack([a, b], axis=0).shape)        # (2, 2, 3)
    print(np.stack([a, b], axis=1).shape)        # (2, 2, 3)
    ```

    `concatenate` is connected along the existing axis; `stack` creates a new axis. Although the shapes of the last two items are similar, the position and meaning of the new axis are different.

### 4. Broadcasting

When performing element-wise operations on two arrays, the comparison starts from the rightmost side. The corresponding dimensions must satisfy any of the following conditions:

- The lengths are the same;
- One of them has a length of `1`;
- If a certain side does not have this dimension, handle it according to `1`.

??? example "Standardization"
    ```python
    x = np.array([[1., 10.], [3., 20.], [5., 30.]])
    mean = x.mean(axis=0, keepdims=True)  # (1, 2)
    std = x.std(axis=0, keepdims=True)    # (1, 2)
    z = (x - mean) / std                  # (3, 2)
    ```

    `(3, 2)` and `(1, 2)` can be broadcasted, and the mean and standard deviation will be applied to each row.

    `(3, 2)` and `(3,)` cannot be broadcasted, as the rightmost `2` is not compatible with `3`. If you want to assign a value to each row, you can set the latter to `(3, 1)`.

Broadcasting usually doesn’t actually copy smaller arrays, but the result can still be quite large. For example, subtracting `(10000, 1, 3)` from `(1, 10000, 3)` results in `(10000, 10000, 3)`. It’s important to consider the memory requirements when dealing with such situations.

---

## V. Operation

### 1. Vectorization

The core approach in NumPy is to apply operations to the entire array.

```python
a = np.arange(1000000)
b = a * 2 + 1
```

This is more concise than executing Python loops element by element, and it’s usually also faster. Operations that can be expressed using broadcasting or ufuncs should be written as array operations whenever possible.

### 2. ufunc

`np.add`, `np.sqrt`, `np.exp`, etc., are universal functions, also known as **ufuncs**. They support broadcasting, type processing, and axis-based reduction.

```python
a = np.array([1., 2., 3.])
b = np.array([4., 5., 6.])

print(np.add(a, b))              # [5. 7. 9.]
print(np.add.reduce(a))          # 6.0
print(np.add.accumulate(a))      # [1. 3. 6.]
print(np.add.outer(a, b).shape)  # (3, 3)
```

In cases where zero values, overflows, or illegal values are encountered, temporary handling methods can be set:

```python
with np.errstate(divide="ignore", invalid="ignore"):
    result = np.log(np.array([1., 0., -1.]))
```

### 3. Sorting

```python
a = np.array([30, 10, 20, 10])

print(np.sort(a))                        # [10 10 20 30]
print(np.argsort(a))                     # [1 3 2 0]
print(np.unique(a))                      # [10 20 30]
print(np.unique(a, return_counts=True))  # (values, counts)
```

To find the `k`-th smallest element or the `k` smallest elements, you can skip the full sort.

```python
a = np.array([8, 2, 5, 1, 9, 3])
k = 3
smallest = np.partition(a, k - 1)[:k]
print(np.sort(smallest))  # [1 2 3]
```

### 4. Missing values

In floating-point arrays, the symbol `NaN` is commonly used to represent missing values.

```python
a = np.array([1., np.nan, 3., np.inf])

print(np.isnan(a))
print(np.isfinite(a))
print(np.nanmean(a[:3]))  # 2.0
clean = np.nan_to_num(a, nan=0.0, posinf=1e6, neginf=-1e6)
```

`NaN` is not equal to itself, so do not use `a == np.nan` for comparison. Integer arrays cannot directly store `NaN`; they need to be converted to floating-point numbers, or other boolean mask records can be used to indicate missing values.

---

## VI. Random numbers

It is recommended to create a separate `Generator` for the new code:

```python
rng = np.random.default_rng(42)
```

| Operation | Syntax |
| --- | --- |
| `[0, 1)` is evenly distributed. | `rng.random((2, 3))` |
| `[low, high)` is evenly distributed. | `rng.uniform(low, high, size)` |
| Standard Normal Distribution | `rng.standard_normal(size)` |
| Normal distribution | `rng.normal(mean, std, size)` |
| Random integer | `rng.integers(low, high, size)` |
| Bernoulli experiment | `rng.binomial(1, p, size)` |
| Random selection | `rng.choice(a, size=3, replace=False)` |
| Disrupt in place | `rng.shuffle(a)` |
| Return to the disordered copy | `rng.permutation(a)` |

??? example "Divide the data"
    ```python
    rng = np.random.default_rng(42)
    indices = rng.permutation(100)

    train_idx = indices[:80]
    val_idx = indices[80:90]
    test_idx = indices[90:]
    ```

    The same seeds and call order usually result in the same sequence, which facilitates the review of the experiment. Do not repeatedly use the same seed within a function to recreate the generator; otherwise, the same samples will be used each time.

---

## VII. Linear Algebra

### 1. Multiplication

```python
a = np.array([[1., 2.], [3., 4.]])
b = np.array([[5., 6.], [7., 8.]])

print(a * b)  # Elementary multiplication
print(a @ b)  # Matrix multiplication
```

`matmul` multiplies matrices along the last two dimensions and broadcasts the preceding batch dimensions.

### 2. Equation

Linear equation $Ax=b$ uses `solve`:

```python
A = np.array([[3., 1.], [1., 2.]])
b = np.array([9., 8.])
x = np.linalg.solve(A, b)

print(x)                       # [2. 3.]
print(np.allclose(A @ x, b))   # True
```

When the vector on the right side is known, it is more accurate and efficient to solve directly, rather than calculating `np.linalg.inv(A) @ b` first.

### 3. Decomposition

| Operation | Syntax | Description |
| --- | --- | --- |
| norm | `np.linalg.norm(a)` | The two-dimensional Frobenius norm is calculated by default. |
| Determinant | `np.linalg.det(a)` | Matrix determinant |
| Matrix rank | `np.linalg.matrix_rank(a)` | Numerical rank |
| Eigen decomposition | `values, vectors = np.linalg.eig(a)` | General matrix |
| Symmetric Eigendecomposition | `values, vectors = np.linalg.eigh(a)` | Symmetric or complex Hermitian matrix |
| Singular Value Decomposition | `u, s, vh = np.linalg.svd(a, full_matrices=False)` | $A=U\Sigma V^H$ |
| Least squares | `coef, *_ = np.linalg.lstsq(X, y, rcond=None)` | Seeking the solution for the fixed or deficient systems |

For symmetric matrices, it is advisable to use `eigh` first. This method utilizes the structure of the matrix to return real eigenvalues, and it is generally more stable.

---

## VIII. Reading and writing

### 1. Binary

NumPy’s native format preserves the shape and data types of the data.

```python
a = np.arange(12).reshape(3, 4)

np.save("array.npy", a)
loaded = np.load("array.npy", allow_pickle=False)
```

Multiple arrays can be stored in the same file:

```python
np.savez_compressed(
    "dataset.npz",
    features=a,
    labels=np.array([0, 1, 0]),
)

with np.load("dataset.npz", allow_pickle=False) as data:
    features = data["features"]
    labels = data["labels"]
```

### 2. Text

```python
np.savetxt("array.csv", a, delimiter=",", fmt="%d")
loaded = np.loadtxt("array.csv", delimiter=",", dtype=np.int64)
```

- `loadtxt`: Suitable for field rules, pure numerical text without missing values;
- `genfromtxt`: Can handle missing values, but the rules are relatively complex.
- Table headers, mixed-type data, dates, and other types of table data are generally better handled using pandas.

### 3. Printing

```python
np.set_printoptions(
    precision=3,
    suppress=True,
    linewidth=100,
    threshold=1000,
)
```

`precision` controls the display precision, and does not change the actual values in the array. `suppress=True` should avoid using scientific notation to represent smaller numbers.

---

## IX. Instances

??? example "Standardization"
    Standardize each feature individually, and handle the constant column with a standard deviation of `0`.

    ```python
    import numpy as np

    x = np.array([
        [1., 10., 5.],
        [3., 20., 5.],
        [5., 30., 5.],
    ])

    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    safe_std = np.where(std == 0, 1, std)
    z = (x - mean) / safe_std

    print(z.mean(axis=0))
    print(z.std(axis=0))
    ```

    After subtracting the mean from the constant columns, the result is always `0`. Setting the divisor to `1` can prevent division by zero. In real machine learning tasks, the mean and standard deviation are calculated only using the training set, and then applied to the validation and test sets.

??? example "Distance"
    Calculate the square Euclidean distance between each point and each center, and find the nearest center.

    ```python
    import numpy as np

    points = np.array([[0., 0.], [2., 1.], [5., 4.]])  # (N, D)
    centers = np.array([[0., 1.], [4., 4.]])           # (K, D)

    diff = points[:, None, :] - centers[None, :, :]    # (N, K, D)
    distance2 = np.sum(diff ** 2, axis=-1)              # (N, K)
    nearest = np.argmin(distance2, axis=1)              # (N,)

    print(distance2)
    print(nearest)
    ```

    Here, the dimension is increased twice, allowing `(N, 1, D)` and `(1, K, D)` to be broadcasted as `(N, K, D)`. When `N` and `K` are very large, the intermediate array will also be quite large, requiring block-based calculations.

??? example "Regression"
    Fitted the data to a linear model using the least squares method. $y=wx+b$

    ```python
    import numpy as np

    x = np.array([0., 1., 2., 3., 4.])
    y = np.array([1.1, 2.9, 5.2, 7.0, 9.1])

    design = np.column_stack([x, np.ones_like(x)])
    w, b = np.linalg.lstsq(design, y, rcond=None)[0]
    prediction = design @ np.array([w, b])
    mse = np.mean((prediction - y) ** 2)

    print(f"w={w:.3f}, b={b:.3f}, mse={mse:.4f}")
    ```

    `column_stack` combines the input and constant `1` to form the design matrix; `lstsq` directly calculates the least squares solution, without the need for manual inversion of the matrix.

---
