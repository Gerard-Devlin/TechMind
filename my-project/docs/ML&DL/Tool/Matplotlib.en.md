---
icon: material/math-compass
---

[TOC]

---

## I. Install and import

```python
!pip install matplotlib
import matplotlib
```

---

## II. `PyPlot`

- The `plt()` function draws a line from the specified point.
- The first parameter is a series of coordinates for $x$, and the second parameter is a series of coordinates for $y$.

```python
import matplotlib.pyplot as plt
import numpy as np

x = np.array([1, 3])
y = np.array([4, 10])

plt.plot(x, y)
plt.show()
```

```python
# Wireless drawing
plt.plot(x, y, "o")
plt.show()
```

```python
# By default, points 0, 1, 2, 3, and 4 are all set to 0.
```

---

## III. Marking

### 1. Point label: `marker`

```python
plt.plot(x, y, marker="o")
plt.show()
```

??? success "Marking style"
    | marker                 | description                   |
    | ---------------------- | ----------------------------- |
    | `"."`                  | point                         |
    | `","`                  | pixel                         |
    | `"o"`                  | circle                        |
    | `"v"`                  | triangle_down                 |
    | `"^"`                  | triangle_up                   |
    | `"<"`                  | triangle_left                 |
    | `">"`                  | triangle_right                |
    | `"1"`                  | tri_down                      |
    | `"2"`                  | tri_up                        |
    | `"3"`                  | tri_left                      |
    | `"4"`                  | tri_right                     |
    | `"8"`                  | octagon                       |
    | `"s"`                  | square                        |
    | `"p"`                  | pentagon                      |
    | `"P"`                  | plus (filled)                 |
    | `"*"`                  | star                          |
    | `"h"`                  | hexagon1                      |
    | `"H"`                  | hexagon2                      |
    | `"+"`                  | plus                          |
    | `"x"`                  | x                             |
    | `"X"`                  | x (filled)                    |
    | `"D"`                  | diamond                       |
    | `"d"`                  | thin_diamond                  |
    | `"|"`                  | vline                         |
    | `"_"`                  | hline                         |
    | `0` (`TICKLEFT`)       | tickleft                      |
    | `1` (`TICKRIGHT`)      | tickright                     |
    | `2` (`TICKUP`)         | tickup                        |
    | `3` (`TICKDOWN`)       | tickdown                      |
    | `4` (`CARETLEFT`)      | caretleft                     |
    | `5` (`CARETRIGHT`)     | caretright                    |
    | `6` (`CARETUP`)        | caretup                       |
    | `7` (`CARETDOWN`)      | caretdown                     |
    | `8` (`CARETLEFTBASE`)  | caretleft (centered at base)  |
    | `9` (`CARETRIGHTBASE`) | caretright (centered at base) |
    | `10` (`CARETUPBASE`)   | caretup (centered at base)    |
    | `11` (`CARETDOWNBASE`) | caretdown (centered at base)  |

### 2. Line marker `linestyle`

| Line Syntax | description   |
| ----------- | ------------- |
| `'-'`       | Solid line    |
| `':'`       | Dotted line   |
| `'--'`      | Dashed line   |
| `'-.'`      | Dash-dot line |

### 3. Line color: `color`

| color | description |
| ----- | ----------- |
| b     | blue        |
| g     | green       |
| r     | red         |
| c     | cyan        |
| m     | magenta     |
| y     | yellow      |
| k     | black       |
| w     | white       |

### 4. Formatted Strings

```python
plt.plot(x, y, "marker | line | color")
plt.plot(x, y, "o:r")  # Red dashed line
plt.show()
```

### 5. Point size: `ms`

- `markersize` is abbreviated as `ms`.

### 6. Color code: `mec/mfc`

- `markeredgecolor` is abbreviated as `mec`.
- `markerfacecolor` is abbreviated as `mfc`.

!!! info
    The colors can all be represented in hexadecimal format.

---

## IV. Line

### 1. Line width: `linewidth`

- `linewidth` is abbreviated as `lw`.

### 2. Multiple lines

```python
y1 = np.array([2, 10, 23, 25])
y2 = np.array([3, 6, 34, 23])

plt.plot(y1, linestyle="-.")
plt.plot(y2, linestyle="-.")

plt.show()
```

---

## V. Tags

### 1. Title of horizontal and vertical coordinates

```python
plt.title("report")  # Chart title
plt.xlabel("date")  # horizontal axis
plt.ylabel("price")  # Ordinal axis

plt.show()
```

### 2. Chart title positioning

```python
plt.title("report", loc="left")  # The chart title should be centered on the left side.
```

---

## VI. Grid lines

- Parameters such as `linewidth`, `linestyle`, and `color` can also be set.

```python
plt.grid()
plt.grid(axis="y")
plt.grid(axis="x")
plt.grid(axis="both")
```

---

## VII. `subplot()`

```python
# Subplot 1
x = np.array([1, 2, 4, 3, 2])
y = np.array([1, 2, 3, 4, 5])
plt.subplot(1, 2, 1)  # One row, two columns. The first sub-chart.
plt.title("Plot 1")
plt.plot(x, y)

# Subplot 2
x = np.array([1, 2, 3, 3, 2])
y = np.array([1, 2, 3, 4, 5])
plt.subplot(1, 2, 2)  # One row, two columns. Second sub-chart
plt.title("Plot 2")
plt.plot(x, y)

plt.suptitle("Plot suptitle")  # General Title
plt.show()
```

---

## VIII. Scatter Plot `scatter()`

- Just change the sentence from `plt.plot` to `plt.scatter`.

### 1. Multiple groups

```python
# The first set of scattered points
x = np.array([5, 7, 8, 7, 2, 17, 2, 9, 4, 11, 12, 9, 6])
y = np.array([99, 86, 87, 88, 111, 86, 103, 87, 94, 78, 77, 85, 86])
plt.scatter(x, y, color='hotpink')

# The second set of scattered points
x = np.array([2, 2, 8, 1, 15, 8, 12, 9, 7, 3, 11, 4, 7, 14, 12])
y = np.array([100, 105, 84, 105, 90, 99, 90, 95, 94, 100, 79, 112, 91, 80, 85])
plt.scatter(x, y, color='#88c999')

plt.xlabel("X")
plt.ylabel("Y")
plt.grid(True)
plt.show()
```

### 2. Coloring individually

- The `color` parameter cannot be used. Only the `c` parameter can be used to specify a specific color for each point.

```python
x = np.array([5, 7, 8, 7, 2, 17, 2, 9, 4, 11, 12, 9, 6])
y = np.array([99, 86, 87, 88, 111, 86, 103, 87, 94, 78, 77, 85, 86])
colors = np.array([
    'red', 'green', 'blue', 'yellow', 'pink', 'black', 'orange',
    'purple', 'beige', 'brown', 'gray', 'cyan', 'magenta'
])

plt.scatter(x, y, c=colors)
plt.title("Muti-color plot")
plt.show()
```

### 3. Color map

- You can use the keyword parameter `cmap` with a color map to specify the color map. In this example, it is `'viridis'`, which is one of the **built-in color maps** available in Matplotlib.
- Additionally, it is necessary to create an array containing values (ranging from 0 to 100). Each point in the scatter plot corresponds to a value in this array.

```python
x = np.array([5, 7, 8, 7, 2, 17, 2, 9, 4, 11, 12, 9, 6])
y = np.array([99, 86, 87, 88, 111, 86, 103, 87, 94, 78, 77, 85, 86])

# The color value (numeric value) corresponding to each point, used for mapping in the colormap.
colors = np.array([0, 10, 20, 30, 40, 45, 50, 55, 60, 70, 80, 90, 100])

# Using colormap for color mapping
plt.scatter(x, y, c=colors, cmap='viridis')

# Add color bars.
plt.colorbar()

plt.title("color-bar")
plt.show()
```

### 4. Size, transparency

- The size is specified using the `s` parameter. The same item requires one `size` array, ensuring that the array length matches the `x,y` parameter.
- For transparency, use the `alpha` parameter.

```python
x = np.array([5, 7, 8, 7, 2, 17, 2, 9, 4, 11, 12, 9, 6])
y = np.array([99, 86, 87, 88, 111, 86, 103, 87, 94, 78, 77, 85, 86])
sizes = np.random.randint(100, size=x.size)

plt.scatter(x, y, alpha=0.3, s=sizes)

plt.show()
```

---

## IX. Bar chart `bar()`

- Just change the sentence from `plt.plot` to `plt.bar`.
- The `barh()` function is used to plot horizontal bar charts.
- The input parameters can still contain `color`, `width`, and `height`.

```python
x = np.array(["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13"])
y = np.array([99, 86, 87, 88, 111, 86, 103, 87, 94, 78, 77, 85, 86])

plt.bar(x, y)

plt.show()
```

---

## X. Histogram: `hist()`

```python
x = np.random.normal(0, 1, 100) # Normal distribution, with a mean of 0 and a variance of 1. 100 units will be generated.
print(x)

plt.hist(x)
plt.show()
```

---

## XI. Bar chart `pie()`

- The title passed in is `labels`.
- Starting angle: `startangle`. By default, it starts from the $x$ axis.

```python
y = np.array([35, 25, 25, 15])
nylabels = ["Apples", "Bananas", "Cherries", "Pears"]

plt.pie(y, labels=nylabels)

plt.show()
```

- Using `explode` can make a pie stand out.

```python
y = np.array([35, 25, 25, 15])
n_ylabels = ["Apples", "Bananas", "Cherries", "Pears"]
n_explode = [0, 0, 0.2, 0.3]

plt.pie(y, labels=n_ylabels, explode=n_explode, shadow=True) # Shadow parameters can be inputted.
plt.legend() # Legend/Illustration

plt.show()
```

---
