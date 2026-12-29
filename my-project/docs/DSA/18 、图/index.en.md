# Graph

[TOC]

---

## I. Basic concepts

- It consists of nodes and edges that connect the nodes. A graph is a **network** composed of nodes and edges.

- Represent $G(V, E)$ as a binary pair. "Vertices" represents vertices, and "Edge" represents edges.
- The number of edges associated with a vertex is called the **degree** of that vertex.

### 1. Directed/undirected graphs

| terminology | Explanation |
| ---------------------------------- | ------------------------------------------------ |
| Undirected Graph | The sides have no direction; in other words, $(u, v)$ and $(v, u)$ are the same side. |
| Directed Graph / Digraph | There is a direction; that is, $(u, v)$ indicates the direction from $u$ to $v$. |

### 2. Sparse graph/Dense graph

| terminology | Explanation |
|-------------------|----------------------------------------|
| Sparse Graph | If the number of edges in a graph is **much smaller** than the square of the number of its vertices, that is, $E \ll V^2$ |
| Dense Graph | If the number of edges in a graph is **close to** the square of its number of vertices, that is, $E \approx V^2$ |

!!! info
    There is no strict mathematical definition for sparse graphs and dense graphs.

### 3. Simple Graph

| terminology | Explanation |
|--------------------|-------------------------------------------------|
| Loop (self-loop) | For the edge $e = (u, v)$ in $E$, if $u = v$, then $e$ is considered a self-loop. |
| Multiple edges | If there are two identical elements (edges) $e_1, e_2$ in the set $E$, they are referred to as duplicate edges. |
| Simple graph | If a graph contains no self-loops or duplicate edges, it is called a simple graph. In a simple undirected graph with at least two vertices, there must be nodes with the same degree. |
| Multigraph | If a diagram contains self-loops or duplicate edges |

!!! tip
    $$
    E_{\max} =
    \begin{cases}
    V \times (V - 1), & \text{Directed Graph} \\
    \frac{V \times (V - 1)}{2}, & \text{Undirected Graph}
    \end{cases}
    $$

---

## II. Path

- **Trail**: For a path $w$, if the elements of $e_1, e_2, \ldots, e_k$ are pairwise distinct, then $w$ can be called a “trail”.

- **Path** (also known as **simple path**): For a trace $w$, if the sequence of points it connects contains pairs of distinct midpoints, then $w$ can be considered a path.

- **Cycle/Ring** (also known as **Simple Circuit**): For a circuit $w$, if $v_0 = v_k$ is the only pair of points that appears repeatedly in the sequence of points, then $w$ can be referred to as a cycle.

---

## III. Connectivity

- **Undirected Graph**: ==Connection==. For any two vertices, there exists a path connecting them.
- **Directed graph** ==Strong connections==. For every pair of vertices $u$ and $v$, there must be paths from $u$ to $v$ and from $v$ to $u$.

---
