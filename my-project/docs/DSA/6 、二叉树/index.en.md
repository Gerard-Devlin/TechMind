<h1>
    Binary Trees
</h1>

[TOC]

---


## I. Definition

Trees: Non-linear data structures

Leaf node: A node that has no children.

- Trees can also be represented as recursive structures.

```mermaid
graph TD
    root --> Tr1
    root --> Tr2
    root --> Tr3
```

Depth: The number of edges starting from the root

Height: The number of edges from this node to the deepest leaf node

!!! info

    Maximum number of nodes: $n=2^{levels}-1$

    Perfect binary tree height: $\log_2{(n+1)}-1$

    Completely binary tree height: $[\log_2n]$

---

## II. Classification

### 1. Full binary tree

Every node layer is fully occupied.

### 2. Complete binary tree
![tree-binary-proper.svg](../../assets/images/DSA/tree-binary-proper.svg)


The last layer is missing

### 3. Degenerate binary tree

Each node **has only one** child node.

### 4. Perfect binary tree

A binary tree in which all leaf nodes have the same depth, and all non-leaf nodes have exactly two children is called a perfect binary tree.

![tree-binary-perfect.svg](../../assets/images/DSA/tree-binary-perfect.svg)

### 5. Balanced Binary Trees

One of the purposes of using a search tree is to reduce the time required for inserting, deleting, modifying, and searching nodes (insertions, deletions, and modifications all involve searching operations).

If the height of a binary search tree is $h$, the worst-case number of comparisons required to find a specific key is $h$. Therefore, the time complexity for searching is $O(h)$. When the tree is nearly balanced, $h=O(\log n)$, inserting, deleting, and searching all can be performed within $O(\log n)$ time units. Here, $n$ represents the total number of nodes in the tree.

However, $O(\log n)$ only holds true when the tree is well-balanced. In the worst case, a binary search tree can be reduced to a linked list. For example, if every node only has a right child, then the time complexity for insertion, deletion, modification, and search operations will all reduce to $O(n)$.

It can be observed that the complexity of operations is related to the height of the tree, which is denoted as $h$. This leads to the concept of balanced trees, where the balance of the tree is maintained through certain operations, thereby reducing the complexity of operations.

A common definition of balance for a binary search tree rooted at T requires the heights of the left and right subtrees of **every node** to differ by at most 1.


---

## III. Static/Dynamic Writing Style

!!! example

    === "static"

        ```c++
        struct tree {
          int v;
          int l, r;
        } tree[N];
        ```

    === "dynamic"

        ```c++
        struct Node {
          int data;
          Node * left;
          Node * right;
        };
        ```


---

## IV. Binary Search Tree

The time complexity for searching/inserting/deleting is $O(\log n)$.

- An empty tree is a binary search tree.
- If the left subtree of a binary search tree is not empty, then all the additional weights of the points on the left subtree are less than the value of the root node.
- If the right subtree of a binary search tree is not empty, then all the additional weights of the nodes on the right subtree must be greater than the value of the root node.
- The left and right subtrees of a binary search tree are both binary search trees.

Search process: The size of the root node is compared to determine whether to recursively process the left or right subtree (worst-case scenario: degenerating into a linked list).

### 1. Implementation

```c++
struct BstNode {
	int data;
	BstNode* left;
	BstNode* right;
};
BstNode* RootPtr = NULL;
```

```c++
#include <bits/stdc++.h>
using namespace std;
struct BstNode {
    int data;
    BstNode *left;
    BstNode *right;
};

BstNode *GetNewNode(int data) {
    BstNode *newNode = new BstNode();
    (*newNode).data = data;
    (*newNode).left = (*newNode).right = NULL;
    return newNode;
}

BstNode *Insert(BstNode *root, int data) {
    if (root == NULL) {
        root = GetNewNode(data);
        return root;
    } else if (data <= root->data) {
        root->left = Insert(root->left, data);
    } else {
        root->right = Insert(root->right, data);
    }
    return root;
}

bool Search(BstNode *root, int data) {
    if (root == NULL)
        return false;
    else if (root->data == data)
        return true;
    else if (root->data > data)
        return Search(root->left, data);
    else
        return Search(root->right, data);
}
int main() {
    BstNode *rootPtr = NULL;
    rootPtr = Insert(rootPtr, 15);
    rootPtr = Insert(rootPtr, 10);
    rootPtr = Insert(rootPtr, 20);
    int number;cin >> number;
    if (Search(rootPtr, number))
        cout << "Found\n";
    else
        cout << "Not Found\n";
}
```

---

### 2. Maximum value/Minimum value

```c++
/* Iterative */
int FindMin(BstNode *root) {
    if (root == NULL) {
        cout << "The tree is empty\n";
        return -1;
    }
    BstNode *current = root;
    // Traverse the left subtree until the leftmost node is found.
    while ((*current).left != NULL) {
        current = (*current).left;
    }
    return (*current).data;
}

/* Recursion */
int FindMin(BstNode *root) {
    if (root == NULL) {
        cout << "The tree is empty\n";
        return -1;
    } else if (root->left == NULL) {
        return root->data;
    }
    return (FindMin(root->left));
}
```

---

### 3. Height

- The **height of the tree**: the number of edges in the longest path (to the leaf node)
- The **depth** of a node: The number of edges that connect the root node to that node.

```c++
int FindHeight(BstNode *root) {
    if (root == NULL) {
        return -1;
        // Since the returned value is max(leftHeight, rightHeight) + 1, the null node is represented by -1.
        // In this case, when the node has no left or right child nodes, its height is 0.
    }
    return max(FindHeight(root->left), FindHeight(root->right)) + 1;
}
```

---

### 4. Determine whether it is a binary search tree

```c++
/* It’s easy to understand, but the efficiency of traversing all nodes is low. */
bool isSubtreeLesser(BstNode *root, int value) {
    if (root == NULL) {
        return true;
    }
    if (root->data <= value
        && isSubtreeLesser(root->left, value)
        && isSubtreeLesser(root->right, value)) {
        return true;
    } else {
        return false;
    }
}
bool isSubtreeGreater(BstNode *root, int value) {
    if (root == NULL) {
        return true;
    }
    if (root->data > value
        && isSubtreeGreater(root->left, value)
        && isSubtreeGreater(root->right, value)) {
        return true;
    } else {
        return false;
    }
}

bool IsBST(BstNode *root) {
    if (isSubtreeLesser(root->left, root->data)
        && isSubtreeGreater(root->right, root->data)
        && IsBST(root->left)
        && IsBST(root->right)) {
        return true;
    } else {
        return false;
    }
}
```

```c++
/* More efficient */
// A helper function to check whether a binary tree is a Binary Search Tree (BST).
// The parameters minValue and maxValue are used to limit the value range of the current node.
bool IsBstUtil(Node* root, int minValue, int maxValue) {
    // An empty tree is considered a valid BST.
    if (root == NULL) return true;

    // The current node must meet the following conditions: The value is within the range (minValue, maxValue).
    // At the same time, recursively check whether the left and right subtrees meet the BST conditions.
    if (root->data > minValue && root->data < maxValue
        && IsBstUtil(root->left, minValue, root->data)   // All nodes in the left subtree must be less than root->data.
        && IsBstUtil(root->right, root->data, maxValue)) // All nodes in the right subtree must be greater than root->data.
        return true;
    else
        return false; // If the BST conditions are violated, return false.
}

// The main function calls the auxiliary function, and sets the initial allowable value range to the minimum and maximum value of the integer type.
bool IsBinarySearchTree(Node* root) {
    return IsBstUtil(root, INT_MIN, INT_MAX);
}
```

!!! tip
    We can also check the **inorder traversal**. In a binary search tree with distinct keys, this sequence must be **strictly increasing**.

---

### 5. Balanced Binary Trees

- Prerequisite: Binary search tree
- For any node:

$$
Balancing factors=|Left subtree height-Right subtree height|\leq 1
$$

- Operations: **Left rotation, Right rotation**
    - Left-handed: The left-handed child becomes a right-handed one after the conflict.
    - Right-handed rotation: The conflicted right side becomes the left side.


---

## V. Traversal

### 1. Breadth-First → Level Traversal

!!! tip
    Effectively utilize the queue structure. The root node is placed in the queue, and then the child nodes at the head of the queue are also included in the queue.

```c++
void LevelOrder(BstNode *root) {
    if(root == NULL) {return;}
    queue<BstNode *> q;
    q.push(root);
    while(!q.empty()) {
        BstNode *current = q.front();
        cout << current->data << " ";
        if(current->left != NULL) {q.push(current->left);}
        if(current->right != NULL) {q.push(current->right);}
        q.pop();
    }
}
```

- Time complexity: $O(1)$
- Space complexity: $O(n),O(1)$

---

### 2. Depth-First Traversal

!!! info

    Time complexity: $O(n)$

!!! bug

    Given preorder and postorder traversal, it’s impossible to determine the inorder traversal of a binary tree; the inorder traversal must be known.

![round.png](../../assets/images/DSA/round.png)

- Preorder Traversal
    - **First, the root node; then, the left subtree; and finally, the right subtree.**
    ```c++
      void PreOrder(BstNode *root) {
          if (root == NULL) {
              return;
          }
          cout << root->data << " "; // We first visit the root node, so we perform pre-order traversal.
          PreOrder(root->left);
          PreOrder(root->right);
      }
    ```
    - ![tree-basic-preorder.svg](../../assets/images/DSA/tree-basic-preorder.svg)
- Preorder traversal
    - Visit the left subtree, **then the root**, then the right subtree
    ```c++
      void InOrder(BstNode *root) {
          if (root == NULL) {
              return;
          }
          InOrder(root->left);
          cout << root->data << " "; // Inorder Traversal
          InOrder(root->right);
      }
    ```
    - ![tree-basic-inorder.svg](../../assets/images/DSA/tree-basic-inorder.svg)
- Backward (Root) Order Traversal
    - First, the left subtree; then, the right subtree. **Finally, the root node**.
    ```c++
      void PostOrder(BstNode *root) {
          if (root == NULL) {
              return;
          }
          PostOrder(root->left);
          PostOrder(root->right);
          cout << root->data << " "; // Postorder Traversal
      }
    ```
    - ![tree-basic-postorder.svg](../../assets/images/DSA/tree-basic-postorder.svg)

---

## VI. The storage structure of the tree

### 1. Parent representation method

Sequential array, where the array elements represent the array indices of the parent nodes

### 2. Methods of expressing children

### 3. Method for expressing siblings

- **Binary linked list**

!!! tip

    Tree → Binary Tree

    - Each layer has its own connection lines.
      - Prune, turn right 45°

    Binary tree → tree

    - The right child of the left child is connected to the parent node. Remove the line that originally connected the right child to the parent node.

    Forest → Binary Tree

    - Every tree becomes a binary tree.
      - The roots are connected together

    Binary tree → Forest

    - Cut off all the right child lines to create multiple binary trees.
      - Binary tree becomes a tree

---

## Example

### Example 6. Binary Tree Traversal

Problem description

There is a binary tree with $n\ (n\leq10^6)$ nodes, where the root node is numbered $1$. Provide the child node numbers for each node; if a node has no children, then the corresponding number is `0`.

After constructing the tree, output its preorder, inorder, and postorder traversal results in sequence.

Input format

The first line contains an integer $n$, which represents the number of nodes.

After <u>, there is a row $n$. In the $i$th row, there are two integers $l$ and $r$, which represent the IDs of the left and right child nodes of node $i$, respectively. If $l=0$ is used, it indicates there is no left child node; the same applies to $r=0$. </u>

Output format

Output three lines, with $n$ numbers per line, separated by spaces.

The first line represents the preorder traversal of this binary tree.

The second line represents the in-order traversal of this binary tree.

The third line represents the post-order traversal of this binary tree.

Example

Sample input

```
7
2 7
4 0
0 0
0 3
0 0
0 5
6 0
```

Sample output

```
1 2 4 3 7 6 5
4 3 2 1 6 5 7
3 4 2 5 6 7 1
```

```c++
#include <bits/stdc++.h>
using namespace std;

const int N = 1e5 + 10;

struct tree {
    int value;//Node value
    int left, right;//The left subtree and the right subtree
} tr[N];

void Preorder(int u) {
    if (u == 0)
        return;//If the node is empty, it will return an empty result.
    cout << u << " ";//Output node value
    Preorder(tr[u].left);//Recursively traverse the left subtree
    Preorder(tr[u].right);//Recursively traversing the right subtree
}

void Inorder(int u) {
    if (u == 0)
        return;
    Inorder(tr[u].left);
    cout << u << " ";
    Inorder(tr[u].right);
}

void Postorder(int u) {
    if (u == 0)
        return;
    Postorder(tr[u].left);
    Postorder(tr[u].right);
    cout << u << " ";
}

int main() {
    int n;
    cin>>n;

    for (int i = 1; i <= n; i++) {//Note that since the minimum value of a tree starts from 1, the value of i also needs to range from 1 to n.
        int a, b;
        cin >> a >> b;//Enter the left subtree and the right subtree.
        tr[i].value = i;//Node value
        tr[i].left = a;//Left Subtree
        tr[i].right = b;//Right Subtree
    }

    Preorder(1);//Preorder Traversal
    cout<<endl;
    Inorder(1);//Inorder Traversal
    cout<<endl;
    Postorder(1);//Postorder Traversal
    cout<<endl;
}

```

---

### E.g.7[NOIP2004 General Group] FBI Tree

Problem description

We can categorize strings composed of 0s and 1s into three types: strings entirely composed of 0s are called B strings, strings entirely composed of 1s are called I strings, and strings that contain both 0s and 1s are called F strings.

An FBI tree is a binary tree with three types of nodes, F, B, and I. Given a binary string of length $2^N$, $S$, we can construct an FBI
tree $T$ recursively as follows.

1. The root node of $T$ is $R$, and its type is the same as that of the string $S$.
2. If the length of $S$ exceeds $1$, split $S$ into equal left and right halves $S_1$ and $S_2$. Use the left half $S_1$ to build the left subtree of $R$, $T_1$.
   Construct the right subtree $T_2$ for $R$, using the right substring $S_2$.

Given a binary string of length $2^N$, build an FBI tree as described above and print its **<u>postorder</u>** traversal.

Input format

The first row contains an integer $N(0 \le N \le 10)$,

The second line is a 01 string with a length of $2^N$.

Output format

A string, which represents the post-order traversal sequence of the FBI tree.

Example

Sample input

```
3
10001011
```

Sample output

```
IBFBBBFIBFIIIFF
```

Hint:

For the data of $40\%$, $N \le 2$;

For all the data, $N \le 10$.

Question 3 of the NOIP2004 Popularization Group

```c++
#include <bits/stdc++.h>
using namespace std;

const int N = 1e4 + 10;
int n;
string s;
int Ls(int p) { return 2 * p; }     // Left son
int Rs(int p) { return 2 * p + 1; } // Right son

struct tree {
    char ch;
    int l, r;
} tr[N];

void build(int p, int l, int r) {
    // Termination conditions
    if (l == r) {
        if (s[l - 1] == '0') {
            tr[p].ch = 'B';
        } else {
            tr[p].ch = 'I';
        }
        return;
    }
    int mid = (l + r) / 2; // Cutting strings
    // Left and right strings
    tr[p].l = Ls(p);
    tr[p].r = Rs(p);
    // Recursion
    build(Ls(p), l, mid);
    build(Rs(p), mid + 1, r);
    if (tr[Ls(p)].ch == 'B' && tr[Rs(p)].ch == 'B') {
        tr[p].ch = 'B';
    } else if (tr[Ls(p)].ch == 'I' && tr[Rs(p)].ch == 'I') {
        tr[p].ch = 'I';
    } else {
        tr[p].ch = 'F';
    }
}
// Postorder Traversal
void post(int p) {
    if(p==0) return;
    if (tr[p].l)
        post(tr[p].l);
    if (tr[p].r)
        post(tr[p].r);
    cout << tr[p].ch;
}

int main() {
    cin >> n >> s;
    int len = pow(2, n);
    build(1, 1, len);

    post(1);
    cout << endl;
}
```

---

### E.g. The width of a binary tree

The algorithm calculates the maximum width of a binary tree. The maximum width of a binary tree refers to the maximum number of nodes at any level of the tree.

Input: The binary tree is created in pre-order arrangement, with dummy nodes denoted by #.

Output: A positive integer N, representing the maximum width of the binary tree.

Example

Sample input

```
11111##11####1#11##1##11#11###1#1##
```

Sample output

```
5
```

```c++
#include <bits/stdc++.h>
using namespace std;

int MaxSize = 0;
struct binaryTree {
    char data;
    binaryTree *left;
    binaryTree *right;

    binaryTree(char val) : data(val), left(nullptr), right(nullptr) {} // Constructor, with the parameter passed in being char. Initialize data, and set left and right to nullptr.
};

// Create a binary tree. Take the string s and the index index as input, and return a pointer to the root node.
binaryTree *createTree(const string &s, int &index) {
    if (index >= s.size()) // The index exceeds the length of the string, resulting in a null pointer.
        return nullptr;

    if (s[index] == '#') { // The character pointed to by the index is '#', indicating an empty node.
        index++;
        return nullptr;
    }

    binaryTree *root = new binaryTree(s[index++]); // The character pointed to by the index is not '#', indicating a non-empty node. A new node is created. This is done using the constructor.
    root->left = createTree(s, index);
    root->right = createTree(s, index);
    return root;
}

void levelOrder(binaryTree *root) {
    if (root == nullptr) // Empty trees
        return;

    queue<binaryTree *> q; // Note: The data type is binaryTree*.
    q.push(root);

    while (!q.empty()) {
        int levelSize = q.size(); // Number of nodes in the current layer

        MaxSize = max(MaxSize, levelSize); // Update the maximum width

        for (int i = 0; i < levelSize; ++i) {
            binaryTree* node = q.front();
            q.pop();

            // Only process nodes at this level, and add nodes at the next level to the queue.
            if (node->left)
                q.push(node->left);
            if (node->right)
                q.push(node->right);
        }
    }

    cout << endl;
}

int main() {
    string s;
    cin >> s;
    int index = 0;
    binaryTree *root = createTree(s, index);
    levelOrder(root);

    cout << MaxSize << endl;
    return 0;
}
```

---

### E.g. Binary Tree Parent-Child Representation

Given a tree’s nodes in **level order** from root to leaves and the degree of each node

(Input values go from left to right in each level). Please write down the algorithm for constructing a **child-brother linked list** for this tree structure.

Read a positive integer N giving the number of nodes. Each of the next N lines contains two space-separated numbers representing **a node and its degree**.

If the tree has M leaves, output M lines in preorder. **Each line gives one path from the root to a leaf**.

Example

Sample input

```
10
R 3
A 2
B 0
C 1
D 0
E 0
F 3
G 0
H 0
K 0
```

Sample output

```
R-A-D
R-A-E
R-B
R-C-F-G
R-C-F-H
R-C-F-K
```

```c++
#include <bits/stdc++.h>
using namespace std;
struct treeNode {
    char data;
    treeNode *firstChild;   // The first child
    treeNode *rightSibling; // Right brother
};

// Create a tree node
// Create a tree node and return a pointer to that node.
treeNode *createTree(char data) {
    // Create a new node and allocate memory space for it.
    treeNode *root = new treeNode;
    // Assign the data field of the node to the passed parameter.
    root->data = data;
    // Set the first child node and the right sibling node of the node to NULL.
    root->firstChild = root->rightSibling = NULL;
    // Pointer to the newly created node
    return root;
}

// Incorrect interface. Insertion cannot be performed, as the insertion position is unknown.
// treeNode *insertTree(treeNode *root,char data) {
// }

// Build the tree based on the input
treeNode *buildTree(int N, vector<pair<char, int>> &inputs) {
    if (N == 0) {
        return nullptr;
    }
    vector<treeNode *> nodes;
    for (int i = 0; i < N; ++i) {
        nodes.push_back(createTree(inputs[i].first));
    }

    queue<treeNode *> q; // Since the input is in a level-order traversal format, a queue structure is used.
    q.push(nodes[0]);    // Root Node
    int idx = 1;         // Current node index

    for (int i = 0; i < N && idx < N; ++i) {
        int degree = inputs[i].second; // The degree of a node
        treeNode *parent = nodes[i];   // Parent Node

        treeNode *prev = nullptr;
        for (int j = 0; j < degree; ++j) {
            if (prev == nullptr)
                parent->firstChild = nodes[idx]; // If prev is empty, it means it’s the first child.
            else
                prev->rightSibling = nodes[idx]; // Otherwise, it’s the right brother.

            prev = nodes[idx];  // Update prev
            q.push(nodes[idx]); // Add the current node to the queue.
            idx++;              // Update the index
        }
    }
    return nodes[0];
}

void preOrder(treeNode *root) {
    if (root == NULL) {
        return;
    }
    cout << root->data << "-";
    preOrder(root->firstChild);
    preOrder(root->rightSibling);
}

void printPaths(treeNode *root, string path) {
    if (!root) // Empty node, return directly
        return;

    path += root->data; // Add the current node to the path.

    if (root->firstChild == nullptr) {
        // It’s a leaf. The output path is…
        for (int i = 0; i < path.size() - 1; i++) {
            cout << path[i] << "-"; // Except for the last node, there is a “-” following all the other nodes.
        }
        cout << path[path.size() - 1]; // There should be no“-” after the last node.
        cout << endl;
    } else {
        // Traverse all children
        treeNode *child = root->firstChild;
        while (child) {
            printPaths(child, path);
            child = child->rightSibling;
        }
    }
}

int main() {
    treeNode *root = nullptr;
    int N;
    cin >> N;
    vector<pair<char, int>> inputs(N);

    for (int i = 0; i < N; i++) {
        cin >> inputs[i].first >> inputs[i].second;
    }

    root = buildTree(N, inputs);
    preOrder(root); // General preorder traversal
    cout << endl;
    printPaths(root, "");
}
```

---
