<h1>
    DFS
</h1>

[TOC]

---
## I. Common approaches

!!! note
    Essence: Recursion

## II. Pruning

- Feasibility pruning

---

## Example

### E.g.35 Maze

Problem description

Given a maze with a size of $N \times M$ squares, there are $T$ obstacles in the maze. You cannot pass through these obstacles.

In the maze, there are four directions of movement: up, down, left, and right. Only one cell can be moved at a time. The data ensures that there are no obstacles at the starting point.

Given the starting point and ending coordinates, each square can be visited at most once. How many ways are there to reach from the starting point to the ending point?

Input format

The first row contains three positive integers: $N,M,T$, which represent the length and width of the maze, as well as the total number of obstacles.

The second line contains four positive integers $SX,SY,FX,FY$. The starting coordinates are $SX,SY$ and the ending coordinates are $FX,FY$.

In the next row, there are $T$ rows in total. Each row contains two positive integers, representing the coordinates of the obstacles.

Output format

The total number of routes that can be taken from the starting coordinate to the ending coordinate.

Example

Sample input

```
2 2 1
1 1 2 2
1 2
```

Sample output

```
1
```

Hint:

For the data of $100\%$, $1 \le N,M \le 5$, $1 \le T \le 10$, $1 \le SX,FX \le n$, $1 \le SY,FY \le m$.

```c++
#include <bits/stdc++.h>
using namespace std;
int n, m, t, ans, g[10][10];

int dir[4][2] = {{0, 1},
                 {1, 0},
                 {-1, 0},
                 {0, -1}}; // Direction array, representing the four directions: up, down, left, and right.
int SX, SY, EX, EY;
bool vis[10][10];
void dfs(int x, int y) {
    if (x == EX && y == EY) {
        ans++;
        return;
    }
    for (int i = 0; i < 4; i++) {
        int nx = x + dir[i][0];
        int ny = y + dir[i][1];
        if (nx < 1 || nx > n ||
            ny < 1 || ny > m ||
            g[nx][ny] == 1 ||
            vis[nx][ny] == 1)
            continue;
        vis[nx][ny] = 1; // Mark the point as visited.
        dfs(nx, ny);     // Recursively call the depth-first search function
        vis[nx][ny] = 0; // Backward traversal, cancel the marker
    }
}
int main() {
    cin >> n >> m >> t;
    cin >> SX >> SY >> EX >> EY;

    for (int i = 1; i <= t; i++) {
        int x, y;
        cin >> x >> y;
        g[x][y] = 1;
    }
    vis[SX][SY] = 1;
    dfs(SX, SY); // Call the depth-first search function.
    cout << ans << endl;
}
```

---

### E.g. 36 Permutation Problems

Problem description

Output all unique permutations of the natural numbers from $1$ to $n$, which are the full permutations of $n$. It is required that no duplicate numbers should appear in any of the resulting sequences.

Input format

An integer: $n$.

Output format

All unique digit sequences composed of $1 \sim n$, one sequence per line.

Each number is reserved with a width of $5$ fields.

Example

Sample input

```
3
```

Sample output

```
    1    2    3
    1    3    2
    2    1    3
    2    3    1
    3    1    2
    3    2    1
```

Hint:

$1 \leq n \leq 9$.

=== "DFS"
    ```c++
    #include <bits/stdc++.h>
    using namespace std;
    int n, cnt, num[10];
    bool vis[10];
    void dfs(int k) {
        if (k == n) {
            for (int i = 1; i <= n; i++) {
                cout << "    " << num[i];
            }
            cout << endl;
            return;
        }
        for (int i = 1; i <= n; i++) {
            if (vis[i] == 0) {
                vis[i] = 1;
                num[++cnt] = i;
                dfs(k + 1);
                vis[i] = 0;
                cnt--;
            }
        }
    }
    int main() {
        cin >> n;
        dfs(0);
        return 0;
    }
    ```
=== "next_permutation"
    ```c++
	#include <bits/stdc++.h>
	using namespace std;
	int main() {
		int n;
		cin >> n;
		int arr[n + 1];
		for (int i = 1; i <= n; i++) {
			arr[i] = i;
		}

		do {
			for (int i = 1; i <= n; i++) {
				cout << "    " << arr[i];
			}
			cout << endl;
		} while (next_permutation(arr + 1, arr + 1 + n));
	}
	```

---

### E.g.37 Maximum Connectivity

Problem description:

Xiaolan has a digital matrix with 30 rows and 60 columns. Each number in the matrix is either 0 or 1.

Sample input

```
110010000011111110101001001001101010111011011011101001111110
010000000001010001101100000010010110001111100010101100011110
001011101000100011111111111010000010010101010111001000010100
101100001101011101101011011001000110111111010000000110110000
010101100100010000111000100111100110001110111101010011001011
010011011010011110111101111001001001010111110001101000100011
101001011000110100001101011000000110110110100100110111101011
101111000000101000111001100010110000100110001001000101011001
001110111010001011110000001111100001010101001110011010101110
001010101000110001011111001010111111100110000011011111101010
011111100011001110100101001011110011000101011000100111001011
011010001101011110011011111010111110010100101000110111010110
001110000111100100101110001011101010001100010111110111011011
111100001000001100010110101100111001001111100100110000001101
001110010000000111011110000011000010101000111000000110101101
100100011101011111001101001010011111110010111101000010000111
110010100110101100001101111101010011000110101100000110001010
110101101100001110000100010001001010100010110100100001000011
100100000100001101010101001101000101101000000101111110001010
101101011010101000111110110000110100000010011111111100110010
101111000100000100011000010001011111001010010001010110001010
001010001110101010000100010011101001010101101101010111100101
001111110000101100010111111100000100101010000001011101100001
101011110010000010010110000100001010011111100011011000110010
011110010100011101100101111101000001011100001011010001110011
000101000101000010010010110111000010101111001101100110011100
100011100110011111000110011001111100001110110111001001000111
111011000110001000110111011001011110010010010110101000011111
011110011110110110011011001011010000100100101010110000010011
010011110011100101010101111010001001001111101111101110011101
```

If it is possible to move from one position marked as 1 to another position marked as 1 by moving up, down, or left/right, then the two positions are said to be connected. All positions that are connected to a certain position marked as 1 (including that position itself) form a connected component.

Could you please tell me the size of the largest connected component in the matrix?

```c++
#include <bits/stdc++.h>
using namespace std;
int n = 30, m = 60, ans, t;
char g[100][100];
bool vis[100][100];
int dir[4][2] = {{0, 1}, {1, 0}, {-1, 0}, {0, -1}};
void dfs(int x, int y) {
    t++;
    for (int i = 0; i < 4; i++) {
        int nx = x + dir[i][0];
        int ny = y + dir[i][1];
        if (nx < 1 || nx > n ||
            ny < 1 || ny > m ||
            g[nx][ny] == '0' ||
            vis[nx][ny] == 1) {
            continue;
        }
        vis[nx][ny] = 1;
        dfs(nx, ny);
    }
}

int main() {
    for (int i = 1; i <= n; i++) {
        scanf("%s", g[i] + 1);
    }
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            if (g[i][j] == '1' && vis[i][j] == 0) {
                t = 0;
                vis[i][j] = 1;
                dfs(i, j);
                ans = max(ans, t);
            }
        }
    }
    cout << ans;
}
```

---

### Example 38. [USACO 1.5] Eight Queens (Checker Challenge)

Problem description

A chessboard of the type $6 \times 6$ consists of six pieces placed on the board, with each row, column, and each diagonal line (including all parallel lines of the two main diagonals) having at most one piece.

![P1215.png](../assets/images/DSA/P1215.png)

The layout above can be described by the sequence $2\ 4\ 6\ 1\ 3\ 5$. Entry $i$ gives the position of a piece in row $i$, as shown below.

Row number: $1\ 2\ 3\ 4\ 5\ 6$

Row number: $2\ 4\ 6\ 1\ 3\ 5$

This is just one possible arrangement of the pieces. Please write a program to find all possible arrangements of the pieces.  
And output them using the above sequence method. The results will be sorted in dictionary order.  
Please output the first $3$ solutions. The last line represents the total number of solutions.

Input format

One positive integer per row: $n$. This indicates that the chessboard has a size of $n \times n$.

Output format

The first three lines represent the first three solutions. The two numbers for each solution are separated by a space. The fourth line contains only one number, which represents the total number of solutions.

Example

Sample input

```
6
```

Sample output

```
2 4 6 1 3 5
3 6 2 5 1 4
4 1 5 2 6 3
4
```

Hint:

【Data Range】  
Regarding the data of $100\%$, $6 \le n \le 13$.

```c++
#include <bits/stdc++.h>
using namespace std;
int n, ans, flag = 3, g[20][20];
bool check(int x, int y) {
    for (int i = 1; i < x; i++)
        if (g[i][y])
            return false;
    int num = 1;
    for (int i = x - 1; i >= 1; i--) {
        if (y - num >= 1 && g[i][y - num])
            return false;
        if (y + num <= n && g[i][y + num])
            return false;
        num++;
    }
    return true;
}
void dfs(int k) {
    if (k == n + 1) {
        ans++;
        if (flag >= 1) {
            flag--;
            for (int i = 1; i <= n; i++)
                for (int j = 1; j <= n; j++) {
                    if (g[i][j])
                        cout << j << " ";
                }
            cout << endl;
        }
        return;
    }
    for (int i = 1; i <= n; i++) {
        g[k][i] = 1;
        if (check(k, i))
            dfs(k + 1);
        g[k][i] = 0;
    }
}
int main() {
    cin >> n;
    dfs(1);
    cout << ans << endl;
    return 0;
}
```

---

### E.g.39 Kitten Climbing the Mountain

Problem description

Freda and Rainbow raised $N(N\le 18)$ kittens. One day, the kittens decided to climb a mountain. After going through many hardships, they finally reached the top of the mountain. But exhausted, they no longer wanted to walk back down the mountain.

Freda and rainbow must pay to bring the kittens down by cable car. Each car carries at most $W$. The $N$ kittens weigh $C_1,C2,\dots C_N$. Their combined weight in a car cannot exceed $W(1\le C_i,W \le 10^8)$. Each car costs $1$ dollars. What is the minimum cost to transport all $N$ kittens downhill?

Input format

The first line contains two integers separated by a space, namely $N$ and $W$.
Next, there is one integer in each line of $N$. The integer in the $i+1$th line represents the weight of the $i$nd kitten, which is denoted as $C_i$.

Output format

Determine how many dollars are required at least, which in turn means how many cable cars are needed at minimum.

Example

Sample input

```
5 1996
1
2
1994
12
29
```

Sample output
