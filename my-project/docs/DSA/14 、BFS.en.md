<h1>
    BFS
</h1>

[TOC]

---

## I. Template

```c++
queue <Type> Q;
Q.push(initial_state);
while(!Q.empty()){
	Type u=Q.front(); Q.pop();
	for(Enumerate all reachable next states){
		if(can_enqueue(next_state)){
			Q.push(state); //Maintain certain necessary information
		}
	}
}
```

---

## Example

### E.g. 40 horses’ traversal

Problem description

There is a chessboard with a total of $n \times m$ squares. There is a knight at the point $(x, y)$. You need to calculate how many moves at least are required for the knight to reach any point on the chessboard.

Input format

The input consists of four integers on one line, which are $n, m, x, y$.

Output format

For a matrix of $n \times m$, it represents the minimum number of steps a horse needs to take to reach a certain point (if it cannot reach that point, then $-1$ should be output).

Example

Sample input

```
3 3 1 1
```

Sample output

```
0    3    2  
3    -1   1  
2    1    4
```

Hint:

Data size and agreements

For all test points, ensure that $1 \leq x \leq n \leq 400$ and $1 \leq y \leq m \leq 400$ are met.

```c++
#include <bits/stdc++.h>
using namespace std;
const int N = 405;
struct node {
    int x, y;
    int s; // How many steps have been taken?
};
int g[N][N];
int dir[8][2] = {{-1, -2},
                 {-2, -1},
                 {-2, 1},
                 {-1, 2},
                 {1, 2},
                 {2, 1},
                 {2, -1},
                 {1, -2}}; // 8 directions
int x, y, n, m;
queue<node> q;
int main() {
    cin >> n >> m >> x >> y;
    memset(g, -1, sizeof(g)); // Make all array elements equal to -1. It’s also possible to use a two-layer loop, but other values cannot be used (it will cause errors).
    g[x][y] = 0;
    q.push({x, y, 0});
    while (!q.empty()) {
        node now = q.front();
        q.pop();
        int x = now.x, y = now.y, s = now.s; // Read the front element of the queue
        for (int i = 0; i <= 7; i++) {
            int nx = x + dir[i][0];
            int ny = y + dir[i][1];
            if (nx < 1 || nx > n || ny < 1 || ny > m || g[nx][ny] != -1)
                continue;            // Crossing the boundary or having already crossed it
            g[nx][ny] = s + 1;       // Record the number of steps taken
            q.push({nx, ny, s + 1}); // Enqueue
        }
    }
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            cout << g[i][j] << " ";
        }
        cout << endl;
    }
}
```

---

### E.g.41 Strange elevator

Problem description

Hehe, one day I had a dream. In my dream, I saw a very strange kind of elevator. On each floor of the building, the elevator could stop. And on the $i$th floor ($1 \le i \le N$), there was a number $K_i$ ($0 \le K_i \le N$). The elevator had only four buttons: “Up”, “Down”, “Left”, and “Right”. The number of floors that can be reached by pressing these buttons is equal to the number indicated by the corresponding button. Of course, if the desired floor isn’t available, the corresponding button will not work. For example, $3, 3, 1, 2, 5$ represents $K_i$ ($K_1=3$, $K_2=3$, …), starting from the $1$th floor. On the $1$th floor, pressing “Up” will take you to the $4$th floor. Pressing “Down” won’t work, because there is no $-2$th floor. So, how many times do you need to press the buttons to go from the $A$th floor to the $B$th floor?

Input format

Two lines in total.  

The first row contains three positive integers separated by spaces, representing $N, A, B$ ($1 \le N \le 200$, $1 \le A, B \le N$).

In the second row, there are $N$ non-negative integers separated by spaces, representing $K_i$.

Output format

One line, which represents the minimum number of key presses. If this cannot be achieved, then `-1` will be output.

Example

Sample input

```
5 1 5
3 3 1 2 5
```

Sample output

```
3
```

Hint:

Regarding the data of $100 \%$, $1 \le N \le 200$, $1 \le A, B \le N$, and $0 \le K_i \le N$.

There are a total of $16$ test points in this question. The first $15$ test points each carry $6$ points, and the last test point carries $10$ points.

```c++
#include <bits/stdc++.h>
using namespace std;
int N, A, B, w[205];

struct node {  // Define a structure to store elements in the queue.
    int floor; // Current Floor
    int time;  // Time required to reach the current floor
};

queue<node> q; // Define a queue for breadth-first search.
bool vis[205]; // Define a boolean array to indicate whether a certain level has been visited before.

int main() {
    cin >> N >> A >> B;
    for (int i = 1; i <= N; i++) {
        cin >> w[i];
    }

    q.push({A, 0}); // Add the starting floor to the queue, and initialize the time to 0.
    vis[A] = 1;     // Mark the starting floor as visited

    while (!q.empty()) {      // When the queue is not empty, the process continues in a loop.
        node now = q.front(); // Get the first element of the queue
        q.pop();              // Remove this element from the queue.
        int f = now.floor;  
        int t = now.time;  

        if (f == B) {  // If the current floor is the target floor
            cout << t; // The time required for the output to reach the target floor
            return 0;  // End the program
        }
        // Try to jump upwards.
        if (f + w[f] <= N && vis[f + w[f]] == 0) { // If it’s possible to jump upwards, and the target floor has not been accessed yet.
            vis[f + w[f]] = 1;                     // Mark as visited
            q.push({f + w[f], t + 1});             // Add the new floor to the queue, and increase the time accordingly.
        }
        // Try to jump down.
        if (f - w[f] >= 1 && vis[f - w[f]] == 0) { // If it’s possible to jump down, and the target floor hasn’t been accessed yet.
            vis[f - w[f]] = 1;                     // Mark as visited
            q.push({f - w[f], t + 1});             // Add the new floor to the queue, and increase the time accordingly.
        }
    }
    cout << -1 << endl; // If the queue is empty, it indicates that the target floor cannot be reached. The output will be -1.
    return 0;
}
```

---

### E.g.42 [Lanqiao Cup 2018 Province AB] Global Warming

Problem description

You have a photo of a certain sea area $N \times N$ pixels in size. `.` represents the ocean, while `#` represents land. The example is as follows:

```
.......
.##....
.##....
....##.
..####.
...###.
.......
```

Among them, the land connected in the four directions of “up, down, left, and right” forms an island. For example, in the above image, there are $2$ islands.

Due to global warming causing sea levels to rise, scientists predict that in the coming decades, areas near the edges of islands will be submerged by seawater. Specifically, if a land pixel is adjacent to the ocean (either horizontally or vertically, within a four-pixel neighborhood), it will be submerged.

For example, the sea area in the above image will look like this in the future:

```
.......
.......
.......
.......
....#..
.......
.......
```

Please calculate: According to the scientists' predictions, how many islands in the photo will be completely submerged?

Input format

The first line contains an integer $N$. $(1 \le N \le 1000)$.

The following $N$ row and $N$ column represents a photo of a sea area.

The photo ensures that the pixels in the $1$ row, $1$ column, $N$ row, and $N$ column are all of the ocean's color.

Output format

An integer represents the answer.

Example

Sample input

```
7
.......
.##....
.##....
....##.
..####.
...###.
.......
```

Sample output

```
1
```

Hint:

Time limit: 1 second, 256M

```c++
#include <bits/stdc++.h>
using namespace std;
const int N = 1e3 + 10;
struct node {
    int x, y;
};
int dir[4][2] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
char g[N][N];
bool vis[N][N];
int n, ans;
int bfs(int sx, int sy) {
    queue<node> q;
    q.push({sx, sy});
    vis[sx][sy] = 1;
    bool flag = 0;
    while (!q.empty()) {
        node now = q.front();
        q.pop();
        int x = now.x, y = now.y;
        if (g[x + 1][y] == '#' && g[x - 1][y] == '#' && g[x][y + 1] == '#' && g[x][y - 1] == '#')
            flag = 1;
        for (int i = 0; i <= 3; i++) {
            int nx = x + dir[i][0];
            int ny = y + dir[i][1];
            if (nx < 1 || nx > n || ny < 1 || ny > n || vis[nx][ny] || g[nx][ny] == '.')
                continue;
            vis[nx][ny] = 1;
            q.push({nx, ny});
        }
    }
    if (flag == 1)
        return false;
    else
        return true;
}
int main() {
    cin >> n;
    for (int i = 1; i <= n; i++)
        scanf("%s", g[i] + 1);
    for (int i = 1; i <= n; i++)
        for (int j = 1; j <= n; j++) {
            if (g[i][j] == '#' && vis[i][j] == 0) {
                if (bfs(i, j))
                    ans++;
            }
        }
    cout << ans << endl;
    return 0;
}
```

---

### E.g.43 Nine-square arrangement

Problem description

As shown in the following nine-square grid, there are number cards from 1 to 8 placed in the squares, with one square left empty. The cards in the squares adjacent to the empty space can be moved into that empty space. After several such moves, the situation depicted in Figure 2 can be achieved.

![eg43.png](../assets/images/DSA/eg43.png)

We denote the situation shown in the above diagram as: 12345678.

Record the situation in the following figure as: 123.46758

![eg43(2).png](../assets/images/DSA/eg43%282%29.png)

Obviously, the numbers are recorded in the order from top to bottom, from left to right. Spaces are represented by periods.

The task requires finding out how many moves are needed at least to reach the destination, given the initial and final states of the nine-square grid. If it is impossible to reach the destination with any number of moves, then output -1.

Enter the description.

Enter the initial state of the nine-square grid in the first line, and the final state of the nine-square grid in the second line.

Output description

Output the minimum number of steps required. If no solution exists, output -1.

Input/Output Examples

Example

Input

```txt
12345678.
123.46758
```

Output

```txt
3
```

!!! tip
	String → Two-dimensional array → String

```c++
#include <bits/stdc++.h>
using namespace std;
struct node {
    string s;
    int k;
};
int dir[4][2] = {{0, 1}, {1, 0}, {-1, 0}, {0, -1}};
string start, goal;
queue<node> q;
map<string, int> m;
int main() {
    cin >> start >> goal;
    q.push({start, 0});
    m[start] = 1;
    while (!q.empty()) {
        node now = q.front();
        q.pop();
        string s = now.s;
        int k = now.k;
        int p = 0, x, y;
        if (s == goal) {
            cout << k << endl;
            return 0;
        }
        for (int i = 0; i < s.size(); i++)
            if (s[i] == '.')
                p = i;
        x = p / 3 + 1, y = p % 3 + 1;
        for (int i = 0; i <= 3; i++) {
            int nx = x + dir[i][0];
            int ny = y + dir[i][1];
            if (nx < 1 || nx > 3 || ny < 1 || ny > 3)
                continue;
            int np = (nx - 1) * 3 + ny - 1;
            string ns = s;
            swap(ns[p], ns[np]);
            if (m[ns])
                continue;
            m[ns] = 1;
            q.push({ns, k + 1});
        }
    }
    cout << -1 << endl;
    return 0;
}
```

---

### E.g.44 Prime Numbers Puzzle Game

Problem description

The jigsaw puzzle game consists of a 3×3 board and numbers from 1 to 9. The goal is to reach the following final state:
1 2 3
4 5 6
7 8 9
Each time, if the sum of two adjacent numbers is a prime number, they can be swapped.
Adjacent: Connected in the four directions—up, down, left, and right.
Given the initial state of the chessboard, find the minimum number of steps required to reach the final state.

Input format

The first line contains a positive integer T, indicating the existence of T sets of test data. 1≤T≤50.
For each set of test data, enter 3 lines. Each line contains 3 numbers, representing the layout of the chessboard.
Please enter valid values. The 9 digits on the board should be between 1 and 9.

Output format

For each set of test data, output an integer representing the answer. If the final state cannot be reached, output -1.

Enter the sample input.

```plain
2
7 3 2
4 1 5
6 8 9
9 8 5
2 4 1
3 7 6
```

Output example

```plain
6
-1
```

Data range and notes

The first set of test data consists of 6 steps, as follows:
![img](http://oj.ecustacm.cn/upload/image/20220423/20220423134048_62068.png)
