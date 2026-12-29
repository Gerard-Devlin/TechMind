<h1>
    Sorting
</h1>

[TOC]

---

## I. Insertion Sort

### (1) Straight Insertion Sort


- Complexity: Ideally $O(n)$, Worst-case $O(n^2)$, Average: $O(n^2)$
- **Stable sorting** ✅
- Direct Insertion Sort ✅: Insert each element into the already sorted portion, gradually expanding the sorted area.
- Half-cut insertion sort: Utilizes binary search to determine where to insert each element, within the process of “inserting each element into the previously sorted portion”.

### (2) Shell Sort


- Complexity: Ideally $O(n)$, Worst-case $O(n^2)$, Average: $O(n^{1.3})$
- Unstable sorting ❌
- Incremental value: $d$. Numbers are taken every $d$ times, and then insertion sort is performed within each group (the number of groups equals the number of increments).
- Start with a gap of half the array length. Halve it each time, rounding down. The final pass is ordinary insertion sort **with a gap of $1$**.

---

## II. Exchange Sort

### (1) Bubble Sort

- Complexity: Ideally $O(n)$, Worst-case $O(n^2)$, Average: $O(n^2)$
- Each time, compare the **adjacent** two elements from the front to the back. After each comparison, swap the elements in the **reverse order**. This constitutes one round of the bubble sort algorithm. After each round, one element is moved to the correct position.
- After arranging one element per round, there are a total of $n-1$ rounds.
- Each round involves comparing just one pair.
- Stable sorting ✅

!!! success

    Improvement: Use a flag to indicate whether an exchange occurs in a certain round. If no exchange occurs, then stop directly.

### (2) Quicksort

- Complexity: Ideally $O(n\log n)$, Worst-case $O(n^2)$, Average: $O(n\log n)$
- Select any element as the pivot point, ensuring that the element on the left side is less than or equal to the pivot point, and the element on the right side is greater than or equal to the pivot point. Then, recursively process the intervals on both sides, until there are no more intervals left or only one element remains.
- Create a temporary variable $pivot$, and then use two pointers to fill the holes.
- Unstable sorting ❌

```c++
int Partition(int A[], int left, int right) {
    int pivot = A[left]; // Select the leftmost option as the pivot point.
    int i = left, j = right;

    while (i < j) {
        while (i < j && A[j] >= pivot)
            j--;
        A[i] = A[j]; // The smaller ones go on the left side.

        while (i < j && A[i] <= pivot)
            i++;
        A[j] = A[i]; // Put the large one on the right side.
    }

    A[i] = pivot; // Axial reset
    return i;     // Return to the final position of the pivot point
}

// Quick Sort Main Function (Recursive)
void QuickSort(int A[], int left, int right) {
    if (left < right) {
        int pivotPos = Partition(A, left, right);
        QuickSort(A, left, pivotPos - 1);
        QuickSort(A, pivotPos + 1, right);
    }
}
```

---

## III. Selection Sort

### (1) Selection Sort


- Complexity: always $O(n^2)$
- Simple Selection Sort: ✅ In each round, **select the smallest element** from the remaining elements and place it at the front.

### (2) Heapsort

- Complexity: Heap construction: $O(n)$, Sorting: $O(n\log n)$, Both best and worst cases: $O(n\log n)$
- It must be a complete binary tree, and the nodes must be arranged in a **contiguous** sequence from left to right.
- Radish Stack: All fathers are greater than their children.
- Small root piles: All fathers are smaller than their children

!!! tip

    Node $i$: Left child: $2i$, Right child: $2i+1$

!!! example "Radish pile"

    ① Building the heap: Start adjusting from the last non-leaf node. Each time, replace the node at the top of the heap with the larger one below it.

    ② Sorting: Move the top of the heap to the bottom, and adjust the new top accordingly.
---

## IV. Merge Sort

- Complexity: Best, worst, and average values are all $O(n\log n)$.
- Merge: Each time, select the two smallest elements from each array (compare the first element of the remaining elements in each array).
- Merge sort: In each round, adjacent subsequences are merged pairwise.
- Stable sorting ✅

```c++
void merge(const int *a, size_t aLen, const int *b, size_t bLen, int *c) {
  size_t i = 0, j = 0, k = 0;
  while (i < aLen && j < bLen) {
    if (b[j] < a[i]) {  // Check b[j] < a[i] first to preserve stability
      c[k] = b[j];
      ++j;
    } else {
      c[k] = a[i];
      ++i;
    }
    ++k;
  }
  // At this point, one array is empty, while the other array is not empty. The non-empty array will be merged into c.
  for (; i < aLen; ++i, ++k) c[k] = a[i];
  for (; j < bLen; ++j, ++k) c[k] = b[j];
}
```

```c++
void merge_sort(int *a, int l, int r) {
  if (r - l <= 1) return;
  // Decomposition
  int mid = l + ((r - l) >> 1);
  merge_sort(a, l, mid), merge_sort(a, mid, r);
  // Merger
  int tmp[1024] = {};  // Please set the length of the tmp array to be the same as that of a, based on the actual situation.
                       // Vector: First, store the merged result in the tmp variable, and then return it to array a.
  merge(a + l, a + mid, a + mid, a + r, tmp + l);  // pointer-style merge
  for (int i = l; i < r; ++i) a[i] = tmp[i];
}
```

---

## V. Radix sort

- Complexity: $O(d(n+r))$
- Lowest priority first (LSD): Place items in each bucket based on their digit positions, then collect them using the Last In, First Out (linked list) ordering principle.
- $r$: Base (number of buckets)
- $n$: Numbers to be sorted
- $d$: The maximum number of digits
- Stable sorting ✅

---

## VI. Summarizing complexity and stability

| Sorting category | Sorting algorithms | Best time complexity | Worst-case time complexity | Average time complexity | Auxiliary space complexity | Stability |
| -------- | ------------ | -------------- | -------------- | -------------- | -------------- | ------ |
| Insertion Sort | Insertion Sort | $O(n)$         | $O(n^2)$       | $O(n^2)$       | $O(1)$         | Stable |
| Insertion Sort | Half-balanced insertion sort | $O(n)$         | $O(n^2)$       | $O(n^2)$       | $O(1)$         | Stable |
| Insertion Sort | Shell Sort | $O(n)$         | $O(n^2)$       | $O(n^{1.3})$   | $O(1)$         | Unstable |
| Exchange Sort | Bubble Sort | $O(n)$         | $O(n^2)$       | $O(n^2)$       | $O(1)$         | Stable |
| Exchange Sort | Quicksort | $O(n\log_2 n)$ | $O(n^2)$       | $O(n\log_2 n)$ | $O(\log_2 n)$  | Unstable |
| Selection Sort | Selection Sort | $O(n^2)$       | $O(n^2)$       | $O(n^2)$       | $O(1)$         | Unstable |
| Selection Sort | Heapsort | $O(n\log_2 n)$ | $O(n\log_2 n)$ | $O(n\log_2 n)$ | $O(1)$         | Unstable |
| Merge Sort | Merge Sort | $O(n\log_2 n)$ | $O(n\log_2 n)$ | $O(n\log_2 n)$ | $O(n)$         | Stable |
| Radix sort | Radix sort | $O(d(n+r))$    | $O(d(n+r))$    | $O(d(n+r))$    | $O(r)$         | Stable |

---

## VII. 💖 Sorting function

- Complexity: $nlog(n)$


```c++
sort(first,last,comp);
```

!!! warning

     - Closed on the left, open on the right
       - `comp` is a comparison function. `sort` comes with four types of `sort`.
       - Default: from smallest to largest

```c++
#include <bits/stdc++.h>
using namespace std;
int a[100];
int main() {
    int n;
    cin >> n;
    for (int i = 1; i <= n; i++) {
        cin >> a[i];
    }
    sort(a + 1, a + n + 1);
    //Starting from index 1, up to index a+n (left closed, right open)
    for (int i = 1; i <= n; i++) {
        cout << a[i] << " ";
    }
}
```

### 1. Custom order

```c++
#include <bits/stdc++.h>
using namespace std;
int a[100];
int cmp(int x, int y) { // Please pay attention to the parameter types of the cmp function. Here, the parameter is an array of integers.
    return x > y;       // Sort in descending order
    //Similarly, if x < y, then…
}

int main() {
    int n;
    cin >> n;
    for (int i = 1; i <= n; i++) {
        cin >> a[i];
    }
    sort(a + 1, a + n + 1, cmp);
    for (int i = 1; i <= n; i++) {
        cout << a[i] << " ";
    }
}
```

### 2. Sorting Structures

```c++
#include <bits/stdc++.h>
using namespace std;
int a[100];

struct node {
    int a, b;
} e[100];
int cmp(node n1, node n2) { // Please pay attention to the parameter types of the cmp function. Here, it refers to the node structure.
    return n1.b > n2.b;     // Sort in descending order
}
int main() {
    int n;
    cin >> n;
    for (int i = 1; i <= n; i++) {
        cin >> e[i].a >> e[i].b;
    }
    sort(e + 1, e + n + 1, cmp);
    for (int i = 1; i <= n; i++) {
        cout << e[i].a << " " << e[i].b;
    }
}
```

```c++
int cmp(node n1, node n2) { // Please pay attention to the parameter types of the cmp function. Here, it refers to the node structure.
    if (n1.b == n2.b) {
        return n1.a < n2.a; // If b is the same, then sort a in ascending order.
    }
    return n1.b > n2.b; // Sort in descending order
}
```

---

## Example

### E.g. 12 [NOIP2007 General Group] Scholarship

Background of the topic

NOIP2007 Popular Group T1

Problem description

An elementary school plans to award scholarships to its top $5$ students. Each student has grades in $3$ subjects, Chinese, mathematics, and English. Rank students by total score, highest first. Break ties by Chinese score, highest first, then by student ID, lowest first. This gives each student a unique rank.

The process is as follows: first, calculate the total score based on the scores of the courses entered in $3$. Then, sort the results according to the above rules. Finally, output the names, student IDs, and total scores of the top five students in order of ranking.

Note that among the $5$ students, the scholarships for each person are different. Therefore, you must sort them strictly according to the above rules. For example, in a correct answer, if the output data for the first two lines (two numbers per line: student ID, total score) is:

```plain
7 279  
5 279
```

The meaning of these two rows of data is as follows: The two students with the highest total scores are numbered $7$ and $5$ respectively. Both of these students have a total score of $279$ (the total score is equal to the sum of the input scores in Chinese, mathematics, and English). However, the student with the number $7$ has a higher score in Chinese.

If the output data for the top two positions are:

```plain
5 279  
7 279
```

If the error is handled during the output process, no points will be awarded.

Input format

Total: $n+1$ rows.

In the $1$ row, the value $n \le 300$ represents the number of students from that school who participated in the evaluation.

Lines $2$ through $n+1$ each contain $3$ space-separated numbers ranging from $0$ to $100$. On line $j$, the $3$ numbers are the Chinese, mathematics, and English scores of student $j-1$. Student IDs follow input order, $1\sim n$, equal to the line number minus $1$.

It is ensured that all provided data are correct; no further verification is required.

Output format

There are a total of $5$ rows. Each row contains two positive integers separated by spaces, representing the student IDs and total scores of the corresponding $5$ students.

Example

Sample input

```
6
90 67 80
87 66 91
78 89 91
88 99 77
67 89 64
78 89 98
```

Sample output

```
6 265
4 264
3 258
2 244
1 237
```

Example #2

Sample input #2

```
8
80 89 89
88 98 78
90 67 80
87 66 91
78 89 91
88 99 77
67 89 64
78 89 98
```

Sample output #2

```
8 265
2 264
6 264
1 258
5 258
```

```c++
#include <bits/stdc++.h>
using namespace std;
struct node {
    int Chinese;
    int Math;
    int English;
    int sum;
    int id;
} score[100005];

bool cmp(node a, node b) {
    if (a.sum == b.sum ) {
        if (a.Chinese == b.Chinese)
            return a.id < b.id;
        return a.Chinese > b.Chinese;
    } // If the total scores are the same, then the score in the Chinese section will be given priority. If the Chinese score is also the same, then the student with the lower student number will be given priority.
    return a.sum > b.sum;
}
int main() {
    int n;
    cin >> n;
    for (int i = 0; i < n; i++) {
        score[i].id = i + 1;
        cin >> score[i].Chinese >> score[i].Math >> score[i].English;
        score[i].sum = score[i].Chinese + score[i].Math + score[i].English;
    }
    sort(score, score + n, cmp);
    for (int i = 0; i <5 ; i++) {
        cout << score[i].id << " " << score[i].sum << endl;
    }
}
```

---

### E.g. 13-digit sorting

Problem description:

Little Blue is very interested in the sum of the digits of a number. Today, he wants to sort the numbers based on the sum of their digits. When the sums of the digits of two numbers are different, the number with the smaller sum should be placed earlier. If the sums of the digits are equal, then the number with the smaller value should be placed earlier.

For example, 2022 comes before 409 because the sum of the digits of 2022 is 6, which is less than the sum of the digits of 409, which is 13.

For example, the number 6 comes before 2022 because their sum of digits is the same, and 6 is less than 2022.

Given the positive integer $n,m$, what is the element that will be in the $m$th position when sorting the elements from 1 to $n$ using this method?

Input format

The first line of input contains a positive integer $n$.

The second line contains a positive integer $m$.

Output format

The output consists of a single number, which represents the answer.

Sample input

```txt
13
5
```

Sample output

```text
3
```

Example description

The sorted order from 1 to 13 is: $1,10,2,11,3,12,4,13,5,6,7,8,9$. The 5th number is 3.

```c++
#include <bits/stdc++.h>
using namespace std;

struct node {
    int number;
    int sum;
} e[1000005];//Be sure to pay attention to the data scale.

bool cmp(node a, node b) {

    if (a.sum == b.sum) {
        return a.number < b.number;
    }
    return a.sum < b.sum;
}
int main() {
    int n;
    cin >> n;
    int m;
    cin >> m;
    for (int i = 1; i <= n; i++) {
        e[i].number = i;
        e[i].sum = 0;
    }
    for (int i = 1; i <= n; i++) {
        int number = e[i].number; //Be careful when using intermediate variables. Do not modify the original array.
        while (number) {
            e[i].sum += number % 10;
            number /= 10;
        }
    }
    sort(e + 1, e + 1 + n, cmp);
    cout << e[m].number << endl ;
}
```

---

### E.g. 14 people queuing for water

Problem description

There are $n$ people waiting to fill their containers at one tap. Their filling times are $T_i$. Find an order for these $n$ people that minimizes the average waiting time of all $n$ people.

Input format

The first row contains an integer $n$.

The second line contains $n$ integers. Entry $i$, denoted by $T_i$, gives the time person $i$ takes to fill their container, $T_i$.

Output format

The output file contains two lines. The first line represents the queueing order with the shortest average waiting time; the second line shows the average waiting time under this arrangement (the output results are accurate to two decimal places).

Example

Sample input

```
10
56 12 1 99 1000 234 33 55 99 812
```

Sample output

```
3 2 7 8 1 4 9 6 10 5
291.90
```

Hint:

$1\le n \leq 1000$, $1\le t_i \leq 10^6$. It is not guaranteed that $t_i$ will not repeat.

```c++
#include <bits/stdc++.h>
using namespace std;
#define int long long
struct node {
    int number;
    int time;
} e[100005];
bool cmp(node a, node b) {
    return a.time < b.time;		//Time: from smallest to largest
}
int32_t main() {
    int n;
    cin >> n;
    for (int i = 1; i <= n; i++) {
        cin >> e[i].time;
        e[i].number = i;
    }
    sort(e + 1, e + n + 1, cmp);
    for (int i = 1; i <= n; i++) {
        cout << e[i].number << " ";
    }
    cout << endl;
    double sum=0;
    //e.time[1]*9+e.time[2]*8+……
    for(int i=1;i<=n;i++){
        sum+=e[i].time*(n-i);
    }
    // cout<<sum<<endl;
    printf("%.2lf",sum/n);
}
```

---

### E.g. 15 ⭐ Mother Ship

Background of the topic

Guangdong Shantou Yühu Junior High School Train#3 Problem 1

(Does it have the same visual style as the Red Alert version?)

Problem description

In Xiao A’s interstellar battle game, a powerful mother ship often determines the outcome of a war. The attack power of a mother ship is incomparable to that of an ordinary Mobile Armor.

For a mother ship, it consists of several attack systems and several defense systems. When two mother ships face each other, one of the mother ships will choose to use different attack systems to target the defense systems of the opposing mother ship. If the attack power of one of the attack systems is greater than the defense strength of the defense system, then the defense system will be destroyed. Once all of the defense systems of a mother ship are destroyed, all attacks will be directed at the enemy mother ship itself, causing damage.

In this way, the damage a mothership can inflict on its opponent depends, to some extent, on the target chosen for the attack.

In a constantly changing battlefield, it is crucial to choose the most suitable target for attack. Therefore, it is necessary to develop a combat system that can determine the maximum damage a ship can inflict on the opponent, and this functionality should be implemented in the system.

Input format

Enter the first two integers, $M$ and $N$, representing the number of defense systems on the opponent's flagship, and the number of attack systems on your own flagship.

Then, there is an integer for each row in $M$. Each of these integers represents the defense strength of the opposing system.

Then, there is an integer for each row in $N$. Each of these integers represents the attack power of the attacking system of one’s own side.

Output format

The output consists of only one line, indicating the maximum damage that can be inflicted.

Example

Sample input

```
3 5
1000
2000
1200
2100
2000
1200
1000
1000
```

Sample output

```
2000
```

Hint:

Example explanation:

The opponent has a defense system with $3$ units, and the defense value is $1000(a),2000(b),1200(c)$. Our attack system consists of $5$ units, with an attack value of $2100(d), 2000(e),1200(f),1000(g),1000(h)$. The optimal attacks in the $1$th round are: $d$ attacks $b$, $e$ attacks $c$, and $f$ attacks $a$. Meanwhile, $g$ and $h$ attack the opponent's mother ships themselves, causing a total of $2000$ points of damage.

Data range and conventions

Regarding the data of $80 \%$, $1 \le N,M \le 1000$.

Regarding the data of $100 \%$, $1 \le N,M \le 10 ^ 5$.

—
