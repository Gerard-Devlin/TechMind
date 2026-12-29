[TOC]

---

## I. `for` loop

```c++
for (i = 1; i <= n; i++) {
    // Content of the loop body
}

/*
 * ① Initial conditions: i = 1
 * Before the loop starts, Initialize loop variables i For 1.
 *
 * ② Conditions under which the cycle continues: i <= n
 * Before the start of each cycle, Check it out i Is it less than or equal to? n.
 * If the conditions are true, Then continue executing the loop body.;If the condition is false, Then exit the loop..
 *
 * ③ What needs to be done in each round of the loop: i++
 * After each loop has been executed, Translate it i Add the value of “” 1.
 */
```

---

## II. `for` and `while`


=== "`while`"
    ```c
    int main() {
        int n;
        int count = 0;
        int factorial = 1;
        printf("Enter the number of factorial: ");
        scanf("%d", &n);
        while (count < n) {
            count++;
            factorial = factorial * count;
        }

        printf("The factorial is %d", factorial);
        return 0;
    }
    ```

=== "`for`"
    ```c++
    int main() {
        int n;
        int fact = 1;
        int i = 1;
        printf("Enter the number of factorial: ");
        scanf("%d", &n);

        // ① Start from 1 and multiply it.
        for (i = 1; i <= n; i++) {
            fact = fact * i;
        }
        // ② Start from n and multiply it.
        for (i = n; i >= 2; i--) {
            fact = fact * i
        }
        printf("The factorial of %d is %d", n, fact);


        return 0;
    }
    ```

!!! warning "`for == while`"
	Each expression within the for loop can be omitted, but the semicolon cannot be omitted.

    ```c++
    for(;conditions;) == while(conditions)
    ```



!!! tip
    - There is a fixed number of times. Use `for`.

    - It must be executed once. Use `do-while`.

    - In other cases, use `while`.

---

## III. `break` and `continue`

```c
int main() {
    int x;
    int i;
    int isPrime = 1;
    scanf("%d", &x);

    for (i = 2; i < x; i++) {
        if (x % i == 0) {
            isPrime = 0;
            break; // Escape the entire loop
        }
    }

    if (isPrime == 1) {
        printf("yes");
    } else {
        printf("no");
    }

    return 0;
}
```

| `break`      | `continue`                 |
| ------------ | -------------------------- |
| Escape the entire loop | Break out of this round of iteration, and proceed to the next round of iteration. |

!!! warning
	`break` exits the innermost enclosing loop or `switch`. `continue` skips the rest of the current iteration of the innermost loop.


??? example "Output prime numbers"

    ```c
    int main() {
        int x;
        int i;

        for (x = 2; x < 100; x++) {
            int isPrime = 1;
            for (i = 2; i < x; i++) {
                if (x % i == 0) {
                    isPrime = 0;
                    break;
                }
            }

            if (isPrime == 1) {
                printf("%d\n", x);
            }
        }

        return 0;
    }
    ```

---

## IV. ⚠️~~`goto`~~

`goto` can disrupt the structure of the program, leading to chaotic processes and poor readability. It also increases the difficulty of maintenance and debugging, and can easily cause hidden errors. Therefore, it should be avoided in modern programming.

---

??? example "Packing coins together"
    ```c++
    #include <stdio.h>

    int main() {
        int target;
        scanf("%d", &target);

        // Traverse all possible combinations of coins
        for (int x = 0; x <= 99; x++) {         // The number of 1-cent coins
            for (int y = 0; y <= 49; y++) {     // The number of 2-cent coins
                for (int z = 0; z <= 19; z++) { // The number of 5-cent coins
                    if (x * 1 + y * 2 + z * 5 == target) {
                        printf("1 cent: %d, 2 cent: %d, 5 cent: %d\n", x, y, z);
                    }
                }
            }
        }

        return 0;
    }
    ```

??? example "Positive integer factorization"

    ```c
    int main() {
        int x; // The integer entered
        int count = 0; // Initialize the digit counter
        printf("Enter a number: ");
        scanf("%d", &x);

        // Statistical number of digits
        int num = x; // Save the original value using "num".
        while (num > 0) {
            num = num / 10; // Remove the lowest digit
            count += 1; // Add 1 to the number of digits
        }

        // Separate digits
        num = x; // Reuse the original values
        int div = pow(10, count - 1); // Calculate the divisor for the highest digit
        while (num > 0) {
            int n = num / div; // Get the highest digit in the current number
            num = num % div; // Remove the current highest bit.
            div = div / 10; // Update divisor

            // Digits that are separated for printing
            printf("%d ", n);
        }

        return 0;
    }
    ```



???+ example "Greatest common divisor"

    === "Enumeration"

        ```c
        int main() {
            int a, b;
            int min;
            printf("Enter two numbers:");
            scanf("%d%d", &a, &b);

            if (a > b) {
                min = b;
            } else {
                min = a;
            }

            int i = 1;
            int ret = 0;
            for (i = 1; i < min; i++) {
                if (a % i == 0) {
                    if (b % i == 0) {
                        ret = i;
                    }
                }
                if (b % i == 0) {
                }
            }

            printf("GCD is %d", ret);

            return 0;
        }
        ```

    === "Divide by the sum of the two numbers"
        ```c
        int main() {
            int a, b; // Define two integer variables: a and b
            printf("Enter two numbers:\n");
            scanf("%d %d", &a, &b); // Read two integers from the user’s input

            // Check if b is equal to 0.
            if (b == 0) {
                printf("%d", a); // If b is 0, simply output a, since a is the greatest common divisor.
            } else {
                // Use the Euclidean algorithm to find the greatest common divisor.
                while (b != 0) {   // When b is not 0, continue the loop.
                    int t = a % b; // Calculate the remainder of a divided by b
                    a = b;         // Assign the value of b to a
                    b = t;         // Assign the remainder t to b.
                }
                printf("%d", a); // After the loop ends, the value of ‘a’ will be the greatest common divisor.
            }

            return 0; // The program has ended.
        }
        ```
    === "`__gcd`"
        ```c++
        #include <bits/stdc++.h>
        using namespace std;
        int main() {
            int a, b;
            cin >> a >> b;
            cout << __gcd(a, b) << endl; // Find the greatest common divisor
        }
        ```
