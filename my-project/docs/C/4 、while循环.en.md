[TOC]

---

## I. `while` loop

```c++
while () {
}
```

??? example "Digital judgment"
    ```c
    int main() {
        int a;
        int digits = 0;


        printf("Enter a number:");
        scanf("%d", &a);
        // The last two lines are written outside the loop to handle the case where the value is “0”. Otherwise, a zero will be output.
        digits++;
        a = a / 10;

        while (a > 0) {
            digits++;
            a = a / 10;
        }
        printf("%d", digits);

        return 0;
    }
    // There are numerical limits in the computer; very large numbers won’t work.
    ```



!!! bug "debug"
 	- The test program often uses ==Boundary data==, such as data at the extremes of the valid range, special multiples, etc.

	- There should be opportunities within the loop to change the conditions → Otherwise, it will turn into an infinite loop.

---

## II. `do-while` loop

```c++
do {
} while ();
```

| `do-while` loop | `while` loop |
| ------------------------ | ------------------------ |
| First, **enter the loop**, and then check the conditions. | First, **determine the conditions** before entering the loop. |

```c++
int main() {
    int a;
    int digits = 0;
    printf("Enter a number:");
    scanf("%d\n", a);

    do {
        x = x / 10;
        digits++;
    } while (a > 0);

    return 0;
}
```

---

??? example "Number guessing game"

    ```c
    #include <bits/stdc++.h>
    using namespace std;

    int generateRandom() {
        srand(time(NULL));
        return rand() % 100;
    }

    int main() {
        int num = generateRandom();
        int guess;
        cout << "Guess a number between 0 and 99: ";

        bool flag = false;
        while (flag == false) {
            cin >> guess;
            if (guess == num) {
                cout << "Congratulations! You guessed the number correctly." << endl;
                flag = true;
            } else if (guess < num) {
                cout << "The number you guessed is too low. Try again: ";
            } else {
                cout << "The number you guessed is too high. Try again: ";
            }
        }
    }
    ```

??? example "average"

    ```c
    #include <bits/stdc++.h>
    int main() {
        int x;
        int sum = 0;
        int count = 0;
        int number[100];

        scanf("%d", &x);
        while (x != -1) {
            number[count] = x;
            sum = sum + x;
            count++;
            scanf("%d", &x);
        }
        if (count > 0) {
            printf("The average of all numbers is %f\n", 1.0 * sum / count);
            int i;
            printf("%d\t", number[i]);
            for (i = 0; i < count; i++) {
                if (number[i] > sum / count) {
                    printf("%d\n", number[i]);
                }
            }
        }

        return 0;
    }
    ```

??? example "Integer reverse decomposition"

    To decompose the digits of an integer and perform calculations, follow these steps:

    - The operation `% 10` is performed to obtain the units digit.
    -  After the operation of `/ 10`, the units digit is removed.
    - Repeat the above two steps until the integer becomes 0.

    ```c
    #include <bits/stdc++.h>
    int main() {
        int x;
        int reverse = 0;
        int digits = 0;
        printf("Enter a number:");
        scanf("%d", &x);

        while (x > 0) {
            digits = x % 10;
            x = x / 10;
            reverse = reverse * 10 + digits;
            printf("%d,%d,%d\n", digits, x, reverse); // Test statements
        }
        printf("The reverse is: %d", reverse); // Output in reverse order
        return 0;
    }
    ```

---
