[TOC]

---

## I. `while` loop

```c++
while () {
}
```

??? example "Counting the Digits of an Integer"
    ```c
    int main() {
        int a;
        int digits = 0;


        printf("Enter a number:");
        scanf("%d", &a);
        // Handle the final digit before the loop so that an input of 0 still produces a count of 1.
        digits++;
        a = a / 10;

        while (a > 0) {
            digits++;
            a = a / 10;
        }
        printf("%d", digits);

        return 0;
    }
    // Built-in integer types have a fixed range, so this approach fails for sufficiently large inputs.
    ```



!!! bug "Debugging"
 	- Test with ==boundary data==, such as the smallest and largest valid inputs and special multiples.

	- The loop body must be able to change the condition. Otherwise, the loop may never terminate.

---

## II. `do-while` loop

```c++
do {
} while ();
```

| `do-while` loop | `while` loop |
| ------------------------ | ------------------------ |
| Execute the body first, then test the condition. | Test the condition before each iteration. |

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

??? example "Number-Guessing Game"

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

??? example "Average of Positive Inputs"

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

??? example "Reversing an Integer One Digit at a Time"

    To process an integer one decimal digit at a time:

    - `x % 10` extracts the units digit.
    - `x / 10` removes the units digit.
    - Repeat until `x` becomes 0.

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
        printf("The reverse is: %d", reverse); // Print the accumulated reversed number.
        return 0;
    }
    ```

---
