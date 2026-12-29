[TOC]

---

# I. Common Linux commands

## 1. Working with files and directories

| Command | What it does |
| -------- | ------------------------------ |
| `pwd` | Show the current working directory |
| `ls` | List directory contents |
| `ls -l` | Show a detailed listing |
| `ls -a` | Include hidden files |
| `cd` | Change directories |
| `cd ..` | Go up one level |
| `mkdir` | Create a directory |
| `rmdir` | Remove an empty directory |
| `touch` | Create an empty file or update timestamps |
| `cat` | Display file contents |
| `cp` | Copy a file |
| `mv` | Move or rename a file |
| `rm` | Remove a file |
| `rm -r` | Recursively remove a directory and its contents |
| `whoami` | Show the current username |
| `man` | Read the manual |

## 2. Redirection and pipes

| Symbol | What it does |
| ---- | -------------------------------------- |
| `>` | Redirect output and overwrite existing contents |
| `>>` | Redirect output and append |
| `<` | Redirect input |
| `|` | Pipe the output of one command into the next |

```
echo hello > a.txt
echo world >> a.txt
```

Here’s what ends up in `a.txt`.

```
hello
world
```

Use `>` on the second line too and you’ll end up with just `world`.

## 3. File permissions and chmod

This is a classic Linux exam calculation.

Suppose `ls -l` prints the following line.

```
-rwxr-xr--
```

The first character gives the **file type**. Split **the next nine characters into three groups**.

| Owner | Group | Others |
| ------ | -------- | -------- |
| rwx    | r-x      | r--      |

Each permission has a numeric value.

| Permission | Meaning | Value |
| ---- | ---- | ---- |
| r | Read | 4 |
| w | Write | 2 |
| x | Execute | 1 |

Add the values in each group.

- `rwx` = 4+2+1 = 7
- `r-x` = 4+1 = 5
- `r--` = 4

The resulting permissions are

```
chmod 754 a.txt
```

## 4. Compiling and running a C program

```
gcc test.c -o test
./test
```

- `gcc` invokes the compiler.
- `-o` specifies the output file name.
- `./test` runs the test program in the current directory.

------

# II. `fork()`

> On Linux, `fork()` creates a child process. The child starts with a copy of the parent’s program and data. Both processes continue where `fork()` returns. The parent receives the child’s PID and the child receives 0. On failure, `fork()` returns −1 and no child is created.

## 1. What does fork actually do?

Imagine a program that’s already running.

It reaches this line.

```
fork();
```

The OS creates a child process.

**The child picks up where `fork()` returns. It doesn’t restart at the beginning of `main`.**

```mermaid
flowchart TD
    A[P0] --> B[First fork]
    B --> C[P0]
    B --> D[P1]
    C --> E[P0]
    C --> F[P2]
    D --> G[P1]
    D --> H[P3]
```

```
int main(){
    printf("A\n");
    fflush(stdout);

    fork();

    printf("B\n");
}
```

Assume `fork` succeeds. The program prints A once, then forks into two processes. Both execute the line that prints B.

```
A
B
B
```

We use `fflush` here so the output buffer copied by `fork` won’t affect the result.

------

## 2. How can we tell parent and child apart?

They resume at the same place, but `fork()` returns different values.

| Case | Return value of fork |
| -------- | ------------------- |
| Parent | Child PID, greater than 0 |
| Child | 0 |
| Failure | −1 |

*Positive for the parent, zero for the child, negative on failure.*

```c
int pid = fork();

if(pid == 0){
    printf("I am the child");
}
else if(pid > 0){
    printf("I am the parent");
}
else{
    printf("Fork failed");
}
```

Suppose the original parent has PID 100 and the new child has PID 101.

| Process | Own PID | Return value of fork |
| ------ | --------- | ---------- |
| Parent | 100 | 101 |
| Child | 101 | 0 |

Notice that the child gets 0 from `fork()`. Its own PID is still 101.

------

## 3. Repeated calls to fork

```
fork();
printf("A");  // Two processes print A twice in total

// ------

fork();
fork();
printf("A");  // Double again to four processes, four copies of A

// With n successful rounds of fork(), A is printed 2^n times
```

Create two child processes.

- The parent prints a.
- The first child prints b.
- The second child prints c.

```c
pid_t child1 = fork();

if(child1 == 0){
    putchar('b');
    exit(0);
}

pid_t child2 = fork();

if(child2 == 0){
    putchar('c');
    exit(0);
}

putchar('a');

waitpid(child1, NULL, 0);
waitpid(child2, NULL, 0);
```

The first child exits right after printing b. It never reaches the second fork. That leaves us with just three processes in total.

The parent forks once → child 1 prints b and exits. The parent forks again → child 2 prints c and exits. The parent prints a and waits.

```
abc
acb
bac
bca
cab
cba
```

All three run concurrently. Nothing enforces an order before they print.

**You can get different output on different runs. Processes run concurrently and asynchronously, so the scheduler can pick a different order each time.**

------

# III. The exec, exit, and wait families

You’ve seen all of these in Lab 2.

| Function | Purpose |
| ------------- | ------------------------------ |
| `fork()` | Create a child process |
| `exec()` family | Replace the current process image with a new program |
| `exit()` | Terminate the current process normally |
| `wait()` | Wait for and reap a child |
| `waitpid()` | Choose which child to wait for |
| `getpid()` | Get the current process ID |
| `getppid()` | Get the parent process ID |

## 1. How do `fork` and `exec` differ?

Suppose you type the following command in a terminal.

```
ls
```

Here’s one way the shell can run it.

1. The shell calls fork to create a child.
2. The child uses exec to load ls.
3. The parent calls wait to wait for the child to finish.

While the child runs ls, the shell waits. Once the child exits, the shell accepts the next command.

**fork creates a process. exec replaces the program running in it.**

After a successful exec, the PID stays the same. Execution never reaches the code following exec in the old program.

## 2. How does wait control output order?

```
int pid = fork();

if(pid == 0){
    printf("B");
    exit(0);
}
else{
    wait(NULL);
    printf("A");
}
```

The child prints B.

The parent must wait for the child to finish before printing A.

That fixes the output order.

```
BA
```

Remove `wait(NULL)` and you could get either AB or BA.

## 3. Zombies and orphans

These two are favorites on multiple-choice exams.

| Type | What happened? |
| -------- | ---------------------------------------- |
| Zombie | The child has exited, but the parent hasn’t collected its exit status |
| Orphan | The parent has exited, but the child is still running |

Another process adopts the orphan. To reap a zombie, the parent usually calls `wait()` or `waitpid()`.

------

# IV. Interprocess communication (IPC)

## 1. Pipes

Think of a water pipe. Write at one end and read from the other.

```
int fd[2];

pipe(fd);
```

This gives us two file descriptors.

| Descriptor | Purpose |
| ------- | ---- |
| `fd[0]` | Read end |
| `fd[1]` | Write end |

Here’s how the parent sends a message to the child.

```
// Parent
close(fd[0]);
write(fd[1], "hello", 5);
close(fd[1]);

// Child
close(fd[1]);
read(fd[0], buffer, 5);
close(fd[0]);
```

**Read from 0, write to 1, and close the end you don’t use.**

Anonymous pipes are typically used between related processes.

## 2. Message queues

Think of a shared mailbox.

The sender puts a message in. The receiver takes it out.

| Function | Purpose |
| ---------- | ------------------ |
| `msgget()` | Create or access a message queue |
| `msgsnd()` | Send a message |
| `msgrcv()` | Receive a message |
| `msgctl()` | Control or remove a message queue |

You can choose which messages to receive by type.

## 3. Shared memory

Two processes access the same region of memory. Process A ↔ shared memory ↔ process B.

| Function | Purpose |
| ---------- | ---------------------------- |
| `shmget()` | Create or access a shared memory segment |
| `shmat()` | Attach the segment to the process’s address space |
| `shmdt()` | Detach the segment |
| `shmctl()` | Control a segment or mark it for removal |

Shared memory is usually very efficient for exchanging data.

But what happens if both processes update the same data at the same time? You might have a race.

How do we handle it? Use **semaphores and P/V operations**.

| | Pipe | Message queue | Shared memory |
| -------- | ---------------- | ---------------- | ---------------- |
| Data | Byte stream | Messages | Shared data region |
| Main idea | Write at one end, read at the other | Select messages by type | Access the same region directly |
| Typical call | pipe | msgget | shmget |
| Synchronization | Reads and writes can block | Senders and receivers can wait | Usually needs separate synchronization |

