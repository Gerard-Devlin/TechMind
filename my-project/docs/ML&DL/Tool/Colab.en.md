---
icon: simple/googlecolab
---

Colab, or “Collaboratory”, allows you to write and execute Python code in a browser. It has the following features:

- No configuration required
- Free access to GPUs
- Easy to share

Scripts `python` and `shell` can be executed. Identify `shell`—precede with `!`.

`%` acts as a magic command that affects the entire system. For example, to use the `cd` command, it is necessary to use `%`.

---

!!! tip
    Change the runtime to GPU-based.

    Check the GPU, use it.

    ```python
    !nvidia-smi
    ```

!!! info

     Commonly used commands

     - `ls`: Lists all files in the current directory.

       - `ls -l`: List all files in the current directory in more detailed format, including file permissions, owners, size, and modification dates.

       - `pwd`: Displays the current working directory path.

       - `mkdir <dirname>`: Create a new directory called `<dirname>`.

       - `cd <dirname>`: Switch to the directory named `<dirname>`.

       - `gdown`: Download the file from Google Drive. This command usually requires installing the `gdown` package first.

       - `wget`: Download files from the internet.

       - `python <python_file>`: Execute a Python file.
