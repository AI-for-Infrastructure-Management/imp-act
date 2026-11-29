# Speedups and Profiling

### Installing the dependencies

Profiling the JAX code requires `tensorboard` and `tensorboard_plugin_profile`.
These dependencies are given in the `jax-profiling` extra in `pyproject.toml`, and can be installed with uv:

```bash
uv sync --extra jax --extra vis --extra jax-profiling
```

### Speedups

Returns ✅ : Jax and Numpy environment are equivalent

Speedups* ⚡: Upto **24x** for ToyExample-v2, **23x** for Cologne-v1

*tested on a MacBookPro 14, 2021 with an Apple M1 Pro-chip (8 CPU cores).

You can run the code in `jax_vs_numpy.py` to see the speedups for different environments. The code will run the JAX and Numpy versions of the environment for the do-nothing policy and plot the results.

```bash
python profiling/jax_vs_numpy.py
```
  
### Environment: ToyExample-v2 | # Agents = 12

![jax_vs_numpy](jax_vs_numpy_toyexample_v2.png)

<details>
<summary>More Details</summary>

Run times (in seconds) and returns for different number of episodes (best time in green)

<img src="jax_vs_numpy_toyexample_v2_table.png" width="75%">
</details>

### Environment: Cologne-v1 | # Agents = 60
![jax_vs_numpy_cologne](jax_vs_numpy_cologne_v1.png)

<details>
<summary>More Details</summary>

Run times (in seconds) and returns for different number of episodes (best time in green)

<img src="jax_vs_numpy_cologne_v1_table.png" width="75%">
</details>


### Profiling JAX code

Main documentation for profiling can be found in the [JAX documentation](https://docs.jax.dev/en/latest/profiling.html#profiling-computation).

We will follow the [Programmatic capture](https://docs.jax.dev/en/latest/profiling.html#programmatic-capture) method for profiling.

The `jax_profile_example.py` profiles the following code:

```python
import jax

# Run the operations to be profiled
key = jax.random.key(0)
x = jax.random.normal(key, (5000, 5000))
y = x @ x
y.block_until_ready()
```

You can generate the profile by running:

```bash
python jax_profile_example.py
```

This creates a directory `./jax-profile` with the profiling data. You can visualize the profiling data using TensorBoard:

```bash
tensorboard --logdir=./jax-profile
```

(If you cannot see any data, try using a different browser.)

Select the run under "Runs" and trace_viewer in the "Tool" option to visualize the profiling data. It should look like this:

![alt text](jax_profiling.png)

We can clearly see the annotated operations `sampling` and `mat_mul`.

```
A. sampling: 185ms 
B. mat_mul: 472ms
C. sampling + mat_mul: 657ms

Time taken: 673ms (C + 16ms)

```
Device: MacBookPro 14, 2021.
