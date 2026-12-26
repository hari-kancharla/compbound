# compbound

Task 3. Under the assumptions below, `MaxBound(model, cl_model, X)` bounds the absolute difference between eager and compiled output for every float32 input in X and every output element (L∞). It uses intervals, not sampling.
It supports chains of Linear and ReLU layers.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python examples/quickstart.py
```
Python 3.12 or newer, a C++ compiler, and the versions in pyproject.toml.

X is `Box(lower, upper)` with float32 tensors of the full input shape including the batch. `Box.uniform(shape, low, high)` and `Box.around(x, eps)` are shortcuts.

```python
import torch
from transformers import DetrForObjectDetection
from compbound import Box, MaxBound

detr = DetrForObjectDetection.from_pretrained(
    "facebook/detr-resnet-50",
    revision="7462bb528223ae4a978acaef24e2addca6252ec9",
    use_pretrained_backbone=False,
).eval()
model = detr.bbox_predictor  # Linear, ReLU, Linear, ReLU, Linear
cl_func = torch.compile

cl_model = cl_func(model)
X = Box.uniform((1, 100, 256), -1.0, 1.0)
bound = MaxBound(model, cl_model, X)
print(bound)  # about 0.268
```

## Idea

I keep the exact value interval, the rounding error of either program (`err`) and the difference between them (`diff`). A Linear layer with n terms including bias adds at most `rho = gamma_n * (|W| m + |b|) + n * 2^-149` of rounding, where m bounds input magnitudes, `gamma_n = n u / (1 - n u)` and `u = 2^-24`.
The next err is `|W| err + rho` and diff is `|W| diff + 2 rho`. ReLU is exact and cannot increase the difference. If a neuron stays below zero even with rounding, its error is zero.
The rounding bound covers any summation order, with or without FMA (Higham, Accuracy and Stability of Numerical Algorithms, chapters 3 and 4). I use float64 with some padding for the bound itself. I used intervals rather than CROWN since the difference in real arithmetic is zero.

## Assumptions

Both sides use the same weights and float32 sums rounded to nearest. No bf16, TF32, Strassen shortcuts or flush to zero. `cl_model` is `torch.compile(model)` on CPU with default options, and the weights do not change.
MaxBound checks the wrapped model, flush to zero, matmul precision, eval mode, float32 weights and layer types. It does not inspect the compiled code, so the summation assumption is not checked. The optional config setting `relu_clamp` defaults to `True`.

## Results and limits

The DETR box head maps 100 queries to boxes using Linear, ReLU, Linear, ReLU, Linear. X is a ball of radius eps around its input for a photo of two cats. Results over 200 random inputs (eps, bound, compiled difference, backwards sum difference):
```
0.001  1.84e-02  0  1.34e-05
0.01   2.25e-02  0  1.24e-05
0.1    8.51e-02  0  1.34e-05
```
Eager and compiled use the same addmm here, so I also test summing the dot products backwards. Both differences stayed below the bound. The bound is loose, more than 1,000 times the largest observed difference, since it charges for the worst rounding order and real errors tend to cancel. A tighter bound needs information about the compiled kernel. Convolutions, normalisation and attention are not covered.
The tests check x1 + x2 by hand, an always inactive ReLU, sampling and two unsupported cases.
