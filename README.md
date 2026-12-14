# Two-sided Mertens oscillation in number fields with multiple central zeros

**Kenan Jiang** · Preprint

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [In the collection](https://github.com/LabmemJiang/math/tree/main/multiple-zero-mertens)

For Serre's totally real quaternion field, the ideal Mertens sum divided by $\sqrt{x}\log x$ has upper limit greater than $0.3791$ and lower limit less than $-3.6960$. A finite trigonometric test preserves the contribution of the central double zero. After adjoining the cubic field of conductor 67, the corresponding bounds are $5196.34$ and $-5198.33$.

## Reproduce the calculations

Use Python with [python-flint 0.9.0](https://pypi.org/project/python-flint/0.9.0/). The [shared certificate](artin-mellin/certificate/README.md) is included here under the path used in the paper. These two commands cover this paper. The [companion paper on Artin functions](https://github.com/LabmemJiang/math/tree/main/artin-mellin) uses the other entry points. Run from the repository root.

```sh
python -B artin-mellin/certificate/verify_round3.py
python -B artin-mellin/certificate/hurwitz_check.py
```

## Build the paper

The source uses the AMS article class and includes the bibliography. With TeX Live, run the command twice from the repository root. Replace `OUTPUT_DIRECTORY` with an existing directory outside the repository.

```sh
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=OUTPUT_DIRECTORY main.tex
```
