# Reproducing the Artin computations

These files accompany two independently compilable manuscripts by Kenan Jiang.

* [Two-sided Mertens oscillation in number fields with multiple central zeros](../../main.tex) uses the arithmetic of quaternion fields, a tensor product and twists. Appendices A and B justify the truncation bounds.
* [Signed zero tables for Artin L-functions and oscillation of a reciprocal Dirichlet series](https://github.com/LabmemJiang/math/blob/main/artin-mellin/main.tex) uses the Gaussian characters, the quartic and quintic examples, and a Riemann zeta check. Sections 3–7 give the analytic bounds and the finite difference calculation.

## Running the checks

Keep the Python files and integer tables in one directory. The tested environment is 64-bit Windows with Python 3.13.1, `python-flint==0.9.0` and FLINT 3.6.0. If necessary, install `python-flint==0.9.0` in a separate environment outside the source tree. Run the following in this directory with that interpreter. Each command also accepts an absolute script path from another working directory. No command downloads data. The `-B` option disables Python bytecode caches.

```text
python -B verify.py
python -B verify_round2.py
python -B verify_round3.py
python -B frequency_check.py
python -B hurwitz_check.py
```

A failed comparison raises an exception. Check each exit status. The three drivers print the runtime versions and finish with `All checks passed.`, `All second-round checks passed.` and `All third-round checks passed.` respectively. The last two commands print the sum with rational floors and the Hurwitz comparisons. The five commands cover the following computations.

| Entry point | What it establishes |
| --- | --- |
| [verify.py](verify.py) | The signed 52 and 68 tables by rotation and split integrals, conductor 283 by two convolution orders, the zeta table by two methods, separation, a finite relation search and the initial residue bounds. |
| [verify_round2.py](verify_round2.py) | The tables for 42025, 50000, 5, 41 and 205, their unions with zeta, the fourteen-frequency test for the octic, and a direct polynomial verification of the signed Gaussian tables and full residue intervals. |
| [verify_round3.py](verify_round3.py) | Repeats the necessary octic and zeta checks. Rebuilds the tensor and fifteen quadratic tables, checks six fields, three cubic composita and the order change on adjoining a square root of minus one. |
| [frequency_check.py](frequency_check.py) | Uses the signed tables and split integral to check ten eight-decimal rational lower bounds and a weighted sum greater than 41.4504436. |
| [hurwitz_check.py](hurwitz_check.py) | Uses the certified central slopes and root boxes to recompute leading terms for the octic and the six tensor fields via finite Hurwitz zeta sums. Also checks bounds on the zeta slopes. |

For the number-field paper alone, use `verify_round3.py` followed by `hurwitz_check.py`. For the signed-table paper use `verify.py`, `verify_round2.py` and `frequency_check.py`. Running only `verify_round3.py` omits the full non-self-dual computations. The evaluations share FLINT. The independent programs cross-check formulas, arithmetic and discretizations within that common library.

## Reading the integer tables

The rows of `zeros-N.txt` are ordered by increasing ordinate. For a triple `k a b`, with signed ordinate $\gamma$ and $\rho=1/2+i\gamma$, the certified inequalities are

$$
 k<2^{64}\gamma<k+1,\qquad
 |2^{34}\Re L'(\rho)-a|<1,\qquad
 |2^{34}\Im L'(\rho)-b|<1.
$$

The derivative is with respect to the complex variable of the uncompleted function. The 52 and 68 tables contain both signs. Conjugating to the dual sends a row to `-k-1 a -b`. The remaining tables store positive ordinates only, with the same reflection for negative ordinates. The first column of `quadratic-32.txt` gives the signed fundamental discriminant before the three integers. Central zeros are checked separately. Row numbers in the papers start at zero.

| File | Rows | Absolute height |
| --- | ---: | ---: |
| [zeros-1.txt](zeros-1.txt) | 111 | 256 |
| [zeros-52.txt](zeros-52.txt) | 763 | 256 |
| [zeros-68.txt](zeros-68.txt) | 785 | 256 |
| [zeros-283.txt](zeros-283.txt) | 165 | 96 |
| [zeros-50000.txt](zeros-50000.txt) | 164 | 64 |
| [zeros-5.txt](zeros-5.txt) | 176 | 256 |
| [zeros-41.txt](zeros-41.txt) | 261 | 256 |
| [zeros-205.txt](zeros-205.txt) | 327 | 256 |
| [zeros-42025.txt](zeros-42025.txt) | 653 | 256 |
| [zeros-23040000.txt](zeros-23040000.txt) | 99 | 32 |
| [quadratic-32.txt](quadratic-32.txt) | 271 | 32 |

For the three degree-24 composita the scripts check the real interval and a selected conjugate pair of ordinates.
