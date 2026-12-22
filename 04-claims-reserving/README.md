# Claims reserving

Claims can take years to settle. At any date an insurer must estimate how much it will still pay on accidents that have already happened. This project estimates that amount for US insurers as at the end of 2007, using only what was known then, and compares it with what they paid afterwards.

## Data

The Casualty Actuarial Society's Schedule P data covers accident years 1998-2007, each followed for ten years. A company's cumulative payments form a triangle: ten years are known for 1998 accidents, but only one for 2007.

Of 772 company and line combinations, 269 are used. The rest had missing years (107), average net premium under $1 million or a year with none (354), or a zero or negative paid total in the triangle (42). Companies that stopped reporting drop out, so the sample leans towards survivors.

## Method

1. **Chain ladder.** Measure how total payments grew from each year to the next in the past, and apply the same growth to recent accident years.
2. **Mack's standard error.** A formula for the uncertainty of that estimate, from random payments and from estimating the growth factors.
3. **Intervals.** 75% and 95% ranges, assuming the unpaid amount is lognormal.
4. **Benchmark.** The Cape Cod method, which bases unpaid claims on premiums and one pooled loss ratio.

The code reproduces Mack's published result for the Taylor-Ashe triangle: a reserve of 18,681 thousand with a standard error of 2,447 thousand.

## Results

| Line | Triangles | Chain-ladder total error | Cape Cod total error | Outcomes inside 95% interval |
|---|---|---|---|---|
| Private motor | 90 | +0.7% | +4.8% | 78% |
| Commercial motor | 67 | -8.3% | +3.5% | 84% |
| Workers' compensation | 36 | -7.5% | +7.7% | 67% |
| Other liability | 64 | +16.6% | +22.1% | 75% |
| Medical malpractice | 6 | -34.4% | +33.9% | 67% |
| Product liability | 6 | +26.0% | +24.9% | 83% |
| **All lines** | **269** | **-0.2%** | **+7.3%** | **77%** |

A minus sign means the reserve was too small. The 75% interval held 52% of outcomes.

![Reserves against outcomes](results/reserving.png)

## What it shows

- **The total hides large errors.** The -0.2% comes from errors that cancel, and private motor is 70% of the money. For a typical triangle the error was 3.6% of total claims cost, and 11% to 12% in the three liability lines.
- **The intervals are too narrow.** A 95% interval should miss about 1 in 20 outcomes. These missed more than 1 in 5, on both sides: 11% of outcomes were below and 12% above.
- **Neither method always wins.** Cape Cod was closer for commercial motor in total and for a typical triangle in the liability lines, where early payments say little about the final cost.

## Limits

- "Final" means paid by the end of the tenth year. Payments after that are ignored, which matters most for workers' compensation and medical malpractice.
- The two smallest lines have six triangles each, too few for conclusions.
- Companies face the same economy and law, so the 269 results are not independent.
- Mack's method measures uncertainty only if the past pattern continues.

## Questions to be ready for

- **What does chain ladder assume?** That each accident year develops in the same proportions, whatever its size, and that accident years are independent.
- **Why can it fail for recent years?** The 2007 estimate multiplies one small payment by all nine growth factors, so any oddity in that payment is magnified.
- **Why might the intervals be too narrow?** They exclude changes in claims handling, inflation or law, which affect many years at once.
- **How is hindsight kept out?** `upper()` deletes every payment made after 2007 before the model sees the triangle. Only the choice of companies used later data.
