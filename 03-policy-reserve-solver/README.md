# Policy reserve solver

A life insurer collects level premiums while the risk of death rises with age. Early premiums are more than the risk costs, so the insurer must hold the difference as a **reserve**. Thiele's equation describes how the reserve V changes:

> dV/dt = δV + P − μ(x+t)(S − V)

It grows with interest (δV) and premiums (P). It falls by the expected cost of deaths: the death rate μ times the amount the insurer must add to the reserve to pay the sum assured S.

## Method

- **Policies.** A 20-year endowment (pays on death or at the end) and a 20-year term policy (pays only on death). Age 40, sum assured 100,000, continuous premiums, 5% interest.
- **Mortality.** Makeham's law, μ(x) = 0.00022 + 0.0000027 × 1.124ˣ, the Standard Ultimate Survival Model of Dickson, Hardy and Waters.
- **Premium.** Set so that the expected values of premiums and benefits are equal at the start.
- **Solve.** The reserve at the end is known, so the equation is solved backwards, by Euler's method and by fourth-order Runge-Kutta (RK4).
- **Check.** Results are compared with the prospective formula: the expected value of future benefits less future premiums, computed by numerical integration to high precision. A test also checks the solver against the closed-form answer that exists when mortality is constant.

## Results

Largest error in the endowment reserve, compared at each policy year:

| Steps a year | Euler | RK4 |
|---|---|---|
| 1 | 1,463 | 0.0029 |
| 2 | 724 | 0.00018 |
| 4 | 360 | 0.000011 |
| 8 | 180 | 0.0000007 |

Halving the step halves Euler's error and divides RK4's by about 16, as theory predicts.

![Reserves and convergence](results/reserves.png)

Reserve after 10 years if conditions change while the premium stays fixed:

| Change | Endowment (base 38,029) | Term (base 568) |
|---|---|---|
| Interest 1 point lower | +13.3% | +6.8% |
| Interest 1 point higher | -11.9% | -6.3% |
| Mortality 10% higher | +0.1% | +26.2% |
| Mortality 20% higher | +0.2% | +52.4% |

The endowment is mainly a savings product, so interest matters most. The term policy is almost pure protection, so mortality matters most. In money, its 52% rise is only 297, against 5,055 for the endowment when interest falls by one point.

## Limits

- No expenses, tax, policy cancellations or profit margin.
- Interest is constant. Real reserves use a curve of rates.
- The mortality law is a textbook model, not fitted to policyholders.

## Questions to be ready for

- **Why solve backwards?** The end value is known exactly, and the reserve at time 0 must come out as zero, which is a useful check.
- **Why is S − V at risk and not S?** The insurer already holds V, so a death costs it only the remainder.
- **Why does the term reserve rise and then fall?** Premiums first exceed the cost of risk, then fall short of it. Nothing is owed at the end if the person survives.
- **Why is RK4 better?** Euler uses the slope at one end of the step. RK4 combines four slopes, so its error shrinks with the fourth power of the step.
