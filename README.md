# Actuarial science projects

Four small projects on public data or a published mortality model. Each one tests a standard actuarial method against data it has not seen, or against an exact answer.

| Project | Question | Main result |
|---|---|---|
| [1. Motor claim pricing](01-motor-claim-pricing) | Do boosted trees predict claims better than a pricing GLM? | Yes, by 2.1% of Poisson deviance on 135,913 held-out policies |
| [2. Lee-Carter mortality](02-lee-carter-mortality) | How well does a mortality forecast made in 2001 describe 2002-2011? | 23% less error than assuming no improvement, but its 95% intervals held only 58% of outcomes |
| [3. Policy reserve solver](03-policy-reserve-solver) | How accurately can Thiele's equation be solved numerically? | Runge-Kutta is within 0.003 on a 100,000 policy with yearly steps; Euler is out by 1,463 |
| [4. Claims reserving](04-claims-reserving) | Were chain-ladder reserves enough to pay the claims that followed? | 0.2% below in total across 269 triangles, but the 95% intervals held only 77% of outcomes |

## Run it

Python 3.11 or later.

```
pip install -r requirements.txt
cd 01-motor-claim-pricing
python download_data.py     # not needed for project 3
python pricing.py
python -m pytest
```

The main scripts are `pricing.py`, `lee_carter.py`, `thiele.py` and `reserving.py`. Each writes its tables, chart and `metrics.json` to its `results/` folder, and every figure quoted in a README comes from there. Project 1 takes about 90 seconds and the others take a few seconds.

## Data

No raw data is stored here. The download scripts fetch fixed versions and check them.

- freMTPL2 French motor data, from [CASdatasets](https://github.com/dutangc/CASdatasets)
- England and Wales male mortality, from the [Human Mortality Database](https://www.mortality.org), as packaged in [StMoMo](https://github.com/amvillegas/StMoMo)
- US insurers' Schedule P claims, compiled by the [Casualty Actuarial Society](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p), from [chainladder-python](https://github.com/casact/chainladder-python)
