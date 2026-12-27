# Power quality classifier

A 2.4 kB neural network that names disturbances in the grid voltage.

![Tool](report/figures/tool.png)

## Features

- Network and training written without a library
- Eight classes, weights with 8 bits
- Draw on the wave and see the answer change

## Results

| Noise | Fixed rules | Network |
|---|---|---|
| 20 dB (strong) | 68.6% | 92.9% |
| 30 dB | 92.2% | 97.5% |
| 40 dB (weak) | 99.2% | 97.5% |

Method and limits: [report](report/report.pdf).

## Run it

Needs Node.js 22 or newer. There are no packages to install.

```
npm start              # http://127.0.0.1:4414
npm test
npm run train
npm run experiments
```

Training and test signals come from formulas. Real signals will give lower values.

Developed with AI assistance (Claude).
