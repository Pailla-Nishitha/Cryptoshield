# CryptoShield

Real-time cryptocurrency scam detection and alert system. CryptoShield monitors Bitcoin and Ethereum transactions, scores wallet risk, classifies scam patterns with machine learning, and pushes live alerts to a web dashboard and a browser extension.

## Features

- Real-time transaction monitoring (Bitcoin and Ethereum collectors)
- Suspicious pattern detection and rule-based scoring
- Wallet risk scoring
- ML scam classification (TensorFlow.js) with an explainable-AI module
- Anomaly detection
- Graph analysis of wallet relationships
- Threat intelligence and community reporting
- Social media monitoring
- Exchange integration and a blockchain abstraction layer
- Predictive scam detection
- Live web dashboard over WebSocket, with analytics, graph, and wallet verification pages
- Browser extension (Manifest V3) for on-page scam warnings

## Tech stack

- Node.js, Express.js, WebSocket (`ws`)
- TensorFlow.js, Axios, Compromise, Natural
- Vanilla JS frontend
- Python research pipeline: pandas, NumPy, scikit-learn, TensorFlow/Keras, matplotlib, seaborn

## Project structure

```
server.js            Express + WebSocket server entry point
src/                 Backend modules (collectors, detectors, scoring, XAI, etc.)
public/              Web dashboard (index, analytics, graph, wallet)
extension/           Browser extension (Manifest V3)
research/            Python data and ML research pipeline plus notebooks
package.json         Node dependencies and scripts
```

## Getting started

### Backend and dashboard

```bash
npm install
npm start
```

The server runs on http://localhost:3000 by default (override with the `PORT` environment variable).

### Browser extension

1. Open `chrome://extensions`
2. Enable Developer mode
3. Choose "Load unpacked" and select the `extension/` folder

### Research pipeline

```bash
cd research
pip install -r requirements.txt
```

## Notes

- The academic manuscript and paper files are intentionally not included in this repository.
- No credentials or API keys are stored in this repository.
