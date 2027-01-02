# CryptoShield

### A Multi-Layered Real-Time Cryptocurrency Scam Detection and Alert System

CryptoShield is an AI-powered cybersecurity research prototype designed to detect and assess suspicious cryptocurrency activity across Bitcoin and Ethereum. It combines blockchain transaction monitoring, machine learning, anomaly detection, wallet risk assessment, and explainable AI to help identify potentially fraudulent activity.

## Key Features

- **Blockchain Monitoring:** Monitors Bitcoin and Ethereum transactions.
- **Scam Detection:** Identifies suspicious transaction patterns.
- **Wallet Risk Assessment:** Assigns risk scores to cryptocurrency wallets.
- **Machine Learning:** Uses TensorFlow.js-based scam classification.
- **Anomaly Detection:** Identifies unusual transaction behaviour.
- **Graph Analysis:** Examines relationships between wallets.
- **Threat Intelligence:** Integrates threat intelligence and community reports.
- **Explainable AI:** Provides supporting information for risk assessments.
- **Analytics Dashboard:** Displays transaction insights and wallet analysis.
- **Browser Extension:** Manifest V3 extension for on-page cryptocurrency scam warnings.

## Technology Stack

| Component | Technologies |
|---|---|
| Backend | Node.js, Express.js, WebSocket |
| Frontend | HTML, CSS, JavaScript |
| Machine Learning | TensorFlow.js |
| Blockchain | Bitcoin and Ethereum APIs |
| Research Pipeline | Python, pandas, NumPy, scikit-learn, TensorFlow/Keras |
| Browser Extension | Chrome Extension Manifest V3 |
## Application Screenshots

### Main Dashboard
![CryptoShield Dashboard](screenshots/Dashboard.png)

### Bitcoin Wallet Analysis
![Bitcoin Analysis](screenshots/Bitcoin.png)

### Ethereum Wallet Analysis
![Ethereum Analysis](screenshots/Ethereum.png)

### Transaction Graph Analysis
![Transaction Graph](screenshots/Graph.png)

## Project Architecture

```text
                  CryptoShield
                       |
          +------------+------------+
          |            |            |
       Backend      Frontend     Extension
          |            |            |
     Blockchain     Dashboard    Scam Warnings
     Monitoring     Analytics
          |
     Detection Engine
          |
   +------+------+---------+
   |      |      |         |
   ML   Anomaly  Graph   Threat
   |    Detection Analysis Intel
   +------+------+---------+
          |
    Wallet Risk Scoring
          |
     Risk Assessment
          |
      Dashboard
```

## Project Structure

```text
CryptoShield/
|
|-- server.js
|-- src/                 # Backend and detection modules
|-- public/              # Web dashboard and user interface
|-- extension/           # Browser extension
|-- research/            # Python research and model pipeline
|-- package.json
|-- package-lock.json
|-- README.md
|-- LICENSE
```
## System Architecture

See the [CryptoShield System Architecture](docs/ARCHITECTURE.md) for the complete architecture diagram and component descriptions.

## Installation and Setup

### Prerequisites

- Node.js and npm
- Python and pip (for the research pipeline)
- Google Chrome (for the browser extension)

### 1. Clone the repository

```bash
git clone https://github.com/Pailla-Nishitha/Cryptoshield.git
cd Cryptoshield
```

### 2. Install dependencies

```bash
npm install
```

### 3. Start CryptoShield

```bash
npm start
```

Open the application in your browser:

```text
http://localhost:3000
```

### 4. Install the browser extension

1. Open `chrome://extensions` in Google Chrome.
2. Enable Developer Mode.
3. Select **Load unpacked**.
4. Choose the `extension/` directory from the cloned project.

### 5. Set up the research environment

```bash
cd research
pip install -r requirements.txt
```

## Research and Development

The research directory contains Python scripts for:

- Baseline model training.
- Dataset preparation and validation.
- Feature ablation experiments.
- Statistical robustness analysis.
- Cost-sensitive model evaluation.

- Temporal drift analysis.

## Security and Disclaimer

CryptoShield is an academic cybersecurity prototype intended for research and educational purposes.

Risk scores and detection results are indicators for further investigation, not definitive proof of fraudulent activity. Users should independently verify suspicious transactions.

Do not commit API keys, passwords, private datasets, or other sensitive credentials to the repository.

## Author

**Pailla Nishitha**

- GitHub: https://github.com/Pailla-Nishitha

---

*CryptoShield — Intelligent Cryptocurrency Scam Detection and Risk Assessment.*