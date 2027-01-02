\# CryptoShield – System Architecture



CryptoShield follows a modular architecture combining blockchain transaction collection, suspicious activity detection, machine-learning analysis, threat intelligence, wallet risk assessment and real-time dashboard updates.



\## Architecture Diagram



```mermaid

flowchart TB

&#x20;   USER\["User"] --> FRONT\["Web Dashboard<br/>HTML · CSS · JavaScript"]

&#x20;   EXT\["Browser Extension"] --> BACKEND

&#x20;   FRONT <-->|"REST API · fetch()"| BACKEND\["Node.js + Express<br/>server.js"]

&#x20;   FRONT <-->|"WebSocket"| WS\["WebSocket Server"]



&#x20;   subgraph COLLECTION\["Blockchain Collection"]

&#x20;       BTC\["Bitcoin Collector"]

&#x20;       ETH\["Ethereum Collector"]

&#x20;       BTCAPI\["Bitcoin Data API"]

&#x20;       ETHAPI\["Ethereum Data API"]

&#x20;       BTCAPI --> BTC

&#x20;       ETHAPI --> ETH

&#x20;   end



&#x20;   BTC --> PIPE\["Transaction Processing"]

&#x20;   ETH --> PIPE



&#x20;   subgraph DETECTION\["Detection and Analysis"]

&#x20;       SD\["Suspicious Detector"]

&#x20;       TI\["Threat Intelligence"]

&#x20;       ML\["ML Scam Detector"]

&#x20;       AN\["Anomaly Detector"]

&#x20;       CL\["ML Scam Classifier"]

&#x20;       PR\["Predictive Scam Detector"]

&#x20;       WR\["Wallet Risk Scorer"]

&#x20;       GA\["Graph Analyzer"]

&#x20;       XAI\["Explainable AI"]

&#x20;   end



&#x20;   PIPE --> SD

&#x20;   PIPE --> TI

&#x20;   BACKEND --> ML

&#x20;   BACKEND --> AN

&#x20;   BACKEND --> CL

&#x20;   BACKEND --> PR

&#x20;   BACKEND --> WR

&#x20;   BACKEND --> GA

&#x20;   BACKEND --> XAI



&#x20;   subgraph SUPPORT\["Supporting Modules"]

&#x20;       ALERT\["Alert Manager"]

&#x20;       COMMUNITY\["Community Reporting"]

&#x20;       SOCIAL\["Social Media Monitor"]

&#x20;       EXCHANGE\["Exchange Integration"]

&#x20;       BLOCK\["Blockchain Abstraction Layer"]

&#x20;   end



&#x20;   SD --> ALERT

&#x20;   TI --> ALERT

&#x20;   BACKEND --> COMMUNITY

&#x20;   BACKEND --> SOCIAL

&#x20;   BACKEND --> EXCHANGE

&#x20;   BACKEND --> BLOCK



&#x20;   PIPE --> WS

&#x20;   ALERT --> WS



&#x20;   subgraph RESEARCH\["Python Research Pipeline"]

&#x20;       DATA\["Dataset Preparation"]

&#x20;       TRAIN\["Baseline Model Training"]

&#x20;       EVAL\["Statistical Analysis"]

&#x20;       TEST\["Model Validation"]

&#x20;       DATA --> TRAIN --> EVAL --> TEST

&#x20;   end

```



\## Main Components



\- \*\*Frontend:\*\* Dashboard, wallet analysis, analytics and transaction graph pages.

\- \*\*Backend:\*\* Node.js, Express REST APIs and WebSocket communication.

\- \*\*Blockchain collection:\*\* Bitcoin and Ethereum transaction collectors.

\- \*\*Detection:\*\* Suspicious activity detection, machine learning, anomaly detection and wallet risk scoring.

\- \*\*Threat intelligence:\*\* Blacklist checks, fraud reports and threat-feed management.

\- \*\*Supporting modules:\*\* Alerts, community reporting, social monitoring, exchange integration and explainable AI.

\- \*\*Research:\*\* Python-based dataset preparation, model training and validation.



\## Communication



The dashboard communicates with the backend through REST API requests and receives real-time updates through WebSocket connections.



