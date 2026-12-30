let ws;
let transactions = [];
let suspiciousTransactions = [];

const connectionStatus = document.getElementById('connection-status');
const statusDot = document.querySelector('.status-dot');
const txCount = document.getElementById('tx-count');
const suspiciousCount = document.getElementById('suspicious-count');
const transactionsBody = document.getElementById('transactions-body');
const suspiciousBody = document.getElementById('suspicious-body');
const walletAddressInput = document.getElementById('wallet-address');
const networkSelect = document.getElementById('network-select');
const checkRiskBtn = document.getElementById('check-risk-btn');
const riskResult = document.getElementById('risk-result');
const scoreCircle = document.getElementById('score-circle');
const scoreValue = document.getElementById('score-value');
const riskLevel = document.getElementById('risk-level');
const detailAddress = document.getElementById('detail-address');
const detailNetwork = document.getElementById('detail-network');
const detailAge = document.getElementById('detail-age');
const detailTxCount = document.getElementById('detail-tx-count');
const detailVolume = document.getElementById('detail-volume');
const factorsList = document.getElementById('factors-list');
const mlWalletAddressInput = document.getElementById('ml-wallet-address');
const mlNetworkSelect = document.getElementById('ml-network-select');
const checkMLBtn = document.getElementById('check-ml-btn');
const mlResult = document.getElementById('ml-result');
const fraudCircle = document.getElementById('fraud-circle');
const fraudProb = document.getElementById('fraud-prob');
const mlClassification = document.getElementById('ml-classification');
const mlAmount = document.getElementById('ml-amount');
const mlFrequency = document.getElementById('ml-frequency');
const mlWalletAge = document.getElementById('ml-wallet-age');
const mlTxCount = document.getElementById('ml-tx-count');
const mlConnections = document.getElementById('ml-connections');
const anomalyAmountInput = document.getElementById('anomaly-amount');
const anomalyFrequencyInput = document.getElementById('anomaly-frequency');
const anomalyWalletAgeInput = document.getElementById('anomaly-wallet-age');
const anomalyTxCountInput = document.getElementById('anomaly-tx-count');
const anomalyConnectionsInput = document.getElementById('anomaly-connections');
const checkAnomalyBtn = document.getElementById('check-anomaly-btn');
const randomAnomalyBtn = document.getElementById('random-anomaly-btn');
const anomalyResult = document.getElementById('anomaly-result');
const reconCircle = document.getElementById('recon-circle');
const reconError = document.getElementById('recon-error');
const anomalySeverity = document.getElementById('anomaly-severity');
const anomalyStatus = document.getElementById('anomaly-status');
const anomalyThreshold = document.getElementById('anomaly-threshold');
const anomalyFeatures = document.getElementById('anomaly-features');
const randomClassifyBtn = document.getElementById('random-classify-btn');
const classifyResult = document.getElementById('classify-result');
const categoryCircle = document.getElementById('category-circle');
const categoryName = document.getElementById('category-name');
const confidenceBadge = document.getElementById('confidence-badge');
const probabilitiesList = document.getElementById('probabilities-list');
const featuresList = document.getElementById('features-list');
const randomXaiBtn = document.getElementById('random-xai-btn');
const xaiResult = document.getElementById('xai-result');
const xaiScoreCircle = document.getElementById('xai-score-circle');
const xaiScoreValue = document.getElementById('xai-score-value');
const xaiPrediction = document.getElementById('xai-prediction');
const xaiSummaryText = document.getElementById('xai-summary-text');
const xaiRiskFactorsList = document.getElementById('xai-risk-factors-list');
const xaiSafeFactorsList = document.getElementById('xai-safe-factors-list');
const xaiContributionsList = document.getElementById('xai-contributions-list');

// THREAT INTELLIGENCE DASHBOARD VARIABLES
const checkWalletBtn = document.getElementById('check-wallet-btn');
const checkWalletAddress = document.getElementById('check-wallet-address');
const checkWalletNetwork = document.getElementById('check-wallet-network');
const updateFeedsBtn = document.getElementById('update-feeds-btn');
const toggleAutoUpdateBtn = document.getElementById('toggle-auto-update-btn');
const statBlacklisted = document.getElementById('stat-blacklisted');
const statFraudReports = document.getElementById('stat-fraud-reports');
const statFeeds = document.getElementById('stat-feeds');
const statLastUpdate = document.getElementById('stat-last-update');
const statRecentMatches = document.getElementById('stat-recent-matches');
const statAutoUpdate = document.getElementById('stat-auto-update');
const walletCheckResult = document.getElementById('wallet-check-result');
const walletCheckContent = document.getElementById('wallet-check-content');
const blacklistTableBody = document.getElementById('blacklist-table-body');
const fraudReportsList = document.getElementById('fraud-reports-list');
const feedsList = document.getElementById('feeds-list');
const recentMatchesList = document.getElementById('recent-matches-list');

// COMMUNITY REPORTING DASHBOARD VARIABLES
const reportAddress = document.getElementById('report-address');
const reportNetwork = document.getElementById('report-network');
const reportCategory = document.getElementById('report-category');
const reportReporter = document.getElementById('report-reporter');
const reportDescription = document.getElementById('report-description');
const reportEvidence = document.getElementById('report-evidence');
const submitReportBtn = document.getElementById('submit-report-btn');
const reportsList = document.getElementById('reports-list');
const reportsFilter = document.getElementById('reports-filter');
const usersList = document.getElementById('users-list');

function initWebSocket() {
  ws = new WebSocket(`ws://${window.location.host}`);

  ws.onopen = () => {
    connectionStatus.textContent = 'Connected';
    statusDot.classList.add('connected');
  };

  ws.onmessage = (event) => {
    const message = JSON.parse(event.data);
    
    switch (message.type) {
      case 'initialData':
        transactions = message.data.transactions;
        suspiciousTransactions = message.data.suspiciousTransactions;
        if (message.data.alerts) {
          alerts = message.data.alerts;
        }
        updateTables();
        updateCounts();
        loadAlertStats();
        break;
      case 'newTransaction':
        transactions.unshift(message.data);
        if (transactions.length > 100) transactions.pop();
        updateTransactionsTable();
        updateCounts();
        break;
      case 'suspiciousAlert':
        suspiciousTransactions.unshift(message.data);
        if (suspiciousTransactions.length > 50) suspiciousTransactions.pop();
        updateSuspiciousTable();
        updateCounts();
        break;
      case 'newAlert':
        alerts.unshift(message.data);
        loadAlertStats();
        if (document.getElementById('alerts-tab').classList.contains('active')) {
          loadAlerts();
        }
        break;
    }
  };

  ws.onclose = () => {
    connectionStatus.textContent = 'Disconnected';
    statusDot.classList.remove('connected');
    setTimeout(initWebSocket, 3000);
  };

  ws.onerror = (error) => {
    console.error('WebSocket error:', error);
  };
}

function formatAddress(address) {
  if (!address || address === 'Unknown') return address;
  return `${address.slice(0, 8)}...${address.slice(-8)}`;
}

function formatHash(hash) {
  return `${hash.slice(0, 10)}...${hash.slice(-10)}`;
}

function formatTime(timestamp) {
  const date = new Date(timestamp);
  return date.toLocaleString();
}

function updateTransactionsTable() {
  transactionsBody.innerHTML = transactions.map((tx, index) => `
    <tr class="${index === 0 ? 'new' : ''}">
      <td><span class="network-badge ${tx.network.toLowerCase() === 'bitcoin' ? 'network-btc' : 'network-eth'}">${tx.network}</span></td>
      <td><span class="hash">${formatHash(tx.hash)}</span></td>
      <td><span class="address">${formatAddress(tx.from)}</span></td>
      <td><span class="address">${formatAddress(tx.to)}</span></td>
      <td><strong>${tx.amount}</strong> ${tx.network === 'Bitcoin' ? 'BTC' : 'ETH'}</td>
      <td>${formatTime(tx.timestamp)}</td>
      <td><span class="status-badge status-confirmed">${tx.status}</span></td>
    </tr>
  `).join('');
}

function updateSuspiciousTable() {
  suspiciousBody.innerHTML = suspiciousTransactions.map((tx, index) => `
    <tr class="${index === 0 ? 'new' : ''}">
      <td><span class="network-badge ${tx.network.toLowerCase() === 'bitcoin' ? 'network-btc' : 'network-eth'}">${tx.network}</span></td>
      <td><span class="alert-badge">${tx.alertType}</span></td>
      <td><span class="hash">${formatHash(tx.hash)}</span></td>
      <td><strong>${tx.amount}</strong> ${tx.network === 'Bitcoin' ? 'BTC' : 'ETH'}</td>
      <td>${formatTime(tx.timestamp)}</td>
    </tr>
  `).join('');
}

function updateTables() {
  updateTransactionsTable();
  updateSuspiciousTable();
}

function updateCounts() {
  txCount.textContent = transactions.length;
  suspiciousCount.textContent = suspiciousTransactions.length;
}

function getRiskLevelColor(level) {
  switch (level) {
    case 'Safe': return '#10b981';
    case 'Medium Risk': return '#f59e0b';
    case 'High Risk': return '#ef4444';
    case 'Scam Wallet': return '#7f1d1d';
    default: return '#64748b';
  }
}

async function checkWalletRisk() {
  const address = walletAddressInput.value.trim();
  const network = networkSelect.value;

  if (!address) {
    alert('Please enter a wallet address');
    return;
  }

  checkRiskBtn.textContent = 'Checking...';
  checkRiskBtn.disabled = true;

  try {
    const response = await fetch(`/api/wallet-risk?address=${encodeURIComponent(address)}&network=${encodeURIComponent(network)}`);
    const data = await response.json();

    if (response.ok) {
      displayRiskResult(data);
    } else {
      alert('Error: ' + (data.error || 'Failed to check risk'));
    }
  } catch (error) {
    console.error('Error checking wallet risk:', error);
    alert('Failed to check wallet risk');
  } finally {
    checkRiskBtn.textContent = 'Check Risk';
    checkRiskBtn.disabled = false;
  }
}

function displayRiskResult(data) {
  riskResult.classList.remove('hidden');

  const color = getRiskLevelColor(data.level);
  
  scoreCircle.style.borderColor = color;
  scoreValue.style.color = color;
  scoreValue.textContent = data.score;

  riskLevel.textContent = data.level;
  riskLevel.style.backgroundColor = color;
  riskLevel.style.color = data.level === 'Safe' ? '#0f172a' : 'white';

  detailAddress.textContent = data.details.address;
  detailNetwork.textContent = data.details.network;
  detailAge.textContent = data.details.walletAge;
  detailTxCount.textContent = data.details.transactionCount;
  detailVolume.textContent = data.details.totalVolume;

  if (data.riskFactors.length > 0) {
    factorsList.innerHTML = data.riskFactors.map(factor => `<li>${factor}</li>`).join('');
    factorsList.parentElement.style.display = 'block';
  } else {
    factorsList.parentElement.style.display = 'none';
  }
}

function getMLClassificationColor(classification) {
  switch (classification) {
    case 'LEGITIMATE': return '#10b981';
    case 'MEDIUM RISK': return '#f59e0b';
    case 'HIGH RISK': return '#ef4444';
    case 'SCAM': return '#7f1d1d';
    default: return '#64748b';
  }
}

async function checkMLScam() {
  const address = mlWalletAddressInput.value.trim();
  const network = mlNetworkSelect.value;

  if (!address) {
    alert('Please enter a wallet address');
    return;
  }

  checkMLBtn.textContent = 'Analyzing...';
  checkMLBtn.disabled = true;

  try {
    const response = await fetch(`/api/ml-detect?address=${encodeURIComponent(address)}&network=${encodeURIComponent(network)}`);
    const data = await response.json();

    if (response.ok) {
      displayMLResult(data);
    } else {
      alert('Error: ' + (data.error || 'Failed to run detection'));
    }
  } catch (error) {
    console.error('Error running ML detection:', error);
    alert('Failed to run ML detection');
  } finally {
    checkMLBtn.textContent = 'Run Detection';
    checkMLBtn.disabled = false;
  }
}

function displayMLResult(data) {
  mlResult.classList.remove('hidden');

  const color = getMLClassificationColor(data.classification);
  
  fraudCircle.style.borderColor = color;
  fraudProb.style.color = color;
  fraudProb.textContent = data.fraudProbability + '%';

  mlClassification.textContent = data.classification;
  mlClassification.style.backgroundColor = color;
  mlClassification.style.color = data.classification === 'LEGITIMATE' ? '#0f172a' : 'white';

  mlAmount.textContent = data.features.amount.toFixed(2);
  mlFrequency.textContent = data.features.frequency.toFixed(2);
  mlWalletAge.textContent = data.features.walletAge.toFixed(0) + ' days';
  mlTxCount.textContent = data.features.txCount.toFixed(0);
  mlConnections.textContent = data.features.connections.toFixed(0);
}

function getAnomalyColor(severity) {
  switch (severity) {
    case 'Normal': return '#10b981';
    case 'Medium': return '#f59e0b';
    case 'High': return '#ef4444';
    case 'Critical': return '#7f1d1d';
    default: return '#64748b';
  }
}

async function checkAnomaly(useRandom = false) {
  let queryParams = '';
  if (!useRandom) {
    const amount = anomalyAmountInput.value;
    const frequency = anomalyFrequencyInput.value;
    const walletAge = anomalyWalletAgeInput.value;
    const txCount = anomalyTxCountInput.value;
    const connections = anomalyConnectionsInput.value;
    
    if (!amount || !frequency || !walletAge || !txCount || !connections) {
      alert('Please fill in all fields or use Random Test');
      return;
    }
    
    queryParams = `?amount=${encodeURIComponent(amount)}&frequency=${encodeURIComponent(frequency)}&walletAge=${encodeURIComponent(walletAge)}&txCount=${encodeURIComponent(txCount)}&connections=${encodeURIComponent(connections)}`;
  }
  
  checkAnomalyBtn.textContent = 'Detecting...';
  checkAnomalyBtn.disabled = true;
  
  try {
    const response = await fetch(`/api/detect-anomaly${queryParams}`);
    const data = await response.json();
    
    if (response.ok) {
      displayAnomalyResult(data);
    } else {
      alert('Error: ' + (data.error || 'Failed to detect anomaly'));
    }
  } catch (error) {
    console.error('Error detecting anomaly:', error);
    alert('Failed to detect anomaly');
  } finally {
    checkAnomalyBtn.textContent = 'Detect Anomaly';
    checkAnomalyBtn.disabled = false;
  }
}

function randomTest() {
  const isAnomaly = Math.random() < 0.5; // 50% chance of random anomaly
  anomalyAmountInput.value = isAnomaly ? Math.floor(Math.random() * 500 + 500) : Math.floor(Math.random() * 100);
  anomalyFrequencyInput.value = isAnomaly ? Math.floor(Math.random() * 200 + 200) : Math.floor(Math.random() * 50);
  anomalyWalletAgeInput.value = isAnomaly ? Math.floor(Math.random() * 30 + 1) : Math.floor(Math.random() * 365 + 30);
  anomalyTxCountInput.value = isAnomaly ? Math.floor(Math.random() * 500 + 500) : Math.floor(Math.random() * 200);
  anomalyConnectionsInput.value = isAnomaly ? Math.floor(Math.random() * 200 + 100) : Math.floor(Math.random() * 50);
}

function displayAnomalyResult(data) {
  anomalyResult.classList.remove('hidden');
  
  const color = getAnomalyColor(data.severity);
  
  reconCircle.style.borderColor = color;
  reconError.style.color = color;
  reconError.textContent = data.reconstructionError;
  
  anomalySeverity.textContent = data.severity;
  anomalySeverity.style.backgroundColor = color;
  anomalySeverity.style.color = data.severity === 'Normal' ? '#0f172a' : 'white';
  
  anomalyStatus.textContent = data.isAnomaly ? '⚠️ ANOMALY DETECTED' : '✅ Normal';
  anomalyStatus.style.color = data.isAnomaly ? '#ef4444' : '#10b981';
  anomalyStatus.style.fontWeight = '700';
  
  anomalyThreshold.textContent = data.threshold;
  
  const features = data.features;
  anomalyFeatures.textContent = `Amt: ${features[0].toFixed(2)}, Freq: ${features[1].toFixed(2)}, Age: ${features[2].toFixed(0)}d, Tx: ${features[3].toFixed(0)}, Con: ${features[4].toFixed(0)}`;
}

function getCategoryColor(category) {
  switch (category) {
    case 'Legitimate': return '#10b981';
    case 'Phishing Wallet': return '#f59e0b';
    case 'Ponzi Scheme': return '#f97316';
    case 'Rug Pull': return '#ef4444';
    case 'Fake Airdrop': return '#dc2626';
    case 'Honeypot Token': return '#b91c1c';
    case 'Pump-and-Dump': return '#991b1b';
    case 'Fake Exchange': return '#7f1d1d';
    default: return '#64748b';
  }
}

async function randomClassify() {
  randomClassifyBtn.textContent = 'Classifying...';
  randomClassifyBtn.disabled = true;
  
  try {
    const response = await fetch('/api/classify-scam');
    const data = await response.json();
    
    if (response.ok) {
      displayClassifyResult(data);
    } else {
      alert('Error: ' + (data.error || 'Failed to classify'));
    }
  } catch (error) {
    console.error('Error classifying:', error);
    alert('Failed to classify');
  } finally {
    randomClassifyBtn.textContent = 'Generate Random Test';
    randomClassifyBtn.disabled = false;
  }
}

function displayClassifyResult(data) {
  classifyResult.classList.remove('hidden');

  const color = getCategoryColor(data.prediction);

  categoryCircle.style.borderColor = color;
  categoryName.style.color = color;
  categoryName.textContent = data.prediction;

  confidenceBadge.textContent = data.confidence + '%';
  confidenceBadge.style.backgroundColor = color;
  confidenceBadge.style.color = data.prediction === 'Legitimate' ? '#0f172a' : 'white';

  probabilitiesList.innerHTML = data.allProbabilities.map(prob => `
    <div class="probability-item">
      <span class="probability-name">${prob.category}</span>
      <div class="probability-bar-container">
        <div class="probability-bar" style="width: ${prob.probability}%; background: ${getCategoryColor(prob.category)}"></div>
      </div>
      <span class="probability-value" style="color: ${getCategoryColor(prob.category)}">${prob.probability}%</span>
    </div>
  `).join('');

  featuresList.innerHTML = data.featureNames.map((name, i) => `
    <div class="feature-item">
      <span class="feature-name">${name}</span>
      <span class="feature-value">${typeof data.features[i] === 'number' ? data.features[i].toFixed(2) : data.features[i]}</span>
    </div>
  `).join('');
}

function getXAIRiskScoreColor(score) {
  if (score <= 25) return '#10b981'; // Safe (Green)
  if (score <= 50) return '#f59e0b'; // Medium (Orange)
  if (score <= 75) return '#ef4444'; // High (Red)
  return '#7f1d1d'; // Critical (Dark Red)
}

async function generateXAIExplanation() {
  randomXaiBtn.textContent = 'Generating...';
  randomXaiBtn.disabled = true;

  try {
    const response = await fetch('/api/xai-explain');
    const data = await response.json();

    if (response.ok) {
      displayXAIResult(data);
    } else {
      alert('Error: ' + (data.error || 'Failed to generate explanation'));
    }
  } catch (error) {
    console.error('Error in XAI generation:', error);
    alert('Failed to generate XAI explanation');
  } finally {
    randomXaiBtn.textContent = 'Generate Random Explanation';
    randomXaiBtn.disabled = false;
  }
}

function displayXAIResult(data) {
  xaiResult.classList.remove('hidden');

  // Risk score display
  const riskColor = getXAIRiskScoreColor(data.overallRiskScore);
  xaiScoreCircle.style.borderColor = riskColor;
  xaiScoreValue.style.color = riskColor;
  xaiScoreValue.textContent = Math.round(data.overallRiskScore);

  // Prediction display
  xaiPrediction.textContent = data.prediction.prediction;
  xaiPrediction.style.backgroundColor = getCategoryColor(data.prediction.prediction);
  xaiPrediction.style.color = data.prediction.isScam ? 'white' : '#0f172a';

  // Summary text
  xaiSummaryText.textContent = data.summary;

  // Risk factors list (top 3)
  const topRiskFactors = data.riskFactors.slice(0, 3);
  xaiRiskFactorsList.innerHTML = topRiskFactors.length > 0
    ? topRiskFactors.map(factor => `
        <div class="xai-factor-item risk">
          <span class="xai-factor-text">${factor.description}</span>
          <span class="xai-factor-score" style="color: #ef4444">${factor.score}</span>
        </div>
      `).join('')
    : '<p style="color: #10b981">No significant risk factors detected.</p>';

  // Safe factors list (top 3)
  const topSafeFactors = data.safeFactors.slice(0, 3);
  xaiSafeFactorsList.innerHTML = topSafeFactors.length > 0
    ? topSafeFactors.map(factor => `
        <div class="xai-factor-item safe">
          <span class="xai-factor-text">${factor.description}</span>
          <span class="xai-factor-score" style="color: #10b981">+${factor.score}</span>
        </div>
      `).join('')
    : '<p style="color: #94a3b8">No significant safe factors detected.</p>';

  // Feature contributions bar chart (all features)
  xaiContributionsList.innerHTML = data.contributions.map(contrib => {
    const barWidth = Math.abs(contrib.score);
    let barClass = contrib.score >= 0 ? 'xai-contribution-bar-positive' : 'xai-contribution-bar-negative';
    let barStyle = 'width: ' + barWidth + '%';

    return `
      <div class="xai-contribution-item">
        <span class="xai-contribution-name">${contrib.feature}</span>
        <div class="xai-contribution-bar-container">
          <div class="${barClass}" style="${barStyle}"></div>
        </div>
        <span class="xai-contribution-score" style="color: ${contrib.score >= 0 ? '#10b981' : '#ef4444'}">
          ${contrib.score >= 0 ? '+' : ''}${contrib.score}
        </span>
      </div>
    `;
  }).join('');
}

// THREAT INTELLIGENCE DASHBOARD FUNCTIONS
let autoUpdateActive = false;

function getRiskScoreColor(score) {
  if (score >= 90) return '#ef4444';
  if (score >= 70) return '#f97316';
  if (score >= 50) return '#f59e0b';
  if (score >= 30) return '#84cc16';
  return '#10b981';
}

async function loadThreatIntelDashboard() {
  await Promise.all([
    loadThreatStats(),
    loadBlacklistedWallets(),
    loadFraudReports(),
    loadThreatFeeds(),
    loadRecentMatches()
  ]);
}

async function loadThreatStats() {
  const res = await fetch('/api/threat-intel/stats');
  const data = await res.json();
  
  statBlacklisted.textContent = data.totalBlacklisted;
  statFraudReports.textContent = data.fraudReportCount;
  statFeeds.textContent = data.activeFeeds + '/' + data.totalFeeds;
  statRecentMatches.textContent = data.recentMatches;
  statLastUpdate.textContent = new Date(data.lastUpdate).toLocaleString();
  
  autoUpdateActive = data.autoUpdateActive;
  statAutoUpdate.textContent = data.autoUpdateActive ? 'Active' : 'Inactive';
  statAutoUpdate.style.color = data.autoUpdateActive ? '#10b981' : '#64748b';
  toggleAutoUpdateBtn.textContent = data.autoUpdateActive ? 'Stop Auto-Update' : 'Start Auto-Update';
}

async function loadBlacklistedWallets() {
  const res = await fetch('/api/threat-intel/blacklist');
  const data = await res.json();
  
  blacklistTableBody.innerHTML = data.wallets.map(wallet => {
    const networkBadge = wallet.network.toLowerCase() === 'bitcoin' ? 'network-btc' : 'network-eth';
    const riskColor = getRiskScoreColor(wallet.riskScore);
    return `
    <tr>
      <td><span class="network-badge ${networkBadge}">${wallet.network}</span></td>
      <td class="address">${formatAddress(wallet.address)}</td>
      <td class="tag" style="background: ${riskColor}20; color: ${riskColor}">${wallet.category}</td>
      <td>
        <span style="color: ${riskColor}; font-weight: bold;">${wallet.riskScore}</span>
      </td>
      <td>${wallet.reports}</td>
      <td>${wallet.source}</td>
      <td>${wallet.firstSeen}</td>
    </tr>
  `;
  }).join('');
}

async function loadFraudReports() {
  const res = await fetch('/api/threat-intel/fraud-reports');
  const data = await res.json();
  
  fraudReportsList.innerHTML = data.map(report => `
    <div class="fraud-report-item">
      <div>
        <div class="fraud-report-title">${report.title}</div>
        <div class="fraud-report-date">${report.date} • Reported by ${report.reported} users • Source: ${report.feed}</div>
      </div>
      <div class="tag" style="color: #ef4444">${report.status}</div>
    </div>
  `).join('');
}

async function loadThreatFeeds() {
  const res = await fetch('/api/threat-intel/feeds');
  const data = await res.json();
  
  feedsList.innerHTML = data.map(feed => `
    <div class="feed-item">
      <div>
        <div class="feed-name">${feed.name}</div>
        <div class="feed-updates">Last Update: ${new Date(feed.lastUpdate).toLocaleString()}</div>
      </div>
      <div style="text-align: right;">
        <div class="feed-status" style="color: ${feed.status === 'active' ? '#10b981' : feed.status === 'error' ? '#ef4444' : '#64748b'}">${feed.status}</div>
        <div class="feed-updates">+${feed.newEntries} new</div>
      </div>
    </div>
  `).join('');
}

async function loadRecentMatches() {
  const res = await fetch('/api/threat-intel/recent-matches');
  const data = await res.json();
  
  recentMatchesList.innerHTML = data.length > 0 ? data.map(match => {
    const matchesStr = match.matches.map(m => m.category + ' (' + m.addressType + ')').join(', ');
    const riskColor = getRiskScoreColor(match.maxRiskScore);
    return `
    <div class="recent-match-item">
      <div style="flex: 1;">
        <div class="recent-match-title">
          <span style="color: #ef4444;">⚠️</span>
          ${match.tx.network} Transaction Match
        </div>
        <div class="recent-match-details">
          ${matchesStr}
        </div>
        <div class="recent-match-time">${formatTime(match.timestamp)}</div>
      </div>
      <div class="recent-match-risk" style="color: ${riskColor}; font-weight: bold;">
        Risk: ${match.maxRiskScore}
      </div>
    </div>
  `;
  }).join('') : `
    <div style="color: #64748b; padding: 20px; text-align: center;">No recent matches found</div>
  `;
}

async function checkWalletAgainstBlacklist() {
  const address = checkWalletAddress.value.trim();
  if (!address) {
    alert('Please enter a wallet address');
    return;
  }
  
  let url = '/api/threat-intel/check-wallet?address=' + encodeURIComponent(address);
  if (checkWalletNetwork.value !== 'all') {
    url += '&network=' + encodeURIComponent(checkWalletNetwork.value);
  }
  
  const res = await fetch(url);
  const data = await res.json();
  
  walletCheckResult.classList.remove('hidden');
  
  if (data.isBlacklisted) {
    walletCheckContent.innerHTML = data.matches.map(match => {
      const riskColor = getRiskScoreColor(match.riskScore);
      return `
      <div class="blacklisted-match">
        <h4 style="color: #ef4444; margin-bottom: 8px;">⚠️ Wallet is BLACKLISTED!</h4>
        <p><strong>Category:</strong> ${match.category}</p>
        <p><strong>Source:</strong> ${match.source}</p>
        <p><strong>Risk Score:</strong> <span style="color: ${riskColor}; font-weight: bold;">${match.riskScore}</span></p>
        <p><strong>Network:</strong> ${match.network}</p>
        <p><strong>Reports:</strong> ${match.reports}</p>
        <p><strong>Description:</strong> ${match.description}</p>
      </div>
    `;
    }).join('');
  } else {
    walletCheckContent.innerHTML = `
      <div class="clean-match">
        <h4 style="color: #10b981; margin-bottom: 8px;">✅ Wallet is CLEAN!</h4>
        <p>This wallet address was not found in any of our threat intelligence blacklists.</p>
      </div>
    `;
  }
}

async function updateThreatFeeds() {
  updateFeedsBtn.textContent = 'Updating...';
  updateFeedsBtn.disabled = true;
  
  try {
    const res = await fetch('/api/threat-intel/update-feeds', { method: 'POST' });
    const data = await res.json();
    
    if (data.success) {
      await loadThreatIntelDashboard();
      alert('Threat feeds updated successfully! Added ' + data.totalAdded + ' new entries!');
    }
  } catch (err) {
    alert('Failed to update threat feeds');
  } finally {
    updateFeedsBtn.textContent = 'Update Threat Feeds';
    updateFeedsBtn.disabled = false;
  }
}

async function toggleAutoUpdate() {
  try {
    const endpoint = autoUpdateActive 
      ? '/api/threat-intel/auto-update/stop' 
      : '/api/threat-intel/auto-update/start';
    
    const res = await fetch(endpoint, { 
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ interval: 300000 }) // 5 minutes
    });
    
    const data = await res.json();
    
    if (data.success) {
      await loadThreatStats();
      alert('Auto-update ' + (autoUpdateActive ? 'stopped' : 'started') + ' successfully!');
    }
  } catch (err) {
    alert('Failed to toggle auto-update');
  }
}

// COMMUNITY REPORTING DASHBOARD FUNCTIONS
async function loadCommunityDashboard() {
  await Promise.all([
    loadReports(),
    loadUsers()
  ]);
}

async function loadReports(status = null) {
  let url = '/api/community/reports';
  if (status) {
    url += '?status=' + status;
  }
  const res = await fetch(url);
  const data = await res.json();
  displayReports(data.reports);
}

function displayReports(reports) {
  // Get reporter names from users first
  loadUsers().then(users => {
    const userMap = {};
    users.forEach(u => userMap[u.id] = u.name);
    
    reportsList.innerHTML = reports.map(r => {
      const reporterName = userMap[r.reporter] || 'Anonymous';
      let moderateBtns = '';
      if (r.status === 'pending') {
        moderateBtns = `
          <button class="moderate-btn verify" onclick="moderateReport('${r.id}', 'verified')">✅ Verify</button>
          <button class="moderate-btn dismiss" onclick="moderateReport('${r.id}', 'dismissed')">❌ Dismiss</button>
        `;
      }
      let evidenceHtml = '';
      if (r.evidence) {
        evidenceHtml = `<p style="font-size: 12px; color: #94a3b8; margin-bottom: 12px;"><strong>Evidence:</strong> ${r.evidence}</p>`;
      }
      return `
        <div class="report-card" data-id="${r.id}">
          <div class="report-card-header">
            <span class="tag">${r.network}</span>
            <span class="tag">${r.category}</span>
            <span class="report-status ${r.status}">${r.status.charAt(0).toUpperCase() + r.status.slice(1)}</span>
          </div>
          <div class="report-card-address">${r.address}</div>
          <div class="report-card-meta">Reported by ${reporterName} • ${new Date(r.createdAt).toLocaleString()}</div>
          <p style="color: #cbd5e1; margin-bottom: 12px;">${r.description}</p>
          ${evidenceHtml}
          <div class="report-card-actions">
            <button class="vote-btn upvote" onclick="voteReport('${r.id}', true)">👍 ${r.upvotes}</button>
            <button class="vote-btn downvote" onclick="voteReport('${r.id}', false)">👎 ${r.downvotes}</button>
            ${moderateBtns}
          </div>
        </div>
      `;
    }).join('');
  });
}

async function loadUsers() {
  const res = await fetch('/api/community/users');
  const users = await res.json();
  displayUsers(users);
  return users;
}

function displayUsers(users) {
  usersList.innerHTML = users.map(u => {
    const scoreColor = u.trustScore >= 70 ? '#10b981' : u.trustScore >= 40 ? '#f59e0b' : '#ef4444';
    return `
      <div class="user-card">
        <div>
          <div class="user-name">${u.name}</div>
          <div class="user-stats">${u.reportsSubmitted} reports • ${u.reportsVerified} verified</div>
        </div>
        <div class="user-score" style="color: ${scoreColor}">${u.trustScore}</div>
      </div>
    `;
  }).join('');
}

async function submitReport() {
  const address = reportAddress.value.trim();
  const network = reportNetwork.value;
  const category = reportCategory.value;
  const reporterName = reportReporter.value.trim();
  const description = reportDescription.value.trim();
  const evidence = reportEvidence.value.trim();

  if (!address || !reporterName || !description) {
    alert('Please fill in address, your name, and description');
    return;
  }

  submitReportBtn.textContent = 'Submitting...';
  submitReportBtn.disabled = true;

  try {
    const res = await fetch('/api/community/reports', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        address,
        network,
        category,
        reporterName,
        description,
        evidence
      })
    });

    if (res.ok) {
      alert('Report submitted successfully!');
      // Clear form
      reportAddress.value = '';
      reportDescription.value = '';
      reportEvidence.value = '';
      // Refresh reports
      loadReports(reportsFilter.value);
      loadUsers();
    } else {
      const err = await res.json();
      alert('Error submitting report: ' + err.error);
    }
  } catch (err) {
    console.error(err);
    alert('Error submitting report');
  } finally {
    submitReportBtn.textContent = 'Submit Report';
    submitReportBtn.disabled = false;
  }
}

async function voteReport(reportId, isUpvote) {
  try {
    await fetch('/api/community/reports/' + reportId + '/vote', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ isUpvote })
    });
    loadReports(reportsFilter.value);
  } catch (err) {
    console.error(err);
    alert('Error voting on report');
  }
}

async function moderateReport(reportId, status) {
  try {
    await fetch('/api/community/reports/' + reportId + '/moderate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status })
    });
    loadReports(reportsFilter.value);
    loadUsers();
  } catch (err) {
    console.error(err);
    alert('Error moderating report');
  }
}

// SOCIAL MEDIA MONITORING DASHBOARD FUNCTIONS
async function loadSocialMonitorDashboard() {
  await Promise.all([
    loadSocialMonitorStats(),
    loadSocialMonitorPosts(),
    loadSocialMonitorAlerts()
  ]);
}

async function loadSocialMonitorStats() {
  const res = await fetch('/api/social-monitor/stats');
  const stats = await res.json();
  
  document.getElementById('stat-social-posts').textContent = stats.totalPosts;
  document.getElementById('stat-social-alerts').textContent = stats.totalAlerts;
  document.getElementById('stat-social-critical').textContent = stats.criticalAlerts;
  document.getElementById('stat-social-high').textContent = stats.highAlerts;
  document.getElementById('stat-social-medium').textContent = stats.mediumAlerts;
}

async function loadSocialMonitorPosts() {
  const res = await fetch('/api/social-monitor/posts');
  const posts = await res.json();
  
  const tbody = document.getElementById('social-posts-body');
  tbody.innerHTML = posts.map(post => {
    const riskColor = getRiskScoreColor(post.riskScore);
    const platformClass = post.platform === 'twitter' ? 'network-btc' : post.platform === 'reddit' ? 'network-eth' : 'tag';
    return `
      <tr>
        <td><span class="network-badge ${platformClass}">${post.platform}</span></td>
        <td class="address">${post.author}</td>
        <td style="max-width: 300px; overflow: hidden; text-overflow: ellipsis;">${post.content.substring(0, 100)}...</td>
        <td>
          <span style="color: ${riskColor}; font-weight: bold;">${post.riskScore}</span>
        </td>
        <td><span class="tag">${post.category}</span></td>
        <td>${new Date(post.timestamp).toLocaleString()}</td>
      </tr>
    `;
  }).join('');
}

async function loadSocialMonitorAlerts() {
  const res = await fetch('/api/social-monitor/alerts');
  const alerts = await res.json();
  
  const container = document.getElementById('social-alerts-list');
  container.innerHTML = alerts.length > 0 ? alerts.map(alert => {
    const riskColor = alert.severity === 'critical' ? '#7f1d1d' : alert.severity === 'high' ? '#ef4444' : '#f59e0b';
    return `
      <div class="fraud-report-item">
        <div>
          <div class="fraud-report-title">
            <span style="color: ${riskColor};">⚠️ ${alert.post.category}</span>
          </div>
          <div class="fraud-report-date">
            ${alert.post.platform} • ${alert.post.author} • ${new Date(alert.timestamp).toLocaleString()}
          </div>
          <p style="color: #cbd5e1; margin-top: 8px;">${alert.post.content.substring(0, 150)}...</p>
        </div>
        <span class="tag" style="background-color: ${riskColor}; color: white;">${alert.severity.toUpperCase()}</span>
      </div>
    `;
  }).join('') : `
    <div style="color: #64748b; padding: 20px; text-align: center;">No recent alerts</div>
  `;
}

// ALERT MANAGEMENT DASHBOARD FUNCTIONS
let alerts = [];

async function loadAlertStats() {
  const res = await fetch('/api/alerts/stats');
  const stats = await res.json();
  
  document.getElementById('stat-alert-total').textContent = stats.total;
  document.getElementById('stat-alert-unread').textContent = stats.unread;
  document.getElementById('stat-alert-critical').textContent = stats.critical;
  document.getElementById('stat-alert-high').textContent = stats.high;
  document.getElementById('stat-alert-medium').textContent = stats.medium;
  document.getElementById('alert-count').textContent = stats.unread;
  const alertCountEl = document.getElementById('alert-count');
  alertCountEl.style.backgroundColor = stats.unread > 0 ? '#ef4444' : '#475569';
}

async function loadAlerts() {
  const res = await fetch('/api/alerts');
  alerts = await res.json();
  
  const container = document.getElementById('alerts-list');
  container.innerHTML = alerts.length > 0 ? alerts.map(alert => {
    const riskColor = alert.severity === 'critical' ? '#7f1d1d' : alert.severity === 'high' ? '#ef4444' : '#f59e0b';
    const readClass = alert.read ? 'read' : '';
    
    return `
      <div class="fraud-report-item ${readClass}" style="opacity: ${alert.read ? '0.7' : '1'};">
        <div style="flex: 1;">
          <div class="fraud-report-title">
            <span style="color: ${riskColor};">
              ${alert.read ? '✅' : '🔔'} ${alert.title}
            </span>
          </div>
          <div class="fraud-report-date">
            ${alert.type} • ${new Date(alert.timestamp).toLocaleString()}
          </div>
          <p style="color: #cbd5e1; margin-top: 8px;">${alert.description}</p>
        </div>
        <div style="display: flex; flex-direction: column; align-items: flex-end; gap: 8px;">
          <span class="tag" style="background-color: ${riskColor}; color: white;">${alert.severity.toUpperCase()}</span>
          ${!alert.read ? `
            <button class="moderate-btn verify" onclick="markAlertAsRead('${alert.id}')" style="padding: 4px 8px; font-size: 12px;">
              Mark as Read
            </button>
          ` : ''}
        </div>
      </div>
    `;
  }).join('') : `
    <div style="color: #64748b; padding: 20px; text-align: center;">No alerts yet</div>
  `;
}

async function markAlertAsRead(alertId) {
  try {
    await fetch('/api/alerts/' + alertId + '/read', { method: 'POST' });
    await loadAlertStats();
    await loadAlerts();
  } catch (err) {
    console.error(err);
  }
}

async function markAllAlertsAsRead() {
  try {
    await fetch('/api/alerts/read-all', { method: 'POST' });
    await loadAlertStats();
    await loadAlerts();
  } catch (err) {
    console.error(err);
  }
}

async function loadAlertDashboard() {
  await Promise.all([
    loadAlertStats(),
    loadAlerts()
  ]);
}

function initTabs() {
  const tabButtons = document.querySelectorAll('.tab-btn');
  const tabContents = document.querySelectorAll('.tab-content');

  tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      tabButtons.forEach(b => b.classList.remove('active'));
      tabContents.forEach(c => c.classList.remove('active'));

      btn.classList.add('active');
      const tabId = btn.getAttribute('data-tab');
      document.getElementById(tabId + '-tab').classList.add('active');
      
      if (tabId === 'threat-intel') {
        loadThreatIntelDashboard();
      } else if (tabId === 'community') {
        loadCommunityDashboard();
      } else if (tabId === 'social-monitor') {
        loadSocialMonitorDashboard();
      } else if (tabId === 'alerts') {
        loadAlertDashboard();
      }
    });
  });
}

document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  initWebSocket();
  checkRiskBtn.addEventListener('click', checkWalletRisk);
  walletAddressInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
      checkWalletRisk();
    }
  });
  checkMLBtn.addEventListener('click', checkMLScam);
  mlWalletAddressInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
      checkMLScam();
    }
  });
  checkAnomalyBtn.addEventListener('click', () => checkAnomaly(false));
  randomAnomalyBtn.addEventListener('click', () => {
    randomTest();
    checkAnomaly(false);
  });
  randomClassifyBtn.addEventListener('click', randomClassify);
  randomXaiBtn.addEventListener('click', generateXAIExplanation);
  
  // THREAT INTELLIGENCE LISTENERS
  checkWalletBtn.addEventListener('click', checkWalletAgainstBlacklist);
  checkWalletAddress.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
      checkWalletAgainstBlacklist();
    }
  });
  updateFeedsBtn.addEventListener('click', updateThreatFeeds);
  toggleAutoUpdateBtn.addEventListener('click', toggleAutoUpdate);

  // COMMUNITY REPORTING LISTENERS
  submitReportBtn.addEventListener('click', submitReport);
  reportsFilter.addEventListener('change', () => {
    loadReports(reportsFilter.value);
  });
  
  // ALERT MANAGEMENT LISTENERS
  const markAllReadBtn = document.getElementById('mark-all-read-btn');
  markAllReadBtn.addEventListener('click', markAllAlertsAsRead);
});
