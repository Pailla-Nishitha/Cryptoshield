const express = require('express');
const http = require('http');
const WebSocket = require('ws');
const cors = require('cors');
const path = require('path');

const BitcoinCollector = require('./src/bitcoinCollector');
const EthereumCollector = require('./src/ethereumCollector');
const SuspiciousDetector = require('./src/suspiciousDetector');
const WalletRiskScorer = require('./src/walletRiskScorer');
const MLScamDetector = require('./src/mlScamDetector');
const AnomalyDetector = require('./src/anomalyDetector');
const { MLScamClassifier, SCAM_CATEGORIES } = require('./src/ml-scam-classifier');
const XAIModule = require('./src/xai-module');
const ThreatIntelModule = require('./src/threat-intel');
const CommunityReportingModule = require('./src/community-reports');
const alertManager = require('./src/alert-manager');
const { SocialMediaMonitor } = require('./src/social-monitor');
const socialMonitor = new SocialMediaMonitor(alertManager);
const GraphAnalyzer = require('./src/graph-analyzer');
const { BlockchainAbstractionLayer } = require('./src/blockchain-abstraction');
const ExchangeIntegrationModule = require('./src/exchange-integration');
const PredictiveScamDetector = require('./src/predictive-scam-detector');

const app = express();
const server = http.createServer(app);
const wss = new WebSocket.Server({ server });
const mlDetector = new MLScamDetector();
const anomalyDetector = new AnomalyDetector();
const mlScamClassifier = new MLScamClassifier();
const xaiModule = new XAIModule();
const threatIntel = new ThreatIntelModule();
const communityReports = new CommunityReportingModule();
const graphAnalyzer = new GraphAnalyzer(threatIntel);
const blockchainLayer = new BlockchainAbstractionLayer();
const exchangeIntegration = new ExchangeIntegrationModule(threatIntel, alertManager, WalletRiskScorer);
const predictiveScamDetector = new PredictiveScamDetector(threatIntel, alertManager);

WalletRiskScorer.configure(threatIntel);

const PORT = process.env.PORT || 3000;

app.use(cors());
app.use(express.static(path.join(__dirname, 'public')));

const transactions = [];
const suspiciousTransactions = [];

const broadcastTransaction = (transaction) => {
  wss.clients.forEach((client) => {
    if (client.readyState === WebSocket.OPEN) {
      client.send(JSON.stringify({
        type: 'newTransaction',
        data: transaction
      }));
    }
  });
};

const broadcastSuspicious = (suspicious) => {
  wss.clients.forEach((client) => {
    if (client.readyState === WebSocket.OPEN) {
      client.send(JSON.stringify({
        type: 'suspiciousAlert',
        data: suspicious
      }));
    }
  });
};

const broadcastAlert = (alert) => {
  wss.clients.forEach((client) => {
    if (client.readyState === WebSocket.OPEN) {
      client.send(JSON.stringify({
        type: 'newAlert',
        data: alert
      }));
    }
  });
};

const handleNewTransaction = (transaction) => {
  transactions.unshift(transaction);
  if (transactions.length > 100) {
    transactions.pop();
  }

  broadcastTransaction(transaction);

  // Check against both SuspiciousDetector AND Threat Intel Module!
  const isSuspicious = SuspiciousDetector.isSuspicious(transaction);
  const threatCheck = threatIntel.checkTransaction(transaction);
  
  if (isSuspicious || threatCheck.isSuspicious) {
    // Combine alerts
    const alertTypes = [];
    if (isSuspicious) alertTypes.push(SuspiciousDetector.getAlertType(transaction));
    if (threatCheck.isSuspicious) alertTypes.push(...threatCheck.matches.map(m => `Blacklisted: ${m.category} (${m.blacklist})`));
    
    const suspicious = {
      ...transaction,
      alertType: [...new Set(alertTypes)].join('; '),
      isThreatIntelMatch: threatCheck.isSuspicious,
      threatIntelMatches: threatCheck.matches,
      timestamp: new Date().toISOString()
    };
    
    suspiciousTransactions.unshift(suspicious);
    if (suspiciousTransactions.length > 50) {
      suspiciousTransactions.pop();
    }
    broadcastSuspicious(suspicious);
    
    // Generate alert using alert manager
    let severity = 'medium';
    if (threatCheck.isSuspicious && threatCheck.matches.some(m => m.riskScore >= 80)) {
      severity = 'critical';
    } else if (threatCheck.isSuspicious && threatCheck.matches.some(m => m.riskScore >= 60)) {
      severity = 'high';
    }
    
    alertManager.generateAlert({
      type: 'suspicious_transaction',
      severity,
      title: `Suspicious ${transaction.network} Transaction Detected`,
      description: `A suspicious transaction of ${transaction.amount} ${transaction.network === 'Bitcoin' ? 'BTC' : 'ETH'} was detected.`,
      details: {
        transaction,
        alertTypes,
        threatCheck
      },
      channels: ['dashboard', 'email']
    });
  }
};

app.get('/api/transactions', (req, res) => {
  res.json(transactions);
});

app.get('/api/suspicious', (req, res) => {
  res.json(suspiciousTransactions);
});

app.get('/api/wallet-risk', async (req, res) => {
  const { address, network } = req.query;
  
  if (!address) {
    return res.status(400).json({ error: 'Wallet address is required' });
  }

  try {
    const riskAssessment = await WalletRiskScorer.assessWallet(address, network || 'Ethereum');
    res.json(riskAssessment);
  } catch (error) {
    console.error('Error assessing wallet risk:', error);
    res.status(500).json({ error: 'Failed to assess wallet risk' });
  }
});

app.get('/api/wallet-assessment', async (req, res) => {
  const { address, network } = req.query;
  
  if (!address) {
    return res.status(400).json({ error: 'Wallet address is required' });
  }

  try {
    const assessment = await WalletRiskScorer.detailedWalletAssessment(address, network || 'Ethereum');
    res.json(assessment);
  } catch (error) {
    console.error('Error assessing wallet:', error);
    res.status(500).json({ error: 'Failed to assess wallet' });
  }
});

app.get('/api/ml-detect', async (req, res) => {
  const { address, network } = req.query;
  
  if (!address) {
    return res.status(400).json({ error: 'Wallet address is required' });
  }

  try {
    const prediction = await mlDetector.predictWallet(address, network || 'Ethereum');
    res.json(prediction);
  } catch (error) {
    console.error('Error running ML detection:', error);
    res.status(500).json({ error: 'Failed to run ML detection' });
  }
});

app.post('/api/train-ml', async (req, res) => {
  try {
    const history = await mlDetector.trainModel();
    res.json({ 
      success: true, 
      finalAccuracy: history.history.acc[history.history.acc.length - 1] 
    });
  } catch (error) {
    console.error('Error training ML model:', error);
    res.status(500).json({ error: 'Failed to train model' });
  }
});

app.get('/api/detect-anomaly', async (req, res) => {
  // Accept either query params with individual features or generate random test data
  const { amount, frequency, walletAge, txCount, connections } = req.query;
  
  try {
    let features;
    if (amount && frequency && walletAge && txCount && connections) {
      features = [
        parseFloat(amount),
        parseFloat(frequency),
        parseFloat(walletAge),
        parseFloat(txCount),
        parseFloat(connections)
      ];
    } else {
      // Generate random test features if not provided
      features = [
        Math.random() * 1000,
        Math.random() * 500,
        Math.random() * 730,
        Math.random() * 500,
        Math.random() * 100
      ];
    }
    
    const result = await anomalyDetector.predict(features);
    res.json(result);
  } catch (error) {
    console.error('Error detecting anomaly:', error);
    res.status(500).json({ error: 'Failed to detect anomaly' });
  }
});

app.post('/api/train-anomaly', async (req, res) => {
  try {
    await anomalyDetector.trainModel();
    res.json({ 
      success: true, 
      threshold: anomalyDetector.threshold.toFixed(4) 
    });
  } catch (error) {
    console.error('Error training anomaly detector:', error);
    res.status(500).json({ error: 'Failed to train anomaly detector' });
  }
});

// Multi-category scam classifier endpoints
app.get('/api/classify-scam', async (req, res) => {
  try {
    let features = null;
    
    // Check if we have individual feature parameters
    const params = Object.keys(req.query);
    if (params.length >= 10) {
      features = params.slice(0, 10).map(key => parseFloat(req.query[key]));
    }
    
    // If no features provided, generate a random prediction
    const result = features 
      ? await mlScamClassifier.predict(features)
      : await mlScamClassifier.predictRandom();
      
    res.json(result);
  } catch (error) {
    console.error('Error classifying scam:', error);
    res.status(500).json({ error: 'Failed to classify scam' });
  }
});

app.post('/api/train-classifier', async (req, res) => {
  try {
    const history = await mlScamClassifier.trainModel();
    res.json({ 
      success: true, 
      finalAccuracy: history.history.accuracy[history.history.accuracy.length - 1] 
    });
  } catch (error) {
    console.error('Error training multi-class classifier:', error);
    res.status(500).json({ error: 'Failed to train classifier' });
  }
});

// XAI Explainability Endpoint
app.get('/api/xai-explain', async (req, res) => {
  try {
    // Check if we have custom features, or generate random for testing
    let features = null;
    
    const allParams = Object.keys(req.query);
    if (allParams.length >= 10) {
      features = allParams.slice(0, 10).map(key => parseFloat(req.query[key]));
    } else {
      // Generate random test features from a random category
      const randomCategoryIndex = Math.floor(Math.random() * SCAM_CATEGORIES.length);
      features = mlScamClassifier.generateSampleForCategory(randomCategoryIndex);
    }
    
    // Get the explanation
    const explanation = await xaiModule.explainPrediction(features);
    res.json(explanation);
  } catch (error) {
    console.error('Error in XAI explain:', error);
    res.status(500).json({ error: 'Failed to generate explanation' });
  }
});

/* ------ THREAT INTELLIGENCE ENDPOINTS ------ */
// Get threat intel stats
app.get('/api/threat-intel/stats', (req, res) => {
  res.json(threatIntel.getStats());
});

// Check wallet against blacklists
app.get('/api/threat-intel/check-wallet', (req, res) => {
  const { address, network } = req.query;
  if (!address) {
    return res.status(400).json({ error: 'Address parameter is required' });
  }
  const checks = threatIntel.checkWallet(address, network);
  res.json({
    isBlacklisted: checks.length > 0,
    matches: checks
  });
});

// Get all blacklisted wallets
app.get('/api/threat-intel/blacklist', (req, res) => {
  const { limit = 50, offset = 0 } = req.query;
  res.json(threatIntel.getAllBlacklisted(parseInt(limit), parseInt(offset)));
});

// Get fraud reports
app.get('/api/threat-intel/fraud-reports', (req, res) => {
  res.json(threatIntel.getFraudReports());
});

// Get threat feed status
app.get('/api/threat-intel/feeds', (req, res) => {
  res.json(threatIntel.getThreatFeeds());
});

// Add wallet to blacklist
app.post('/api/threat-intel/blacklist', express.json(), (req, res) => {
  const walletData = req.body;
  if (!walletData.address) {
    return res.status(400).json({ error: 'Wallet address is required' });
  }
  const result = threatIntel.addToBlacklist(walletData);
  res.json(result);
});

// Remove wallet from blacklist
app.delete('/api/threat-intel/blacklist/:id', (req, res) => {
  const { blacklist } = req.query;
  const result = threatIntel.removeFromBlacklist(req.params.id, blacklist);
  res.json(result);
});

// Update threat feeds (simulate)
app.post('/api/threat-intel/update-feeds', async (req, res) => {
  try {
    const result = await threatIntel.updateFromFeeds();
    res.json(result);
  } catch (error) {
    console.error('Error updating feeds:', error);
    res.status(500).json({ error: 'Failed to update feeds' });
  }
});

// Start auto-updates
app.post('/api/threat-intel/auto-update/start', (req, res) => {
  const { interval } = req.body;
  const result = threatIntel.startAutoUpdate(interval ? parseInt(interval) : undefined);
  res.json(result);
});

// Stop auto-updates
app.post('/api/threat-intel/auto-update/stop', (req, res) => {
  const result = threatIntel.stopAutoUpdate();
  res.json(result);
});

// Get recent matches
app.get('/api/threat-intel/recent-matches', (req, res) => {
  const limit = parseInt(req.query.limit) || 20;
  res.json(threatIntel.getRecentMatches(limit));
});

// Enhanced blacklist endpoint with filters
app.get('/api/threat-intel/blacklist', (req, res) => {
  const options = {
    limit: parseInt(req.query.limit) || 50,
    offset: parseInt(req.query.offset) || 0,
    network: req.query.network || null,
    category: req.query.category || null,
    minRiskScore: parseInt(req.query.minRiskScore) || 0
  };
  res.json(threatIntel.getAllBlacklisted(options));
});

/* ------ ANALYTICS ENDPOINTS ------ */
app.get('/api/analytics', (req, res) => {
  const blacklistResult = threatIntel.getAllBlacklisted({ limit: 1000 });
  const blacklistedWallets = blacklistResult.wallets;
  const categories = [
    'Phishing', 'Rug Pull', 'Fake Airdrop', 'Ponzi', 
    'Fake Exchange', 'Honeypot', 'Pump-and-Dump'
  ];
  
  // 1. Scam categories distribution
  const categoryCounts = {
    'Phishing': blacklistedWallets.filter(w => w.category === 'phishing').length,
    'Rug Pull': blacklistedWallets.filter(w => w.category === 'rugPull').length,
    'Fake Airdrop': blacklistedWallets.filter(w => w.category === 'fakeAirdrop').length,
    'Ponzi': blacklistedWallets.filter(w => w.category === 'ponzi').length,
    'Fake Exchange': blacklistedWallets.filter(w => w.category === 'fakeExchange').length,
    'Honeypot': blacklistedWallets.filter(w => w.category === 'honeypot').length,
    'Pump-and-Dump': blacklistedWallets.filter(w => w.category === 'pumpAndDump').length
  };

  // 2. Fraud trends (last 7 days)
  const today = new Date();
  const fraudTrends = [];
  for (let i = 6; i >= 0; i--) {
    const date = new Date(today);
    date.setDate(date.getDate() - i);
    const dateStr = date.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    fraudTrends.push({
      date: dateStr,
      scams: Math.floor(Math.random() * 15 + 5)
    });
  }

  // 3. Risk levels
  const riskLevelCounts = {
    'Low Risk': blacklistedWallets.filter(w => w.riskScore < 50).length,
    'Medium Risk': blacklistedWallets.filter(w => w.riskScore >=50 && w.riskScore < 80).length,
    'High Risk': blacklistedWallets.filter(w => w.riskScore >=80 && w.riskScore <95).length,
    'Critical': blacklistedWallets.filter(w => w.riskScore >=95).length
  };

  //4. Blockchain activity (network distribution)
  const blockchainActivity = {
    'Bitcoin': blacklistedWallets.filter(w => w.network === 'Bitcoin').length,
    'Ethereum': blacklistedWallets.filter(w => w.network === 'Ethereum').length
  };

  //5. High-risk wallets (top 10)
  const highRiskWallets = blacklistedWallets
    .sort((a, b) => b.riskScore - a.riskScore)
    .slice(0, 10)
    .map(w => ({
      address: w.address.slice(0, 12) + '...',
      network: w.network,
      category: w.category,
      riskScore: w.riskScore,
      reports: w.reports
    }));

  //6. Summary stats
  const totalScams = blacklistedWallets.length;
  const totalReports = blacklistedWallets.reduce((sum, w) => sum + (w.reports || 0), 0);
  
  //7. Social alerts (from our social monitor)
  const socialAlerts = socialMonitor.getAlerts(10);

  res.json({
    summary: {
      totalScams,
      totalReports,
      avgRiskScore: totalScams > 0 ? Math.round(blacklistedWallets.reduce((sum, w) => sum + w.riskScore,0)/totalScams) : 0
    },
    fraudTrends,
    categoryCounts,
    riskLevelCounts,
    blockchainActivity,
    highRiskWallets,
    socialAlerts
  });
});

// --- GRAPH VISUALIZATION ENDPOINTS ---
app.get('/api/graph', (req, res) => {
  try {
    const graphData = graphAnalyzer.getGraphData();
    res.json(graphData);
  } catch (error) {
    console.error('Error getting graph data:', error);
    res.status(500).json({ error: error.message });
  }
});

// --- BLOCKCHAIN ABSTRACTION LAYER ENDPOINTS ---
app.get('/api/blockchains', (req, res) => {
  res.json({
    supported: blockchainLayer.listSupportedBlockchains()
  });
});

app.get('/api/blockchain/:name/latest-block', async (req, res) => {
  try {
    const blockData = await blockchainLayer.getLatestBlock(req.params.name);
    const normalizedTxs = await blockchainLayer.getNormalizedTransactions(req.params.name, blockData);
    res.json({
      blockchain: req.params.name,
      blockNumber: blockData.number ? parseInt(blockData.number, 16) : (blockData.height || null),
      transactions: normalizedTxs
    });
  } catch (error) {
    console.error('Error getting latest block:', error);
    res.status(500).json({ error: error.message });
  }
});

// --- COMMUNITY REPORTING ENDPOINTS ---
// Get all reports with pagination and optional status filter
app.get('/api/community/reports', (req, res) => {
  try {
    const limit = parseInt(req.query.limit) || 20;
    const offset = parseInt(req.query.offset) || 0;
    const status = req.query.status || null;
    res.json(communityReports.getReports(limit, offset, status));
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// Get report by ID
app.get('/api/community/reports/:id', (req, res) => {
  try {
    const report = communityReports.getReportById(req.params.id);
    if (!report) {
      return res.status(404).json({ error: 'Report not found' });
    }
    res.json(report);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// Get reports by address
app.get('/api/community/reports/address/:address', (req, res) => {
  try {
    const network = req.query.network || null;
    const reports = communityReports.getReportsByAddress(req.params.address, network);
    res.json(reports);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// Submit new report
app.post('/api/community/reports', express.json(), (req, res) => {
  try {
    const report = communityReports.submitReport(req.body);
    res.json(report);
  } catch (err) {
    res.status(400).json({ error: err.message });
  }
});

// Vote on a report
app.post('/api/community/reports/:id/vote', express.json(), (req, res) => {
  try {
    const { isUpvote } = req.body;
    const report = communityReports.voteReport(req.params.id, isUpvote);
    res.json(report);
  } catch (err) {
    res.status(400).json({ error: err.message });
  }
});

// Moderate a report
app.post('/api/community/reports/:id/moderate', express.json(), (req, res) => {
  try {
    const { status, moderator } = req.body;
    const report = communityReports.moderateReport(req.params.id, status, moderator || 'admin');
    res.json(report);
  } catch (err) {
    res.status(400).json({ error: err.message });
  }
});

// Get community score for an address
app.get('/api/community/score/:address', (req, res) => {
  try {
    const network = req.query.network || null;
    const score = communityReports.getCommunityScore(req.params.address, network);
    res.json(score);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// Get community users with trust scores
app.get('/api/community/users', (req, res) => {
  res.json(communityReports.getUsers());
});

// --- SOCIAL MEDIA MONITORING ENDPOINTS ---
// Get social media monitoring stats
app.get('/api/social-monitor/stats', (req, res) => {
  res.json(socialMonitor.getStats());
});

// Get all monitored posts
app.get('/api/social-monitor/posts', (req, res) => {
  const limit = parseInt(req.query.limit) || 50;
  res.json(socialMonitor.getPosts(limit));
});

// Get scam alerts
app.get('/api/social-monitor/alerts', (req, res) => {
  const limit = parseInt(req.query.limit) || 20;
  res.json(socialMonitor.getAlerts(limit));
});

// --- ALERT MANAGER ENDPOINTS ---
// Get alert stats
app.get('/api/alerts/stats', (req, res) => {
  res.json(alertManager.getStats());
});

// Get all alerts (with filters)
app.get('/api/alerts', (req, res) => {
  const options = {
    limit: parseInt(req.query.limit) || 50,
    read: req.query.read !== undefined ? (req.query.read === 'true') : undefined,
    severity: req.query.severity,
    type: req.query.type
  };
  
  res.json(alertManager.getAlerts(options));
});

// Mark alert as read
app.post('/api/alerts/:id/read', (req, res) => {
  const alert = alertManager.markAsRead(req.params.id);
  if (!alert) {
    return res.status(404).json({ error: 'Alert not found' });
  }
  res.json(alert);
});

// Mark all alerts as read
app.post('/api/alerts/read-all', (req, res) => {
  res.json(alertManager.markAllAsRead());
});

// --- EXCHANGE INTEGRATION ENDPOINTS ---
// Get exchange integration config
app.get('/api/exchange/config', (req, res) => {
  res.json(exchangeIntegration.getConfig());
});

// Check wallet risk
app.get('/api/exchange/check-wallet', async (req, res) => {
  const { address, network, amount } = req.query;
  
  if (!address) {
    return res.status(400).json({ error: 'Wallet address is required' });
  }
  
  try {
    const result = await exchangeIntegration.checkWalletRisk(
      address, 
      network || 'Ethereum', 
      amount ? parseFloat(amount) : 0
    );
    res.json(result);
  } catch (error) {
    console.error('Error checking wallet risk:', error);
    res.status(500).json({ error: 'Failed to check wallet risk' });
  }
});

// Simulate transaction
app.post('/api/exchange/simulate-transaction', express.json(), async (req, res) => {
  const { exchange, walletAddress, network, amount, direction } = req.body;
  
  if (!exchange || !walletAddress) {
    return res.status(400).json({ error: 'Exchange and wallet address are required' });
  }
  
  try {
    const result = await exchangeIntegration.simulateTransaction(
      exchange, 
      walletAddress, 
      network || 'Ethereum', 
      amount || 0, 
      direction || 'deposit'
    );
    res.json(result);
  } catch (error) {
    console.error('Error simulating transaction:', error);
    res.status(500).json({ error: error.message });
  }
});

// PREDICTIVE SCAM DETECTION ENDPOINTS
// Predict wallet risk using ML and behavioral analytics
app.get('/api/predictive-scam/check-wallet', async (req, res) => {
  const { address, network } = req.query;
  
  if (!address) {
    return res.status(400).json({ error: 'Wallet address is required' });
  }
  
  try {
    // Parse optional behavioral features from query parameters
    const walletData = {
      transactionVolume: req.query.transactionVolume ? parseFloat(req.query.transactionVolume) : undefined,
      walletAgeDays: req.query.walletAgeDays ? parseFloat(req.query.walletAgeDays) : undefined,
      transactionFrequency: req.query.transactionFrequency ? parseFloat(req.query.transactionFrequency) : undefined,
      uniqueRecipients: req.query.uniqueRecipients ? parseFloat(req.query.uniqueRecipients) : undefined,
      largeTransfers: req.query.largeTransfers ? parseFloat(req.query.largeTransfers) : undefined,
      activitySpike: req.query.activitySpike ? parseFloat(req.query.activitySpike) : undefined,
      shortLifespan: req.query.shortLifespan ? parseFloat(req.query.shortLifespan) : undefined,
      airdropRequests: req.query.airdropRequests ? parseFloat(req.query.airdropRequests) : undefined,
      sellRestrictions: req.query.sellRestrictions ? parseFloat(req.query.sellRestrictions) : undefined,
      exchangeDomainAge: req.query.exchangeDomainAge ? parseFloat(req.query.exchangeDomainAge) : undefined
    };
    
    const result = await predictiveScamDetector.predictWalletRisk(
      address, 
      network || 'Ethereum',
      walletData
    );
    res.json(result);
  } catch (error) {
    console.error('Error in predictive scam detection:', error);
    res.status(500).json({ error: 'Failed to analyze wallet risk' });
  }
});

// Batch analyze multiple wallets
app.post('/api/predictive-scam/batch-analyze', express.json(), async (req, res) => {
  const { wallets } = req.body;
  
  if (!wallets || !Array.isArray(wallets)) {
    return res.status(400).json({ error: 'Wallets array is required' });
  }
  
  try {
    const results = await predictiveScamDetector.batchAnalyzeWallets(wallets);
    res.json({ total: results.length, results });
  } catch (error) {
    console.error('Error in batch analysis:', error);
    res.status(500).json({ error: 'Failed to batch analyze wallets' });
  }
});

// Get predictive scam detection system stats
app.get('/api/predictive-scam/stats', async (req, res) => {
  res.json({
    status: predictiveScamDetector.isInitialized ? 'ready' : 'initializing',
    models: {
      mlClassifier: 'ready',
      anomalyDetector: 'ready',
      walletRiskScorer: 'ready'
    },
    categories: SCAM_CATEGORIES,
    features: require('./src/ml-scam-classifier').FEATURE_NAMES
  });
});

// Subscribe to alert updates (WebSocket handled in connection)
app.get('/api/alerts/subscribe', (req, res) => {
  res.json({ message: 'WebSocket connection should be used for real-time alerts' });
});

wss.on('connection', (ws) => {
  console.log('New client connected');
  
  ws.send(JSON.stringify({
    type: 'initialData',
    data: { 
      transactions, 
      suspiciousTransactions,
      alerts: alertManager.getAlerts({ limit: 20 })
    }
  }));
  
  // Subscribe alert manager to send new alerts to this client
  const alertSubscriber = (alert) => {
    ws.send(JSON.stringify({
      type: 'newAlert',
      data: alert
    }));
  };
  
  alertManager.subscribe(alertSubscriber);

  ws.on('close', () => {
    console.log('Client disconnected');
  });
});

server.listen(PORT, async () => {
  console.log(`CryptoShield Transaction Monitor running on http://localhost:${PORT}`);
  
  const btcCollector = new BitcoinCollector(handleNewTransaction);
  const ethCollector = new EthereumCollector(handleNewTransaction);
  
  btcCollector.start();
  ethCollector.start();

  console.log('Training ML scam detection model...');
  await mlDetector.trainModel();
  console.log('ML model ready for predictions!');

  console.log('Training anomaly detection autoencoder...');
  await anomalyDetector.trainModel();
  console.log('Anomaly detector ready!');

  console.log('Training multi-category scam classifier...');
  await mlScamClassifier.trainModel();
  console.log('Multi-category classifier ready!');

  console.log('Initializing XAI module...');
  await xaiModule.initialize();
  console.log('XAI module ready!');
  
  console.log('Starting threat intelligence auto-updates...');
  threatIntel.startAutoUpdate(300000); // Update every 5 minutes
  console.log('Threat intelligence auto-updates started!');
});
