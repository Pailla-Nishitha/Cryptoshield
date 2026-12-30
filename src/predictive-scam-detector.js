const { MLScamClassifier, SCAM_CATEGORIES, FEATURE_NAMES } = require('./ml-scam-classifier');
const AnomalyDetector = require('./anomalyDetector');
const WalletRiskScorer = require('./walletRiskScorer');

class PredictiveScamDetector {
  constructor(threatIntel, alertManager) {
    this.threatIntel = threatIntel;
    this.alertManager = alertManager;
    this.mlClassifier = new MLScamClassifier();
    this.anomalyDetector = new AnomalyDetector();
    this.isInitialized = false;
  }

  /**
   * Initialize all ML models
   */
  async initialize() {
    console.log('Initializing Predictive Scam Detection System...');
    await this.mlClassifier.trainModel();
    await this.anomalyDetector.trainModel();
    this.isInitialized = true;
    console.log('Predictive Scam Detection System ready!');
  }

  /**
   * Generate comprehensive behavioral features for a wallet
   */
  generateBehavioralFeatures(walletData = {}) {
    // Default values if not provided
    const defaults = {
      transactionVolume: Math.random() * 100,
      walletAgeDays: Math.random() * 365 + 30,
      transactionFrequency: Math.random() * 50 + 5,
      uniqueRecipients: Math.random() * 20 + 3,
      largeTransfers: Math.random() * 5,
      activitySpike: Math.random() * 0.3,
      shortLifespan: Math.random() * 0.2,
      airdropRequests: Math.random() * 2,
      sellRestrictions: Math.random() * 0.1,
      exchangeDomainAge: Math.random() * 0.1
    };

    // Merge provided data with defaults, ensuring no null/undefined values
    const data = {};
    Object.keys(defaults).forEach(key => {
      data[key] = walletData[key] != null && !isNaN(walletData[key]) 
        ? Number(walletData[key]) 
        : defaults[key];
    });

    // Features for ML classifier (10 features)
    const classificationFeatures = [
      data.transactionVolume,
      data.walletAgeDays,
      data.transactionFrequency,
      data.uniqueRecipients,
      data.largeTransfers,
      data.activitySpike,
      data.shortLifespan,
      data.airdropRequests,
      data.sellRestrictions,
      data.exchangeDomainAge
    ];

    // Features for anomaly detector (5 features)
    const anomalyFeatures = [
      data.transactionVolume,
      data.transactionFrequency,
      data.walletAgeDays,
      data.largeTransfers + data.uniqueRecipients,
      data.uniqueRecipients
    ];

    return { classificationFeatures, anomalyFeatures, rawData: data };
  }

  /**
   * Predict if a wallet is potentially malicious using ML and behavioral analytics
   */
  async predictWalletRisk(walletAddress, network = 'Ethereum', walletData = {}) {
    if (!this.isInitialized) {
      await this.initialize();
    }

    // Step 1: Check threat intelligence blacklist
    const threatCheck = this.threatIntel.checkWallet(walletAddress, network);
    const isBlacklisted = threatCheck.length > 0;

    // Step 2: Generate behavioral features
    const { classificationFeatures, anomalyFeatures, rawData } = this.generateBehavioralFeatures(walletData);

    // Step 3: Run ML classification
    const classificationResult = await this.mlClassifier.predict(classificationFeatures);

    // Step 4: Run anomaly detection
    const anomalyResult = await this.anomalyDetector.predict(anomalyFeatures);

    // Step 5: Get detailed wallet risk score
    let walletRiskScore;
    try {
      walletRiskScore = await WalletRiskScorer.detailedWalletAssessment(walletAddress, network);
    } catch (e) {
      walletRiskScore = {
        riskScore: isBlacklisted ? 100 : classificationResult.confidence,
        riskLevel: isBlacklisted ? 'Scam Wallet' : (classificationResult.isScam ? 'High Risk' : 'Safe')
      };
    }

    // Step 6: Combine all signals for final prediction
    const combinedRisk = this._combineRiskSignals(
      isBlacklisted,
      classificationResult,
      anomalyResult,
      walletRiskScore
    );

    // Step 7: Generate alert if high risk
    if (combinedRisk.overallRiskLevel !== 'Safe') {
      this.alertManager.generateAlert({
        type: 'PREDICTIVE_SCAM_DETECTED',
        severity: combinedRisk.severity,
        title: `⚠️ ${combinedRisk.overallRiskLevel}: Predictive Scam Detection`,
        description: `Wallet ${walletAddress.slice(0, 15)}... shows suspicious behavioral patterns. Predicted: ${combinedRisk.predictedCategory} (${combinedRisk.confidence}% confidence)`,
        details: {
          walletAddress,
          network,
          combinedRisk,
          classificationResult,
          anomalyResult,
          walletRiskScore,
          threatCheck
        }
      });
    }

    return {
      walletAddress,
      network,
      timestamp: new Date().toISOString(),
      isBlacklisted,
      threatIntelMatches: threatCheck,
      behavioralFeatures: {
        raw: rawData,
        classificationFeatures,
        anomalyFeatures,
        featureNames: FEATURE_NAMES
      },
      mlClassification: classificationResult,
      anomalyDetection: anomalyResult,
      walletRiskAssessment: walletRiskScore,
      combinedRisk
    };
  }

  /**
   * Combine multiple risk signals into a single risk assessment
   */
  _combineRiskSignals(isBlacklisted, classification, anomaly, walletRisk) {
    let overallScore = 0;
    let riskFactors = [];
    let severity = 'low';

    // Blacklist signal (highest priority)
    if (isBlacklisted) {
      overallScore += 50;
      riskFactors.push('Appears on threat intelligence blacklist');
      severity = 'critical';
    }

    // ML classification signal
    if (classification.isScam && !isNaN(parseFloat(classification.confidence))) {
      const confidence = parseFloat(classification.confidence);
      overallScore += (confidence * 0.3);
      riskFactors.push(`ML classifies as ${classification.prediction} (${confidence}% confidence)`);
      if (confidence > 80) {
        severity = severity === 'critical' ? 'critical' : 'high';
      }
    } else if (classification.isScam) {
      // Handle case where confidence is NaN but still flagged as scam
      riskFactors.push(`ML classifies as ${classification.prediction}`);
    }

    // Anomaly detection signal
    if (anomaly.isAnomaly) {
      const anomalyWeight = anomaly.severity === 'Critical' ? 25 : 
                          anomaly.severity === 'High' ? 20 : 
                          anomaly.severity === 'Medium' ? 10 : 5;
      overallScore += anomalyWeight;
      riskFactors.push(`Behavioral anomaly detected (${anomaly.severity})`);
      if (anomaly.severity === 'Critical') {
        severity = severity === 'critical' ? 'critical' : 'high';
      }
    }

    // Wallet risk score signal
    if (walletRisk.riskScore > 50) {
      overallScore += (walletRisk.riskScore * 0.2);
      riskFactors.push(`Wallet risk score: ${walletRisk.riskScore}/100 (${walletRisk.riskLevel})`);
    }

    // Cap the score at 100
    overallScore = Math.min(100, Math.round(overallScore));

    // Determine overall risk level
    let overallRiskLevel;
    if (overallScore >= 80 || isBlacklisted) {
      overallRiskLevel = 'Critical';
      severity = 'critical';
    } else if (overallScore >= 60) {
      overallRiskLevel = 'High';
      severity = severity === 'critical' ? 'critical' : 'high';
    } else if (overallScore >= 40) {
      overallRiskLevel = 'Medium';
      severity = 'medium';
    } else if (overallScore >= 20) {
      overallRiskLevel = 'Low';
      severity = 'low';
    } else {
      overallRiskLevel = 'Safe';
      severity = 'low';
    }

    return {
      overallScore,
      overallRiskLevel,
      severity,
      predictedCategory: classification.prediction || 'Unknown',
      confidence: !isNaN(parseFloat(classification.confidence)) ? classification.confidence : 'N/A',
      riskFactors,
      recommendedActions: this._getRecommendedActions(overallRiskLevel, classification.prediction)
    };
  }

  /**
   * Get recommended actions based on risk level
   */
  _getRecommendedActions(riskLevel, predictedCategory) {
    const actions = [];
    
    switch (riskLevel) {
      case 'Critical':
        actions.push('DO NOT interact with this wallet under any circumstances');
        actions.push('Report to exchange and blockchain authorities immediately');
        actions.push('Check all your connected wallets for suspicious activity');
        actions.push('Enable 2FA and change passwords for all crypto services');
        break;
      
      case 'High':
        actions.push('Avoid sending any transactions to this wallet');
        actions.push('Monitor the wallet activity closely');
        actions.push('Verify the wallet address with multiple independent sources');
        break;
      
      case 'Medium':
        actions.push('Exercise caution with this wallet');
        actions.push('Limit transaction amounts');
        actions.push('Consider using escrow for any interactions');
        break;
      
      case 'Low':
        actions.push('Monitor transactions involving this wallet');
        actions.push('Continue with normal security practices');
        break;
      
      default:
        actions.push('This wallet appears to be safe');
        actions.push('Continue with normal security practices');
    }

    // Add category-specific recommendations
    if (predictedCategory && predictedCategory !== 'Legitimate' && predictedCategory !== 'Unknown') {
      actions.push(`⚠️ Behavioral patterns match ${predictedCategory}`);
    }

    return actions;
  }

  /**
   * Batch analyze multiple wallets
   */
  async batchAnalyzeWallets(wallets) {
    const results = [];
    for (const wallet of wallets) {
      const result = await this.predictWalletRisk(
        wallet.address,
        wallet.network || 'Ethereum',
        wallet.data || {}
      );
      results.push(result);
    }
    return results;
  }

  /**
   * Predict scam likelihood over time (trend analysis)
   */
  predictScamTrend(walletHistory) {
    if (!walletHistory || walletHistory.length < 2) {
      return { trend: 'insufficient_data', trendDirection: 'stable' };
    }

    const recentScores = walletHistory.slice(-10).map(h => h.combinedRisk.overallScore);
    const avgRecent = recentScores.reduce((a, b) => a + b, 0) / recentScores.length;
    const avgOlder = walletHistory.slice(0, -10).length > 0 
      ? walletHistory.slice(0, -10).map(h => h.combinedRisk.overallScore).reduce((a, b) => a + b, 0) / walletHistory.slice(0, -10).length
      : avgRecent;

    const trendDirection = avgRecent > avgOlder + 10 ? 'increasing' 
                        : avgRecent < avgOlder - 10 ? 'decreasing' 
                        : 'stable';

    return {
      trend: trendDirection,
      avgRecentScore: Math.round(avgRecent),
      avgOlderScore: Math.round(avgOlder),
      scoreChange: Math.round(avgRecent - avgOlder)
    };
  }
}

module.exports = PredictiveScamDetector;
