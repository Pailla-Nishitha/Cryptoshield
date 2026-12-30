class ExchangeIntegrationModule {
  constructor(threatIntel, alertManager, walletRiskScorer) {
    this.threatIntel = threatIntel;
    this.alertManager = alertManager;
    this.walletRiskScorer = walletRiskScorer;
    this.supportedExchanges = ['Binance', 'Coinbase', 'Kraken', 'FTX'];
  }

  /**
   * Check a wallet's risk score before deposit/withdrawal
   */
  async checkWalletRisk(walletAddress, network = 'Ethereum', amount = 0) {
    const threatCheck = this.threatIntel.checkWallet(walletAddress, network);
    const isBlacklisted = threatCheck.length > 0;

    let riskAssessment;
    try {
      riskAssessment = await this.walletRiskScorer.detailedWalletAssessment(walletAddress, network);
    } catch (e) {
      riskAssessment = {
        riskScore: isBlacklisted ? 100 : 0,
        riskLevel: isBlacklisted ? 'Scam Wallet' : 'Safe',
        scamProbability: isBlacklisted ? 100 : 0,
        riskFactors: isBlacklisted ? ['Blacklisted wallet'] : [],
        recommendedActions: isBlacklisted ? ['Do NOT interact with this wallet'] : ['Proceed with normal security practices']
      };
    }

    const riskLevel = riskAssessment.riskLevel;
    let warningLevel;

    if (isBlacklisted || riskLevel === 'Scam Wallet') {
      warningLevel = 'CRITICAL';
    } else if (riskLevel === 'High Risk' || riskAssessment.scamProbability > 70) {
      warningLevel = 'WARNING';
    } else if (riskLevel === 'Medium Risk' || riskAssessment.scamProbability > 40) {
      warningLevel = 'CAUTION';
    } else {
      warningLevel = 'SAFE';
    }

    const result = {
      walletAddress,
      network,
      amount,
      isBlacklisted,
      blacklistMatches: threatCheck,
      riskScore: riskAssessment.riskScore,
      riskLevel: riskAssessment.riskLevel,
      scamProbability: riskAssessment.scamProbability,
      riskFactors: riskAssessment.riskFactors,
      recommendedActions: riskAssessment.recommendedActions,
      warningLevel,
      timestamp: new Date().toISOString()
    };

    if (warningLevel === 'CRITICAL' || warningLevel === 'WARNING') {
      this.alertManager.generateAlert({
        type: 'HIGH_RISK_WALLET',
        severity: warningLevel === 'CRITICAL' ? 'critical' : 'high',
        title: `${warningLevel}: High-risk wallet detected for ${network} transaction`,
        description: `Wallet ${walletAddress.slice(0, 10)}... has a risk score of ${riskAssessment.riskScore} and risk level: ${riskLevel}`,
        details: result
      });
    }

    return result;
  }

  /**
   * Simulates deposit/withdrawal process with risk check
   */
  async simulateTransaction(exchange, walletAddress, network, amount, direction = 'deposit') {
    if (!this.supportedExchanges.includes(exchange)) {
      throw new Error(`Exchange ${exchange} not supported. Supported: ${this.supportedExchanges.join(', ')}`);
    }

    const riskCheck = await this.checkWalletRisk(walletAddress, network, amount);

    return {
      exchange,
      direction, // deposit or withdrawal
      riskCheck,
      approved: riskCheck.warningLevel === 'SAFE', // Only approve safe transactions
      transactionId: `txn_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`,
      timestamp: new Date().toISOString()
    };
  }

  /**
   * Get exchange integration configuration
   */
  getConfig() {
    return {
      supportedExchanges: this.supportedExchanges,
      features: ['Wallet Risk Check', 'Transaction Approval', 'High-Risk Alerts']
    };
  }
}

module.exports = ExchangeIntegrationModule;
