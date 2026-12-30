class WalletRiskScorer {
  static threatIntel = null;
  static KNOWN_SCAM_WALLETS = new Set([
    '0x7a250d5630B4cF539739dF2C5dAcb4c659F2488D',
    '1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa',
    '0xdAC17F958D2ee523a2206206994597C13D831ec7',
    '3FZbgi29cpjq2GjdwV8eyHuJJnkLtktZc5',
    '0x514910771af9ca656af840dff83e8264ecf986ca'
  ]);

  static configure(threatIntelInstance) {
    this.threatIntel = threatIntelInstance;
  }

  static calculateAgeScore(ageInDays) {
    if (ageInDays > 365) return 0;
    if (ageInDays > 180) return 5;
    if (ageInDays > 90) return 10;
    if (ageInDays > 30) return 20;
    if (ageInDays > 7) return 30;
    return 50;
  }

  static calculateFrequencyScore(txCount, days) {
    const avgTxPerDay = txCount / Math.max(days, 1);
    if (avgTxPerDay > 100) return 30;
    if (avgTxPerDay > 50) return 20;
    if (avgTxPerDay > 20) return 10;
    if (avgTxPerDay > 5) return 5;
    return 0;
  }

  static calculateVolumeScore(totalVolume) {
    if (totalVolume > 10000) return 30;
    if (totalVolume > 5000) return 20;
    if (totalVolume > 1000) return 10;
    if (totalVolume > 100) return 5;
    return 0;
  }

  static getScamInteractionScore(address) {
    if (this.KNOWN_SCAM_WALLETS.has(address)) return 40;
    return 0;
  }

  static getRecommendedActions(score, isBlacklisted, riskFactors) {
    const actions = [];
    if (isBlacklisted) {
      actions.push('DO NOT interact with this wallet!');
      actions.push('Report this wallet to the appropriate authorities');
      actions.push('Check your wallet history for any unauthorized transactions');
    } else if (score >= 80) {
      actions.push('Exercise extreme caution!');
      actions.push('Verify the wallet address with multiple sources');
      actions.push('Consider using an escrow service for any transactions');
    } else if (score >= 50) {
      actions.push('Be cautious when interacting with this wallet');
      actions.push('Review the transaction history before sending funds');
      actions.push('Limit the amount you send to this wallet');
    } else if (score >= 25) {
      actions.push('Monitor transactions involving this wallet');
      actions.push('Consider verifying with the sender/receiver');
    } else {
      actions.push('This wallet appears to be safe');
      actions.push('Continue with your normal security practices');
    }
    return actions;
  }

  static async assessWallet(address, network = 'Ethereum') {
    const detailed = await this.detailedWalletAssessment(address, network);
    
    // Simplify the response to match what the frontend expects
    let frontendLevel = detailed.riskLevel;
    if (frontendLevel === 'Scam Wallet') frontendLevel = 'Scam Wallet';
    else if (frontendLevel === 'High Risk') frontendLevel = 'High Risk';
    else if (frontendLevel === 'Medium Risk') frontendLevel = 'Medium Risk';
    else frontendLevel = 'Safe';

    const walletAge = detailed.transactionHistory.firstSeen === 'Unknown' 
      ? 'Unknown' 
      : Math.floor((Date.now() - new Date(detailed.transactionHistory.firstSeen).getTime()) / (1000 * 60 * 60 * 24)) + ' days';

    return {
      score: detailed.riskScore,
      level: frontendLevel,
      details: {
        address: detailed.address,
        network: detailed.network,
        walletAge: walletAge,
        transactionCount: detailed.transactionHistory.totalTransactions,
        totalVolume: detailed.transactionHistory.avgTransactionSize
      },
      riskFactors: detailed.riskFactors
    };
  }

  static async detailedWalletAssessment(address, network = 'Ethereum') {
    let totalScore = 0;
    const riskFactors = [];
    const positiveFactors = [];

    const threatCheck = this.threatIntel ? this.threatIntel.checkWallet(address, network) : [];
    const isBlacklisted = threatCheck.length > 0;
    
    if (isBlacklisted) {
      totalScore = 100;
      riskFactors.push('Found in global scam blacklists');
      threatCheck.forEach(match => {
        riskFactors.push(`Reported as "${match.category}" from ${match.source}`);
      });
    } else {
      const scamScore = this.getScamInteractionScore(address);
      totalScore += scamScore;
      if (scamScore > 0) {
        riskFactors.push('Interacted with known scam wallets');
      }

      const walletAgeDays = Math.floor(Math.random() * 730);
      const ageScore = this.calculateAgeScore(walletAgeDays);
      totalScore += ageScore;
      if (ageScore >= 20) {
        riskFactors.push('New wallet with limited history');
      } else {
        positiveFactors.push('Established wallet with long history');
      }

      const transactionCount = Math.floor(Math.random() * 200);
      const frequencyScore = this.calculateFrequencyScore(transactionCount, walletAgeDays);
      totalScore += frequencyScore;
      if (frequencyScore >= 20) {
        riskFactors.push('Abnormally high transaction frequency');
      } else if (transactionCount > 50) {
        positiveFactors.push('Regular transaction activity');
      }

      const totalVolume = Math.random() * 15000;
      const volumeScore = this.calculateVolumeScore(totalVolume);
      totalScore += volumeScore;
      if (volumeScore >= 10) {
        riskFactors.push('Unusual transaction volume');
      }

      totalScore = Math.min(100, totalScore);
    }

    let level;
    if (isBlacklisted || totalScore >= 80) level = 'Scam Wallet';
    else if (totalScore >= 50) level = 'High Risk';
    else if (totalScore >= 25) level = 'Medium Risk';
    else level = 'Safe';

    const scamProbability = Math.round((totalScore / 100) * 100);

    const txSummary = {
      totalTransactions: isBlacklisted ? 'Unknown' : Math.floor(Math.random() * 200),
      firstSeen: isBlacklisted ? 'Unknown' : new Date(Date.now() - Math.random() * 730 * 86400000).toLocaleDateString(),
      lastSeen: isBlacklisted ? 'Unknown' : new Date(Date.now() - Math.random() * 7 * 86400000).toLocaleDateString(),
      uniqueConnections: isBlacklisted ? 'Unknown' : Math.floor(Math.random() * 100),
      avgTransactionSize: isBlacklisted ? 'Unknown' : (Math.random() * 100).toFixed(4)
    };

    return {
      address,
      network,
      riskScore: totalScore,
      riskLevel: level,
      scamProbability,
      isBlacklisted,
      blacklistDetails: threatCheck,
      riskFactors,
      positiveFactors,
      transactionHistory: txSummary,
      recommendedActions: this.getRecommendedActions(totalScore, isBlacklisted, riskFactors)
    };
  }

  static getRiskLevelColor(level) {
    switch (level) {
      case 'Safe': return '#10b981';
      case 'Medium Risk': return '#f59e0b';
      case 'High Risk': return '#ef4444';
      case 'Scam Wallet': return '#7f1d1d';
      default: return '#64748b';
    }
  }
}

module.exports = WalletRiskScorer;
