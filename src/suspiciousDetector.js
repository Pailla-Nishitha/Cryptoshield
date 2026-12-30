class SuspiciousDetector {
  static largeAmountThresholds = {
    Bitcoin: 10,
    Ethereum: 100
  };

  static isSuspicious(transaction) {
    return (
      this.isLargeAmount(transaction) ||
      this.isUnusualAddress(transaction)
    );
  }

  static isLargeAmount(transaction) {
    const threshold = this.largeAmountThresholds[transaction.network] || 100;
    return parseFloat(transaction.amount) > threshold;
  }

  static isUnusualAddress(transaction) {
    const unusualPatterns = [
      /^0x0000000000000000000000000000000000000000$/,
      /^1111111111111111111111111111111111$/,
    ];
    return unusualPatterns.some(pattern => 
      pattern.test(transaction.from) || pattern.test(transaction.to)
    );
  }

  static getAlertType(transaction) {
    const alerts = [];
    if (this.isLargeAmount(transaction)) {
      alerts.push('Large Amount');
    }
    if (this.isUnusualAddress(transaction)) {
      alerts.push('Unusual Address');
    }
    return alerts.join(', ');
  }
}

module.exports = SuspiciousDetector;
