const { MLScamClassifier, SCAM_CATEGORIES, FEATURE_NAMES } = require('./ml-scam-classifier');

class XAIModule {
  constructor() {
    this.classifier = new MLScamClassifier();
  }

  async initialize() {
    if (!this.classifier.isTrained) {
      await this.classifier.trainModel();
    }
  }

  generateFeatureContributions(features) {
    const contributions = [];
    
    for (let i = 0; i < features.length; i++) {
      let score = 0;
      let description = '';
      let impact = 'neutral'; // 'positive' = safer, 'negative' = riskier

      switch (FEATURE_NAMES[i]) {
        case 'Transaction Volume':
          if (features[i] > 500) {
            score = -80;
            description = 'Very high transaction volume';
            impact = 'negative';
          } else if (features[i] > 200) {
            score = -40;
            description = 'Elevated transaction volume';
            impact = 'negative';
          } else if (features[i] > 50) {
            score = 0;
            description = 'Normal transaction volume';
            impact = 'neutral';
          } else {
            score = 30;
            description = 'Low transaction volume';
            impact = 'positive';
          }
          break;

        case 'Wallet Age':
          if (features[i] < 7) {
            score = -90;
            description = 'Extremely new wallet';
            impact = 'negative';
          } else if (features[i] < 30) {
            score = -60;
            description = 'Very new wallet';
            impact = 'negative';
          } else if (features[i] < 180) {
            score = -20;
            description = 'Relatively new wallet';
            impact = 'negative';
          } else if (features[i] < 365) {
            score = 20;
            description = 'Established wallet';
            impact = 'positive';
          } else {
            score = 50;
            description = 'Long-standing wallet';
            impact = 'positive';
          }
          break;

        case 'Transaction Frequency':
          if (features[i] > 400) {
            score = -85;
            description = 'Extremely high transaction frequency';
            impact = 'negative';
          } else if (features[i] > 200) {
            score = -60;
            description = 'Very high transaction frequency';
            impact = 'negative';
          } else if (features[i] > 100) {
            score = -30;
            description = 'Elevated transaction frequency';
            impact = 'negative';
          } else if (features[i] > 20) {
            score = 10;
            description = 'Normal active wallet';
            impact = 'positive';
          } else {
            score = 20;
            description = 'Low activity (stable)';
            impact = 'positive';
          }
          break;

        case 'Unique Recipients':
          if (features[i] > 300) {
            score = -80;
            description = 'Suspiciously high number of unique recipients';
            impact = 'negative';
          } else if (features[i] > 150) {
            score = -50;
            description = 'Very high number of recipients';
            impact = 'negative';
          } else if (features[i] > 50) {
            score = -20;
            description = 'Above average connections';
            impact = 'negative';
          } else if (features[i] > 10) {
            score = 15;
            description = 'Normal number of connections';
            impact = 'positive';
          } else {
            score = 30;
            description = 'Low number of connections (conservative behavior)';
            impact = 'positive';
          }
          break;

        case 'Large Transfers':
          if (features[i] > 100) {
            score = -90;
            description = 'Extremely high number of large transfers';
            impact = 'negative';
          } else if (features[i] > 50) {
            score = -65;
            description = 'Very high number of large transfers';
            impact = 'negative';
          } else if (features[i] > 10) {
            score = -30;
            description = 'Some large transfers';
            impact = 'negative';
          } else if (features[i] > 3) {
            score = 0;
            description = 'Occasional large transfers';
            impact = 'neutral';
          } else {
            score = 25;
            description = 'Minimal large transfers';
            impact = 'positive';
          }
          break;

        case 'Sudden Activity Spike':
          if (features[i] > 0.8) {
            score = -95;
            description = 'Extreme activity spike detected';
            impact = 'negative';
          } else if (features[i] > 0.5) {
            score = -60;
            description = 'Significant activity spike';
            impact = 'negative';
          } else if (features[i] > 0.2) {
            score = -25;
            description = 'Minor activity increase';
            impact = 'negative';
          } else {
            score = 20;
            description = 'Stable, predictable activity';
            impact = 'positive';
          }
          break;

        case 'Short Lifespan':
          if (features[i] > 0.9) {
            score = -90;
            description = 'Highly likely to be short-lived';
            impact = 'negative';
          } else if (features[i] > 0.7) {
            score = -60;
            description = 'Likely short lifespan';
            impact = 'negative';
          } else if (features[i] > 0.4) {
            score = -20;
            description = 'Somewhat transient behavior';
            impact = 'negative';
          } else {
            score = 30;
            description = 'Looks like a long-term wallet';
            impact = 'positive';
          }
          break;

        case 'Airdrop Requests':
          if (features[i] > 100) {
            score = -85;
            description = 'Extremely high airdrop participation';
            impact = 'negative';
          } else if (features[i] > 50) {
            score = -60;
            description = 'Very high airdrop activity';
            impact = 'negative';
          } else if (features[i] > 20) {
            score = -30;
            description = 'Above average airdrop requests';
            impact = 'negative';
          } else if (features[i] > 5) {
            score = 0;
            description = 'Some airdrop activity';
            impact = 'neutral';
          } else {
            score = 20;
            description = 'Minimal airdrop participation';
            impact = 'positive';
          }
          break;

        case 'Token Sell Restrictions':
          if (features[i] > 0.8) {
            score = -95;
            description = 'Honeypot-like token restrictions detected';
            impact = 'negative';
          } else if (features[i] > 0.5) {
            score = -60;
            description = 'Significant token sell restrictions';
            impact = 'negative';
          } else if (features[i] > 0.2) {
            score = -25;
            description = 'Some token restrictions';
            impact = 'negative';
          } else {
            score = 25;
            description = 'No unusual token restrictions';
            impact = 'positive';
          }
          break;

        case 'Exchange Domain Age':
          if (features[i] > 0.9) {
            score = -90;
            description = 'Fake exchange characteristics detected';
            impact = 'negative';
          } else if (features[i] > 0.6) {
            score = -55;
            description = 'Exchange behavior looks suspicious';
            impact = 'negative';
          } else if (features[i] > 0.3) {
            score = -20;
            description = 'Some exchange-like behavior';
            impact = 'negative';
          } else {
            score = 20;
            description = 'Normal user wallet behavior';
            impact = 'positive';
          }
          break;
      }

      contributions.push({
        feature: FEATURE_NAMES[i],
        value: features[i],
        score: score,
        description: description,
        impact: impact
      });
    }

    // Sort contributions by absolute score (most important first)
    contributions.sort((a, b) => Math.abs(b.score) - Math.abs(a.score));
    return contributions;
  }

  async explainPrediction(features) {
    // First, get the prediction from our classifier
    const prediction = await this.classifier.predict(features);
    
    // Generate feature contributions
    const contributions = this.generateFeatureContributions(features);
    
    // Separate into risk factors and safe factors
    const riskFactors = contributions.filter(c => c.impact === 'negative');
    const safeFactors = contributions.filter(c => c.impact === 'positive');
    
    // Calculate overall risk score from contributions
    const totalScore = contributions.reduce((sum, c) => sum + c.score, 0);
    const normalizedRiskScore = Math.max(0, Math.min(100, (totalScore + 500) / 10)); // Scale to 0-100
    
    // Generate an overall summary
    let summary = '';
    if (prediction.isScam) {
      summary = `This wallet is classified as ${prediction.prediction} with ${prediction.confidence}% confidence. Key risk factors include ${riskFactors.slice(0, 2).map(f => f.description.toLowerCase()).join(' and ')}.`;
    } else {
      summary = `This wallet is classified as Legitimate with ${prediction.confidence}% confidence. Key strengths include ${safeFactors.slice(0, 2).map(f => f.description.toLowerCase()).join(' and ')}.`;
    }

    return {
      prediction: prediction,
      contributions: contributions,
      riskFactors: riskFactors,
      safeFactors: safeFactors,
      overallRiskScore: normalizedRiskScore,
      summary: summary
    };
  }
}

module.exports = XAIModule;
