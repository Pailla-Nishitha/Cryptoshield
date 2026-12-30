const nlp = require('compromise');
const natural = require('natural');

class SocialMediaMonitor {
  constructor(alertManager) {
    this.posts = [];
    this.alerts = [];
    this.alertManager = alertManager;
    
    this.scamPatterns = {
      fakeGiveaway: [
        /win.*crypto/i, /free.*btc/i, /free.*eth/i, /giveaway/i, /double your/i,
        /send.*0\.1.*get/i, /send.*btc/i, /send.*eth/i, /limited time/i,
        /hurry.*up/i, /only today/i, /act now/i
      ],
      rugPull: [
        /rug.*pull/i, /exit.*scam/i, /dev.*sell/i, /liquidity.*removed/i,
        /token.*dump/i, /abandoned/i, /no.*update/i, /team.*disappeared/i
      ],
      phishing: [
        /verify.*wallet/i, /connect.*wallet/i, /seed.*phrase/i,
        /private.*key/i, /login.*here/i, /click.*link/i, /official.*website/i,
        /important.*update/i, /security.*alert/i
      ],
      investmentScheme: [
        /guaranteed.*returns/i, /high.*returns/i, /risk-free/i, /passive.*income/i,
        /daily.*profit/i, /investment.*opportunity/i, /join.*now/i, /don't miss/i
      ]
    };
    
    this.sentimentAnalyzer = new natural.SentimentAnalyzer('English', natural.PorterStemmer, 'afinn');
    this.tokenizer = new natural.WordTokenizer();
    
    this.startSimulatedCollectors();
  }
  
  analyzePost(post) {
    const text = post.content.toLowerCase();
    const doc = nlp(text);
    const tokens = this.tokenizer.tokenize(text);
    const score = this.sentimentAnalyzer.getSentiment(tokens);
    
    const matches = {
      fakeGiveaway: this.scamPatterns.fakeGiveaway.some(pattern => pattern.test(text)),
      rugPull: this.scamPatterns.rugPull.some(pattern => pattern.test(text)),
      phishing: this.scamPatterns.phishing.some(pattern => pattern.test(text)),
      investmentScheme: this.scamPatterns.investmentScheme.some(pattern => pattern.test(text))
    };
    
    const hasScamIndicators = Object.values(matches).some(Boolean);
    
    let riskScore = 0;
    let category = 'unknown';
    
    if (hasScamIndicators) {
      let matchCount = 0;
      Object.values(matches).forEach(m => { if (m) matchCount++; });
      
      if (matches.fakeGiveaway) {
        category = 'fake_giveaway';
        riskScore = 60 + matchCount * 15;
      } else if (matches.rugPull) {
        category = 'rug_pull';
        riskScore = 55 + matchCount * 15;
      } else if (matches.phishing) {
        category = 'phishing';
        riskScore = 70 + matchCount * 15;
      } else if (matches.investmentScheme) {
        category = 'investment_scheme';
        riskScore = 50 + matchCount * 15;
      }
      
      riskScore = Math.min(100, riskScore + Math.abs(score) * 10);
    }
    
    const analyzedPost = {
      ...post,
      sentiment: score,
      riskScore,
      category,
      scamIndicators: matches
    };
    
    this.posts.unshift(analyzedPost);
    
    if (riskScore > 50) {
      const severity = riskScore > 80 ? 'critical' : riskScore > 60 ? 'high' : 'medium';
      
      this.alerts.unshift({
        id: Date.now() + Math.random(),
        post: analyzedPost,
        timestamp: new Date().toISOString(),
        severity
      });
      
      if (this.alertManager) {
        this.alertManager.generateAlert({
          type: 'social_scam',
          severity,
          title: `Social Media Scam Detected on ${post.platform}`,
          description: `Potential ${category.replace('_', ' ')} detected from ${post.author}`,
          details: { post: analyzedPost },
          channels: ['dashboard', 'email', 'sms']
        });
      }
    }
    
    return analyzedPost;
  }
  
  startSimulatedCollectors() {
    this.collectTwitterPosts();
    this.collectRedditPosts();
    this.collectTelegramPosts();
    
    setInterval(() => this.collectTwitterPosts(), 30000);
    setInterval(() => this.collectRedditPosts(), 45000);
    setInterval(() => this.collectTelegramPosts(), 60000);
  }
  
  collectTwitterPosts() {
    const simulatedPosts = [
      {
        id: 'twitter_' + Date.now(),
        platform: 'twitter',
        author: 'CryptoGiveawayKing',
        content: '🚨 MASSIVE GIVEAWAY! Send 0.1 BTC to this address and get 1 BTC back! Limited time only! 🚀',
        timestamp: new Date().toISOString(),
        url: 'https://twitter.com/CryptoGiveawayKing/status/123456789'
      },
      {
        id: 'twitter_' + (Date.now() + 1),
        platform: 'twitter',
        author: 'DeFiNews',
        content: 'Just launched a new DeFi protocol! Join our community for updates.',
        timestamp: new Date().toISOString(),
        url: 'https://twitter.com/DeFiNews/status/987654321'
      }
    ];
    
    simulatedPosts.forEach(post => this.analyzePost(post));
  }
  
  collectRedditPosts() {
    const simulatedPosts = [
      {
        id: 'reddit_' + Date.now(),
        platform: 'reddit',
        author: 'rugpullinvestigator',
        content: '⚠️ WARNING: New token just removed liquidity! Devs disappeared with all funds.',
        timestamp: new Date().toISOString(),
        url: 'https://reddit.com/r/CryptoCurrency/comments/123456'
      },
      {
        id: 'reddit_' + (Date.now() + 1),
        platform: 'reddit',
        author: 'cryptoenthusiast',
        content: 'What are your favorite Bitcoin price predictions for this year?',
        timestamp: new Date().toISOString(),
        url: 'https://reddit.com/r/Bitcoin/comments/789012'
      }
    ];
    
    simulatedPosts.forEach(post => this.analyzePost(post));
  }
  
  collectTelegramPosts() {
    const simulatedPosts = [
      {
        id: 'telegram_' + Date.now(),
        platform: 'telegram',
        author: 'AdminCrypto',
        content: 'IMPORTANT: Verify your wallet to claim your airdrop! Click here: https://scam-link.com',
        timestamp: new Date().toISOString(),
        channel: 'CryptoAirdropsOfficial'
      },
      {
        id: 'telegram_' + (Date.now() + 1),
        platform: 'telegram',
        author: 'CryptoTrader',
        content: 'Market update: Ethereum showing strong support at $2000',
        timestamp: new Date().toISOString(),
        channel: 'CryptoTradersGroup'
      }
    ];
    
    simulatedPosts.forEach(post => this.analyzePost(post));
  }
  
  getPosts(limit = 50) {
    return this.posts.slice(0, limit);
  }
  
  getAlerts(limit = 20) {
    return this.alerts.slice(0, limit);
  }
  
  getStats() {
    const totalPosts = this.posts.length;
    const totalAlerts = this.alerts.length;
    const criticalAlerts = this.alerts.filter(a => a.severity === 'critical').length;
    const highAlerts = this.alerts.filter(a => a.severity === 'high').length;
    const mediumAlerts = this.alerts.filter(a => a.severity === 'medium').length;
    
    const platformCounts = {
      twitter: this.posts.filter(p => p.platform === 'twitter').length,
      reddit: this.posts.filter(p => p.platform === 'reddit').length,
      telegram: this.posts.filter(p => p.platform === 'telegram').length
    };
    
    const categoryCounts = {
      fake_giveaway: this.alerts.filter(a => a.post.category === 'fake_giveaway').length,
      rug_pull: this.alerts.filter(a => a.post.category === 'rug_pull').length,
      phishing: this.alerts.filter(a => a.post.category === 'phishing').length,
      investment_scheme: this.alerts.filter(a => a.post.category === 'investment_scheme').length
    };
    
    return {
      totalPosts,
      totalAlerts,
      criticalAlerts,
      highAlerts,
      mediumAlerts,
      platformCounts,
      categoryCounts
    };
  }
}

// Create a default instance for backward compatibility
const socialMonitor = new SocialMediaMonitor();

module.exports = {
  SocialMediaMonitor,
  default: socialMonitor,
  socialMonitor
};
