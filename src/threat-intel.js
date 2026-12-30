const crypto = require('crypto');

class ThreatIntelModule {
  constructor() {
    // Initialize blacklists (we'll use in-memory for this example, but could be a DB)
    this.blacklists = {
      scamWallets: new Map(),
      phishingWallets: new Map(),
      rugPullWallets: new Map(),
      fakeExchangeWallets: new Map(),
      pumpAndDumpWallets: new Map(),
      ponziWallets: new Map(),
      honeypotWallets: new Map()
    };
    this.fraudReports = [];
    this.threatFeeds = [];
    this.lastUpdate = null;
    this.updateInterval = null;
    this.transactionMatches = []; // Track recent matches
    this.maxTransactionMatches = 100;
    
    // Load initial sample data
    this._loadInitialData();
    
    // Configure threat feeds
    this._configureThreatFeeds();
  }

  // Configure available threat feeds
  _configureThreatFeeds() {
    this.threatFeeds = [
      { 
        id: 'cryptoscamdb', 
        name: 'CryptoScamDB', 
        status: 'active', 
        lastUpdate: new Date().toISOString(), 
        newEntries: 0,
        url: 'https://cryptoscamdb.org',
        updateInterval: 300000 // 5 minutes
      },
      { 
        id: 'chainalysis', 
        name: 'Chainalysis', 
        status: 'active', 
        lastUpdate: new Date().toISOString(), 
        newEntries: 0,
        url: 'https://chainalysis.com',
        updateInterval: 600000 // 10 minutes
      },
      { 
        id: 'fbi_ic3', 
        name: 'FBI IC3 Feed', 
        status: 'active', 
        lastUpdate: new Date().toISOString(), 
        newEntries: 0,
        url: 'https://www.ic3.gov',
        updateInterval: 900000 // 15 minutes
      },
      { 
        id: 'etherscamdb', 
        name: 'EtherScamDB', 
        status: 'active', 
        lastUpdate: new Date().toISOString(), 
        newEntries: 0,
        url: 'https://etherscamdb.info',
        updateInterval: 300000 // 5 minutes
      },
      { 
        id: 'community', 
        name: 'Community Reports', 
        status: 'active', 
        lastUpdate: new Date().toISOString(), 
        newEntries: 0,
        url: 'internal',
        updateInterval: 60000 // 1 minute
      }
    ];
  }

  // Load some sample initial data
  _loadInitialData() {
    // Sample scam wallet addresses (these are fake, just for demo)
    const sampleScamWallets = [
      {
        address: 'bc1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh',
        network: 'Bitcoin',
        type: 'scam',
        category: 'phishing',
        source: 'CryptoScamDB',
        firstSeen: '2026-01-15',
        lastSeen: '2026-06-20',
        reports: 47,
        riskScore: 95,
        description: 'Fake Binance deposit address'
      },
      {
        address: '0x71C7656EC7ab88b098defB751B7401B5f6d8F726',
        network: 'Ethereum',
        type: 'scam',
        category: 'rugPull',
        source: 'Chainalysis',
        firstSeen: '2026-03-01',
        lastSeen: '2026-06-15',
        reports: 123,
        riskScore: 98,
        description: 'Rug pull from CryptoPets token'
      },
      {
        address: '0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045',
        network: 'Ethereum',
        type: 'scam',
        category: 'fakeAirdrop',
        source: 'EtherScamDB',
        firstSeen: '2026-05-10',
        lastSeen: '2026-06-19',
        reports: 87,
        riskScore: 90,
        description: 'Fake Uniswap airdrop scam'
      },
      {
        address: 'bc1ql49ydapnjafl5t2cp9zqpjwe9pdgug5ga8x97h',
        network: 'Bitcoin',
        type: 'scam',
        category: 'ponzi',
        source: 'FBI IC3 Feed',
        firstSeen: '2026-02-20',
        lastSeen: '2026-06-18',
        reports: 210,
        riskScore: 99,
        description: 'CryptoTrust Ponzi scheme'
      },
      {
        address: '0x690B9A9a0E17B75a820A4983212720144e242e6E',
        network: 'Ethereum',
        type: 'scam',
        category: 'fakeExchange',
        source: 'CryptoScamDB',
        firstSeen: '2026-04-05',
        lastSeen: '2026-06-17',
        reports: 156,
        riskScore: 97,
        description: 'Fake FTX deposit wallet'
      },
      {
        address: '0x1234567890abcdef1234567890abcdef12345678',
        network: 'Ethereum',
        type: 'scam',
        category: 'honeypot',
        source: 'Community Reports',
        firstSeen: '2026-06-10',
        lastSeen: '2026-06-20',
        reports: 34,
        riskScore: 88,
        description: 'Honeypot token scam'
      },
      {
        address: 'bc1q9876543210fedcba9876543210fedcba987654',
        network: 'Bitcoin',
        type: 'scam',
        category: 'pumpAndDump',
        source: 'Chainalysis',
        firstSeen: '2026-05-25',
        lastSeen: '2026-06-19',
        reports: 67,
        riskScore: 85,
        description: 'Pump and dump group wallet'
      }
    ];
    
    sampleScamWallets.forEach(wallet => {
      this.addToBlacklist(wallet, false); // Don't update lastUpdate for initial load
    });
    
    // Sample fraud reports
    this.fraudReports = [
      { id: '1', title: 'Fake Ledger Seed Phishing Scam', category: 'phishing', date: '2026-06-20', reportedBy: 12, status: 'active', feed: 'CryptoScamDB' },
      { id: '2', title: 'CryptoPets Rug Pull', category: 'rugPull', date: '2026-06-15', reportedBy: 189, status: 'active', feed: 'Chainalysis' },
      { id: '3', title: 'Uniswap Fake Airdrop', category: 'fakeAirdrop', date: '2026-06-10', reportedBy: 95, status: 'active', feed: 'EtherScamDB' },
      { id: '4', title: 'New Honeypot Token Detected', category: 'honeypot', date: '2026-06-18', reportedBy: 45, status: 'active', feed: 'Community Reports' }
    ];
    
    this.lastUpdate = new Date().toISOString();
  }

  // Generate wallet ID
  _getWalletId(address) {
    return crypto.createHash('md5').update(address.toLowerCase()).digest('hex');
  }

  // Get the appropriate blacklist for a category
  _getBlacklistForCategory(category) {
    const categoryMap = {
      'phishing': this.blacklists.phishingWallets,
      'rugPull': this.blacklists.rugPullWallets,
      'rugpull': this.blacklists.rugPullWallets,
      'fakeAirdrop': this.blacklists.scamWallets,
      'fakeairdrop': this.blacklists.scamWallets,
      'ponzi': this.blacklists.ponziWallets,
      'fakeExchange': this.blacklists.fakeExchangeWallets,
      'fakeexchange': this.blacklists.fakeExchangeWallets,
      'pumpAndDump': this.blacklists.pumpAndDumpWallets,
      'pumpanddump': this.blacklists.pumpAndDumpWallets,
      'honeypot': this.blacklists.honeypotWallets
    };
    return categoryMap[category] || this.blacklists.scamWallets;
  }

  // Check if a wallet is blacklisted
  checkWallet(address, network) {
    if (!address) return [];
    
    const id = this._getWalletId(address);
    const results = [];
    
    // Check all blacklists
    Object.entries(this.blacklists).forEach(([listName, list]) => {
      if (list.has(id)) {
        const wallet = list.get(id);
        // Ensure network matches (if specified)
        if (!network || wallet.network.toLowerCase() === network.toLowerCase()) {
          results.push({
            ...wallet,
            blacklist: listName
          });
        }
      }
    });
    
    return results;
  }

  // Check a transaction against our blacklists
  checkTransaction(tx) {
    if (!tx) return { isSuspicious: false, matches: [], tx };
    
    const fromChecks = this.checkWallet(tx.from, tx.network);
    const toChecks = this.checkWallet(tx.to, tx.network);
    
    const allChecks = [
      ...fromChecks.map(c => ({...c, addressType: 'from'})),
      ...toChecks.map(c => ({...c, addressType: 'to'}))
    ];
    
    const result = {
      isSuspicious: allChecks.length > 0,
      matches: allChecks,
      tx,
      timestamp: new Date().toISOString(),
      maxRiskScore: allChecks.length > 0 ? Math.max(...allChecks.map(c => c.riskScore || 0)) : 0
    };
    
    // Track the match
    if (result.isSuspicious) {
      this.transactionMatches.unshift(result);
      if (this.transactionMatches.length > this.maxTransactionMatches) {
        this.transactionMatches.pop();
      }
    }
    
    return result;
  }

  // Get recent transaction matches
  getRecentMatches(limit = 20) {
    return this.transactionMatches.slice(0, limit);
  }

  // Get all blacklisted wallets with pagination and filters
  getAllBlacklisted(options = {}) {
    const { limit = 50, offset = 0, network = null, category = null, minRiskScore = 0 } = options;
    const allWallets = [];
    
    Object.entries(this.blacklists).forEach(([listName, list]) => {
      list.forEach((wallet, id) => {
        // Apply filters
        if (network && wallet.network.toLowerCase() !== network.toLowerCase()) return;
        if (category && wallet.category !== category) return;
        if (wallet.riskScore < minRiskScore) return;
        
        allWallets.push({...wallet, id, blacklist: listName});
      });
    });
    
    // Sort by risk score (descending)
    allWallets.sort((a, b) => (b.riskScore || 0) - (a.riskScore || 0));
    
    return {
      total: allWallets.length,
      wallets: allWallets.slice(offset, offset + limit)
    };
  }

  // Get fraud reports
  getFraudReports() {
    return this.fraudReports;
  }

  // Get threat feed status
  getThreatFeeds() {
    return this.threatFeeds;
  }

  // Add wallet to blacklist
  addToBlacklist(walletData, updateLastUpdate = true) {
    if (!walletData || !walletData.address) {
      return { success: false, error: 'Wallet address is required' };
    }
    
    const id = this._getWalletId(walletData.address);
    const list = this._getBlacklistForCategory(walletData.category);
    
    // Check if wallet already exists
    const existingWallet = list.get(id);
    if (existingWallet) {
      // Update existing wallet
      existingWallet.lastSeen = new Date().toISOString().split('T')[0];
      existingWallet.reports = (existingWallet.reports || 0) + (walletData.reports || 1);
      existingWallet.riskScore = Math.min(100, (existingWallet.riskScore || 50) + 5);
      if (walletData.source) existingWallet.source = walletData.source;
      if (walletData.description) existingWallet.description = walletData.description;
    } else {
      // Add new wallet
      const newWallet = {
        address: walletData.address,
        network: walletData.network || 'Unknown',
        type: walletData.type || 'scam',
        category: walletData.category || 'other',
        source: walletData.source || 'Manual',
        firstSeen: walletData.firstSeen || new Date().toISOString().split('T')[0],
        lastSeen: new Date().toISOString().split('T')[0],
        reports: walletData.reports || 1,
        riskScore: walletData.riskScore || this._calculateRiskScore(walletData),
        description: walletData.description || 'No description'
      };
      list.set(id, newWallet);
    }
    
    if (updateLastUpdate) {
      this.lastUpdate = new Date().toISOString();
    }
    
    return { success: true, id, wallet: list.get(id) };
  }

  // Calculate risk score for a wallet
  _calculateRiskScore(walletData) {
    let score = 50; // Base score
    
    // Category-based scoring
    const categoryScores = {
      'rugPull': 30,
      'rugpull': 30,
      'ponzi': 30,
      'fakeExchange': 25,
      'fakeexchange': 25,
      'phishing': 20,
      'pumpAndDump': 15,
      'pumpanddump': 15,
      'honeypot': 20,
      'fakeAirdrop': 15,
      'fakeairdrop': 15
    };
    score += categoryScores[walletData.category] || 0;
    
    // Report count based scoring
    if (walletData.reports) {
      score += Math.min(20, walletData.reports * 2);
    }
    
    // Source-based scoring
    const sourceScores = {
      'Chainalysis': 10,
      'FBI IC3 Feed': 10,
      'CryptoScamDB': 5,
      'EtherScamDB': 5
    };
    score += sourceScores[walletData.source] || 0;
    
    return Math.min(100, Math.max(0, score));
  }

  // Remove from blacklist
  removeFromBlacklist(id, blacklist = null) {
    let deleted = false;
    
    if (blacklist && this.blacklists[blacklist]) {
      deleted = this.blacklists[blacklist].delete(id);
    } else {
      // Try all lists
      Object.values(this.blacklists).forEach(list => {
        if (list.delete(id)) deleted = true;
      });
    }
    
    if (deleted) {
      this.lastUpdate = new Date().toISOString();
    }
    
    return { success: deleted };
  }

  // Simulate updating from a specific feed
  async _updateFromFeed(feed) {
    // In a real app, this would fetch from the actual feed API
    // For demo purposes, we'll simulate new entries
    const numUpdates = Math.floor(Math.random() * 5) + 1;
    const updates = [];
    
    const categories = ['phishing', 'rugPull', 'fakeAirdrop', 'ponzi', 'fakeExchange', 'pumpAndDump', 'honeypot'];
    
    for (let i = 0; i < numUpdates; i++) {
      const network = Math.random() > 0.5 ? 'Bitcoin' : 'Ethereum';
      const address = network === 'Bitcoin' 
        ? `bc1q${crypto.randomBytes(20).toString('hex').slice(0, 38)}` 
        : `0x${crypto.randomBytes(20).toString('hex')}`;
      
      const walletData = {
        address,
        network,
        type: 'scam',
        category: categories[Math.floor(Math.random() * categories.length)],
        source: feed.name,
        firstSeen: new Date().toISOString().split('T')[0],
        lastSeen: new Date().toISOString().split('T')[0],
        reports: Math.floor(Math.random() * 50) + 1,
        description: `Auto-detected via ${feed.name}`
      };
      
      updates.push(walletData);
      this.addToBlacklist(walletData, false);
    }
    
    // Update feed status
    feed.lastUpdate = new Date().toISOString();
    feed.newEntries = numUpdates;
    
    return updates;
  }

  // Update from all threat feeds
  async updateFromFeeds() {
    console.log('Updating threat intelligence feeds...');
    const allUpdates = [];
    
    for (const feed of this.threatFeeds) {
      if (feed.status === 'active') {
        try {
          const updates = await this._updateFromFeed(feed);
          allUpdates.push(...updates.map(u => ({ ...u, feed: feed.name })));
        } catch (error) {
          console.error(`Error updating feed ${feed.name}:`, error);
          feed.status = 'error';
        }
      }
    }
    
    this.lastUpdate = new Date().toISOString();
    console.log(`Threat feeds updated. Added ${allUpdates.length} new entries.`);
    
    return { success: true, updates: allUpdates, totalAdded: allUpdates.length };
  }

  // Start automatic updates
  startAutoUpdate(intervalMs = 300000) { // Default 5 minutes
    if (this.updateInterval) {
      clearInterval(this.updateInterval);
    }
    
    console.log(`Starting automatic threat feed updates every ${intervalMs / 1000} seconds...`);
    
    this.updateInterval = setInterval(async () => {
      try {
        await this.updateFromFeeds();
      } catch (error) {
        console.error('Error in auto-update:', error);
      }
    }, intervalMs);
    
    return { success: true, interval: intervalMs };
  }

  // Stop automatic updates
  stopAutoUpdate() {
    if (this.updateInterval) {
      clearInterval(this.updateInterval);
      this.updateInterval = null;
      console.log('Automatic threat feed updates stopped.');
      return { success: true };
    }
    return { success: false, message: 'No auto-update running' };
  }

  // Get overall stats
  getStats() {
    let totalBlacklisted = 0;
    let categoryCounts = {};
    
    Object.entries(this.blacklists).forEach(([listName, list]) => {
      totalBlacklisted += list.size;
      categoryCounts[listName] = list.size;
    });
    
    return {
      totalBlacklisted,
      categoryCounts,
      fraudReportCount: this.fraudReports.length,
      activeFeeds: this.threatFeeds.filter(f => f.status === 'active').length,
      totalFeeds: this.threatFeeds.length,
      recentMatches: this.transactionMatches.length,
      lastUpdate: this.lastUpdate,
      autoUpdateActive: this.updateInterval !== null
    };
  }
}

module.exports = ThreatIntelModule;
