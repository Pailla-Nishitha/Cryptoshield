const crypto = require('crypto');

class CommunityReportingModule {
  constructor() {
    this.reports = []; // {id, address, network, category, description, evidence, reporter, status, upvotes, downvotes, createdAt, moderatedAt, moderator}
    this.users = new Map(); // Map of reporter id -> {id, name, trustScore, reportsSubmitted, reportsVerified}
    this.statuses = ['pending', 'verified', 'dismissed'];
    this.categories = ['phishing', 'rugPull', 'fakeAirdrop', 'fakeExchange', 'pumpAndDump', 'other'];
    this._initializeSampleData();
  }

  _initializeSampleData() {
    // Sample users
    const sampleUsers = [
      {id: 'u1', name: 'Satoshi Nakamoto', trustScore: 95, reportsSubmitted: 23, reportsVerified: 21},
      {id: 'u2', name: 'Vitalik Buterin', trustScore: 88, reportsSubmitted: 18, reportsVerified: 15},
      {id: 'u3', name: 'Charlie Lee', trustScore: 72, reportsSubmitted: 12, reportsVerified: 8}
    ];
    sampleUsers.forEach(user => this.users.set(user.id, user));

    // Sample reports
    const sampleReports = [
      {
        id: crypto.randomUUID(),
        address: 'bc1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh',
        network: 'Bitcoin',
        category: 'phishing',
        description: 'Fake Ledger seed phishing website asking for seed phrase',
        evidence: 'https://example.com/evidence1.png, https://example.com/evidence2.txt',
        reporter: 'u1',
        status: 'verified',
        upvotes: 156,
        downvotes: 4,
        createdAt: '2026-06-18T14:23:00Z',
        moderatedAt: '2026-06-19T09:15:00Z',
        moderator: 'admin'
      },
      {
        id: crypto.randomUUID(),
        address: '0x71C7656EC7ab88b098defB751B7401B5f6d8F726',
        network: 'Ethereum',
        category: 'rugPull',
        description: 'CryptoPets token rug pull, all liquidity removed',
        evidence: 'https://etherscan.io/tx/0xabcdef123456',
        reporter: 'u2',
        status: 'verified',
        upvotes: 342,
        downvotes: 7,
        createdAt: '2026-06-15T10:30:00Z',
        moderatedAt: '2026-06-16T11:00:00Z',
        moderator: 'admin'
      },
      {
        id: crypto.randomUUID(),
        address: '0x1234567890abcdef1234567890abcdef12345678',
        network: 'Ethereum',
        category: 'fakeAirdrop',
        description: 'Fake Uniswap airdrop asking for wallet approval',
        evidence: 'Twitter screenshot, Discord chat log',
        reporter: 'u3',
        status: 'pending',
        upvotes: 45,
        downvotes: 2,
        createdAt: '2026-06-20T18:45:00Z'
      }
    ];
    this.reports = sampleReports;
  }

  getReports(limit = 20, offset = 0, status = null) {
    let filtered = [...this.reports];
    if (status && this.statuses.includes(status)) {
      filtered = filtered.filter(r => r.status === status);
    }
    filtered.sort((a, b) => new Date(b.createdAt) - new Date(a.createdAt));
    return {
      total: filtered.length,
      reports: filtered.slice(offset, offset + limit)
    };
  }

  getReportById(id) {
    return this.reports.find(r => r.id === id) || null;
  }

  getReportsByAddress(address, network = null) {
    let filtered = this.reports.filter(r => 
      r.address.toLowerCase() === address.toLowerCase()
    );
    if (network) {
      filtered = filtered.filter(r => r.network.toLowerCase() === network.toLowerCase());
    }
    return filtered;
  }

  submitReport(reportData) {
    // Validate report data
    if (!reportData.address || !reportData.network || !reportData.category || !reportData.description || !reportData.reporterName) {
      throw new Error('Missing required fields');
    }

    if (!this.categories.includes(reportData.category)) {
      throw new Error('Invalid category');
    }

    // Check if reporter exists, create if not
    let reporterId;
    let reporterName = reportData.reporterName.trim();
    
    // Find or create user
    let user = [...this.users.values()].find(u => u.name.toLowerCase() === reporterName.toLowerCase());
    if (!user) {
      reporterId = crypto.randomUUID();
      user = {
        id: reporterId,
        name: reporterName,
        trustScore: 50,
        reportsSubmitted: 0,
        reportsVerified: 0
      };
      this.users.set(reporterId, user);
    }
    reporterId = user.id;

    // Create the report
    const report = {
      id: crypto.randomUUID(),
      address: reportData.address,
      network: reportData.network,
      category: reportData.category,
      description: reportData.description,
      evidence: reportData.evidence || '',
      reporter: reporterId,
      status: 'pending',
      upvotes: 0,
      downvotes: 0,
      createdAt: new Date().toISOString()
    };

    this.reports.unshift(report);
    
    // Update user stats
    user.reportsSubmitted += 1;
    
    return report;
  }

  voteReport(reportId, isUpvote) {
    const report = this.getReportById(reportId);
    if (!report) {
      throw new Error('Report not found');
    }
    
    if (isUpvote) {
      report.upvotes += 1;
    } else {
      report.downvotes += 1;
    }
    
    return report;
  }

  moderateReport(reportId, newStatus, moderator = 'admin') {
    const report = this.getReportById(reportId);
    if (!report) {
      throw new Error('Report not found');
    }
    if (!this.statuses.includes(newStatus)) {
      throw new Error('Invalid status');
    }

    report.status = newStatus;
    report.moderatedAt = new Date().toISOString();
    report.moderator = moderator;

    // Update reporter's trust score if needed
    const user = this.users.get(report.reporter);
    if (user && newStatus === 'verified') {
      user.reportsVerified += 1;
      user.trustScore = Math.min(100, user.trustScore + 5);
    } else if (user && newStatus === 'dismissed') {
      user.trustScore = Math.max(0, user.trustScore - 3);
    }

    return report;
  }

  getCommunityScore(address, network = null) {
    const reports = this.getReportsByAddress(address, network);
    if (reports.length === 0) {
      return {
        address,
        network,
        totalReports: 0,
        verifiedReports: 0,
        communityScore: 100 // Safe
      };
    }

    const verifiedReports = reports.filter(r => r.status === 'verified');
    const totalVotes = reports.reduce((acc, r) => acc + r.upvotes + r.downvotes, 0);
    const upvoteRatio = totalVotes > 0 
      ? reports.reduce((acc, r) => acc + r.upvotes, 0) / totalVotes 
      : 1;

    const score = 100 - (verifiedReports.length * 30) - ((1 - upvoteRatio) * 20);
    const clampedScore = Math.max(0, Math.min(100, Math.round(score)));

    return {
      address,
      network,
      totalReports: reports.length,
      verifiedReports: verifiedReports.length,
      communityScore: clampedScore
    };
  }

  getUsers() {
    return [...this.users.values()].sort((a, b) => b.trustScore - a.trustScore);
  }
}

module.exports = CommunityReportingModule;
