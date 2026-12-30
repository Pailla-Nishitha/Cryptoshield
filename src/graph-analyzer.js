const ThreatIntelModule = require('./threat-intel');

class GraphAnalyzer {
  constructor(threatIntel) {
    this.threatIntel = threatIntel;
    this.nodes = [];
    this.edges = [];
    this.nodeMap = new Map();
    this.simulateData();
  }

  simulateData() {
    // Node types: scam, victim, exchange, normal
    // First add known scam wallets from ThreatIntel
    const blacklisted = this.threatIntel.getAllBlacklisted({ limit: 100 });
    this.nodes = [];
    this.edges = [];
    this.nodeMap.clear();

    // Add scam wallets as scam type
    blacklisted.wallets.forEach((wallet) => {
      this.addNode(wallet.address, {
        type: 'scam',
        network: wallet.network,
        category: wallet.category,
        risk: wallet.riskScore,
        label: wallet.address.slice(0,10)+'...',
        reports: wallet.reports
      });
    });

    // Now add some exchanges
    const exchanges = ['Binance', 'Coinbase', 'Kraken', 'Bybit', 'OKX'];
    exchanges.forEach(ex => {
      const addr = ex === 'Binance' ? '0x28C6c06298d514Db0899340711dF2342d4' : 
                    ex === 'Coinbase' ? '0x71660c400d05e40b007d8e97592b414e6' :
                    ex === 'Kraken' ? '0x50620d97d4592332335096a2' :
                    ex === 'Bybit' ? '0x32a90b0060090e3e01030381' :
                    '0x690b0a90e0a00a0e080d00090';
      this.addNode(addr, {
        type: 'exchange',
        network: 'Ethereum',
        label: ex,
        risk: 0
      });
    });

    // Add some victims
    for (let i =0; i< 20; i++) {
      const addr = '0x' + Array.from({length:40}).map(()=>'0123456789abcdef'[Math.floor(Math.random()*16)]).join('');
      this.addNode(addr, {
        type: 'victim',
        network: Math.random() >0.5? 'Ethereum' : 'Bitcoin',
        label: `Victim ${i+1}`,
        risk: 0
      });
    }
    // Add normal users
    for (let i =0; i<10; i++) {
      const addr = '0x' + Array.from({length:40}).map(()=>'0123456789abcdef'[Math.floor(Math.random()*16)]).join('');
      this.addNode(addr, {
        type: 'normal',
        network: Math.random() >0.5? 'Ethereum' : 'Bitcoin',
        label: `User ${i+1}`,
        risk: Math.floor(Math.random()*15)
      });
    }

    // Add random edges/transactions between them!
    const allNodeAddresses = Array.from(this.nodeMap.keys());
    // Connect some to exchanges!
    const scamNodes = this.nodes.filter(n=>n.type === 'scam').map(n=>n.id);
    const exchangeNodes = this.nodes.filter(n=>n.type === 'exchange').map(n=>n.id);
    
    scamNodes.forEach(scam => {
      // Scam receives from victims
      for(let i=0; i<Math.floor(Math.random()*5)+2; i++) {
        const victim = allNodeAddresses[Math.floor(Math.random()*allNodeAddresses.length)];
        this.addEdge(victim, scam, Math.random()*5 +0.1, Math.random()*10 +1, Math.random()>0.5? 'Ethereum':'Bitcoin');
      }
      
      // Scam sends to exchange
      const toEx = exchangeNodes[Math.floor(Math.random()*exchangeNodes.length)];
      this.addEdge(scam, toEx, Math.random()*50+5, Math.random()*100+10, Math.random()>0.5?'Ethereum':'Bitcoin');
    });

    // Some normal nodes transact!
    for(let i=0; i<30; i++) {
      const n1 = allNodeAddresses[Math.floor(Math.random()*allNodeAddresses.length)];
      const n2 = allNodeAddresses[Math.floor(Math.random()*allNodeAddresses.length)];
      if(n1 !== n2) this.addEdge(n1, n2, Math.random()*2 +0.01, Math.random()*10+1, Math.random()>0.5?'Ethereum':'Bitcoin');
    }

    // Find clusters!
    this.computeClusters();
  }

  addNode(id, data) {
    if(!this.nodeMap.has(id)) {
      const node = { id, ...data };
      this.nodes.push(node);
      this.nodeMap.set(id, node);
    }
  }

  addEdge(from, to, amount, count, network) {
    this.edges.push({
      source: from,
      target: to,
      amount: amount,
      transactionCount: count,
      network: network
    });
  }

  // Compute connected components/clusters
  computeClusters() {
    const visited = new Set();
    let clusterId =0;
    const nodeClusterMap = new Map();
    const clusterSizes = {};

    // Iterate each node
    for(const node of this.nodes) {
      if(!visited.has(node.id)) {
        clusterId++;
        const queue = [node.id];
        visited.add(node.id);

        while(queue.length >0) {
          const curr = queue.shift();
          nodeClusterMap.set(curr, clusterId);
          
          const neighbors = this.edges.filter(e => e.source === curr || e.target === curr)
                              .map(e => e.source === curr ? e.target : e.source);
          for(const neighbor of neighbors) {
            if(!visited.has(neighbor)) {
              visited.add(neighbor);
              queue.push(neighbor);
            }
          }
        }
      }
    }

    // Set cluster ID on each node!
    this.nodes.forEach(node => {
      node.clusterId = nodeClusterMap.get(node.id);
    });
  }

  getGraphData() {
    return {
      nodes: this.nodes,
      edges: this.edges,
      stats: this.getGraphStats()
    };
  }

  getGraphStats() {
    const typeCounts = {
      scam: this.nodes.filter(n => n.type === 'scam').length,
      victim: this.nodes.filter(n => n.type === 'victim').length,
      exchange: this.nodes.filter(n => n.type === 'exchange').length,
      normal: this.nodes.filter(n => n.type === 'normal').length,
    };
    const totalEdges = this.edges.length;
    return {
      totalNodes: this.nodes.length,
      totalEdges: totalEdges,
      typeCounts
    };
  }
}

module.exports = GraphAnalyzer;