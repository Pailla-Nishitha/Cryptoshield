const axios = require('axios');

class EthereumCollector {
  constructor(callback) {
    this.callback = callback;
    this.lastBlock = null;
    this.pollingInterval = null;
    this.pollingDelay = 10000;
    this.apiKey = 'demo';
  }

  async getLatestBlockNumber() {
    try {
      const response = await axios.get('https://api.etherscan.io/api', {
        params: {
          module: 'proxy',
          action: 'eth_blockNumber',
          apikey: this.apiKey
        }
      });
      return parseInt(response.data.result, 16);
    } catch (error) {
      console.error('Error fetching latest Ethereum block number:', error.message);
      return null;
    }
  }

  async getBlockByNumber(blockNumber) {
    try {
      const hexBlockNumber = '0x' + blockNumber.toString(16);
      const response = await axios.get('https://api.etherscan.io/api', {
        params: {
          module: 'proxy',
          action: 'eth_getBlockByNumber',
          tag: hexBlockNumber,
          boolean: true,
          apikey: this.apiKey
        }
      });
      return response.data.result;
    } catch (error) {
      console.error('Error fetching Ethereum block:', error.message);
      return null;
    }
  }

  processTransaction(tx, block) {
    const amount = parseInt(tx.value, 16) / 1e18;

    return {
      network: 'Ethereum',
      hash: tx.hash,
      from: tx.from,
      to: tx.to || 'Contract Creation',
      amount: amount.toFixed(8),
      timestamp: new Date(parseInt(block.timestamp, 16) * 1000).toISOString(),
      status: 'confirmed',
      blockHeight: parseInt(block.number, 16)
    };
  }

  async poll() {
    const latestBlockNumber = await this.getLatestBlockNumber();
    if (!latestBlockNumber || latestBlockNumber === this.lastBlock) return;

    this.lastBlock = latestBlockNumber;
    const block = await this.getBlockByNumber(latestBlockNumber);

    if (block && block.transactions) {
      for (let i = 0; i < Math.min(5, block.transactions.length); i++) {
        const tx = this.processTransaction(block.transactions[i], block);
        this.callback(tx);
      }
    }
  }

  start() {
    console.log('Ethereum collector started');
    this.poll();
    this.pollingInterval = setInterval(() => this.poll(), this.pollingDelay);
  }

  stop() {
    if (this.pollingInterval) {
      clearInterval(this.pollingInterval);
    }
  }
}

module.exports = EthereumCollector;
