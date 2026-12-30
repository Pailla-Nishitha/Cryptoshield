const axios = require('axios');

class BitcoinCollector {
  constructor(callback) {
    this.callback = callback;
    this.lastHash = null;
    this.pollingInterval = null;
    this.pollingDelay = 10000;
  }

  async getLatestBlock() {
    try {
      const response = await axios.get('https://blockchain.info/latestblock');
      return response.data;
    } catch (error) {
      console.error('Error fetching latest Bitcoin block:', error.message);
      return null;
    }
  }

  async getBlockTransactions(hash) {
    try {
      const response = await axios.get(`https://blockchain.info/rawblock/${hash}`);
      return response.data.tx || [];
    } catch (error) {
      console.error('Error fetching Bitcoin block transactions:', error.message);
      return [];
    }
  }

  processTransaction(tx, block) {
    const totalOutput = tx.out.reduce((sum, output) => sum + (output.value || 0), 0);
    const amount = totalOutput / 100000000;

    return {
      network: 'Bitcoin',
      hash: tx.hash,
      from: tx.inputs[0]?.prev_out?.addr || 'Unknown',
      to: tx.out[0]?.addr || 'Unknown',
      amount: amount.toFixed(8),
      timestamp: new Date(block.time * 1000).toISOString(),
      status: 'confirmed',
      blockHeight: block.height
    };
  }

  async poll() {
    const latestBlock = await this.getLatestBlock();
    if (!latestBlock || latestBlock.hash === this.lastHash) return;

    this.lastHash = latestBlock.hash;
    const transactions = await this.getBlockTransactions(latestBlock.hash);

    for (let i = 0; i < Math.min(5, transactions.length); i++) {
      const tx = this.processTransaction(transactions[i], latestBlock);
      this.callback(tx);
    }
  }

  start() {
    console.log('Bitcoin collector started');
    this.poll();
    this.pollingInterval = setInterval(() => this.poll(), this.pollingDelay);
  }

  stop() {
    if (this.pollingInterval) {
      clearInterval(this.pollingInterval);
    }
  }
}

module.exports = BitcoinCollector;
