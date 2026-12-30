// Unified transaction format for all blockchains
class NormalizedTransaction {
  constructor(data) {
    this.id = data.id;
    this.blockchain = data.blockchain;
    this.hash = data.hash;
    this.blockNumber = data.blockNumber;
    this.timestamp = data.timestamp;
    this.from = data.from;
    this.to = data.to;
    this.value = data.value;
    this.currency = data.currency;
    this.fee = data.fee;
    this.status = data.status;
    this.metadata = data.metadata || {};
  }
}

class BlockchainAdapter {
  constructor(name) {
    this.name = name;
  }

  async getLatestBlockNumber() { throw new Error('Not implemented'); }
  async getBlockByNumber(blockNumber) { throw new Error('Not implemented'); }
  async getTransactionByHash(hash) { throw new Error('Not implemented'); }
  async getAddressTransactions(address) { throw new Error('Not implemented'); }
  normalizeTransaction(rawTx) { throw new Error('Not implemented'); }
}

class EthereumAdapter extends BlockchainAdapter {
  constructor(config = {}) {
    super('Ethereum');
    this.apiKey = config.apiKey || 'demo';
    this.baseUrl = 'https://api.etherscan.io/api';
  }

  async getLatestBlockNumber() {
    try {
      const { default: axios } = await import('axios');
      const res = await axios.get(this.baseUrl, {
        params: {
          module: 'proxy',
          action: 'eth_blockNumber',
          apikey: this.apiKey
        }
      });
      return parseInt(res.data.result, 16);
    } catch (error) {
      console.error('Ethereum getLatestBlockNumber error:', error);
      return 0;
    }
  }

  async getBlockByNumber(blockNumber) {
    try {
      const { default: axios } = await import('axios');
      const res = await axios.get(this.baseUrl, {
        params: {
          module: 'proxy',
          action: 'eth_getBlockByNumber',
          tag: '0x' + blockNumber.toString(16),
          boolean: true,
          apikey: this.apiKey
        }
      });
      return res.data.result;
    } catch (error) {
      console.error('Ethereum getBlockByNumber error:', error);
      return null;
    }
  }

  normalizeTransaction(rawTx, block) {
    return new NormalizedTransaction({
      id: `${this.name}-${rawTx.hash}`,
      blockchain: this.name,
      hash: rawTx.hash,
      blockNumber: rawTx.blockNumber ? parseInt(rawTx.blockNumber, 16) : (block ? parseInt(block.number, 16) : null),
      timestamp: block ? new Date(parseInt(block.timestamp, 16) * 1000).toISOString() : new Date().toISOString(),
      from: rawTx.from,
      to: rawTx.to || 'Contract Creation',
      value: parseInt(rawTx.value, 16) / 10**18,
      currency: 'ETH',
      fee: rawTx.gasPrice && rawTx.gasUsed ? (parseInt(rawTx.gasPrice,16) * parseInt(rawTx.gasUsed,16)) / 10**18 : 0,
      status: rawTx.status ? (parseInt(rawTx.status,16) === 1 ? 'confirmed' : 'failed') : 'pending',
      metadata: {
        nonce: rawTx.nonce ? parseInt(rawTx.nonce,16) : null,
        gasLimit: rawTx.gas ? parseInt(rawTx.gas,16) : null,
        gasPrice: rawTx.gasPrice ? parseInt(rawTx.gasPrice,16) : null,
        input: rawTx.input
      }
    });
  }
}

class BitcoinAdapter extends BlockchainAdapter {
  constructor(config = {}) {
    super('Bitcoin');
    this.baseUrl = 'https://blockchain.info';
  }

  async getLatestBlockNumber() {
    try {
      const { default: axios } = await import('axios');
      const res = await axios.get(`${this.baseUrl}/q/getblockcount`);
      return parseInt(res.data);
    } catch (error) {
      console.error('Bitcoin getLatestBlockNumber error:', error);
      return 0;
    }
  }

  async getBlockByNumber(blockNumber) {
    try {
      const { default: axios } = await import('axios');
      const hashRes = await axios.get(`${this.baseUrl}/block-height/${blockNumber}?format=json`);
      const hash = hashRes.data.blocks[0].hash;
      const blockRes = await axios.get(`${this.baseUrl}/rawblock/${hash}?format=json`);
      return blockRes.data;
    } catch (error) {
      console.error('Bitcoin getBlockByNumber error:', error);
      return null;
    }
  }

  normalizeTransaction(rawTx, block) {
    return new NormalizedTransaction({
      id: `${this.name}-${rawTx.hash}`,
      blockchain: this.name,
      hash: rawTx.hash,
      blockNumber: block ? block.height : null,
      timestamp: block ? new Date(block.time * 1000).toISOString() : new Date().toISOString(),
      from: rawTx.inputs?.[0]?.prev_out?.addr || 'Unknown',
      to: rawTx.out?.[0]?.addr || 'Unknown',
      value: rawTx.out?.[0]?.value ? rawTx.out[0].value / 10**8 : 0,
      currency: 'BTC',
      fee: 0,
      status: 'confirmed',
      metadata: {
        inputs: rawTx.inputs,
        outputs: rawTx.out
      }
    });
  }
}

class BinanceSmartChainAdapter extends BlockchainAdapter {
  constructor(config = {}) {
    super('BinanceSmartChain');
    this.apiKey = config.apiKey || 'demo';
    this.baseUrl = 'https://api.bscscan.com/api';
  }

  async getLatestBlockNumber() {
    try {
      const { default: axios } = await import('axios');
      const res = await axios.get(this.baseUrl, {
        params: {
          module: 'proxy',
          action: 'eth_blockNumber',
          apikey: this.apiKey
        }
      });
      return parseInt(res.data.result, 16);
    } catch (error) {
      console.error('BSC getLatestBlockNumber error:', error);
      return 0;
    }
  }

  normalizeTransaction(rawTx, block) {
    return new NormalizedTransaction({
      id: `${this.name}-${rawTx.hash}`,
      blockchain: this.name,
      hash: rawTx.hash,
      blockNumber: rawTx.blockNumber ? parseInt(rawTx.blockNumber, 16) : (block ? parseInt(block.number,16) : null),
      timestamp: block ? new Date(parseInt(block.timestamp,16) * 1000).toISOString() : new Date().toISOString(),
      from: rawTx.from,
      to: rawTx.to || 'Contract Creation',
      value: parseInt(rawTx.value,16) / 10**18,
      currency: 'BNB',
      fee: rawTx.gasPrice && rawTx.gasUsed ? (parseInt(rawTx.gasPrice,16) * parseInt(rawTx.gasUsed,16)) /10**18 :0,
      status: rawTx.status ? (parseInt(rawTx.status,16) ===1 ? 'confirmed' : 'failed') : 'pending',
      metadata: {}
    });
  }
}

class PolygonAdapter extends BlockchainAdapter {
  constructor(config = {}) {
    super('Polygon');
    this.apiKey = config.apiKey || 'demo';
    this.baseUrl = 'https://api.polygonscan.com/api';
  }

  async getLatestBlockNumber() {
    try {
      const { default: axios } = await import('axios');
      const res = await axios.get(this.baseUrl, {
        params: {
          module: 'proxy',
          action: 'eth_blockNumber',
          apikey: this.apiKey
        }
      });
      return parseInt(res.data.result,16);
    } catch (error) {
      console.error('Polygon getLatestBlockNumber error:', error);
      return 0;
    }
  }

  normalizeTransaction(rawTx, block) {
    return new NormalizedTransaction({
      id: `${this.name}-${rawTx.hash}`,
      blockchain: this.name,
      hash: rawTx.hash,
      blockNumber: rawTx.blockNumber ? parseInt(rawTx.blockNumber,16) : (block ? parseInt(block.number,16) : null),
      timestamp: block ? new Date(parseInt(block.timestamp,16) * 1000).toISOString() : new Date().toISOString(),
      from: rawTx.from,
      to: rawTx.to || 'Contract Creation',
      value: parseInt(rawTx.value,16)/10**18,
      currency: 'MATIC',
      fee: rawTx.gasPrice && rawTx.gasUsed ? (parseInt(rawTx.gasPrice,16) * parseInt(rawTx.gasUsed,16))/10**18 : 0,
      status: rawTx.status ? (parseInt(rawTx.status,16)===1 ? 'confirmed' : 'failed') : 'pending',
      metadata: {}
    });
  }
}

class SolanaAdapter extends BlockchainAdapter {
  constructor(config = {}) {
    super('Solana');
    this.baseUrl = 'https://api.mainnet-beta.solana.com';
  }

  async getLatestBlockNumber() {
    try {
      const { default: axios } = await import('axios');
      const res = await axios.post(this.baseUrl, {
        jsonrpc: '2.0', id:1, method:'getSlot'
      });
      return res.data.result;
    } catch (error) {
      console.error('Solana getLatestBlockNumber error:', error);
      return 0;
    }
  }

  normalizeTransaction(rawTx) {
    return new NormalizedTransaction({
      id: `${this.name}-${rawTx.signature}`,
      blockchain: this.name,
      hash: rawTx.signature,
      blockNumber: null,
      timestamp: new Date().toISOString(),
      from: rawTx.transaction?.message?.accountKeys?.[0] || 'Unknown',
      to: rawTx.transaction?.message?.accountKeys?.[1] || 'Unknown',
      value: 0,
      currency: 'SOL',
      fee: 0,
      status: 'confirmed',
      metadata: {
        accountKeys: rawTx.transaction?.message?.accountKeys
      }
    });
  }
}

class BlockchainAbstractionLayer {
  constructor() {
    this.adapters = {
      Ethereum: new EthereumAdapter(),
      Bitcoin: new BitcoinAdapter(),
      BinanceSmartChain: new BinanceSmartChainAdapter(),
      Polygon: new PolygonAdapter(),
      Solana: new SolanaAdapter()
    };
  }

  getAdapter(blockchain) {
    return this.adapters[blockchain];
  }

  listSupportedBlockchains() {
    return Object.keys(this.adapters);
  }

  async getLatestBlock(blockchain) {
    const adapter = this.getAdapter(blockchain);
    if (!adapter) throw new Error(`Blockchain ${blockchain} not supported`);
    
    try {
      const blockNumber = await adapter.getLatestBlockNumber();
      console.log(`${blockchain} latest block number:`, blockNumber);
      if (blockNumber > 0) {
        const blockData = await adapter.getBlockByNumber(blockNumber);
        return blockData;
      } else {
        console.log('Demo mode: using simulated data');
        // Return simulated block data for testing
        return this.getSimulatedBlockData(blockchain);
      }
    } catch (error) {
      console.error('Error fetching block, using demo data:', error);
      return this.getSimulatedBlockData(blockchain);
    }
  }

  getSimulatedBlockData(blockchain) {
    const now = new Date();
    const transactions = Array.from({ length: 5 }, (_, i) => {
      const from = `0x${Array.from({ length: 40 }, () => '0123456789abcdef'[Math.floor(Math.random() * 16)]).join('')}`;
      const to = `0x${Array.from({ length: 40 }, () => '0123456789abcdef'[Math.floor(Math.random() * 16)]).join('')}`;
      return {
        hash: `0x${Array.from({ length: 64 }, () => '0123456789abcdef'[Math.floor(Math.random() * 16)]).join('')}`,
        from,
        to,
        value: '0x' + (Math.floor(Math.random() * 10**18)).toString(16),
        blockNumber: '0x' + Math.floor(Math.random() * 10**7).toString(16),
        timestamp: Math.floor(now.getTime() / 1000 - Math.random() * 600).toString(16),
        status: '0x1',
        gasPrice: '0x' + Math.floor(Math.random() * 10**11).toString(16),
        gas: '0x5208',
        gasUsed: '0x' + Math.floor(Math.random() * 100000).toString(16),
        input: '0x'
      };
    });

    return {
      number: '0x' + Math.floor(Math.random() * 10**7).toString(16),
      timestamp: '0x' + Math.floor(now.getTime() / 1000).toString(16),
      transactions
    };
  }

  async getNormalizedTransactions(blockchain, blockData) {
    const adapter = this.getAdapter(blockchain);
    if (!adapter) throw new Error(`Blockchain ${blockchain} not supported`);

    if (!blockData || !blockData.transactions) {
      return [];
    }

    return blockData.transactions.map(rawTx => adapter.normalizeTransaction(rawTx, blockData));
  }
}

module.exports = {
  BlockchainAbstractionLayer,
  NormalizedTransaction,
  BlockchainAdapter,
  EthereumAdapter,
  BitcoinAdapter,
  BinanceSmartChainAdapter,
  PolygonAdapter,
  SolanaAdapter
};
