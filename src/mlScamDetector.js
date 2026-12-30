const tf = require('@tensorflow/tfjs');

class MLScamDetector {
  constructor() {
    this.model = null;
    this.isTrained = false;
  }

  generateSyntheticData(numSamples = 1000) {
    const features = [];
    const labels = [];

    for (let i = 0; i < numSamples; i++) {
      const isScam = Math.random() < 0.3; // 30% scams
      
      let amount, frequency, walletAge, txCount, connections;

      if (isScam) {
        // Scam wallet characteristics
        amount = Math.random() * 500 + 100; // Large amounts
        frequency = Math.random() * 200 + 50; // High frequency
        walletAge = Math.random() * 60 + 1; // New wallet (0-60 days)
        txCount = Math.random() * 300 + 100; // High transaction count
        connections = Math.random() * 50 + 10; // Many connections
      } else {
        // Legitimate wallet characteristics
        amount = Math.random() * 100 + 1; // Normal amounts
        frequency = Math.random() * 50 + 1; // Normal frequency
        walletAge = Math.random() * 730 + 30; // Older wallet (30 days+)
        txCount = Math.random() * 100 + 5; // Normal transaction count
        connections = Math.random() * 20 + 2; // Normal connections
      }

      features.push([
        this.normalize(amount, 0, 600),
        this.normalize(frequency, 0, 250),
        this.normalize(walletAge, 0, 760),
        this.normalize(txCount, 0, 400),
        this.normalize(connections, 0, 60)
      ]);
      
      labels.push(isScam ? 1 : 0);
    }

    return { features, labels };
  }

  normalize(value, min, max) {
    return (value - min) / (max - min);
  }

  denormalize(value, min, max) {
    return value * (max - min) + min;
  }

  async trainModel() {
    console.log('Generating training data...');
    const { features, labels } = this.generateSyntheticData(2000);
    
    const splitIndex = Math.floor(features.length * 0.8);
    const trainFeatures = features.slice(0, splitIndex);
    const trainLabels = labels.slice(0, splitIndex);
    const testFeatures = features.slice(splitIndex);
    const testLabels = labels.slice(splitIndex);

    const xs = tf.tensor2d(trainFeatures);
    const ys = tf.tensor2d(trainLabels, [trainLabels.length, 1]);
    const testXs = tf.tensor2d(testFeatures);
    const testYs = tf.tensor2d(testLabels, [testLabels.length, 1]);

    console.log('Building and training model...');
    this.model = tf.sequential({
      layers: [
        tf.layers.dense({ inputShape: [5], units: 32, activation: 'relu' }),
        tf.layers.dropout({ rate: 0.2 }),
        tf.layers.dense({ units: 16, activation: 'relu' }),
        tf.layers.dropout({ rate: 0.2 }),
        tf.layers.dense({ units: 1, activation: 'sigmoid' })
      ]
    });

    this.model.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'binaryCrossentropy',
      metrics: ['accuracy']
    });

    const history = await this.model.fit(xs, ys, {
      epochs: 50,
      batchSize: 32,
      validationData: [testXs, testYs],
      shuffle: true,
      verbose: 0
    });

    console.log('Model training complete!');
    console.log(`Final accuracy: ${(history.history.acc[history.history.acc.length - 1] * 100).toFixed(2)}%`);
    
    this.isTrained = true;

    xs.dispose();
    ys.dispose();
    testXs.dispose();
    testYs.dispose();

    return history;
  }

  async predict(features) {
    if (!this.isTrained) {
      await this.trainModel();
    }

    const normalizedFeatures = [
      this.normalize(features.amount, 0, 600),
      this.normalize(features.frequency, 0, 250),
      this.normalize(features.walletAge, 0, 760),
      this.normalize(features.txCount, 0, 400),
      this.normalize(features.connections, 0, 60)
    ];

    const inputTensor = tf.tensor2d([normalizedFeatures]);
    const prediction = this.model.predict(inputTensor);
    const probability = await prediction.data();
    
    inputTensor.dispose();
    prediction.dispose();

    const fraudProbability = probability[0];
    
    let classification;
    if (fraudProbability >= 0.8) {
      classification = 'SCAM';
    } else if (fraudProbability >= 0.5) {
      classification = 'HIGH RISK';
    } else if (fraudProbability >= 0.2) {
      classification = 'MEDIUM RISK';
    } else {
      classification = 'LEGITIMATE';
    }

    return {
      fraudProbability: (fraudProbability * 100).toFixed(2),
      classification,
      features: {
        amount: features.amount,
        frequency: features.frequency,
        walletAge: features.walletAge,
        txCount: features.txCount,
        connections: features.connections
      }
    };
  }

  async predictWallet(address, network) {
    const mockFeatures = {
      amount: Math.random() * 600,
      frequency: Math.random() * 250,
      walletAge: Math.random() * 760,
      txCount: Math.random() * 400,
      connections: Math.random() * 60
    };

    return this.predict(mockFeatures);
  }
}

module.exports = MLScamDetector;
