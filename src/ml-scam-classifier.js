const tf = require('@tensorflow/tfjs');

// Define scam categories
const SCAM_CATEGORIES = [
  'Legitimate',           // 0
  'Phishing Wallet',      // 1
  'Ponzi Scheme',         // 2
  'Rug Pull',             // 3
  'Fake Airdrop',         // 4
  'Honeypot Token',       // 5
  'Pump-and-Dump',        // 6
  'Fake Exchange'         // 7
];

// Feature names for transparency
const FEATURE_NAMES = [
  'Transaction Volume',
  'Wallet Age',
  'Transaction Frequency',
  'Unique Recipients',
  'Large Transfers',
  'Sudden Activity Spike',
  'Short Lifespan',
  'Airdrop Requests',
  'Token Sell Restrictions',
  'Exchange Domain Age'
];

class MLScamClassifier {
  constructor() {
    this.model = null;
    this.isTrained = false;
    this.featureMeans = null;
    this.featureStds = null;
    this.numClasses = SCAM_CATEGORIES.length;
    this.numFeatures = FEATURE_NAMES.length;
  }

  // Generate synthetic training data for all categories
  generateSyntheticData(numSamplesPerCategory = 500) {
    const features = [];
    const labels = [];

    SCAM_CATEGORIES.forEach((category, labelIndex) => {
      for (let i = 0; i < numSamplesPerCategory; i++) {
        const sample = this.generateSampleForCategory(labelIndex);
        features.push(sample);
        labels.push(labelIndex);
      }
    });

    // Shuffle data
    const indices = Array.from({ length: features.length }, (_, i) => i);
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }

    const shuffledFeatures = indices.map(i => features[i]);
    const shuffledLabels = indices.map(i => labels[i]);

    return { features: shuffledFeatures, labels: shuffledLabels };
  }

  // Generate a sample for a specific category with category-specific feature patterns
  generateSampleForCategory(labelIndex) {
    const sample = [];

    switch (labelIndex) {
      case 0: // Legitimate
        sample.push(Math.random() * 100);                  // Transaction Volume
        sample.push(Math.random() * 365 + 30);            // Wallet Age
        sample.push(Math.random() * 50 + 5);              // Transaction Frequency
        sample.push(Math.random() * 20 + 3);              // Unique Recipients
        sample.push(Math.random() * 5);                   // Large Transfers
        sample.push(Math.random() * 0.3);                 // Sudden Activity Spike
        sample.push(Math.random() * 0.2);                 // Short Lifespan
        sample.push(Math.random() * 2);                   // Airdrop Requests
        sample.push(Math.random() * 0.1);                 // Token Sell Restrictions
        sample.push(Math.random() * 0.1);                 // Exchange Domain Age
        break;

      case 1: // Phishing Wallet
        sample.push(Math.random() * 200 + 100);           // Transaction Volume
        sample.push(Math.random() * 7 + 1);               // Wallet Age
        sample.push(Math.random() * 30 + 10);             // Transaction Frequency
        sample.push(Math.random() * 100 + 50);            // Unique Recipients
        sample.push(Math.random() * 20 + 5);              // Large Transfers
        sample.push(Math.random() * 0.8 + 0.2);           // Sudden Activity Spike
        sample.push(Math.random() * 0.9 + 0.1);           // Short Lifespan
        sample.push(Math.random() * 5);                   // Airdrop Requests
        sample.push(Math.random() * 0.2);                 // Token Sell Restrictions
        sample.push(Math.random() * 0.1);                 // Exchange Domain Age
        break;

      case 2: // Ponzi Scheme
        sample.push(Math.random() * 500 + 200);           // Transaction Volume
        sample.push(Math.random() * 90 + 10);             // Wallet Age
        sample.push(Math.random() * 200 + 100);           // Transaction Frequency
        sample.push(Math.random() * 200 + 100);           // Unique Recipients
        sample.push(Math.random() * 30 + 10);             // Large Transfers
        sample.push(Math.random() * 0.9 + 0.1);           // Sudden Activity Spike
        sample.push(Math.random() * 0.6 + 0.3);           // Short Lifespan
        sample.push(Math.random() * 3);                   // Airdrop Requests
        sample.push(Math.random() * 0.3);                 // Token Sell Restrictions
        sample.push(Math.random() * 0.1);                 // Exchange Domain Age
        break;

      case 3: // Rug Pull
        sample.push(Math.random() * 1000 + 500);          // Transaction Volume
        sample.push(Math.random() * 60 + 5);              // Wallet Age
        sample.push(Math.random() * 500 + 300);           // Transaction Frequency
        sample.push(Math.random() * 50 + 20);             // Unique Recipients
        sample.push(Math.random() * 100 + 20);            // Large Transfers
        sample.push(Math.random() * 0.95 + 0.05);         // Sudden Activity Spike
        sample.push(Math.random() * 0.8 + 0.2);           // Short Lifespan
        sample.push(Math.random() * 10 + 5);              // Airdrop Requests
        sample.push(Math.random() * 0.9 + 0.1);           // Token Sell Restrictions
        sample.push(Math.random() * 0.1);                 // Exchange Domain Age
        break;

      case 4: // Fake Airdrop
        sample.push(Math.random() * 100 + 50);            // Transaction Volume
        sample.push(Math.random() * 14 + 1);              // Wallet Age
        sample.push(Math.random() * 500 + 200);           // Transaction Frequency
        sample.push(Math.random() * 500 + 300);           // Unique Recipients
        sample.push(Math.random() * 3);                   // Large Transfers
        sample.push(Math.random() * 0.7 + 0.3);           // Sudden Activity Spike
        sample.push(Math.random() * 0.95 + 0.05);         // Short Lifespan
        sample.push(Math.random() * 100 + 50);            // Airdrop Requests
        sample.push(Math.random() * 0.2);                 // Token Sell Restrictions
        sample.push(Math.random() * 0.1);                 // Exchange Domain Age
        break;

      case 5: // Honeypot Token
        sample.push(Math.random() * 300 + 100);           // Transaction Volume
        sample.push(Math.random() * 30 + 5);              // Wallet Age
        sample.push(Math.random() * 100 + 50);            // Transaction Frequency
        sample.push(Math.random() * 30 + 10);             // Unique Recipients
        sample.push(Math.random() * 15 + 5);              // Large Transfers
        sample.push(Math.random() * 0.6 + 0.4);           // Sudden Activity Spike
        sample.push(Math.random() * 0.5 + 0.5);           // Short Lifespan
        sample.push(Math.random() * 20 + 10);             // Airdrop Requests
        sample.push(Math.random() * 0.95 + 0.05);         // Token Sell Restrictions
        sample.push(Math.random() * 0.1);                 // Exchange Domain Age
        break;

      case 6: // Pump-and-Dump
        sample.push(Math.random() * 2000 + 1000);         // Transaction Volume
        sample.push(Math.random() * 180 + 30);            // Wallet Age
        sample.push(Math.random() * 1000 + 500);          // Transaction Frequency
        sample.push(Math.random() * 100 + 50);            // Unique Recipients
        sample.push(Math.random() * 200 + 50);            // Large Transfers
        sample.push(Math.random() * 0.98 + 0.02);         // Sudden Activity Spike
        sample.push(Math.random() * 0.4 + 0.3);           // Short Lifespan
        sample.push(Math.random() * 10);                  // Airdrop Requests
        sample.push(Math.random() * 0.4);                 // Token Sell Restrictions
        sample.push(Math.random() * 0.1);                 // Exchange Domain Age
        break;

      case 7: // Fake Exchange
        sample.push(Math.random() * 5000 + 2000);         // Transaction Volume
        sample.push(Math.random() * 30 + 5);              // Wallet Age
        sample.push(Math.random() * 2000 + 1000);         // Transaction Frequency
        sample.push(Math.random() * 1000 + 500);          // Unique Recipients
        sample.push(Math.random() * 500 + 100);           // Large Transfers
        sample.push(Math.random() * 0.9 + 0.1);           // Sudden Activity Spike
        sample.push(Math.random() * 0.7 + 0.3);           // Short Lifespan
        sample.push(Math.random() * 30);                  // Airdrop Requests
        sample.push(Math.random() * 0.3);                 // Token Sell Restrictions
        sample.push(Math.random() * 0.95 + 0.05);         // Exchange Domain Age
        break;
    }

    return sample;
  }

  // Normalize features using mean and standard deviation
  normalize(features) {
    if (!this.featureMeans || !this.featureStds) {
      this.featureMeans = [];
      this.featureStds = [];
      
      for (let i = 0; i < this.numFeatures; i++) {
        const column = features.map(row => row[i]);
        const mean = column.reduce((a, b) => a + b, 0) / column.length;
        const variance = column.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / column.length;
        const std = Math.sqrt(variance) || 1;
        this.featureMeans.push(mean);
        this.featureStds.push(std);
      }
    }

    return features.map(row => 
      row.map((val, i) => (val - this.featureMeans[i]) / this.featureStds[i])
    );
  }

  // Build multi-class classification model
  buildModel() {
    this.model = tf.sequential({
      layers: [
        tf.layers.dense({ 
          inputShape: [this.numFeatures], 
          units: 64, 
          activation: 'relu' 
        }),
        tf.layers.dropout({ rate: 0.3 }),
        tf.layers.dense({ units: 32, activation: 'relu' }),
        tf.layers.dropout({ rate: 0.2 }),
        tf.layers.dense({ units: this.numClasses, activation: 'softmax' })
      ]
    });

    this.model.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'sparseCategoricalCrossentropy',
      metrics: ['accuracy']
    });

    return this.model;
  }

  // Train the model
  async trainModel() {
    console.log('Generating multi-category scam classification training data...');
    const { features, labels } = this.generateSyntheticData(700);
    const normalizedFeatures = this.normalize(features);

    console.log('Building and training multi-class model...');
    this.buildModel();

    const xs = tf.tensor2d(normalizedFeatures);
    const ys = tf.tensor1d(labels, 'float32'); // Use float32 to avoid type issues

    const history = await this.model.fit(xs, ys, {
      epochs: 30,
      batchSize: 64,
      validationSplit: 0.2,
      shuffle: true,
      verbose: 0
    });

    console.log(`Multi-category model training complete!`);
    const accKey = Object.keys(history.history).find(key => key.includes('acc'));
    if (accKey) {
      console.log(`Final accuracy: ${(history.history[accKey][history.history[accKey].length - 1] * 100).toFixed(2)}%`);
    }

    this.isTrained = true;
    xs.dispose();
    ys.dispose();

    return history;
  }

  // Predict scam category for a single sample
  async predict(features) {
    if (!this.isTrained) {
      await this.trainModel();
    }

    // Normalize single sample
    const normalizedSample = [features.map((val, i) => 
      (val - this.featureMeans[i]) / this.featureStds[i]
    )];

    const inputTensor = tf.tensor2d(normalizedSample);
    const prediction = this.model.predict(inputTensor);
    const probabilities = await prediction.data();

    inputTensor.dispose();
    prediction.dispose();

    // Get top prediction
    const topIndex = probabilities.indexOf(Math.max(...probabilities));
    const confidenceScore = (probabilities[topIndex] * 100).toFixed(2);

    // Get all category probabilities
    const allProbabilities = SCAM_CATEGORIES.map((category, i) => ({
      category,
      probability: (probabilities[i] * 100).toFixed(2)
    }));

    return {
      prediction: SCAM_CATEGORIES[topIndex],
      confidence: confidenceScore,
      isScam: topIndex !== 0,
      allProbabilities,
      features,
      featureNames: FEATURE_NAMES
    };
  }

  // Generate a random prediction test
  async predictRandom() {
    const randomCategory = Math.floor(Math.random() * this.numClasses);
    const features = this.generateSampleForCategory(randomCategory);
    return this.predict(features);
  }
}

module.exports = { MLScamClassifier, SCAM_CATEGORIES, FEATURE_NAMES };
