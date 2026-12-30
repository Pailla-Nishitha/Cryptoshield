const tf = require('@tensorflow/tfjs');

class AnomalyDetector {
  constructor() {
    this.model = null;
    this.threshold = 0.5; // Reconstruction error threshold for anomaly
    this.isTrained = false;
    this.featureMeans = null;
    this.featureStds = null;
  }

  // Generate synthetic transaction data for training
  generateSyntheticData(numSamples = 5000) {
    const data = [];
    for (let i = 0; i < numSamples; i++) {
      // Normal transaction features
      let amount = Math.random() * 100; // Normal: small amounts
      let frequency = Math.random() * 50; // Normal: moderate frequency
      let walletAge = Math.random() * 730 + 30; // Normal: established wallet
      let txCount = Math.random() * 200 + 10; // Normal: reasonable tx count
      let connections = Math.random() * 50 + 5; // Normal: moderate connections

      // Add 10% anomalies
      if (i > numSamples * 0.9) {
        // Anomaly patterns: large amount, high frequency, new wallet, etc.
        amount = Math.random() * 1000 + 500;
        frequency = Math.random() * 500 + 200;
        walletAge = Math.random() * 7 + 1;
        txCount = Math.random() * 1000 + 500;
        connections = Math.random() * 500 + 200;
      }

      data.push([amount, frequency, walletAge, txCount, connections]);
    }
    return data;
  }

  // Normalize features using mean and standard deviation
  normalize(data) {
    if (!this.featureMeans || !this.featureStds) {
      this.featureMeans = [];
      this.featureStds = [];
      
      // Calculate mean and std for each feature
      for (let i = 0; i < data[0].length; i++) {
        const featureValues = data.map(row => row[i]);
        const mean = featureValues.reduce((a, b) => a + b, 0) / featureValues.length;
        const std = Math.sqrt(
          featureValues.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / featureValues.length
        );
        this.featureMeans.push(mean);
        this.featureStds.push(std || 1); // Avoid division by zero
      }
    }

    return data.map(row => 
      row.map((val, i) => (val - this.featureMeans[i]) / this.featureStds[i])
    );
  }

  // Build autoencoder model
  buildModel(inputDim = 5) {
    this.model = tf.sequential({
      layers: [
        // Encoder
        tf.layers.dense({ inputShape: [inputDim], units: 16, activation: 'relu' }),
        tf.layers.dense({ units: 8, activation: 'relu' }),
        tf.layers.dense({ units: 4, activation: 'relu' }), // Latent space
        
        // Decoder
        tf.layers.dense({ units: 8, activation: 'relu' }),
        tf.layers.dense({ units: 16, activation: 'relu' }),
        tf.layers.dense({ units: inputDim, activation: 'linear' }) // Reconstruct input
      ]
    });

    this.model.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'meanSquaredError' // MSE for reconstruction error
    });

    return this.model;
  }

  // Train autoencoder
  async trainModel() {
    console.log('Generating anomaly detection training data...');
    const rawData = this.generateSyntheticData();
    const normalizedData = this.normalize(rawData);
    
    console.log('Building and training autoencoder...');
    this.buildModel();
    
    const xs = tf.tensor2d(normalizedData);
    await this.model.fit(xs, xs, {
      epochs: 50,
      batchSize: 32,
      shuffle: true,
      verbose: 0
    });

    // Calculate threshold: mean + 2*std of reconstruction errors on normal data
    const reconstructions = this.model.predict(xs);
    const mse = tf.losses.meanSquaredError(xs, reconstructions);
    const errors = await mse.data();
    const meanError = errors.reduce((a, b) => a + b, 0) / errors.length;
    const stdError = Math.sqrt(
      errors.reduce((sum, err) => sum + Math.pow(err - meanError, 2), 0) / errors.length
    );
    
    this.threshold = meanError + 2 * stdError;
    console.log(`Anomaly detection threshold set to: ${this.threshold.toFixed(4)}`);
    
    this.isTrained = true;
    xs.dispose();
    reconstructions.dispose();
  }

  // Predict if a transaction is anomalous
  async predict(features) {
    if (!this.isTrained) {
      await this.trainModel();
    }

    // Normalize the input features
    const normalizedFeatures = this.normalize([features])[0];
    const inputTensor = tf.tensor2d([normalizedFeatures]);
    
    // Reconstruct and calculate error
    const reconstruction = this.model.predict(inputTensor);
    const mse = tf.losses.meanSquaredError(inputTensor, reconstruction);
    const error = (await mse.data())[0];
    
    inputTensor.dispose();
    reconstruction.dispose();
    
    // Determine anomaly status
    const isAnomaly = error > this.threshold;
    let severity;
    if (!isAnomaly) {
      severity = 'Normal';
    } else if (error > this.threshold * 3) {
      severity = 'Critical';
    } else if (error > this.threshold * 2) {
      severity = 'High';
    } else {
      severity = 'Medium';
    }
    
    return {
      isAnomaly,
      severity,
      reconstructionError: error.toFixed(4),
      threshold: this.threshold.toFixed(4),
      features
    };
  }
}

module.exports = AnomalyDetector;
