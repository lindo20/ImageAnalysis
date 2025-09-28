import * as tf from '@tensorflow/tfjs';

// Dental radiography categories
export const DENTAL_CATEGORIES = [
  'Normal',
  'Caries (Cavity)',
  'Periapical Lesion',
  'Periodontitis',
  'Impacted Tooth'
];

// This would normally be loaded from the Kaggle dataset
// For demo purposes, we'll create a simple model
export async function createDentalModel(): Promise<tf.LayersModel> {
  // Create a simple CNN model for dental radiography classification
  const model = tf.sequential();
  
  // Input layer
  model.add(tf.layers.conv2d({
    inputShape: [224, 224, 3],
    filters: 16,
    kernelSize: 3,
    activation: 'relu'
  }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  
  // Hidden layers
  model.add(tf.layers.conv2d({
    filters: 32,
    kernelSize: 3,
    activation: 'relu'
  }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  
  model.add(tf.layers.conv2d({
    filters: 64,
    kernelSize: 3,
    activation: 'relu'
  }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  
  // Flatten and dense layers
  model.add(tf.layers.flatten());
  model.add(tf.layers.dense({ units: 128, activation: 'relu' }));
  model.add(tf.layers.dropout({ rate: 0.5 }));
  model.add(tf.layers.dense({ units: DENTAL_CATEGORIES.length, activation: 'softmax' }));
  
  // Compile the model
  model.compile({
    optimizer: 'adam',
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy']
  });
  
  console.log('Dental radiography model created');
  return model;
}

// Function to preprocess image for the model
export async function preprocessImage(imageElement: HTMLImageElement): Promise<tf.Tensor> {
  return tf.tidy(() => {
    // Convert image to tensor
    const imageTensor = tf.browser.fromPixels(imageElement);
    
    // Resize to expected size
    const resized = tf.image.resizeBilinear(imageTensor, [224, 224]);
    
    // Normalize pixel values
    const normalized = resized.toFloat().div(tf.scalar(255));
    
    // Add batch dimension
    return normalized.expandDims(0);
  });
}

// Function to classify dental radiography
export async function classifyDentalImage(
  model: tf.LayersModel, 
  imageElement: HTMLImageElement
): Promise<Array<{ className: string; probability: number }>> {
  // Preprocess the image
  const imageTensor = await preprocessImage(imageElement);
  
  // Run prediction
  const predictions = await model.predict(imageTensor) as tf.Tensor;
  const probabilities = await predictions.data();
  
  // Clean up tensors
  tf.dispose([imageTensor, predictions]);
  
  // Format results
  const results = Array.from(probabilities)
    .map((probability, index) => ({
      className: DENTAL_CATEGORIES[index],
      probability
    }))
    .sort((a, b) => b.probability - a.probability);
  
  return results;
}