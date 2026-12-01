'use strict';

function decodeModelLayers(layers) {
  return layers.map((layer) => {
    if (!layer.weights) return layer;
    const bytes = Uint8Array.from(atob(layer.weights), (character) => character.charCodeAt(0));
    const data = new DataView(bytes.buffer);
    const weights = Float32Array.from({length: bytes.length / 4}, (_, i) => data.getFloat32(i * 4, true));
    return {...layer, weights};
  });
}

function convolve(values, size, layer) {
  // The CNN uses stride-one, zero-padded convolutions that preserve the image size.
  const [outChannels, inChannels, kernel] = layer.shape;
  const plane = size * size;
  const padding = Math.floor(kernel / 2);
  const output = new Float32Array(outChannels * plane);
  for (let channel = 0; channel < outChannels; channel += 1) {
    for (let y = 0; y < size; y += 1) {
      for (let x = 0; x < size; x += 1) {
        let sum = layer.bias[channel];
        for (let input = 0; input < inChannels; input += 1) {
          for (let ky = 0; ky < kernel; ky += 1) {
            const iy = y + ky - padding;
            if (iy < 0 || iy >= size) continue;
            for (let kx = 0; kx < kernel; kx += 1) {
              const ix = x + kx - padding;
              if (ix < 0 || ix >= size) continue;
              const weight = ((channel * inChannels + input) * kernel + ky) * kernel + kx;
              sum += values[input * plane + iy * size + ix] * layer.weights[weight];
            }
          }
        }
        output[channel * plane + y * size + x] = sum;
      }
    }
  }
  return output;
}

function maxPool(values, size) {
  const nextSize = size / 2;
  const output = new Float32Array(values.length / 4);
  const channelSize = size * size;
  let write = 0;
  for (let channel = 0; channel < values.length; channel += channelSize) {
    for (let y = 0; y < nextSize; y += 1) {
      for (let x = 0; x < nextSize; x += 1) {
        const i = channel + 2 * y * size + 2 * x;
        output[write++] = Math.max(values[i], values[i + 1], values[i + size], values[i + size + 1]);
      }
    }
  }
  return output;
}

function decodeClassical(model) {
  const readers = {f4: ['getFloat32', 4], f8: ['getFloat64', 8], i4: ['getInt32', 4]};
  const tensors = {};
  for (const [key, tensor] of Object.entries(model.tensors)) {
    const bytes = Uint8Array.from(atob(tensor.data), (character) => character.charCodeAt(0));
    const data = new DataView(bytes.buffer);
    const [read, width] = readers[tensor.type];
    tensors[key] = Array.from({length: bytes.length / width}, (_, i) => data[read](i * width, true));
  }
  return {kind: model.kind, neighbours: model.neighbours, ...tensors};
}

function scoreClassical(input, model) {
  if (model.kind === 'forest') {
    let sum = 0;
    for (const root of model.roots) {
      let node = root;
      while (model.left[node] >= 0) {
        node = input[model.feature[node]] <= model.threshold[node] ? model.left[node] : model.right[node];
      }
      sum += model.value[node];
    }
    const tumour = sum / model.roots.length;
    return Float32Array.of(1 - tumour, tumour);
  }
  // SVM and KNN first project the pixels onto the PCA components.
  const width = input.length;
  const count = model.components.length / width;
  const z = Array.from({length: count}, (_, c) => {
    let sum = 0;
    for (let i = 0; i < width; i += 1) sum += (input[i] - model.mean[i]) * model.components[c * width + i];
    return sum;
  });
  const distances = Array.from({length: model.points.length / count}, (_, p) =>
    z.reduce((sum, value, c) => sum + (value - model.points[p * count + c]) ** 2, 0));
  let tumour;
  if (model.kind === 'svm') {
    const score = distances.reduce((sum, d, p) => sum + Math.exp(-model.gamma[0] * d) * model.coefficients[p],
      model.intercept[0]);
    tumour = 1 / (1 + Math.exp(-score));
  } else {
    const nearest = distances.map((d, p) => [d, model.labels[p]]).sort((a, b) => a[0] - b[0]);
    tumour = nearest.slice(0, model.neighbours).reduce((sum, item) => sum + item[1], 0) / model.neighbours;
  }
  return Float32Array.of(1 - tumour, tumour);
}

function scoreSlice(input, size, layers) {
  if (layers.kind) return scoreClassical(input, layers);
  let values = input;
  let width = size;
  for (const layer of layers) {
    switch (layer.type) {
      case 'conv':
        values = convolve(values, width, layer);
        break;
      case 'pool':
        values = maxPool(values, width);
        width /= 2;
        break;
      case 'relu':
        values = values.map((value) => Math.max(0, value));
        break;
      case 'linear':
        values = Float32Array.from(layer.bias, (bias, output) => {
          let sum = bias;
          for (let i = 0; i < values.length; i += 1) sum += values[i] * layer.weights[output * values.length + i];
          return sum;
        });
        break;
      default:
        throw new Error('The browser model contains an unsupported layer.');
    }
  }
  const max = Math.max(...values);
  const exps = Array.from(values, (value) => Math.exp(value - max));
  const total = exps.reduce((sum, value) => sum + value, 0);
  return exps.map((value) => value / total);
}

async function prepareMRI(file, canvas, size) {
  if (!file) throw new Error('Choose an MRI slice image first.');
  const imageTypes = ['image/jpeg', 'image/png', 'image/webp'];
  if (file.type ? !imageTypes.includes(file.type) : !/\.(jpe?g|png|webp)$/i.test(file.name)) {
    throw new Error('Choose a JPG, PNG, or WebP image.');
  }
  if (file.size > 15_000_000) throw new Error('Choose an image that is 15 MB or smaller.');

  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode().catch(() => { throw new Error('This image could not be opened. Try another file.'); });
    const scale = size / Math.max(image.naturalWidth, image.naturalHeight);
    const width = Math.max(1, Math.round(image.naturalWidth * scale));
    const height = Math.max(1, Math.round(image.naturalHeight * scale));
    canvas.width = canvas.height = size;
    const ctx = canvas.getContext('2d', {alpha: false});
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, size, size);
    ctx.drawImage(image, Math.floor((size - width) / 2), Math.floor((size - height) / 2), width, height);
    const frame = ctx.getImageData(0, 0, size, size);
    const {data} = frame;
    const input = new Float32Array(size * size);
    for (let i = 0; i < input.length; i += 1) {
      const offset = i * 4;
      const gray = Math.round(0.299 * data[offset] + 0.587 * data[offset + 1] + 0.114 * data[offset + 2]);
      data[offset] = data[offset + 1] = data[offset + 2] = gray;
      input[i] = gray / 255;
    }
    ctx.putImageData(frame, 0, 0);
    return input;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function loadBrowserModel(base, lock) {
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = `${base}/browser-model.js`;
    script.addEventListener('load', () => {
      script.remove();
      const model = window.brainBrowserModel;
      delete window.brainBrowserModel;
      if (model?.source_sha256 !== lock.sha256) {
        reject(new Error('The browser model does not match this run’s locked checkpoint.'));
        return;
      }
      try {
        resolve(model.kind ? decodeClassical(model) : decodeModelLayers(model.layers));
      } catch {
        reject(new Error('The browser model could not be read.'));
      }
    });
    script.addEventListener('error', () => {
      script.remove();
      reject(new Error('The browser model for this run is missing. See the README for export instructions.'));
    });
    document.head.append(script);
  });
}

function setupMRIUpload(report, base) {
  const form = document.getElementById('upload-form');
  const field = document.getElementById('mri-file');
  const button = document.getElementById('predict-button');
  const status = document.getElementById('upload-status');
  const result = document.getElementById('upload-result');
  const preview = document.getElementById('upload-preview');
  let layers;

  field.addEventListener('change', () => {
    result.hidden = true;
    status.textContent = '';
    delete status.dataset.error;
  });
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (button.disabled) return;
    const file = field.files[0];
    button.disabled = field.disabled = true;
    result.hidden = true;
    delete status.dataset.error;
    status.textContent = 'Running the locked model…';
    try {
      const input = await prepareMRI(file, preview, report.size);
      layers ??= await loadBrowserModel(base, report.lock);
      const scores = scoreSlice(input, report.size, layers);
      const prediction = scores[1] > scores[0] ? 1 : 0;
      document.getElementById('upload-prediction').textContent = report.labels[prediction];
      document.getElementById('upload-scores').textContent = scores.map((score, index) =>
        `${report.labels[index]} ${(score * 100).toFixed(1)}%`).join(' · ');
      result.hidden = false;
      status.textContent = `Demo prediction complete. Model prediction: ${report.labels[prediction]}.`;
    } catch (error) {
      status.dataset.error = '';
      status.textContent = error.message;
    } finally {
      button.disabled = field.disabled = false;
    }
  });
}
