'use strict';

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat('en');
const percent = (value) => `${(value * 100).toFixed(1)}%`;
const views = {ax: 'Axial', co: 'Coronal', sa: 'Sagittal'};
const splitNames = {train: 'Training', validation: 'Validation', test: 'Held-out test'};

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function put(id, text) {
  byId(id).textContent = text;
}

function total(values) {
  return values.reduce((sum, value) => sum + value, 0);
}

function table(headers, rows, className) {
  const result = element('table', undefined, className);
  const heading = result.createTHead().insertRow();
  for (const title of headers) {
    const cell = element('th', title);
    cell.scope = 'col';
    heading.append(cell);
  }
  const body = result.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const [index, value] of values.entries()) {
      const cell = element(index ? 'td' : 'th');
      if (!index) cell.scope = 'row';
      cell.append(value);
      row.append(cell);
    }
  }
  return result;
}

function showSplits(report) {
  const used = total(Object.values(report.counts).map(total));
  for (const [split, counts] of Object.entries(report.counts)) {
    const count = total(counts);
    const label = element('div', undefined, 'split-label');
    label.append(element('span', splitNames[split]), element('span', `${number.format(count)} · ${percent(count / used)}`));
    const track = element('div', undefined, 'track');
    const fill = element('div', undefined, 'fill');
    fill.style.width = percent(count / used);
    track.append(fill);
    const classes = counts.map((n, index) => `${number.format(n)} ${report.labels[index].toLowerCase()}`);
    const group = element('div');
    group.append(label, track, element('p', classes.join(' · '), 'note'));
    byId('split-bars').append(group);
  }
  put('split-note', `${number.format(report.excluded)} duplicate slices excluded after resizing. The official test partition takes priority when the same image appears in both partitions. Validation uses 20% of the remaining official training split, stratified by class.`);
  put('input-size', `${report.size} × ${report.size}`);
}

function addModels(id, models, initial) {
  const select = byId(id);
  select.replaceChildren(...models.map((model) => new Option(model.name, model.id)));
  select.value = initial;
  return select;
}

function drawCurve(model) {
  const canvas = byId('curve');
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  const area = {left: 41, right: width - 12, top: 13, bottom: height - 29};
  const history = model.history;
  const x = (index) => history.length === 1 ? (area.left + area.right) / 2 :
    area.left + index * (area.right - area.left) / (history.length - 1);
  const y = (value) => area.bottom - value * (area.bottom - area.top);
  ctx.font = '11px system-ui';
  ctx.fillStyle = '#4c635e';
  ctx.strokeStyle = '#dce6e0';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let tick = 0; tick <= 4; tick += 1) {
    const value = tick / 4;
    ctx.beginPath();
    ctx.moveTo(area.left, y(value));
    ctx.lineTo(area.right, y(value));
    ctx.stroke();
    ctx.fillText(`${tick * 25}%`, area.left - 7, y(value));
  }
  ctx.textAlign = 'center';
  const step = Math.max(1, Math.ceil(history.length / 8));
  history.forEach((entry, index) => {
    if (index % step === 0) ctx.fillText(entry.epoch, x(index), area.bottom + 16);
  });
  for (const [field, color] of [['train_accuracy', '#158467'], ['validation_accuracy', '#5366ac']]) {
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.lineWidth = 2.25;
    ctx.beginPath();
    history.forEach((entry, index) => {
      if (index === 0) ctx.moveTo(x(index), y(entry[field]));
      else ctx.lineTo(x(index), y(entry[field]));
    });
    ctx.stroke();
    if (history.length <= 20) {
      history.forEach((entry, index) => {
        ctx.beginPath();
        ctx.arc(x(index), y(entry[field]), 2.8, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  }
  canvas.setAttribute('aria-label', `${model.name} training and validation accuracy across ${history.length} epochs. Select View epoch values for the data.`);
}

function showTraining(report) {
  const trained = report.models.filter((model) => model.history.length);
  const initial = trained.some((model) => model.id === report.lock.model) ? report.lock.model : trained[0].id;
  const select = addModels('training-model', trained, initial);
  const selected = () => report.models.find((model) => model.id === select.value);
  const update = () => {
    const model = selected();
    drawCurve(model);
    const rows = model.history.map((row) => [String(row.epoch), percent(row.train_accuracy),
      percent(row.validation_accuracy), percent(row.validation_f1), row.validation_loss.toFixed(3)]);
    byId('epoch-table').replaceChildren(table(['Epoch', 'Train accuracy', 'Val. accuracy', 'Val. macro F1', 'Val. loss'], rows));
  };
  select.addEventListener('change', update);
  new ResizeObserver(() => drawCurve(selected())).observe(byId('curve'));
  update();
}

function showResults(report) {
  const rows = report.models.map((model) => {
    const title = element('span', model.name);
    if (model.id === report.lock.model) title.append(element('span', 'Locked', 'tag'));
    const scores = model.test;
    return [title, model.epoch ? String(model.epoch) : '—', percent(model.validation.macro_f1), percent(scores.accuracy),
      percent(scores.macro_f1), percent(scores.precision), percent(scores.recall), percent(scores.specificity)];
  });
  byId('comparison-table').append(table(['Model', 'Epoch', 'Val. macro F1', 'Test accuracy',
    'Test macro F1', 'Precision', 'Recall', 'Specificity'], rows));
  const locked = report.models.find((model) => model.id === report.lock.model);
  const testLeader = report.models.reduce((best, model) => model.test.macro_f1 > best.test.macro_f1 ? model : best);
  if (testLeader.test.macro_f1 > locked.test.macro_f1) {
    put('comparison-note', `${testLeader.name} had the higher test macro F1. ${locked.name} was locked earlier using validation macro F1.`);
    byId('comparison-note').hidden = false;
  }

  const select = addModels('matrix-model', report.models, report.lock.model);
  const update = () => {
    const {test} = report.models.find((model) => model.id === select.value);
    const descriptions = [['True negative', 'False positive'], ['False negative', 'True positive']];
    const matrixRows = test.matrix.map((values, index) => [report.labels[index], ...values.map((count, column) => {
      const cell = element('div', number.format(count));
      cell.append(element('small', descriptions[index][column]));
      return cell;
    })]);
    const matrix = table(['Actual / predicted', ...report.labels], matrixRows, 'matrix-table');
    Array.from(matrix.tBodies[0].rows).forEach((row, index) => row.cells[index + 1].classList.add('correct'));
    byId('matrix').replaceChildren(matrix);
  };
  select.addEventListener('change', update);
  update();
}

function showSamples(report, base) {
  const select = byId('sample-select');
  report.samples.forEach((sample, index) => {
    const outcome = sample.label === sample.prediction ? 'match' : 'error';
    select.add(new Option(`Slice ${index + 1} · ${report.labels[sample.label]} (${outcome})`, index));
  });
  const update = () => {
    const sample = report.samples[Number(select.value)];
    byId('sample-original').src = `${base}/${sample.original}`;
    byId('sample-processed').src = `${base}/${sample.processed}`;
    put('original-caption', `Original · ${sample.dimensions.join(' × ')} px`);
    put('processed-caption', `Processed · ${report.size} × ${report.size} px`);
    const facts = [['Dataset label', report.labels[sample.label]], ['Locked prediction', report.labels[sample.prediction]],
      ['Tumour score', percent(sample.tumour_score)], ['Plane', views[sample.view]]];
    byId('sample-facts').replaceChildren(...facts.map(([label, value]) => {
      const group = element('div');
      group.append(element('dt', label), element('dd', value));
      return group;
    }));
  };
  select.addEventListener('change', update);
  update();
}

function showDashboard(report, base) {
  const lock = report.lock;
  const model = report.models.find((candidate) => candidate.id === lock.model);
  const hero = report.samples[0];
  byId('hero-scan').src = `${base}/${hero.original}`;
  put('hero-view', views[hero.view].toUpperCase());
  put('summary-slices', number.format(report.source_count));
  put('summary-model', model.name);
  put('summary-epoch', model.epoch ? `Selected at epoch ${model.epoch}` : 'Selected on validation');
  put('summary-accuracy', percent(model.test.accuracy));
  put('summary-test', `${number.format(total(report.counts.test))} held-out slices`);
  put('summary-f1', percent(model.test.macro_f1));
  put('lock-title', `${model.name} is locked`);
  put('lock-description', `The ${model.epoch ? `epoch ${model.epoch} checkpoint` : 'fitted model'} was selected with a validation macro F1 of ${percent(lock.validation_macro_f1)}. The SHA-256 in the manifest lets the pipeline verify the saved weights before loading them.`);
  put('lock-hash', lock.sha256);
  byId('weights-download').href = `${base}/model.pt`;
  byId('manifest-download').href = `${base}/model-lock.json`;
  showSplits(report);
  showResults(report);
  showSamples(report, base);
  setupMRIUpload(report, base);
  byId('dashboard').hidden = false;
  showTraining(report);
  if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
}

function showError(message) {
  put('load-error', message);
  byId('load-error').hidden = false;
}

const run = new URLSearchParams(location.search).get('run');
if (run !== null && !/^[a-zA-Z0-9_-]+$/.test(run)) {
  showError('Choose a run folder name using letters, numbers, hyphens, or underscores.');
} else {
  const base = run ? `runs/${run}` : 'demo';
  const script = document.createElement('script');
  script.src = `${base}/report.js`;
  script.addEventListener('load', () => {
    if (window.brainReport) showDashboard(window.brainReport, base);
    else showError('The experiment report has no data. Regenerate it with train.py.');
  });
  script.addEventListener('error', () => showError(`Could not open ${base}/report.js. Check that the run folder exists.`));
  document.head.append(script);
}
