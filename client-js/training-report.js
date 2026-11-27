// Shows what training a Parametric UMAP network did — its loss curve and
// timing — and keeps a log of every training in the session, so network sizes and
// training settings can be compared by trial and error.

const SVG_NS = 'http://www.w3.org/2000/svg';

export class TrainingReport {
  constructor({ reportId, summaryId, curveId, logBoxId, logId, clearId }) {
    this.report = document.getElementById(reportId);
    this.summary = document.getElementById(summaryId);
    this.curve = document.getElementById(curveId);
    this.logBox = document.getElementById(logBoxId);
    this.log = document.getElementById(logId);
    this._loggedFit = null;
    document.getElementById(clearId).addEventListener('click', () => this._clearLog());
  }

  // proj is a parametric-umap response: training, params, fit_id, knn_overlap.
  show(proj) {
    const t = proj.training;
    this.report.hidden = !t;
    if (!t) return;
    const loss = t.final_loss == null ? '–' : t.final_loss.toFixed(3);
    this.summary.textContent =
      `${t.kind === 'trained' ? 'Trained' : 'Fine-tuned'} ${t.n_parameters.toLocaleString()} parameters (${t.hidden || 'linear'}) · ${t.steps} steps in ${t.seconds}s · final loss ${loss}`;
    this._drawCurve(t.losses);
    if (proj.fit_id !== this._loggedFit) {
      this._loggedFit = proj.fit_id;
      this._append(proj, t, loss);
    }
  }

  hide() {
    this.report.hidden = true;
  }

  _drawCurve(losses) {
    this.curve.replaceChildren();
    if (!losses || losses.length < 2) return;
    const lo = Math.min(...losses);
    const span = Math.max(...losses) - lo || 1;
    const points = losses.map((v, i) => `${(i / (losses.length - 1)) * 200},${38 - ((v - lo) / span) * 36}`);
    const line = document.createElementNS(SVG_NS, 'polyline');
    line.setAttribute('points', points.join(' '));
    this.curve.appendChild(line);
  }

  _append(proj, t, loss) {
    const overlap = proj.knn_overlap == null ? '' : ` · kNN overlap ${proj.knn_overlap}`;
    const item = document.createElement('li');
    item.textContent = `${t.kind} · ${t.hidden || 'linear'} · ${t.steps} steps · lr ${proj.params.net_learning_rate} · batch ${proj.params.batch_size} · loss ${loss}${overlap} · ${t.seconds}s`;
    this.log.appendChild(item);
    this.logBox.hidden = false;
  }

  _clearLog() {
    this.log.replaceChildren();
    this.logBox.hidden = true;
  }
}
