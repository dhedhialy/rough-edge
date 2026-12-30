const fs = require("fs");
const path = require("path");
require(path.join(__dirname, "..", "site", "js", "engine.js"));

const input = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const ctrl = globalThis.RoughEdgeEngine.runController(input.dates, input.closes, {
  initial_train: 756,
  event_sigma: 2,
  event_vol_window: 252,
  rv_window: 5,
  rough_window: 64,
  hurst_window: 252,
  ewma_span: 20,
  jump_kappa: 1,
  drift_shrink_n0: 252,
  w_max: 1,
});
process.stdout.write(JSON.stringify({ gamma: ctrl.gamma, wClosed: ctrl.wClosed }));
