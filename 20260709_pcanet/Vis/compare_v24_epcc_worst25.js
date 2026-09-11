const fs = require('fs');
const path = require('path');

const v24Path = '/mnt/d/nuoqi/Pure-Color/20260709_pcanet/awb-output/v24-ablation/pcanet_v24_ablation_msi_uniform/testv2/pcanet_v24_ablation_msi_uniform_best/sample_predictions.json';
const epccPath = '/mnt/d/nuoqi/Pure-Color/20260709_methods/epcc-master/epcc-master/awb_output/rgb_input_resize16&testv2/epcc#renorm#rgb_input_resize16&training#val/result.json';
const outputDir = '/mnt/d/nuoqi/Pure-Color/20260709_pcanet/Vis/worst25-epccvsv24-v2';

const v24Rows = JSON.parse(fs.readFileSync(v24Path, 'utf8'));
const epccResult = JSON.parse(fs.readFileSync(epccPath, 'utf8'));
const epccRows = Object.entries(epccResult)
  .filter(([, value]) => value && typeof value === 'object' && Number.isFinite(value.angular_error))
  .map(([sampleId, value]) => ({ sampleId, error: value.angular_error }));

const v24ById = new Map(v24Rows.map(row => [row.sample_id, row.final_error_deg]));
const epccById = new Map(epccRows.map(row => [row.sampleId, row.error]));
const commonIds = [...v24ById.keys()].filter(id => epccById.has(id));

if (commonIds.length !== v24Rows.length || commonIds.length !== epccRows.length) {
  throw new Error(`Sample mismatch: v24=${v24Rows.length}, epcc=${epccRows.length}, shared=${commonIds.length}`);
}

const worstCount = Math.floor(commonIds.length / 4);
const byV24Descending = [...commonIds].sort((a, b) => v24ById.get(b) - v24ById.get(a));
const byEpccDescending = [...commonIds].sort((a, b) => epccById.get(b) - epccById.get(a));
const v24Worst = byV24Descending.slice(0, worstCount);
const epccWorst = byEpccDescending.slice(0, worstCount);
const v24WorstSet = new Set(v24Worst);
const epccWorstSet = new Set(epccWorst);
const sharedWorst = v24Worst.filter(id => epccWorstSet.has(id));
const v24Only = v24Worst.filter(id => !epccWorstSet.has(id));
const epccOnly = epccWorst.filter(id => !v24WorstSet.has(id));

const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
const fixed = value => value.toFixed(6);
const nameList = ids => `${ids.join('\n')}\n`;
const rows = ids => ids.map(id => `${id}\tv24=${fixed(v24ById.get(id))} deg\tepcc=${fixed(epccById.get(id))} deg\tv24-epcc=${fixed(v24ById.get(id) - epccById.get(id))} deg`).join('\n');
const groupStats = (heading, ids) => {
  const v24Mean = mean(ids.map(id => v24ById.get(id)));
  const epccMean = mean(ids.map(id => epccById.get(id)));
  const v24IsBetter = v24Mean < epccMean;
  const betterName = v24IsBetter ? 'V24' : 'EPCC';
  const worseName = v24IsBetter ? 'EPCC' : 'V24';
  const betterMean = v24IsBetter ? v24Mean : epccMean;
  const worseMean = v24IsBetter ? epccMean : v24Mean;
  const absoluteDecrease = worseMean - betterMean;
  const v24Lower = ids.filter(id => v24ById.get(id) < epccById.get(id)).length;
  const epccLower = ids.filter(id => epccById.get(id) < v24ById.get(id)).length;
  return [
    heading,
    `Images: ${ids.length}`,
    `V24 mean error: ${fixed(v24Mean)} deg`,
    `EPCC mean error: ${fixed(epccMean)} deg`,
    `${betterName} absolute decrease vs ${worseName}: ${fixed(absoluteDecrease)} deg`,
    `${betterName} percentage decrease vs ${worseName}: ${fixed(absoluteDecrease / worseMean * 100)}%`,
    `V24 lower error: ${v24Lower}`,
    `EPCC lower error: ${epccLower}`,
    `Equal error: ${ids.length - v24Lower - epccLower}`,
  ];
};

fs.mkdirSync(outputDir, { recursive: true });
fs.writeFileSync(path.join(outputDir, 'common_worst25.txt'), nameList(sharedWorst));
fs.writeFileSync(path.join(outputDir, 'v24_only_worst25.txt'), nameList(v24Only));
fs.writeFileSync(path.join(outputDir, 'epcc_only_worst25.txt'), nameList(epccOnly));

const stats = [
  'Comparison: PCANet v24 ablation MSI uniform (final_error_deg) vs EPCC (angular_error)',
  `Samples compared: ${commonIds.length}`,
  `Worst 25% count: ${worstCount} (floor(${commonIds.length} / 4))`,
  '',
  'Worst-25 overlap',
  `Shared: ${sharedWorst.length}`,
  `V24 only: ${v24Only.length}`,
  `EPCC only: ${epccOnly.length}`,
  '',
  ...groupStats('Shared worst 25% images evaluated by both models', sharedWorst),
  '',
  ...groupStats('V24-only worst 25% images evaluated by both models', v24Only),
  '',
  ...groupStats('EPCC-only worst 25% images evaluated by both models', epccOnly),
  '',
  'Shared worst 25% images (ordered by V24 error)',
  rows(sharedWorst),
  '',
  'V24-only worst 25% images (ordered by V24 error)',
  rows(v24Only),
  '',
  'EPCC-only worst 25% images (ordered by EPCC error)',
  rows(epccOnly),
  '',
  'All V24 worst 25% images (ordered by V24 error)',
  rows(v24Worst),
  '',
  'All EPCC worst 25% images (ordered by EPCC error)',
  rows(epccWorst),
  '',
].join('\n');
fs.writeFileSync(path.join(outputDir, 'worst25_cross_model_stats.txt'), stats);

console.log(`Wrote ${outputDir}`);
console.log(`shared=${sharedWorst.length}, v24_only=${v24Only.length}, epcc_only=${epccOnly.length}`);
