import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
const root=path.dirname(fileURLToPath(import.meta.url));
const p=s=>path.join(root,s);
const read=s=>fs.readFileSync(p(s),'utf8').replace(/^\uFEFF/,'');
function csv(text){const rows=[];let row=[],v='',quoted=false;for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){v+='"';i++;}else quoted=!quoted;}else if(!quoted&&(c===','||c==='\n')){row.push(v.replace(/\r$/,''));v='';if(c==='\n'){rows.push(row);row=[];}}else v+=c;}if(v||row.length){row.push(v.replace(/\r$/,''));rows.push(row);}const head=rows.shift();return rows.filter(r=>r.some(Boolean)).map(r=>Object.fromEntries(head.map((h,i)=>[h,r[i]??''])));}
function write(s,value){fs.mkdirSync(path.dirname(p(s)),{recursive:true});fs.writeFileSync(p(s),value);}
function outcsv(s,rows){const keys=Object.keys(rows[0]);const q=v=>'"'+String(v??'').replaceAll('"','""')+'"';write(s,[keys.map(q).join(','),...rows.map(r=>keys.map(k=>q(r[k])).join(','))].join('\n')+'\n');}
const historical='history/strict_gate_results';
if(!fs.existsSync(p(historical))){fs.renameSync(p('results/extra10'),p(historical));const manifest=csv(read('SOURCE_MANIFEST.csv'));for(const r of manifest)if(r.path.startsWith('results/extra10/'))r.path=r.path.replace('results/extra10/',historical+'/');outcsv('SOURCE_MANIFEST.csv',manifest);}
const old=csv(read(historical+'/summary/convergence_by_draw.csv'));
export function passes(v){return v!==null&&v!==undefined&&String(v).trim()!==''&&Number.isFinite(Number(v))&&Number(v)<1.05;}
assert(passes(1.049999));assert(!passes(1.05));assert(!passes(''));assert(!passes('NaN'));assert(!passes(null));
const selected=old.filter(r=>passes(r.max_rhat)).map(r=>r.draw), set=new Set(selected);
assert.deepEqual(selected,['20261010','20261011','20261012','20261014','20261016','20261018']);
const derived=(r)=>{const x={...r};if('clean'in x){x.historical_clean=x.clean;delete x.clean;}if('both_clean'in x){x.historical_both_clean=x.both_clean;delete x.both_clean;}const ok=r.draw?set.has(r.draw):set.has(r.draw_a)&&set.has(r.draw_b);x[r.draw?'rhat_pass':'both_rhat_pass']=ok;if('posterior_interpretation'in x)x.posterior_interpretation=ok?'included_under_rhat_rule':'excluded_by_rhat_rule';if('interpretation'in x)x.interpretation=ok?'included_under_rhat_rule':'excluded_by_rhat_rule';return x;};
for(const name of ['convergence_by_draw','group_parameters_by_draw','parameter_pairwise_shifts','qualitative_trajectory'])outcsv('results/extra10/summary/'+name+'.csv',csv(read(historical+'/summary/'+name+'.csv')).map(derived));
for(const name of ['crossover_by_draw','pairwise_shape_metrics'])outcsv('results/extra10/trajectory_similarity_rhat105/'+name+'.csv',csv(read(historical+'/trajectory_similarity_rhat105/'+name+'.csv')).map(derived));
const params=csv(read('results/extra10/summary/parameter_pairwise_shifts.csv')).filter(r=>r.both_rhat_pass==='true'&&r.primary_lr_parameter==='True');
const paramTable=csv(read('results/extra10/summary/group_parameters_by_draw.csv'));
for(const r of params){const a=paramTable.find(x=>x.draw===r.draw_a&&x.variable===r.variable),b=paramTable.find(x=>x.draw===r.draw_b&&x.variable===r.variable);const shift=Math.abs(Number(a.mean)-Number(b.mean))/Math.hypot(Number(a.sd),Number(b.sd));assert(Math.abs(shift-Number(r.standardized_shift))<1e-10);}
const shapes=csv(read('results/extra10/trajectory_similarity_rhat105/pairwise_shape_metrics.csv'));
const cross=csv(read('results/extra10/trajectory_similarity_rhat105/crossover_by_draw.csv'));
assert.equal(cross.length,6);assert.equal(cross.filter(r=>r.crossover==='True').length,1);
const pairs=new Set(params.map(r=>r.draw_a+'_'+r.draw_b));assert.equal(pairs.size,15);assert.equal(params.length,60);
const within=params.filter(r=>Number(r.standardized_shift)<=1).length;
const shapeSummary=['lr_pos','lr_neg','difference'].map(t=>{const rows=shapes.filter(r=>r.trajectory===t);return {trajectory:t,n_pairs:rows.length,n_fraction_at_least_90pct:rows.filter(r=>Number(r.fraction_abs_z_le_1p96)>=.9).length,min_pearson:Math.min(...rows.map(r=>Number(r.pearson_r))),max_rmse:Math.max(...rows.map(r=>Number(r.rmse)))};}).filter(r=>r.n_pairs);
outcsv('results/extra10/trajectory_similarity_rhat105/shape_summary.csv',shapeSummary);
const n=10,k=6,z=1.959963984540054,den=1+z*z/n,center=(k/n+z*z/(2*n))/den,half=z*Math.sqrt((k/n)*(1-k/n)/n+z*z/(4*n*n))/den;
write('CURRENT_CRITERION.json',JSON.stringify({date:'2026-12-09',criterion:'maximum parameter R-hat < 1.05',operator:'<',threshold:1.05,other_diagnostics:'reported only; do not determine inclusion',historical_pipeline:'sampling_pipeline retains original strict-gate code and configuration; use revise_rhat_results.mjs for current result interpretation'},null,2)+'\n');
const report=`# R-hat标准下的episode抽样稳健性结果\n\n2026-12-09按用户指定标准修订。唯一纳入判据：最大参数 R-hat < 1.05。原数值不变；ESS、发散、树深度、E-BFMI仅作为补充诊断。\n\n- 十次预定抽样通过 **6/10（60%）**；Wilson 95%区间 **${center-half}–${center+half}**。这是有限十次抽样的描述性比例。\n- 纳入draw：${selected.join(', ')}。\n- 六次拟合形成 **15对**；四个主要学习率参数共 **60项**比较，其中 **${within}/60** 的偏移不超过1个合并后验SD。\n- 六次中 **1/6** 发生后验中位学习率曲线几何交叉（20261016，首次约117.91565 trial）；其余五次不交叉。交叉状态不一致，不等同于联合后验差值显著变号。\n- 原完整clean标准下仍为1/10；五个新增纳入拟合的bulk ESS低于400，这不影响当前纳入，但保留其后验估计精度限制。\n\n## 轨迹两两比较\n\n${shapeSummary.map(r=>`- ${r.trajectory}: ${r.n_pairs}对；${r.n_fraction_at_least_90pct}对有至少90%试次满足 |z|≤1.96；最小Pearson r=${r.min_pearson}，最大RMSE=${r.max_rmse}`).join('\n')}\n\n参数偏移的分母为 sqrt(sd_a²+sd_b²)，沿用原表的合并SD定义，不是两组SD平方的均值。轨迹z为中位曲线差除以 sqrt(sd_a²+sd_b²)。这里的z及相关指标沿用保存的原比较表定义；未从后验重新估计，也不作为新的显著性检验。相关性高不能替代绝对轨迹接近。结论应同时考虑参数偏移、轨迹差异和交叉状态，不能仅由60%的R-hat通过率推断抽样稳健。\n\n## 可复现范围\n\n运行 node revise_rhat_results.mjs 重建当前汇总和SVG诊断图。原结果图、表、报告保存在 history/strict_gate_results，明确属于历史严格判据。sampling_pipeline为原始服务器代码快照，仍生成原严格诊断；CURRENT_CRITERION.json与本脚本定义当前重新解释。缺少完整trajectory_by_draw.csv与36拟合结果，不重绘原轨迹曲线、不重新声称核验27/36。\n`;
write('results/extra10/summary/RHAT_STABILITY_REPORT.md',report);
const bars=old.map((r,i)=>{const x=70+i*78,h=(Number(r.max_rhat)-1)*220;return `<rect x="${x}" y="${300-h}" width="44" height="${h}" fill="${set.has(r.draw)?'#0072B2':'#D55E00'}"/><text x="${x+22}" y="325" text-anchor="middle" font-size="12">${r.draw.slice(4)}</text><text x="${x+22}" y="${290-h}" text-anchor="middle" font-size="11">${Number(r.max_rhat).toFixed(3)}</text>`;}).join('');
write('results/extra10/summary/rhat_inclusion.svg',`<svg xmlns="http://www.w3.org/2000/svg" width="900" height="390" viewBox="0 0 900 390"><rect width="900" height="390" fill="white"/><g font-family="Arial"><text x="40" y="32" font-size="22">Episode sampling: 6/10 pass maximum R-hat &lt; 1.05</text><text x="40" y="58" font-size="14">Blue: included; orange: excluded. Bar baseline R-hat = 1.00.</text>${bars}<line x1="50" x2="860" y1="289" y2="289" stroke="black" stroke-dasharray="5 4"/><text x="45" y="365" font-size="14">Dashed line: 1.05. ESS and sampler diagnostics are supplementary.</text></g></svg>`);
const manifest=csv(read('SOURCE_MANIFEST.csv'));for(const r of manifest){const b=fs.readFileSync(p(r.path));assert.equal(crypto.createHash('sha256').update(b).digest('hex'),r.sha256);assert.equal(b.length,Number(r.bytes));}
const hashes=[];function walk(d){for(const e of fs.readdirSync(p(d),{withFileTypes:true})){const rel=d?d+'/'+e.name:e.name;if(e.isDirectory())walk(rel);else if(!['DERIVED_MANIFEST.csv','VERIFICATION.json'].includes(rel)){const b=fs.readFileSync(p(rel));assert(!/\.rds|\.npz$|\.pkl$|\.###$|\.exe$|\.hpp$/i.test(rel));assert(b.length<2*1024*1024);hashes.push({path:rel,bytes:b.length,sha256:crypto.createHash('sha256').update(b).digest('hex')});}}}walk('');outcsv('DERIVED_MANIFEST.csv',hashes);
write('VERIFICATION.json',JSON.stringify({date:'2026-12-09',status:'passed',source_files_verified:manifest.length,rhat_pass:6,total_draws:10,eligible_fit_pairs:15,primary_parameter_comparisons:60,within_one_pooled_sd:within,crossover_draws:1,boundary_and_missing_checks:'passed',posterior_refit:false,python_tests_run:false},null,2)+'\n');
console.log(report);
