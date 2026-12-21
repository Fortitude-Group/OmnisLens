// Encode a capture from scripts/record_demo.mjs into an H.264 MP4 with captions per shot.
//
//   node scripts/build_demo_videos.mjs <captureDir> <out.mp4> [--short]
//
// The frames keep their real timing (ffconcat durations) and are resampled to a steady 30 fps.
// --short cuts a 1080x1920 vertical video from the same 1920x1080 capture: the 3D scene on top,
// the inspector panel scaled up underneath, captions across the top.
import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const [dir, out] = process.argv.slice(2).map((p) => path.resolve(p));
const short = process.argv.includes('--short');
const seg = JSON.parse(readFileSync(path.join(dir, 'segments.json'), 'utf8'));

const captions = {
  ask: ['Every token, every attention head, live', 'Each beam is the model looking back at an earlier word'],
  memory: ["Qwen3.5's memory, as it writes", 'Gated DeltaNet layers keep a running state. Here it is.'],
  lens: ['What every layer would say', 'The logit lens: watch the answer form on the way up'],
  steer: ['Steer it while it talks', 'Same prompt. Cheerful, then gloomy. One slider.'],
  fly: ['OmnisLens: faster than llama.cpp CUDA', '+17.3% decode on Qwen3.5 4B, RTX 3080 Ti, llama.cpp b13533'],
};

const font = 'C\\:/Windows/Fonts/bahnschrift.ttf';
const esc = (t) => t.replace(/\\/g, '\\\\').replace(/'/g, '\u2019').replace(/:/g, '\\:');
const big = short ? 50 : 54;
const small = short ? 31 : 30;
const y0 = short ? '420' : '120';
// Captions sit over the 3D scene, clear of the inspector panel (x >= 1464 in the capture).
const cw = short ? 'w' : '1440';
const filters = short
  ? [
      'fps=30,split[a][b]',
      '[a]crop=1440:810:0:20,scale=1080:608[s]',
      '[b]crop=448:1080:1464:0,scale=544:1312,pad=1080:1312:(ow-iw)/2:0:color=0x0a0c10[i]',
      '[s][i]vstack,format=yuv420p',
    ]
  : ['fps=30', 'format=yuv420p'];
const marks = seg.segments;
for (let i = 0; i < marks.length - 1; i++) {
  const c = captions[marks[i].id];
  if (!c) continue;
  const a = marks[i].at + 0.3;
  const b = marks[i + 1].at - 0.2;
  const fade = `alpha='if(lt(t,${a}+0.4),(t-${a})/0.4,if(gt(t,${b}-0.4),(${b}-t)/0.4,1))'`;
  const en = `enable='between(t,${a},${b})'`;
  filters.push(
    `drawbox=x=0:y=${y0}-40:w=${short ? 'iw' : 1440}:h=${short ? 190 : 190}:color=black@0.55:t=fill:${en}`,
    `drawtext=expansion=none:fontfile='${font}':text='${esc(c[0])}':fontsize=${big}:fontcolor=white:x=(${cw}-text_w)/2:y=${y0}:${fade}:${en}`,
    `drawtext=expansion=none:fontfile='${font}':text='${esc(c[1])}':fontsize=${small}:fontcolor=0x4ade80:x=(${cw}-text_w)/2:y=${y0}+${big + 22}:${fade}:${en}`,
  );
}
filters.push(
  `drawtext=expansion=none:fontfile='${font}':text='OmnisLens · by Fortitude Omnis Group':fontsize=${short ? 28 : 26}:fontcolor=white@0.75:x=(${cw}-text_w)/2:y=${short ? 24 : 30}`,
);
const script = path.join(dir, 'filters.txt');
// The vertical cut's first lines are a graph (labels, semicolons); the rest is one chain.
const graph = short ? filters.slice(0, 4).join(';\n') + ',\n' + filters.slice(4).join(',\n') : filters.join(',\n');
writeFileSync(script, graph);
// The frames become a steady 30 fps master first (the concat demuxer trips up a split graph).
const master = path.join(dir, 'master.mp4');
const m = spawnSync(
  'ffmpeg',
  ['-y', '-hide_banner', '-loglevel', 'error', '-safe', '0', '-f', 'concat', '-i', path.join(dir, 'frames.txt'),
    '-vf', 'fps=30,format=yuv420p', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '10', master],
  { stdio: 'inherit' },
);
if (m.status !== 0) process.exit(m.status ?? 1);
const args = [
  '-y', '-hide_banner', '-loglevel', 'error', '-i', master,
  short ? '-/filter_complex' : '-/vf', script, '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-movflags', '+faststart',
  '-r', '30', out,
];
const r = spawnSync('ffmpeg', args, { stdio: 'inherit' });
if (r.status !== 0) process.exit(r.status ?? 1);
console.log(`wrote ${out}`);
