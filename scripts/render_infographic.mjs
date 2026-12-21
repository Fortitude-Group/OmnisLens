// Render the launch infographic to PNG (2x) and PDF with Playwright's Chromium.
// Run from the repo root after `python scripts/launch_infographic.py`.
import { chromium } from 'playwright';
import { pathToFileURL } from 'node:url';
import path from 'node:path';

const dir = path.resolve('docs/launch/infographic');
const html = pathToFileURL(path.join(dir, 'omnislens-infographic.html')).href;
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1200, height: 1000 }, deviceScaleFactor: 2 });
await page.goto(html, { waitUntil: 'load' });
const height = await page.evaluate(() => document.documentElement.scrollHeight);
await page.screenshot({ path: path.join(dir, 'omnislens-infographic.png'), fullPage: true });
await page.pdf({
  path: path.join(dir, 'omnislens-infographic.pdf'),
  width: '1200px',
  height: `${height + 2}px`,
  printBackground: true,
  pageRanges: '1',
});
await browser.close();
console.log(`rendered 1200x${height} to ${dir}`);
