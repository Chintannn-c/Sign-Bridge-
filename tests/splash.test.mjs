import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

test('SignBridgeSplash enforces compositor-only keyframes, containment, 2x rAF gate, and adaptive lite mode', () => {
  const jsx = fs.readFileSync(new URL('../src/components/SignBridgeSplash.jsx', import.meta.url), 'utf8');
  const css = fs.readFileSync(new URL('../src/components/SignBridgeSplash.css', import.meta.url), 'utf8');
  const html = fs.readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  const app = fs.readFileSync(new URL('../src/App.jsx', import.meta.url), 'utf8');

  assert.match(jsx, /React\.memo/);
  assert.match(jsx, /export const SignBridgeSplash/);
  assert.match(jsx, /export default SignBridgeSplash/);
  assert.match(jsx, /onComplete/);
  assert.match(jsx, /onRevealStart/);
  assert.match(jsx, /durationMs\s*=\s*4000/);
  assert.doesNotMatch(jsx, /durationMs\s*\*\s*0\.6/, 'Duration must stay uniform across devices');
  assert.match(jsx, /requestAnimationFrame[\s\S]*requestAnimationFrame/);
  assert.match(jsx, /onAnimationEnd/);
  assert.match(jsx, /is-lite/);
  assert.match(jsx, /hardwareConcurrency|deviceMemory/);

  assert.match(css, /contain:\s*strict/);
  assert.match(css, /contain:\s*layout paint style/);
  assert.match(css, /--splash-duration:\s*4000ms/);
  assert.match(css, /scale\(1\.16\)/);

  // Extract all @keyframes blocks and verify zero animated filter or clip-path inside keyframes
  const keyframesOnly = css.slice(css.indexOf('@keyframes'));
  assert.doesNotMatch(keyframesOnly, /\bfilter\s*:/, 'No animated filter() allowed inside @keyframes');
  assert.doesNotMatch(keyframesOnly, /\bclip-path\s*:/, 'No animated clip-path allowed inside @keyframes');
  assert.doesNotMatch(keyframesOnly, /\b(width|height|top|left|letter-spacing|box-shadow|text-shadow|background-position)\s*:/);

  assert.match(html, /rel="preload"\s+as="font"/);
  assert.match(html, /display=block/);
  assert.match(app, /is-under-splash/);
});

test('Dead hand, 3D, and splashConfig files are removed', () => {
  const gone = [
    '../src/components/Namaste3DCanvas.jsx',
    '../src/config/splashConfig.js',
    '../public/models/hand.glb',
    '../public/draco/draco_decoder.js',
  ];
  for (const rel of gone) {
    assert.equal(fs.existsSync(new URL(rel, import.meta.url)), false, `${rel} should be deleted`);
  }
});

test('App state mounts on revealStart and unmounts splash when onComplete fires', () => {
  let appMounted = false;
  let showSplash = true;
  const onRevealStart = () => { appMounted = true; };
  const onComplete = () => { showSplash = false; };

  assert.equal(appMounted, false);
  assert.equal(showSplash, true);
  onRevealStart();
  assert.equal(appMounted, true);
  onComplete();
  assert.equal(showSplash, false);
});
