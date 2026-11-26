// Four-button control of dasher-js in word mode.
// Expects the bundled dasher-js library as the global DJS (see build_demo.py).
//   up / down  move the highlight through the predicted next words
//   right      zoom into the highlighted word (writes it)
//   left       zoom back out (removes the last word)
const END = '⏎';            // end-of-phrase token
const DASHER_K = 9;          // words offered at each step
const P_FLOOR = 0.06, P_CAP = 0.40;  // keep every box legible; no box reaches the crosshair by itself
const PHRASES = [
  'i am hungry', 'i am thirsty', 'i am tired', 'i am cold', 'i am in pain', 'i am okay',
  'i need help', 'i need water', 'i need my medicine', 'i need to rest',
  'i want to sleep', 'i want to go outside', 'i want to watch a film', 'i want to say good night',
  'i feel good today', 'i feel sick', 'i will see you tomorrow',
  'can you help me', 'can you call the nurse', 'can you open the window',
  'can you turn off the light', 'can you turn on the tv', 'can you find my phone',
  'please call my family', 'please move my pillow', 'please turn me over', 'please come here',
  'please turn the music up', 'please turn the music down', 'please tell me the news',
  'thank you very much', 'thank you for your help', 'yes please', 'no thank you',
  'what time is it', 'what is for dinner', 'what are you doing today',
  'it is too hot', 'it is too cold', 'it is too loud',
  'my head hurts', 'my back hurts', 'my legs hurt',
];

function makeWordModel(){
  const tokenize = t => t.toLowerCase().split(/\s+/).filter(Boolean);
  const text = END + ' ' + PHRASES.map(p => p + ' ' + END).join(' ');
  const index = DJS.buildNgramIndex(text, 2, { tokenize });
  const base = new DJS.NgramLanguageModel(index, { maxContextSize: 2, temperature: 1.5 });
  return {
    createContext(){ const c = base.createContext(); c.tokens = [END]; return c; },
    cloneContext: c => base.cloneContext(c),
    enterToken(c, t){ if (t === END) c.tokens = [END]; else base.enterToken(c, t); },
    // dasher-js's word predictions, cut to the top K, kept legible, most likely in the middle.
    getContinuations(c){
      const top = base.getContinuations(c).slice(0, DASHER_K).map(o => ({ ...o }));
      let sum = top.reduce((a, o) => a + o.prob, 0);
      for (let it = 0; it < 6; it++){
        top.forEach(o => { o.prob = Math.min(P_CAP, Math.max(P_FLOOR, o.prob / sum)); });
        sum = top.reduce((a, o) => a + o.prob, 0);
      }
      top.forEach(o => { o.prob /= sum; });
      const out = new Array(top.length), mid = Math.floor((top.length - 1) / 2);
      top.forEach((o, r) => { out[mid + (r % 2 ? -(r + 1) / 2 : r / 2)] = o; });
      return out.filter(Boolean);
    },
  };
}

const DZ = { lm: null, model: null, view: null, hl: 0, anim: null, reachable: [] };

function dasherReachable(lm, phrase){
  const c = lm.createContext();
  return (phrase + ' ' + END).split(' ').every(t => { const ok = lm.getContinuations(c).some(o => o.token === t); lm.enterToken(c, t); return ok; });
}
function dasherCentre(){ const ch = DZ.model.root.children; let b = 0; ch.forEach((n, i) => { if (n.probability > ch[b].probability) b = i; }); return b; }
function dasherReset(){
  if (!DZ.lm){ DZ.lm = makeWordModel(); DZ.reachable = PHRASES.filter(p => dasherReachable(DZ.lm, p)); }
  const m = DZ.model = new DJS.DasherModel({ languageModel: DZ.lm });
  m.init(); m.rootmin = 0; m.rootmax = DJS.MAX_Y;
  DZ.anim = null; DZ.hl = dasherCentre();
}
// Words written = the path from the first screen to the box that now fills the view.
function dasherTokens(){ return DZ.model.rootTokenPath; }
function dasherChoices(){ return DZ.model.root.children.map(n => n.token); }

// Animation: slide one child of the root between its resting slot and the full view.
function setFromChild(child, c1, c2){
  const N = DJS.NORMALIZATION, range = (c2 - c1) * N / (child.hbnd - child.lbnd), m = DZ.model;
  m.rootmin = c1 - child.lbnd / N * range; m.rootmax = m.rootmin + range;
}
function slot(child){ const N = DJS.NORMALIZATION; return [child.lbnd / N * DJS.MAX_Y, child.hbnd / N * DJS.MAX_Y]; }
function dasherFinish(){ if (DZ.anim){ const a = DZ.anim; DZ.anim = null; a.done(); } }
function dasherStep(dt){
  const a = DZ.anim; if (!a) return;
  a.t += dt; const u = Math.min(1, a.t / a.dur), e = u * u * (3 - 2 * u);
  setFromChild(a.child, a.from[0] + (a.to[0] - a.from[0]) * e, a.from[1] + (a.to[1] - a.from[1]) * e);
  if (u >= 1) dasherFinish();
}
// Apply one button press (class index: 0 left, 1 right, 2 down, 3 up). Returns what happened.
function dasherPress(c){
  dasherFinish();
  const m = DZ.model, ch = m.root.children, rest = () => { m.rootmin = 0; m.rootmax = DJS.MAX_Y; };
  if (c === 3 || c === 2){ const to = Math.max(0, Math.min(ch.length - 1, DZ.hl + (c === 2 ? 1 : -1))); const moved = to !== DZ.hl; DZ.hl = to; return moved ? 'highlight moved' : 'already at the edge'; }
  if (c === 1){
    const child = ch[DZ.hl];
    DZ.anim = { child, from: slot(child), to: [0, DJS.MAX_Y], t: 0, dur: 0.7, done(){ m.makeRoot(child); rest(); DZ.hl = dasherCentre(); } };
    return 'wrote "' + child.token + '"';
  }
  if (!m.rootTokenPath.length) return 'nothing to undo';
  const child = m.root; m.reparentRoot();
  // dasher-js rebuilds distant parents without their word; restore it from the path
  if (!m.root.token && m.rootTokenPath.length) m.root.token = m.rootTokenPath[m.rootTokenPath.length - 1];
  DZ.anim = { child, from: [0, DJS.MAX_Y], to: slot(child), t: 0, dur: 0.7, done(){ rest(); DZ.hl = Math.max(0, m.root.children.indexOf(child)); } };
  return 'removed "' + child.token + '"';
}
// What a user who wants to write `target` (token array) would imagine next.
function dasherIntent(target){
  dasherFinish();
  const out = dasherTokens();
  for (let i = 0; i < out.length; i++) if (out[i] !== target[i]) return 0;        // wrong word on screen: undo
  const idx = dasherChoices().indexOf(target[out.length]);
  if (idx < 0) return 0;
  return idx === DZ.hl ? 1 : idx < DZ.hl ? 3 : 2;
}
function dasherDraw(cv, accent){
  const r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1, w = Math.round(r.width), h = Math.round(r.height);
  if (!w || !h) return;
  if (cv.width !== w * d || cv.height !== h * d){ cv.width = w * d; cv.height = h * d; }
  const ratio = w < 600 ? 1.4 : 0.95;   // wider boxes than pointer-driven Dasher: the crosshair is not the control here
  if (!DZ.view || DZ.view.width !== w || DZ.view.height !== h || DZ.view.crosshairRatio !== ratio) DZ.view = new DJS.DasherView(w, h, ratio);
  const g = cv.getContext('2d'), m = DZ.model, v = DZ.view;
  g.setTransform(d, 0, 0, d, 0, 0);
  DJS.render(g, m, v, { width: w, height: h }, { mode: 'word', opacityDecay: 0.8 }, null, true);
  const child = DZ.anim ? DZ.anim.child : m.root.children[DZ.hl];
  if (!child || child.parent !== m.root) return;
  const b = m.getNodeDasherBounds(child, m.rootmin, m.rootmax), p1 = v.dasher2Screen(b.y2 - b.y1, b.y1), p2 = v.dasher2Screen(0, b.y2);
  const x = Math.max(2, p1.x), y = Math.max(2, p1.y), y2 = Math.min(h - 2, p2.y);
  g.strokeStyle = accent; g.lineWidth = 4; g.strokeRect(x, y, w - 2 - x, y2 - y);
  g.fillStyle = accent; g.beginPath(); const cy = (y + y2) / 2; g.moveTo(x - 14, cy - 9); g.lineTo(x - 2, cy); g.lineTo(x - 14, cy + 9); g.fill();
}
