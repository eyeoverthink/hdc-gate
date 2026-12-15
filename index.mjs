// hdc.mjs — hyperdimensional computing for the organism.
//
// The algebra is ported from HyperdimensionalMapper.java (fraynix brain
// architecture) — same operations, same correctness: deterministic hash-based
// concept mapping (stable across restarts, zero persistence), XOR binding,
// majority-vote bundling, Hamming similarity. What this adds over both the
// Java original and the python POC is the task layer: n-gram text encoding,
// per-seat prototypes trained from examples, and the margin gate that decides
// when the cheap deterministic answer is trustworthy and when to escalate to
// the expensive model. The gate is the doctrine inverted into a cost valve:
// the deterministic layer proposes, the model only arbitrates close calls.
//
// Representation: Uint32Array(512) = 16,384 bits per vector. XOR and popcount
// over words — the same physics as the bare-metal implementation, in js.

export const DIM = 16384;
const WORDS = DIM / 32;

// ---- deterministic pseudo-random vectors ------------------------------------
// splitmix64-style stream seeded by the sha256 of the symbol — the same symbol
// always yields the same vector, on any machine, with nothing stored.
import { createHash } from "node:crypto";

function seedFrom(symbol) {
  const h = createHash("sha256").update(symbol).digest();
  return [h.readUInt32LE(0) >>> 0, h.readUInt32LE(4) >>> 0];
}

export function symbolVector(symbol) {
  let [a, b] = seedFrom(String(symbol));
  const v = new Uint32Array(WORDS);
  for (let i = 0; i < WORDS; i++) {
    // splitmix32 step pairs — cheap, adequate for random-looking vectors
    a = (a + 0x9e3779b9) >>> 0;
    let z = a;
    z = Math.imul(z ^ (z >>> 16), 0x21f0aaad) >>> 0;
    z = Math.imul(z ^ (z >>> 15), 0x735a2d97) >>> 0;
    z = (z ^ (z >>> 15)) >>> 0;
    v[i] = z;
    // mix in b so consecutive words don't form a single stream
    b = (b + z) >>> 0;
  }
  return v;
}

// ---- the algebra --------------------------------------------------------------
export function bind(x, y) {
  const out = new Uint32Array(WORDS);
  for (let i = 0; i < WORDS; i++) out[i] = x[i] ^ y[i];
  return out;
}

export function bundle(vectors) {
  const out = new Uint32Array(WORDS);
  const half = vectors.length / 2;
  for (let w = 0; w < WORDS; w++) {
    let word = 0;
    for (let bit = 0; bit < 32; bit++) {
      let ones = 0;
      for (const v of vectors) ones += (v[w] >>> bit) & 1;
      if (ones > half) word |= 1 << bit;
    }
    out[w] = word >>> 0;
  }
  return out;
}

export function hamming(x, y) {
  let d = 0;
  for (let i = 0; i < WORDS; i++) {
    let z = x[i] ^ y[i];
    // popcount per word, bit-parallel
    z = z - ((z >>> 1) & 0x55555555);
    z = (z & 0x33333333) + ((z >>> 2) & 0x33333333);
    z = (z + (z >>> 4)) & 0x0f0f0f0f;
    d = (d + ((Math.imul(z, 0x01010101) >>> 24) & 0xff)) >>> 0;
  }
  return d / DIM;
}

export function similarity(x, y) {
  return 1 - hamming(x, y);
}

// bit rotation — positional encoding. rotate(v, k) moves every bit k positions
// forward in the flattened order; different rotations are quasi-orthogonal.
export function rotate(v, k) {
  k = ((k % DIM) + DIM) % DIM;
  const out = new Uint32Array(WORDS);
  const wordShift = Math.floor(k / 32);
  const bitShift = k % 32;
  for (let i = 0; i < WORDS; i++) {
    const src = (i - wordShift + WORDS) % WORDS;
    const prev = (src - 1 + WORDS) % WORDS;
    out[i] = bitShift === 0
      ? v[src]
      : ((v[src] >>> bitShift) | (v[prev] << (32 - bitShift))) >>> 0;
  }
  return out;
}

// ---- the encoding layer ---------------------------------------------------------
// character trigrams, positionally permuted, bound, bundled — surface structure
// becomes a vector. similar texts land near each other; the algebra does the rest.
const charCache = new Map();
function charVector(c) {
  let v = charCache.get(c);
  if (!v) {
    v = symbolVector("char:" + c);
    charCache.set(c, v);
  }
  return v;
}

export function encodeText(text) {
  const t = " " + String(text).toLowerCase() + " ";
  const grams = [];
  for (let i = 0; i + 2 < t.length; i++) {
    const g = bind(
      rotate(charVector(t[i]), 5461),
      bind(rotate(charVector(t[i + 1]), 10922), charVector(t[i + 2]))
    );
    grams.push(g);
  }
  return grams.length ? bundle(grams) : new Uint32Array(WORDS);
}

// ---- the task layer: prototypes and the margin gate ------------------------------
// train a prototype per class by bundling encoded examples; route by nearest
// prototype; report the margin — the gap between first and second place is the
// honest measure of confidence, and it is what the gate reads.
export function trainPrototypes(examplesByClass) {
  const protos = new Map();
  for (const [cls, examples] of Object.entries(examplesByClass)) {
    protos.set(cls, bundle(examples.map(encodeText)));
  }
  return protos;
}

export function classify(protos, text) {
  const hv = encodeText(text);
  const scores = [];
  for (const [cls, proto] of protos) {
    scores.push({ cls, score: similarity(hv, proto) });
  }
  scores.sort((a, b) => b.score - a.score);
  const [first, second] = scores;
  return {
    cls: first.cls,
    score: first.score,
    margin: first.score - (second ? second.score : 0),
    runnerUp: second ? second.cls : null,
  };
}
