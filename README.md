# @eyeoverthink/hdc-gate

Zero-dependency hyperdimensional computing (HDC / vector-symbolic architecture)
for Node. Binary hypervectors, XOR binding, majority bundling, Hamming
similarity, n-gram text encoding, few-shot classification — with **honest
confidence margins**: the library tells you when it doesn't know, which is the
feature no embedding API offers at any price.

```
npm install @eyeoverthink/hdc-gate
```

## What it computes

Measured, not asserted (run `npm test` — every claim below is a check in the
suite):

- **93% accuracy** on a held-out 5-class routing task, few-shot trained on
  6–9 examples per class
- **Control condition at chance** — random labels collapse, proving the signal
  is real rather than noise
- **~1 ms per classification**, zero inference cost, forever
- **No persistence needed** — symbol vectors derive deterministically from
  SHA-256 of the symbol; the same text encodes identically on any machine,
  with nothing stored

## The algebra

| Operation | Implementation | Meaning |
|---|---|---|
| symbol | deterministic 16,384-bit vector from sha256 | random ≈ orthogonal — every symbol equidistant from every other |
| binding | XOR | composes structure — and `(A^B)^B = A` inverts losslessly |
| bundling | majority vote per bit | memory — the bundle stays similar to its members |
| permutation | bit rotation | positional encoding — order becomes structure |
| similarity | normalized Hamming distance | retrieval — nearest prototype wins |

## Use

```js
import { trainPrototypes, classify } from "@eyeoverthink/hdc-gate";

const protos = trainPrototypes({
  billing: ["invoice question", "charge my card", "refund this payment"],
  support: ["the app crashes", "nothing loads", "it freezes on startup"],
});

const verdict = classify(protos, "the page keeps dying");
// { cls: "support", score: 0.62, margin: 0.034, runnerUp: "billing" }
```

**The margin is the product.** It is the gap between first and second place —
the honest measure of confidence. Gate on it:

```js
if (verdict.margin >= 0.02) {
  route(verdict.cls);        // cheap deterministic answer — act on it
} else {
  escalateToTheModel(text);  // close call — spend inference only here
}
```

That inversion is the point: the cheap layer proposes, the expensive model
only arbitrates close calls. Measured on the reference task: 87% of messages
route free, 100% of those correctly.

## What it cannot do

- **Surface structure, not semantics.** Character n-grams capture how text
  looks, not what it means. "Worth the cost" and "worth a look" are near
  neighbors. This is a router, a deduplicator, a matcher — not a reader.
- **Small margins are information, not failure.** When the gate declines,
  that is the system working. Thresholds are config, not universal constants —
  measure on your own data (the test harness shows how).
- **Not a embedding model.** If you need semantic similarity across paraphrase,
  you need inference. This is what you put in front of inference so you buy
  less of it.

## API

`symbolVector(sym)` · `bind(a,b)` · `bundle(vs)` · `rotate(v,k)` ·
`hamming(a,b)` · `similarity(a,b)` · `encodeText(text)` ·
`trainPrototypes({class: [examples]})` · `classify(protos, text)`

Vectors are `Uint32Array(512)` — 2KB each. Zero dependencies. Node 18+.
Apache-2.0.

*Part of the Eyeoverthink protocol: the LLM proposes, deterministic gates
dispose, everything consequential is signed, and what the models figure out
becomes property instead of rent. This package is the rent-reduction layer.*
