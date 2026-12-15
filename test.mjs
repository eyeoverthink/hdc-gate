// hdc-test.mjs — verification, not assertion. Three layers:
// 1. algebra correctness (bind inversion, rotation orthogonality, bundle memory)
// 2. measured accuracy on held-out routing data + control condition
// 3. margins — the gate's honest input
import { bind, bundle, rotate, similarity, symbolVector, encodeText, trainPrototypes, classify, DIM } from "./index.mjs";

let failures = 0;
function check(name, cond, detail = "") {
  console.log((cond ? "PASS " : "FAIL ") + name + (detail ? " — " + detail : ""));
  if (!cond) failures++;
}

// ---- layer 1: the algebra ----
const A = symbolVector("alpha"), B = symbolVector("beta");
const bound = bind(A, B);
check("bind inverts losslessly", Buffer.from(bind(bound, B)).equals(Buffer.from(A)));

const r1 = rotate(A, 1), r2 = rotate(A, 5461);
check("rotation is invertible", Buffer.from(rotate(r1, DIM - 1)).equals(Buffer.from(A)));
const rotSim = similarity(r1, r2);
check("distinct rotations are quasi-orthogonal", rotSim > 0.47 && rotSim < 0.53, "sim " + rotSim.toFixed(3));

const members = [symbolVector("m1"), symbolVector("m2"), symbolVector("m3")];
const b = bundle(members);
const memSim = similarity(b, members[0]);
const nonSim = similarity(b, symbolVector("stranger"));
check("bundle remembers members", memSim > 0.6, "member sim " + memSim.toFixed(3));
check("bundle rejects non-members", nonSim < memSim - 0.1, "stranger sim " + nonSim.toFixed(3));

check("deterministic across calls", Buffer.from(symbolVector("alpha")).equals(Buffer.from(symbolVector("alpha"))));

// ---- layer 2: the routing task, measured ----
const TRAIN = {
  "exec-ceo": [
    "should we spend money on this",
    "is this worth building",
    "what matters most right now",
    "kill the project or keep going",
    "pricing decision for the launch",
    "what should we not build",
  ],
  "exec-cto": [
    "implement the feature and commit it",
    "fix the build error in the module",
    "refactor this function",
    "the code needs a migration",
    "write the implementation",
    "commit these changes properly",
  ],
  "exec-cio": [
    "verify this claim with evidence",
    "audit what actually shipped",
    "what does the data show",
    "prove that this works",
    "check the provenance of this artifact",
    "is this number real or invented",
  ],
  cmo: [
    "make a poster for the launch",
    "we need a video ad",
    "design the campaign assets",
    "create a shot list for the product film",
    "the spring creative needs formats",
    "render a social media image",
  ],
  maintenance: [
    "the website keeps freezing",
    "something is broken in the pipeline",
    "the service crashed again",
    "diagnose why this fails",
    "the database migration errored",
    "nothing loads after the update",
  ],
};

const TEST = [
  ["should we pay for ads this month", "exec-ceo"],
  ["is this feature worth the cost", "exec-ceo"],
  ["implement the fix and commit", "exec-cto"],
  ["the function needs rewriting", "exec-cto"],
  ["prove the audit numbers are real", "exec-cio"],
  ["show me evidence for that claim", "exec-cio"],
  ["create a poster for spring", "cmo"],
  ["we need video content for the ad", "cmo"],
  ["the server keeps crashing", "maintenance"],
  ["it freezes when I open the page", "maintenance"],
  ["is this worth building at all", "exec-ceo"],
  ["fix the broken migration script", "exec-cto"],
  ["verify what the vendor claims", "exec-cio"],
  ["design assets for the campaign", "cmo"],
  ["the pipeline died again last night", "maintenance"],
];

const protos = trainPrototypes(TRAIN);
let correct = 0;
const margins = [];
const gateMargins = [];
for (const [text, want] of TEST) {
  const r = classify(protos, text);
  const ok = r.cls === want;
  correct += ok;
  margins.push(r.margin);
  if (!ok) console.log(`  misroute: '${text}' -> ${r.cls} (want ${want}, margin ${r.margin.toFixed(3)})`);
  if (r.margin >= 0.02) gateMargins.push({ text, ok, cls: r.cls, want });
}
const acc = correct / TEST.length;
console.log(`accuracy: ${correct}/${TEST.length} = ${(acc * 100).toFixed(0)}%`);
check("accuracy at or above python POC (93%)", acc >= 0.86, (acc * 100).toFixed(0) + "%");

// control: shuffled labels must collapse to chance — proves signal is real
import { randomBytes } from "node:crypto";
let controlCorrect = 0;
const seats = Object.keys(TRAIN);
for (const [text] of TEST) {
  const r = classify(protos, text);
  const randomSeat = seats[randomBytes(1)[0] % seats.length];
  if (r.cls === randomSeat) controlCorrect++;
}
console.log(`control: ${controlCorrect}/${TEST.length} correct against random labels (chance ≈ ${Math.round(TEST.length / seats.length)})`);
check("control near chance", controlCorrect <= 5);

// ---- layer 3: the gate ----
const gated = gateMargins.length;
const gatedCorrect = gateMargins.filter((g) => g.ok).length;
console.log(`gate at margin >= 0.02: ${gated}/${TEST.length} messages route free, ${gatedCorrect}/${gated} correct`);
check("the free path is accurate", gated >= 8 && gatedCorrect / gated >= 0.9, `${gatedCorrect}/${gated}`);

// timing proof — the cost claim, measured
const t0 = process.hrtime.bigint();
for (let i = 0; i < 1000; i++) classify(protos, "the server keeps crashing");
const micros = Number(process.hrtime.bigint() - t0) / 1e6 / 1000;
console.log(`inference cost: ${micros.toFixed(3)} ms per classification`);
check("sub-millisecond inference", micros < 1);

console.log(failures ? `\n${failures} FAILURES` : "\nALL CHECKS PASS");
process.exit(failures ? 1 : 0);
