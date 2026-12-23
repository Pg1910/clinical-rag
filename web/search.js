"use strict";

/* The word search of clinical_rag/retrieval.py and text.py, for the online copy, which has no server.
   data/words.json holds how rare each word is over all records. */

const STOPWORDS = new Set(("a about after also an and any are as at be been before being both but by can did do doctor does during each for from had has have he her hers him his how i if in into is it its me my of on or other our patient patients she so some such than that the their them then there these they this those to very was we were what when where which while who whom why will with would you your").split(" "));
const NUMBER_WORDS = {one: "1", two: "2", three: "3", four: "4", five: "5", six: "6", seven: "7", eight: "8", nine: "9", ten: "10", eleven: "11", twelve: "12", thirteen: "13", fourteen: "14", fifteen: "15", sixteen: "16", seventeen: "17", eighteen: "18", nineteen: "19", twenty: "20", thirty: "30", forty: "40", fifty: "50", sixty: "60", seventy: "70", eighty: "80", ninety: "90"};
const ENDINGS = [["ations", "", 4], ["ation", "", 4], ["ments", "", 4], ["ment", "", 4], ["ingly", "", 4], ["ings", "", 4], ["ies", "y", 2], ["ing", "", 4],
  ["edly", "", 4], ["ed", "", 3], ["ly", "", 4], ["sses", "ss", 2], ["es", "", 4], ["s", "", 3]];
const TENS = /\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ](one|two|three|four|five|six|seven|eight|nine)\b/g;

function stem(w) {
  for (const [end, add, keep] of ENDINGS) {
    if (w.endsWith(end) && w.length - end.length >= keep && !(end === "s" && /(ss|us|is)$/.test(w))) {
      w = w.slice(0, w.length - end.length) + add;
      break;
    }
  }
  return w.length > 4 && w.endsWith("e") ? w.slice(0, -1) : w;
}

function wordsOf(text) {
  const plain = text.toLowerCase().replace(/’/g, "'").replace(/[–—]/g, "-").replace(TENS, (_, a, b) => String(+NUMBER_WORDS[a] + +NUMBER_WORDS[b]));
  const out = [];
  for (let w of plain.match(/[a-z]+|\d+(?:[.,]\d+)*/g) || []) {
    w = NUMBER_WORDS[w] || w;
    if (/^\d/.test(w)) out.push(w.replace(/,/g, "").replace(/\.+$/, ""));
    else if (!STOPWORDS.has(w) && w.length > 1) out.push(stem(w));
  }
  return out;
}

let rarity = null;

/** The passages of this patient that fit the question best (BM25). The clinical note counts a little more. */
async function findPassages(patient, question, most = 3) {
  rarity ||= await get("words");
  const { idf, length, k1, b } = rarity;
  const asked = wordsOf(question);
  const scored = patient.passages.map((p) => {
    const words = wordsOf(p.text), count = {};
    for (const w of words) count[w] = (count[w] || 0) + 1;
    let score = 0;
    for (const w of asked) if (count[w]) score += (idf[w] || 0) * (count[w] * (k1 + 1)) / (count[w] + k1 * (1 - b + (b * words.length) / length));
    return { id: p.id, text: p.text, score: score * (p.id[0] === "N" ? 1.2 : 1) };
  });
  return scored.filter((p) => p.score > 0).sort((x, y) => y.score - x.score).slice(0, most);
}
