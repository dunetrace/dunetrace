/** Model prices, from the table the Python SDK owns (see pricing-table.ts). */

import { DEFAULT_PRICE, PRICES, VENDOR_PREFIXES } from "./pricing-table.js";

const KEYS_LONGEST_FIRST = Object.keys(PRICES).sort((a, b) => b.length - a.length);

function pricePerMillion(model: string): readonly [number, number] {
  let m = model.toLowerCase().trim();
  const vendor = VENDOR_PREFIXES.find(p => m.startsWith(p));
  if (vendor) m = m.slice(vendor.length);
  if (m.startsWith("meta-llama-")) m = m.slice("meta-".length);
  // A key counts only on token boundaries: "gpt-4.5" is not "gpt-4".
  for (const key of KEYS_LONGEST_FIRST) {
    for (let at = m.indexOf(key); at !== -1; at = m.indexOf(key, at + 1)) {
      const end = at + key.length;
      if ((at === 0 || "/.:".includes(m[at - 1])) && (end === m.length || "-:@".includes(m[end]))) {
        return PRICES[key];
      }
    }
  }
  return DEFAULT_PRICE;
}

/** Estimated USD cost of one LLM call. Reasoning tokens are already part of
 *  `completionTokens` in what providers report. */
export function estimateCost(model: string, promptTokens: number, completionTokens: number): number {
  const [input, output] = pricePerMillion(model);
  return (promptTokens * input + completionTokens * output) / 1_000_000;
}
