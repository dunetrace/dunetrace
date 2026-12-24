/**
 * `matches` patterns for policy conditions.
 *
 * Policies are written once and run in both SDKs, so a pattern is Python `re`
 * syntax. This parses it, refuses the shapes that backtrack catastrophically
 * (matching runs inside the agent's process, and neither engine has a timeout),
 * and compiles the equivalent JavaScript RegExp. Syntax JavaScript has no
 * equivalent for throws: a policy that would silently match something else is
 * refused instead.
 *
 * The screen is a port of the Python SDK's `policies/regex_safety.py`; see that
 * module for the reasoning. tests/policy-parity.test.ts holds the two together.
 *
 * One known difference: `\w`, `\d` and `\b` are ASCII-only here.
 */

/** Characters a node can start with; null means "could be any". */
type First = [number, number][] | null;

type Node =
  | { t: "set"; first: First }
  | { t: "empty" }                          // anchors
  | { t: "assert"; body: Node[] }
  | { t: "group"; body: Node[] }
  | { t: "ref" }
  | { t: "alt"; alts: Node[][] }
  | { t: "repeat"; lo: number; hi: number; body: Node[] };

const DIGIT: [number, number][] = [[0x30, 0x39]];
const WORD: [number, number][] = [[0x30, 0x39], [0x41, 0x5a], [0x5f, 0x5f], [0x61, 0x7a]];
const SPACE: [number, number][] = [[0x09, 0x0d], [0x20, 0x20]];
const CLASSES: Record<string, First> = { d: DIGIT, w: WORD, s: SPACE, D: null, W: null, S: null };
const CONTROL: Record<string, number> = { a: 7, f: 12, n: 10, r: 13, t: 9, v: 11 };

/** `{,n}` means `{0,n}` in Python; to JavaScript it is literal text. */
const QUANTIFIER = /^(?:[*+?]|\{(\d*),(\d*)\}|\{(\d+)\})/;

class Parser {
  private i = 0;
  private out = "";
  flags = "";

  constructor(private readonly src: string) {}

  parse(): { nodes: Node[]; source: string } {
    // Global flags are only legal at the very start: (?i), (?im), ...
    for (let m; (m = /^\(\?([a-zA-Z]+)\)/.exec(this.src.slice(this.i))); this.i += m[0].length) {
      for (const f of m[1]) {
        if ("ims".includes(f)) {
          if (!this.flags.includes(f)) this.flags += f;
        } else if (!"au".includes(f)) {
          throw new Error(`the inline flag (?${f}) has no JavaScript equivalent`);
        }
      }
    }
    const nodes = this.alternation();
    if (this.i < this.src.length) throw new Error("unbalanced parenthesis");
    return { nodes, source: this.out };
  }

  private alternation(): Node[] {
    const alts: Node[][] = [this.sequence()];
    while (this.src[this.i] === "|") {
      this.i += 1;
      this.out += "|";
      alts.push(this.sequence());
    }
    if (alts.length === 1) return alts[0];
    // As Python's parser does: factor out a common prefix, and turn an
    // alternation of single characters into one class.
    const prefix: Node[] = [];
    while (alts.every(a => a.length > 0 && JSON.stringify(a[0]) === JSON.stringify(alts[0][0]))) {
      prefix.push(alts[0][0]);
      for (const a of alts) a.shift();
    }
    const single = alts.map(a => (a.length === 1 && a[0].t === "set" ? a[0].first : null));
    if (single.every((f): f is [number, number][] => f !== null)) {
      return [...prefix, { t: "set", first: single.flat() }];
    }
    return [...prefix, { t: "alt", alts }];
  }

  private sequence(): Node[] {
    const nodes: Node[] = [];
    while (this.i < this.src.length && this.src[this.i] !== "|" && this.src[this.i] !== ")") {
      const node = this.atom();
      if (node) nodes.push(this.quantified(node));
    }
    return nodes;
  }

  private quantified(node: Node): Node {
    const m = QUANTIFIER.exec(this.src.slice(this.i));
    if (!m) return node;
    if (node.t === "empty") throw new Error("nothing to repeat");
    let lo: number;
    let hi: number;
    if (m[0] === "*") [lo, hi] = [0, Infinity];
    else if (m[0] === "+") [lo, hi] = [1, Infinity];
    else if (m[0] === "?") [lo, hi] = [0, 1];
    else if (m[3] !== undefined) lo = hi = Number(m[3]);
    else [lo, hi] = [Number(m[1] || 0), m[2] ? Number(m[2]) : Infinity];
    this.i += m[0].length;
    this.out += m[0].startsWith("{,") ? `{0,${m[2]}}` : m[0];
    const next = this.src[this.i];
    if (next === "?") {
      this.i += 1;
      this.out += "?";
    } else if (next === "+") {
      throw new Error("possessive quantifiers have no JavaScript equivalent");
    } else if (QUANTIFIER.test(this.src.slice(this.i))) {
      throw new Error("multiple repeat");
    }
    return { t: "repeat", lo, hi, body: [node] };
  }

  private atom(): Node | null {
    const c = this.src[this.i];
    if (c === "(") return this.group();
    if (c === "[") return this.charClass();
    if (c === "\\") return this.escape();
    if (QUANTIFIER.test(this.src.slice(this.i))) throw new Error("nothing to repeat");
    this.i += 1;
    if (c === ".") return this.emit(".", { t: "set", first: null });
    if (c === "^") return this.emit("^", { t: "empty" });
    if (c === "$") {
      // Python's $ also matches just before a final newline.
      return this.emit(this.flags.includes("m") ? "$" : "(?=\\n?(?![\\s\\S]))", { t: "empty" });
    }
    // A brace or bracket that is literal in Python must stay literal here.
    const literal = "{}]".includes(c) ? `\\${c}` : c;
    return this.emit(literal, { t: "set", first: point(c.charCodeAt(0)) });
  }

  private emit(js: string, node: Node): Node {
    this.out += js;
    return node;
  }

  private group(): Node | null {
    const rest = this.src.slice(this.i);
    const comment = /^\(\?#[^)]*\)/.exec(rest);
    if (comment) {
      this.i += comment[0].length;
      return null;
    }
    const back = /^\(\?P=(\w+)\)/.exec(rest);
    if (back) {
      this.i += back[0].length;
      return this.emit(`\\k<${back[1]}>`, { t: "ref" });
    }
    const open = /^\((?:\?(?::|=|!|<=|<!|P<([A-Za-z_]\w*)>)|(?!\?))/.exec(rest);
    if (!open) throw new Error(`"${rest.slice(0, 4)}" has no JavaScript equivalent`);
    this.i += open[0].length;
    this.out += open[1] ? `(?<${open[1]}>` : open[0];
    const body = this.alternation();
    if (this.src[this.i] !== ")") throw new Error("missing ), unterminated subpattern");
    this.i += 1;
    this.out += ")";
    return /^\(\?<?[=!]/.test(open[0]) ? { t: "assert", body } : { t: "group", body };
  }

  private charClass(): Node {
    let first: First = [];
    this.i += 1;
    this.out += "[";
    if (this.src[this.i] === "^") {
      this.i += 1;
      this.out += "^";
      first = null;
    }
    const add = (f: First): void => { first = first === null || f === null ? null : [...first, ...f]; };
    for (let start = true; ; start = false) {
      const c = this.src[this.i];
      if (c === undefined) throw new Error("unterminated character set");
      if (c === "]" && !start) break;
      const lo = this.classItem();
      // "a-z", but not the literal hyphen in "a-]" or "a-" at the end.
      if (this.src[this.i] === "-" && this.src[this.i + 1] !== "]" && this.src[this.i + 1] !== undefined) {
        this.i += 1;
        this.out += "-";
        const hi = this.classItem();
        if (typeof lo !== "number" || typeof hi !== "number" || hi < lo) throw new Error("bad character range");
        add([[lo, hi]]);
      } else {
        add(typeof lo === "number" ? point(lo) : lo);
      }
    }
    this.i += 1;
    this.out += "]";
    return { t: "set", first };
  }

  /** One member of a class: its code point, or the set of a \d-style escape. */
  private classItem(): number | First {
    const c = this.src[this.i];
    if (c !== "\\") {
      this.i += 1;
      this.out += c === "]" || c === "[" ? `\\${c}` : c;
      return c.charCodeAt(0);
    }
    const e = this.src[this.i + 1];
    if (e === "b") {
      this.i += 2;
      this.out += "\\b";
      return 8;
    }
    return this.commonEscape();
  }

  private escape(): Node {
    const e = this.src[this.i + 1];
    const anchor = { b: "\\b", B: "\\B", A: "(?<![\\s\\S])", Z: "(?![\\s\\S])" }[e ?? ""];
    if (anchor) {
      this.i += 2;
      return this.emit(anchor, { t: "empty" });
    }
    const ref = /^\\([1-9]\d?)/.exec(this.src.slice(this.i));
    if (ref) {
      this.i += ref[0].length;
      return this.emit(`(?:${ref[0]})`, { t: "ref" });
    }
    const v = this.commonEscape();
    return { t: "set", first: typeof v === "number" ? point(v) : v };
  }

  private commonEscape(): number | First {
    const rest = this.src.slice(this.i);
    const e = rest[1];
    if (e === undefined) throw new Error("bad escape (end of pattern)");
    const hex = /^\\(?:x([0-9a-fA-F]{2})|u([0-9a-fA-F]{4}))/.exec(rest);
    if (hex) return this.point(hex[0].length, parseInt(hex[1] ?? hex[2], 16));
    if (e in CLASSES) {
      this.i += 2;
      this.out += `\\${e}`;
      return CLASSES[e];
    }
    if (e in CONTROL) return this.point(2, CONTROL[e]);
    if (/^\\0(?![0-7])/.test(rest)) return this.point(2, 0);
    if (/[A-Za-z0-9]/.test(e)) throw new Error(`bad escape \\${e}`);
    this.i += 2;
    this.out += `\\${e}`;
    return e.charCodeAt(0);
  }

  private point(consumed: number, code: number): number {
    this.i += consumed;
    this.out += `\\u${code.toString(16).padStart(4, "0")}`;
    return code;
  }
}

function point(code: number): [number, number][] {
  return [[code, code]];
}

const NESTED =
  "it nests one unbounded quantifier (*, + or {n,}) inside another, as in (a+)+, " +
  "which can take exponential time on a non-matching input. Drop the inner or the " +
  "outer quantifier: (a+)+ is a+";
const AMBIGUOUS =
  "it repeats an alternation whose branches can match the same next character, as " +
  "in (a|aa)+, which can take exponential time on a non-matching input. Make the " +
  "branches start differently, or match the union with one character class";

/** Port of `_scan`: `depth` counts enclosing unbounded repeats, `follow` is what
 *  can come next, `repeating` says whether an enclosing repeat can iterate. */
function scan(nodes: Node[], ic: boolean, depth: number, follow: First, repeating: boolean): string | null {
  for (let i = 0; i < nodes.length; i++) {
    const node = nodes[i];
    const after = withFollow(nodes.slice(i + 1), follow, ic);
    let risk: string | null = null;
    if (node.t === "repeat") {
      const inner = depth + (node.hi === Infinity ? 1 : 0);
      if (inner > 1) return NESTED;
      risk = node.hi > 1
        ? scan(node.body, ic, inner, union(firstOf(node.body, ic).first, after), true)
        : scan(node.body, ic, inner, after, repeating);
    } else if (node.t === "group") {
      risk = scan(node.body, ic, depth, after, repeating);
    } else if (node.t === "assert") {
      risk = scan(node.body, ic, depth, [], false);
    } else if (node.t === "alt") {
      if (repeating) {
        const firsts = node.alts.map(a => withFollow(a, after, ic));
        if (firsts.some((a, x) => firsts.some((b, y) => y > x && overlap(a, b)))) return AMBIGUOUS;
      }
      for (const alt of node.alts) risk = risk ?? scan(alt, ic, depth, after, repeating);
    }
    if (risk) return risk;
  }
  return null;
}

function withFollow(nodes: Node[], follow: First, ic: boolean): First {
  const { first, nullable } = firstOf(nodes, ic);
  return nullable ? union(first, follow) : first;
}

function firstOf(nodes: Node[], ic: boolean): { first: First; nullable: boolean } {
  let acc: First = [];
  for (const node of nodes) {
    const { first, nullable } = firstOfNode(node, ic);
    acc = union(acc, first);
    if (!nullable) return { first: acc, nullable: false };
  }
  return { first: acc, nullable: true };
}

function firstOfNode(node: Node, ic: boolean): { first: First; nullable: boolean } {
  switch (node.t) {
    case "set": return { first: fold(node.first, ic), nullable: false };
    case "empty":
    case "assert": return { first: [], nullable: true };
    case "group": return firstOf(node.body, ic);
    case "ref": return { first: null, nullable: true };
    case "alt": {
      const parts = node.alts.map(a => firstOf(a, ic));
      return { first: parts.reduce<First>((a, p) => union(a, p.first), []), nullable: parts.some(p => p.nullable) };
    }
    case "repeat": {
      const body = firstOf(node.body, ic);
      return { first: body.first, nullable: node.lo === 0 || body.nullable };
    }
  }
}

function union(a: First, b: First): First {
  return a === null || b === null ? null : [...a, ...b];
}

function fold(first: First, ic: boolean): First {
  const letters: [number, number][] = [[0x41, 0x5a], [0x61, 0x7a]];
  if (!ic || first === null || !letters.some(l => overlap(first, [l]))) return first;
  return [...first, ...letters];
}

function overlap(a: First, b: First): boolean {
  if (a === null || b === null) return true;
  return a.some(([lo1, hi1]) => b.some(([lo2, hi2]) => lo1 <= hi2 && lo2 <= hi1));
}

/** Compile a policy pattern. Throws an Error saying what is wrong with it. */
export function compilePolicyRegex(pattern: string): RegExp {
  const parser = new Parser(pattern);
  const { nodes, source } = parser.parse();
  const re = new RegExp(source, parser.flags);
  const risk = scan(nodes, parser.flags.includes("i"), 0, [], false);
  if (risk) throw new Error(`refused: ${risk}`);
  return re;
}
