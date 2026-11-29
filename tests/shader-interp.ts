/**
 * Tiny interpreter for the WGSL / GLSL ES subset that src/rpn/codegen.ts emits
 * (functions, structs, let / var / typed declarations, if / for / switch,
 * vector arithmetic with swizzles, mat3 * vec3, the builtins used by the
 * generated helpers). It runs the GENERATED SOURCE TEXT in plain Node so the
 * emitted map() / map_owner() / map_prim() can be checked against the CPU RPN
 * evaluators without a GPU. Float64 arithmetic; not a general shader parser.
 */

type Vec = number[] & { __v?: true };
interface Mat { m: number[] } // 3x3 column-major
type Struct = { [k: string]: Value } & { __s: string };
export type Value = number | boolean | Vec | Mat | Struct | Value[];

type Lang = 'wgsl' | 'glsl';
type Tok = { t: 'id' | 'num' | 'op'; v: string };

function tokenize(src: string): Tok[] {
  const out: Tok[] = [];
  const s = src.replace(/\/\/[^\n]*/g, '');
  const re = /\s*(?:([A-Za-z_][A-Za-z0-9_]*)|((?:\d+\.\d*|\.\d+|\d+)(?:e[+-]?\d+)?[uif]?)|(->|==|!=|<=|>=|&&|\|\||\+\+|--|\+=|-=|\*=|\/=|<<|>>|[-+*/%<>=!(){}[\],;:.?@&|^~]))/gy;
  let m: RegExpExecArray | null;
  let last = 0;
  while ((m = re.exec(s))) {
    last = re.lastIndex;
    if (m[1]) out.push({ t: 'id', v: m[1] });
    else if (m[2]) out.push({ t: 'num', v: m[2] });
    else if (m[3]) out.push({ t: 'op', v: m[3] });
    else break;
  }
  if (s.slice(last).trim()) throw new Error(`tokenize: stuck at ${JSON.stringify(s.slice(last, last + 40))}`);
  return out;
}

type Expr = (f: Frame) => Value;
type Stmt = (f: Frame) => number; // 0 normal, 1 return, 2 break, 3 continue
interface Frame { vars: Map<string, Value>; ret: Value }
interface FnDef { params: string[]; body: Stmt }

const GLSL_TYPES = new Set(['float', 'int', 'uint', 'bool', 'vec2', 'vec3', 'vec4', 'mat3', 'void']);
const VEC_CTORS: Record<string, number> = { vec2f: 2, vec3f: 3, vec4f: 4, vec2: 2, vec3: 3, vec4: 4 };
const SW = 'xyzw', SWC = 'rgba';

const isVec = (x: Value): x is Vec => Array.isArray(x);
const isMat = (x: Value): x is Mat => typeof x === 'object' && x !== null && 'm' in x && !Array.isArray(x);
const clone = (x: Value): Value => {
  if (Array.isArray(x)) return x.slice() as Vec;
  if (typeof x === 'object' && x !== null && '__s' in x) return { ...(x as Struct) };
  return x;
};
const num = (x: Value): number => {
  if (typeof x === 'number') return x;
  if (typeof x === 'boolean') return x ? 1 : 0;
  throw new Error(`expected scalar, got ${JSON.stringify(x)}`);
};
function map2(a: Value, b: Value, f: (x: number, y: number) => number): Value {
  if (isVec(a) && isVec(b)) {
    if (a.length !== b.length) throw new Error('vector size mismatch');
    return a.map((x, i) => f(x, b[i])) as Vec;
  }
  if (isVec(a)) { const y = num(b); return a.map((x) => f(x, y)) as Vec; }
  if (isVec(b)) { const x = num(a); return b.map((y) => f(x, y)) as Vec; }
  return f(num(a), num(b));
}
const map1 = (a: Value, f: (x: number) => number): Value => (isVec(a) ? (a.map(f) as Vec) : f(num(a)));
const map3 = (a: Value, b: Value, c: Value, f: (x: number, y: number, z: number) => number): Value => {
  const n = isVec(a) ? a.length : isVec(b) ? b.length : isVec(c) ? c.length : 0;
  if (!n) return f(num(a), num(b), num(c));
  const at = (v: Value, i: number) => (isVec(v) ? v[i] : num(v));
  return Array.from({ length: n }, (_, i) => f(at(a, i), at(b, i), at(c, i))) as Vec;
};
const vlen = (v: Value) => (isVec(v) ? Math.sqrt(v.reduce((s, x) => s + x * x, 0)) : Math.abs(num(v)));

const BUILTINS: Record<string, (a: Value[]) => Value> = {
  min: (a) => map2(a[0], a[1], Math.min),
  max: (a) => map2(a[0], a[1], Math.max),
  abs: (a) => map1(a[0], Math.abs),
  sqrt: (a) => map1(a[0], Math.sqrt),
  length: (a) => vlen(a[0]),
  dot: (a) => (a[0] as Vec).reduce((s, x, i) => s + x * (a[1] as Vec)[i], 0),
  clamp: (a) => map3(a[0], a[1], a[2], (x, lo, hi) => Math.min(Math.max(x, lo), hi)),
  smoothstep: (a) => map3(a[0], a[1], a[2], (e0, e1, x) => {
    const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  }),
  select: (a) => (a[2] ? a[1] : a[0]),
  u32: (a) => Math.trunc(num(a[0])) >>> 0, uint: (a) => Math.trunc(num(a[0])) >>> 0,
  i32: (a) => Math.trunc(num(a[0])) | 0, int: (a) => Math.trunc(num(a[0])) | 0,
  f32: (a) => num(a[0]), float: (a) => num(a[0]),
  mat3x3f: (a) => ({ m: a.map(num) }), mat3: (a) => ({ m: a.map(num) }),
};

export interface ShaderProgram {
  call(name: string, ...args: Value[]): Value;
  has(name: string): boolean;
}

/**
 * Parse `source` and bind `globals` (e.g. the parameter array as an array of
 * 4-element arrays, or host hook identifiers). Unknown identifiers throw at run time.
 */
export function loadShader(source: string, lang: Lang, globals: Record<string, Value> = {}): ShaderProgram {
  const toks = tokenize(source);
  let i = 0;
  const peek = (k = 0) => toks[i + k];
  const isOp = (v: string, k = 0) => peek(k)?.t === 'op' && peek(k).v === v;
  const isId = (v: string, k = 0) => peek(k)?.t === 'id' && peek(k).v === v;
  const next = () => toks[i++];
  const expect = (v: string) => {
    const t = next();
    if (!t || t.v !== v) throw new Error(`expected '${v}' got '${t?.v}' near token ${i}: ${toks.slice(i - 5, i + 5).map((x) => x.v).join(' ')}`);
    return t;
  };
  const ident = () => {
    const t = next();
    if (t?.t !== 'id') throw new Error(`expected identifier, got '${t?.v}'`);
    return t.v;
  };
  const structs = new Map<string, string[]>();
  const fns = new Map<string, FnDef>();
  const consts = new Map<string, Expr>();
  const isType = (k = 0) => peek(k)?.t === 'id' && (GLSL_TYPES.has(peek(k).v) || structs.has(peek(k).v));

  // WGSL type: name, or name<...> (skipped)
  const skipType = () => {
    ident();
    if (isOp('<')) { let depth = 0; do { const t = next(); if (t.v === '<') depth++; else if (t.v === '>') depth--; } while (depth > 0); }
  };
  const skipAttrs = () => {
    while (isOp('@')) { next(); ident(); if (isOp('(')) { let d = 0; do { const t = next(); if (t.v === '(') d++; else if (t.v === ')') d--; } while (d > 0); } }
  };

  // ------------------------------------------------------------ expressions
  const lookup = (name: string): Expr => (f) => {
    const v = f.vars.get(name);
    if (v !== undefined) return v;
    if (name in globals) return globals[name];
    const c = consts.get(name);
    if (c) return c(f);
    throw new Error(`undefined identifier ${name}`);
  };
  const callFn = (name: string, args: Value[]): Value => {
    const def = fns.get(name);
    if (def) {
      const fr: Frame = { vars: new Map(), ret: 0 };
      def.params.forEach((p, k) => fr.vars.set(p, clone(args[k])));
      const r = def.body(fr);
      if (r !== 1) throw new Error(`function ${name} did not return`);
      return fr.ret;
    }
    if (name in VEC_CTORS) {
      const n = VEC_CTORS[name];
      const flat: number[] = [];
      for (const a of args) if (isVec(a)) flat.push(...a); else flat.push(num(a));
      if (flat.length === 1) return new Array(n).fill(flat[0]) as Vec;
      if (flat.length !== n) throw new Error(`${name}: ${flat.length} components`);
      return flat as Vec;
    }
    const sf = structs.get(name);
    if (sf) {
      const o = { __s: name } as Struct;
      sf.forEach((fname, k) => { o[fname] = clone(args[k]); });
      return o;
    }
    const b = BUILTINS[name];
    if (b) return b(args);
    throw new Error(`unknown function ${name}`);
  };

  const primary = (): Expr => {
    const t = next();
    if (t.t === 'num') {
      const v = Number(t.v.replace(/[uif]$/, ''));
      return () => v;
    }
    if (t.t === 'op' && t.v === '(') { const e = expr(); expect(')'); return e; }
    if (t.t === 'id') {
      if (t.v === 'true') return () => true;
      if (t.v === 'false') return () => false;
      if (isOp('(')) {
        next();
        const args: Expr[] = [];
        while (!isOp(')')) { args.push(expr()); if (isOp(',')) next(); }
        expect(')');
        const name = t.v;
        return (f) => callFn(name, args.map((a) => a(f)));
      }
      return lookup(t.v);
    }
    throw new Error(`unexpected token '${t.v}'`);
  };
  const postfix = (): Expr => {
    let e = primary();
    for (;;) {
      if (isOp('.')) {
        next();
        const field = ident();
        const base = e;
        e = (f) => {
          const v = base(f);
          if (isVec(v)) {
            const idx = [...field].map((ch) => (SW.includes(ch) ? SW.indexOf(ch) : SWC.indexOf(ch)));
            if (idx.some((k) => k < 0 || k >= v.length)) throw new Error(`bad swizzle .${field}`);
            return idx.length === 1 ? v[idx[0]] : (idx.map((k) => v[k]) as Vec);
          }
          const sv = (v as Struct)[field];
          if (sv === undefined) throw new Error(`no field ${field}`);
          return sv;
        };
      } else if (isOp('[')) {
        next();
        const ix = expr();
        expect(']');
        const base = e;
        e = (f) => {
          const arr = base(f) as Value[];
          const k = num(ix(f));
          if (!(k >= 0 && k < arr.length)) throw new Error(`index ${k} out of range ${arr.length}`);
          return arr[k];
        };
      } else return e;
    }
  };
  const unary = (): Expr => {
    if (isOp('-')) { next(); const e = unary(); return (f) => map1(e(f), (x) => -x); }
    if (isOp('!')) { next(); const e = unary(); return (f) => !e(f); }
    return postfix();
  };
  const BIN: [string[], (a: Value, b: Value, op: string) => Value][] = [
    [['||'], (a, b) => !!a || !!b],
    [['&&'], (a, b) => !!a && !!b],
    [['==', '!='], (a, b, op) => (op === '==' ? num(a) === num(b) : num(a) !== num(b))],
    [['<', '>', '<=', '>='], (a, b, op) => {
      const x = num(a), y = num(b);
      return op === '<' ? x < y : op === '>' ? x > y : op === '<=' ? x <= y : x >= y;
    }],
    [['+', '-'], (a, b, op) => map2(a, b, op === '+' ? (x, y) => x + y : (x, y) => x - y)],
    [['*', '/', '%'], (a, b, op) => {
      if (op === '*' && isMat(a) && isVec(b)) {
        const m = a.m;
        return [0, 1, 2].map((r) => m[r] * b[0] + m[3 + r] * b[1] + m[6 + r] * b[2]) as Vec;
      }
      return map2(a, b, op === '*' ? (x, y) => x * y : op === '/' ? (x, y) => x / y : (x, y) => x % y);
    }],
  ];
  const binary = (level: number): Expr => {
    if (level >= BIN.length) return unary();
    let e = binary(level + 1);
    const [ops, fn] = BIN[level];
    while (peek()?.t === 'op' && ops.includes(peek().v)) {
      const op = next().v;
      const a = e, b = binary(level + 1);
      if (op === '&&') e = (f) => !!a(f) && !!b(f);
      else if (op === '||') e = (f) => !!a(f) || !!b(f);
      else e = (f) => fn(a(f), b(f), op);
    }
    return e;
  };
  const expr = (): Expr => {
    const c = binary(0);
    if (isOp('?')) {
      next();
      const a = expr();
      expect(':');
      const b = expr();
      return (f) => (c(f) ? a(f) : b(f));
    }
    return c;
  };

  // ------------------------------------------------------------ statements
  const assignTo = (target: string, field: string | null, op: string, rhs: Expr): Stmt => (f) => {
    let v = rhs(f);
    const cur = f.vars.get(target);
    if (cur === undefined) throw new Error(`assignment to undeclared ${target}`);
    if (field) {
      const s = cur as Struct;
      if (op !== '=') v = map2(s[field], v, opFn(op));
      s[field] = clone(v);
    } else {
      if (op !== '=') v = map2(cur, v, opFn(op));
      f.vars.set(target, clone(v));
    }
    return 0;
  };
  const opFn = (op: string): ((x: number, y: number) => number) => {
    switch (op) {
      case '+=': return (x, y) => x + y;
      case '-=': return (x, y) => x - y;
      case '*=': return (x, y) => x * y;
      default: return (x, y) => x / y;
    }
  };
  const declare = (name: string, e: Expr): Stmt => (f) => { f.vars.set(name, clone(e(f))); return 0; };

  /** Declaration or assignment / increment without the trailing ';' (also used in for headers). */
  const simple = (): Stmt => {
    if (isId('let') || isId('var') || isId('const')) {
      next();
      const name = ident();
      if (isOp(':')) { next(); skipType(); }
      expect('=');
      return declare(name, expr());
    }
    if (lang === 'glsl' && isType() && peek(1)?.t === 'id') {
      next();
      const name = ident();
      expect('=');
      return declare(name, expr());
    }
    if (isId('const') && lang === 'glsl') { next(); return simple(); }
    const target = ident();
    let field: string | null = null;
    if (isOp('.')) { next(); field = ident(); }
    if (isOp('++') || isOp('--')) {
      const d = next().v === '++' ? 1 : -1;
      return (f) => { f.vars.set(target, num(f.vars.get(target)!) + d); return 0; };
    }
    const op = next().v;
    if (!['=', '+=', '-=', '*=', '/='].includes(op)) throw new Error(`unexpected '${op}' in statement`);
    return assignTo(target, field, op, expr());
  };

  const block = (): Stmt => {
    expect('{');
    const body: Stmt[] = [];
    while (!isOp('}')) body.push(statement());
    expect('}');
    return seq(body);
  };
  const seq = (body: Stmt[]): Stmt => (f) => {
    for (const s of body) { const r = s(f); if (r) return r; }
    return 0;
  };

  const statement = (): Stmt => {
    if (isOp('{')) return block();
    if (isOp(';')) { next(); return () => 0; }
    if (isId('return')) {
      next();
      if (isOp(';')) { next(); return () => 1; }
      const e = expr();
      expect(';');
      return (f) => { f.ret = e(f); return 1; };
    }
    if (isId('break')) { next(); expect(';'); return () => 2; }
    if (isId('continue')) { next(); expect(';'); return () => 3; }
    if (isId('if')) {
      next(); expect('(');
      const c = expr();
      expect(')');
      const a = statement();
      let b: Stmt | null = null;
      if (isId('else')) { next(); b = statement(); }
      return (f) => (c(f) ? a(f) : b ? b(f) : 0);
    }
    if (isId('for')) {
      next(); expect('(');
      const init = simple(); expect(';');
      const c = expr(); expect(';');
      const upd = simple(); expect(')');
      const body = statement();
      return (f) => {
        init(f);
        for (let guard = 0; c(f); upd(f)) {
          if (++guard > 1e6) throw new Error('runaway loop');
          const r = body(f);
          if (r === 1) return 1;
          if (r === 2) break;
        }
        return 0;
      };
    }
    if (isId('switch')) {
      next();
      const sel = expr(); // parenthesized
      expect('{');
      const cases: { v: number | null; body: Stmt[] }[] = [];
      while (!isOp('}')) {
        let v: number | null = null;
        if (isId('case')) { next(); const t = next(); v = Number(t.v.replace(/[uif]$/, '')); }
        else { expect('default'); }
        expect(':');
        const body: Stmt[] = [];
        while (!isId('case') && !isId('default') && !isOp('}')) body.push(statement());
        cases.push({ v, body });
      }
      expect('}');
      const fallthrough = lang === 'glsl';
      return (f) => {
        const s = num(sel(f));
        let k = cases.findIndex((c) => c.v === s);
        if (k < 0) k = cases.findIndex((c) => c.v === null);
        if (k < 0) return 0;
        for (; k < cases.length; k++) {
          const r = seq(cases[k].body)(f);
          if (r === 2) return 0;
          if (r) return r;
          if (!fallthrough) return 0;
        }
        return 0;
      };
    }
    const s = simple();
    expect(';');
    return s;
  };

  // ------------------------------------------------------------ top level
  while (i < toks.length) {
    skipAttrs();
    if (isId('struct')) {
      next();
      const name = ident();
      expect('{');
      const fields: string[] = [];
      while (!isOp('}')) {
        if (lang === 'wgsl') {
          skipAttrs();
          fields.push(ident()); expect(':'); skipType();
          if (isOp(',')) next();
        } else {
          next(); fields.push(ident()); expect(';');
        }
      }
      expect('}');
      if (isOp(';')) next();
      structs.set(name, fields);
      continue;
    }
    if (isId('fn')) {
      next();
      const name = ident();
      expect('(');
      const params: string[] = [];
      while (!isOp(')')) { skipAttrs(); params.push(ident()); expect(':'); skipType(); if (isOp(',')) next(); }
      expect(')');
      if (isOp('->')) { next(); skipAttrs(); skipType(); }
      const def: FnDef = { params, body: () => 0 };
      fns.set(name, def);
      def.body = block();
      continue;
    }
    if (isId('var') && lang === 'wgsl') {
      // module-scope binding: var<storage, read> NAME: array<vec4f>;
      next();
      if (isOp('<')) { while (!isOp('>')) next(); next(); }
      const name = ident(); expect(':'); skipType(); expect(';');
      if (!(name in globals)) throw new Error(`missing global ${name}`);
      continue;
    }
    if (isId('const') && lang === 'wgsl') {
      next();
      const name = ident();
      if (isOp(':')) { next(); skipType(); }
      expect('=');
      consts.set(name, expr());
      expect(';');
      continue;
    }
    if (isId('uniform') && lang === 'glsl') {
      while (!isOp(';')) next();
      next();
      continue;
    }
    if (lang === 'glsl' && (isType() || isId('const'))) {
      if (isId('const')) next();
      next(); // return / value type
      if (isOp('[')) { while (!isOp(']')) next(); next(); }
      const name = ident();
      if (isOp('(')) {
        next();
        const params: string[] = [];
        while (!isOp(')')) {
          if (isId('in') || isId('out') || isId('inout')) next();
          next(); params.push(ident());
          if (isOp(',')) next();
        }
        expect(')');
        const def: FnDef = { params, body: () => 0 };
        fns.set(name, def);
        def.body = block();
      } else {
        expect('=');
        consts.set(name, expr());
        expect(';');
      }
      continue;
    }
    throw new Error(`unexpected top-level token '${peek().v}'`);
  }

  return {
    has: (name) => fns.has(name),
    call: (name, ...args) => callFn(name, args),
  };
}

/** Parameter array (Float32Array of vec4s) as interpreter values. */
export function vec4Array(params: Float32Array | null): Value[] {
  if (!params) return [];
  const out: Value[] = [];
  for (let k = 0; k < params.length; k += 4) out.push([params[k], params[k + 1], params[k + 2], params[k + 3]] as Vec);
  return out;
}
