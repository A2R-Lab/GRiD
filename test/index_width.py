"""Find products that multiply a batch position or batch count by a per-state size in 32 bits.

``&d_out[k*171500]`` leaves the int range once ``k`` passes 12,522. C++ evaluates a product from the
left, so a ``size_t`` factor protects only the multiplications after it. The scan reads emitted C++
text, walks each product that contains a batch value and reports it when that value meets another
32-bit factor before anything 64-bit has entered the product.
"""
import re
from collections import namedtuple

Site = namedtuple("Site", "line name product function")

_TOKEN = re.compile(r"\s*(?:(//[^\n]*|/\*.*?\*/)|(\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')|([A-Za-z_]\w*)"
                    r"|(\d[\w.']*)|(::|->|<<=?|>>=|<=|>=|==|!=|&&|\|\||\+\+|--|[-+*/%&|^]=|\S))", re.S)
_WIDE_TYPES = {"size_t", "ptrdiff_t", "ssize_t", "int64_t", "uint64_t", "Py_ssize_t"}
_NARROW_TYPES = {"int", "unsigned", "uint32_t", "int32_t", "short", "char", "uint8_t", "uint16_t"}
_OPEN, _CLOSE = {"(": ")", "[": "]", "{": "}"}, {")": "(", "]": "[", "}": "{"}


def tokenize(text):
    """Return ``[(token, line)]`` without comments, string bodies or line continuations."""
    out, pos, line = [], 0, 1
    while True:
        m = _TOKEN.match(text, pos)
        if m is None:
            return out
        tok = m.group(2) and '""' or m.group(3) or m.group(4) or m.group(5)
        start = m.start(m.lastindex)
        line += text.count("\n", pos, start)
        if tok and tok != "\\":
            out.append((tok, line))
        line += text.count("\n", start, m.end())
        pos = m.end()


def _partners(toks):
    pair, stack = {}, []
    for i, t in enumerate(toks):
        if t in _OPEN:
            stack.append(i)
        elif t in _CLOSE:
            while stack and _OPEN[toks[stack[-1]]] != t:
                stack.pop()
            if stack:
                j = stack.pop()
                pair[i], pair[j] = j, i
    return pair


def _wide_names(toks):
    """Names declared (variables, constants or functions) with a 64-bit type and never a 32-bit one."""
    wide, narrow = set(), set()
    for i, t in enumerate(toks[:-1]):
        bag = wide if t in _WIDE_TYPES else narrow if t in _NARROW_TYPES else None
        if bag is not None and re.match(r"[A-Za-z_]\w*$", toks[i + 1]):
            bag.add(toks[i + 1])
    return wide - narrow


class _Scan:
    def __init__(self, text):
        pairs = tokenize(text)
        self.toks, self.lines = [t for t, _ in pairs], [n for _, n in pairs]
        self.pair = _partners(self.toks)
        self.wide = _wide_names(self.toks)

    def factor_left(self, end):
        """Start of the postfix/primary expression ending at token ``end`` (inclusive)."""
        i = end
        while True:
            if self.toks[i] in (")", "]"):
                i = self.pair.get(i, i)
                prev = self.toks[i - 1] if i else ""
                if prev == ">":  # name<...>( ... )
                    j, depth = i - 1, 0
                    while j > 0 and i - j < 64:
                        depth += {">": 1, "<": -1}.get(self.toks[j], 0)
                        if depth == 0:
                            break
                        j -= 1
                    i = j - 1
                elif re.match(r"[A-Za-z_]\w*$|\)$|\]$", prev) and prev not in ("return", "case"):
                    i -= 1
                    continue
            if i >= 2 and self.toks[i - 1] in ("::", ".", "->"):
                i -= 2
                continue
            return i

    def factor_right(self, start):
        """End (inclusive) of the unary/postfix expression starting at token ``start``."""
        i, n = start, len(self.toks)
        while self.toks[i] in ("+", "-", "~", "!", "&", "*"):
            i += 1
        if self.toks[i] == "(" and self.pair[i] + 1 < n and re.match(r"[A-Za-z_]", self.toks[self.pair[i] + 1]):
            inner = set(self.toks[i + 1:self.pair[i]])
            if inner <= (_WIDE_TYPES | _NARROW_TYPES | {"std", "py", "::", "long", "const"}):  # (size_t)x
                return self.factor_right(self.pair[i] + 1)
        while True:
            if self.toks[i] in _OPEN and i in self.pair:
                i = self.pair[i]
            if i + 1 >= n:
                return i
            nxt = self.toks[i + 1]
            if nxt in ("::", ".", "->"):
                i += 2
            elif nxt in ("(", "["):
                i += 1
            elif nxt == "<" and re.match(r"[A-Za-z_]\w*$", self.toks[i]):
                j, depth = i + 1, 0
                while j < n and j - i < 64 and self.toks[j] not in (";", "{", "}"):
                    depth += {"<": 1, ">": -1}.get(self.toks[j], 0)
                    if depth == 0:
                        break
                    j += 1
                if depth == 0 and self.toks[j + 1] in ("(", "::"):
                    i = j + 1
                else:
                    return i
            else:
                return i

    def is_wide(self, a, b):
        """True when the factor in tokens [a, b] certainly has a 64-bit integer type."""
        toks = self.toks[a:b + 1]
        while toks and toks[0] in ("std", "::"):
            toks = toks[1:]
        if not toks:
            return False
        head = toks[0]
        if head in _WIDE_TYPES or head == "sizeof":
            return True
        if head == "static_cast":
            return bool(set(toks[2:toks.index("(")]) & _WIDE_TYPES)
        if head == "(" and ")" in toks[:5] and set(toks[1:toks.index(")")]) & _WIDE_TYPES:  # (size_t)x, (py::ssize_t)x
            return True
        if re.match(r"\d[\d']*[uU]?(ll|LL|l|L)[uU]?$|\d[\d']*(ull|ULL|ul|UL)$", head):
            return True
        if head == "(" and self.pair.get(a) == b:  # a parenthesised sum is wide when one of its terms is
            return any(self.is_wide(i, i) for i in range(a + 1, b))
        if "." in head or head in ("T", "double", "float"):
            return True  # floating arithmetic
        base = re.sub(r"\W.*", "", head)
        if base in self.wide and (len(toks) == 1 or toks[1] in ("<", "(")):
            return True
        return toks[-1] in self.wide and len(toks) > 1

    def cast_before(self, a):
        """Token set of a C-style cast ``(size_t)`` directly before token ``a``, else an empty set."""
        if a > 1 and self.toks[a - 1] == ")" and a - 1 in self.pair:
            inner = set(self.toks[self.pair[a - 1] + 1:a - 1])
            if inner and inner <= (_WIDE_TYPES | _NARROW_TYPES | {"std", "py", "::", "long", "const"}):
                return inner
        return set()

    def product(self, a, b):
        """Follow the factor [a, b] holding a batch value outward; return a narrow product span or None."""
        toks = self.toks
        while True:
            cast = self.cast_before(a)
            if cast & (_WIDE_TYPES | {"long"}):
                return None
            if cast:
                a = self.pair[a - 1]
            lead_wide, start = False, a
            while start > 0 and toks[start - 1] in ("*", "/", "%"):
                left = self.factor_left(start - 2)
                if self.cast_before(left):
                    left = self.pair[left - 1]
                if toks[start - 1] == "*" and left > 0 and toks[left - 1] in (";", "{", "}", "const"):
                    break  # a declaration such as "T *name"
                lead_wide |= self.is_wide(left, start - 2)
                start = left
            if lead_wide:
                return None
            if start != a:
                return start, b
            if b + 1 < len(toks) and toks[b + 1] in ("*", "/", "%"):
                right = self.factor_right(b + 2)
                if self.is_wide(b + 2, right):
                    return None
                if toks[b + 1] == "*":
                    return a, right
            # no product at this level: step out of plain parentheses only
            i = a - 1
            while i >= 0 and toks[i] not in ("(", "[", "{", ";", "}", ",", "?", "=", "<", ">", "==", "return"):
                i = self.pair[i] - 1 if toks[i] in _CLOSE and i in self.pair else i - 1
            if i < 0 or toks[i] != "(" or i not in self.pair:
                return None
            if self.is_wide_sum(i, a, b):
                return None
            if i and (re.match(r"[A-Za-z_]\w*$", toks[i - 1]) and toks[i - 1] != "return" or toks[i - 1] in (">", ")", "]")):
                return None  # a call argument, a cast or an index: the value is converted there
            a, b = i, self.pair[i]

    def is_wide_sum(self, open_, a, b):
        return any(self.is_wide(j, j) for j in range(open_ + 1, self.pair[open_]) if not a <= j <= b)


def _state_index_uses(scan):
    """Tokens that use a variable set from the block index, inside the loop or function that sets it."""
    toks = scan.toks
    for i, t in enumerate(toks):
        if t not in ("blockIdx", "grid_workspace_slot") or toks[i + 1:i + 2] not in (["."], ["("]):
            continue
        j = i
        while j > 0 and toks[j] not in (";", "{", "}", "(") and toks[j] != "=":
            j -= 1
        if toks[j] != "=" or toks[j - 2] not in _NARROW_TYPES | {"auto"}:
            continue
        name, k = toks[j - 1], j
        opener = next((p for p in range(j - 1, max(j - 5, 0), -1) if toks[p] == "("), None)
        if opener is not None:  # for (...) header, then its body
            end = scan.pair[opener]
            end = scan.pair[end + 1] if toks[end + 1] == "{" else next(p for p in range(end, len(toks)) if toks[p] == ";")
        else:
            depth, end = 0, j
            while end < len(toks) and depth >= 0:
                depth += {"{": 1, "}": -1}.get(toks[end], 0)
                end += 1
        for p in range(k, end):
            if toks[p] == name and toks[p - 1] not in (".", "->"):
                yield p


def _counted_loop_uses(scan, batch_names):
    """Tokens that use the counter of ``for (int t = 0; t < batch; ...)`` for a named batch count."""
    toks = scan.toks
    for i in range(len(toks) - 9):
        if toks[i:i + 2] == ["for", "("] and toks[i + 2] in _NARROW_TYPES and toks[i + 4] == "=" and toks[i + 6] == ";" \
                and toks[i + 7] == toks[i + 3] and toks[i + 8] in ("<", "<=") and toks[i + 9] in batch_names:
            close = scan.pair[i + 1]
            end = scan.pair[close + 1] if toks[close + 1] == "{" else close + 1
            while toks[end] not in (";", "}"):
                end = scan.pair[end] + 1 if toks[end] in _OPEN else end + 1
            yield from (p for p in range(close, end) if toks[p] == toks[i + 3] and toks[p - 1] not in (".", "->"))


def _shadowed(scan, p):
    """True when a small ``for (int k = 0; ...)`` loop redeclares the name around token ``p``."""
    toks, name = scan.toks, scan.toks[p]
    i = p
    for _ in range(4000):
        i -= 1
        if i < 3:
            return False
        if toks[i] in _CLOSE and i in scan.pair:
            i = scan.pair[i]
        if toks[i] == "for" and toks[i + 1] == "(" and toks[i + 3] == name:
            close = scan.pair[i + 1]
            end = scan.pair[close + 1] if toks[close + 1] == "{" else None
            if end is None:
                end, q = close, close + 1
                while toks[q] != ";" or q < close:
                    q = scan.pair[q] + 1 if toks[q] in _OPEN else q + 1
                end = q
            if i < p <= end:
                return "blockIdx" not in toks[i:close]
    return False


def narrow_products(text, batch_names=("num_timesteps",), state_index=True):
    """Report 32-bit products of a batch value. ``batch_names`` are counts or positions known by name;
    ``state_index`` adds every variable the text itself sets from the block index."""
    scan = _Scan(text)
    uses = {i for i, t in enumerate(scan.toks) if t in batch_names and scan.toks[i - 1] not in (".", "->")}
    uses |= set(_counted_loop_uses(scan, batch_names))
    if state_index:
        uses |= {p for p in _state_index_uses(scan) if not _shadowed(scan, p)}
    sites, seen = [], set()
    for p in sorted(uses):
        if scan.toks[p + 1:p + 2] == ["("] or scan.toks[p - 1] in _NARROW_TYPES | _WIDE_TYPES:
            continue
        span = scan.product(p, p)
        if span and span not in seen:
            seen.add(span)
            sites.append(Site(scan.lines[p], scan.toks[p], "".join(scan.toks[span[0]:span[1] + 1]), _owner(scan, p)))
    return sites


def _owner(scan, p):
    """Name of the enclosing function, for messages."""
    toks, i, best = scan.toks, p, ""
    while i > 0:
        i -= 1
        if toks[i] in _CLOSE and i in scan.pair:
            i = scan.pair[i]
        elif toks[i] == "{" and i and toks[i - 1] in (")", "const", "noexcept"):
            j = i - 1
            while toks[j] != ")":
                j -= 1
            name = toks[scan.pair[j] - 1]
            if name not in ("if", "for", "while", "switch", "constexpr"):
                best = name
    return best


Expression = namedtuple("Expression", "text name kind function line")


def batch_expressions(text, batch_names=("num_timesteps",)):
    """Every emitted expression that multiplies a batch value, whatever its width: the content of an array
    index, or the longest product elsewhere (a copy length or a pointer offset)."""
    scan = _Scan(text)
    toks, out, seen = scan.toks, [], set()
    uses = {i for i, t in enumerate(toks) if t in batch_names} | {p for p in _state_index_uses(scan) if not _shadowed(scan, p)}
    for p in sorted(uses):
        a, b = p, p
        while True:  # step out of (k), size_t(k), static_cast<size_t>(k) and grow along the product
            if a and toks[a - 1] == "(" and toks[b + 1] == ")" and (
                    toks[a - 2] in _WIDE_TYPES or (toks[a - 2] == ">" and "static_cast" in toks[a - 9:a - 2])):
                a, b = scan.factor_left(b + 1), b + 1
            elif scan.cast_before(a):
                a = scan.pair[a - 1]
            elif toks[b + 1] == "*" and not toks[b + 2] in ("*", "=", ","):
                b = scan.factor_right(b + 2)
            elif a and toks[a - 1] == "*" and toks[a - 2] not in ("*", "T", "const"):
                a = scan.factor_left(a - 2)
            else:
                break
        if "*" not in toks[a:b + 1]:
            continue
        kind = "length"
        i = a - 1
        while i > 0 and toks[i] not in ("[", "(", ";", "{", "}", ","):
            i = scan.pair[i] - 1 if toks[i] in _CLOSE else i - 1
        if toks[i] == "[":
            a, b, kind = i + 1, scan.pair[i] - 1, "index"
        elif toks[p] not in batch_names:
            kind = "offset"
        if (a, b) not in seen:
            seen.add((a, b))
            target = toks[i - 1] if kind == "index" else ""
            if kind == "length" and toks[i] == ",":  # cudaMemcpy(destination, source, length, ...)
                target = next((t for t in toks[i - 8:i][::-1] if t.startswith(("d_", "h_"))), "")
            out.append(Expression(" ".join(toks[a:b + 1]), target, kind, _owner(scan, p), scan.lines[p]))
    return out


def probe_source(text, batch_names=("num_timesteps",)):
    """C++ source that evaluates every expression of ``text`` twice, with the 32-bit variables the header
    declares and with 64-bit ones, on both sides of the batch where 32 bits stop being enough.

    One line per expression: number, elements per state, last good and first bad batch, then the emitted
    and the 64-bit value at each. With CUDA the same functions also run on the GPU.
    """
    constants = dict(re.findall(r"^\s*const(?:expr)? int ([A-Z][A-Z_0-9]*) = (\d+);", text, re.M))
    sites, order = {}, []
    for e in batch_expressions(text, batch_names):
        sites.setdefault(e.text.replace("grid :: ", ""), []).append(e)
    counters = set(batch_names) | set(re.findall(r"(?:int|unsigned)\s+(\w+)\s*=\s*blockIdx", text))
    body, calls = [], []
    for n, (expr, uses) in enumerate(sites.items()):
        names = [t for t, _ in tokenize(expr) if re.match(r"[A-Za-z_]\w*$", t)]
        var = next(t for t in names if t in counters)
        others = sorted(set(names) - {var, "T", "sizeof", "static_cast", "std", "int"} - _WIDE_TYPES - set(constants))
        size_calls = [t for t in others if re.search(r"\bsize_t\s+" + t + r"\s*\(", text)]
        locals_ = [t for t in others if t not in size_calls]
        strides = [t for t in locals_ if t.startswith("stride")]
        entries = [t for t in locals_ if not t.startswith("stride")]
        params = "".join(f", I {t}" for t in strides) + "".join(f", I {t}" for t in entries)
        body.append(f"template <class I> HD long long site{n}(I {var}{params}) {{ return static_cast<long long>({expr}); }}")
        args = ", (I)(3 * NUM_JOINTS)" * len(strides) + ", (I)entry" * len(entries)
        body.append(f"template <class I> HD long long at{n}(long long batch, long long entry) "
                    f"{{ return site{n}<I>((I)batch{args}); }}")
        order.append((expr, uses, bool(entries)))
        last = 1 if uses[0].kind == "length" else 0
        elements = f"(at{n}<long long>(1, 0) - at{n}<long long>(0, 0)) / {'4' if 'sizeof' in names or size_calls else '1'}"
        calls.append(f"    row({n}, {elements}, {int(bool(entries))}, {last}, at{n}<int>, at{n}<long long>);")
        for t in size_calls:
            line = f"template <class T> HD constexpr size_t {t}() {{ return sizeof(T) * 2065386; }}"
            if line not in body:
                body.insert(0, line)
    decl = "\n".join(f"static constexpr int {k} = {v};" for k, v in constants.items())
    cases = "\n".join(f"        case {n}: out[2 * {n}] = at{n}<int>(at[2 * {n}], entry[{n}]); "
                      f"out[2 * {n} + 1] = at{n}<int>(at[2 * {n} + 1], entry[{n}]); break;" for n in range(len(order)))
    source = _PROBE.replace("@DECL@", decl).replace("@SITES@", "\n".join(body)).replace("@CALLS@", "\n".join(calls)) \
                   .replace("@CASES@", cases).replace("@COUNT@", str(len(order)))
    return source, order


_PROBE = r"""// Written by test/index_width.py.
#include <climits>
#include <cstddef>
#include <cstdio>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
typedef float T;
@DECL@
@SITES@
static const int COUNT = @COUNT@;
static long long g_at[2 * COUNT], g_entry[COUNT], g_want[2 * COUNT];
typedef long long (*Eval)(long long, long long);
// `last` is 1 for a count (batch * elements must fit) and 0 for a position (state batch - 1, last entry).
static void row(int n, long long elements, int has_entry, int last, Eval emitted, Eval wide) {
    const long long entry = has_entry ? elements - 1 : 0;
    const long long bad = (INT_MAX - entry) / elements + 1;  // first position whose 32-bit product is out of range
    g_at[2 * n] = bad - 1; g_at[2 * n + 1] = bad; g_entry[n] = entry;
    g_want[2 * n] = wide(bad - 1, entry); g_want[2 * n + 1] = wide(bad, entry);
    printf("host %d %lld %lld %lld %lld %lld %lld %lld\n", n, elements, bad - last, bad + 1 - last,
           emitted(bad - 1, entry), g_want[2 * n], emitted(bad, entry), g_want[2 * n + 1]);
}
#ifdef __CUDACC__
__global__ void probe(const long long *at, const long long *entry, long long *out) {
    switch (blockIdx.x) {
@CASES@
    }
}
#endif
int main() {
@CALLS@
#ifdef __CUDACC__
    long long *at, *entry, *out, got[2 * COUNT];
    if (cudaMalloc(&at, sizeof(g_at)) || cudaMalloc(&entry, sizeof(g_entry)) || cudaMalloc(&out, sizeof(got))) return 2;
    cudaMemset(out, 0xff, sizeof(got));
    cudaMemcpy(at, g_at, sizeof(g_at), cudaMemcpyHostToDevice);
    cudaMemcpy(entry, g_entry, sizeof(g_entry), cudaMemcpyHostToDevice);
    probe<<<COUNT, 1>>>(at, entry, out);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 3;
    if (cudaMemcpy(got, out, sizeof(got), cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
    for (int n = 0; n < COUNT; ++n)
        printf("device %d 0 0 0 %lld %lld %lld %lld\n", n, got[2 * n], g_want[2 * n], got[2 * n + 1], g_want[2 * n + 1]);
#endif
    return 0;
}
"""
