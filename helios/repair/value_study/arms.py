"""The arms of PLAN.md as spliced token ids. No GPU, no Lean.

locate()     finds the fence, the proof start and every matched proof line in an attempt's stored output ids
build_arms() turns located attempts into requests: what is kept (token slices), or a new text prompt
"""
import difflib, hashlib, re
import numpy as np

SPLICED = ("none", "prefix", "block", "back", "swap", "random")   # continue from kept token ids
TEXT = ("feedback", "think_prefix")                               # a new prompt; the model writes everything
NOTHINK = ("nt_fresh", "nt_prompt")                               # no-thinking fresh attempts, per target (amendment 2)                                # a new prompt; the model writes everything
asc = lambda s: re.sub(r"[^\x21-\x7e]", "", s)                     # visible ASCII, as in choose.py and prep_local.py

def pieces_of(tok): return np.array([tok.decode([i]) for i in range(len(tok))], dtype=object)

_hide = lambda m: re.sub(r"[^\n]", " ", m.group())          # comments become spaces, so positions are kept

def statement_end(block):
    """Offset in the block of the first line after the main (last) theorem's ':= by', or (None, reason).
    Line counts of the stored statement are not used: for lemma targets they don't match the block's layout.
    Attempts that write their own helper proofs before the theorem are rejected, since a 'no proof yet' cut doesn't exist."""
    t = re.sub(r"--[^\n]*", _hide, re.sub(r"/-.*?-/", _hide, block, flags=re.S))
    th = list(re.finditer(r"(?m)^[ \t]*(?:theorem|lemma)\s", t))
    if not th: return None, "no theorem in the block"
    if len(th) > 1: return None, "helper theorem before the main one"
    if re.search(r"(?m)^[ \t]*(?:noncomputable\s+)?(?:def|instance|abbrev)\s", t[: th[-1].start()]): return None, "helper definition before the main theorem"
    depth = 0
    for m in re.finditer(r":=|[(\[{⟨]|[)\]}⟩]|\n[ \t]*\n", t[th[-1].end():]):
        g = m.group()
        if g in "([{⟨": depth += 1
        elif g in ")]}⟩": depth -= 1
        elif g == ":=" and depth == 0:
            i = th[-1].end() + m.end(); y = re.match(r"\s*by\b", t[i:])
            if not y: continue                     # a 'let x := ...' inside the statement
            j = i + y.end(); nl = t.find("\n", j)
            if nl < 0 or t[j:nl].strip(): return None, "proof starts on the statement's line"
            return nl + 1, None
    return None, "no ':= by' after the statement"

def locate(output_ids, code, err_line, n_stmt, pieces, back_lines=3):
    """(dict, None) or (None, reason). The line mapping and the LOCAL and BACK cuts are prep_local.local_cut's."""
    pc = pieces[np.asarray(output_ids)].tolist(); text = "".join(pc)
    blocks = list(re.finditer(r"```lean4?\n(.*?)```", text, re.S))
    if not blocks: return None, "no lean block"
    b = blocks[-1]; b0, b1 = b.start(1), b.end(1); bl = b.group(1).split("\n")
    starts = np.cumsum([0] + [len(x) + 1 for x in bl])[:-1] + b0
    lens = np.array([len(p) for p in pc]); ends = np.cumsum(lens) - 1; ts = ends - lens + 1
    tline = np.searchsorted(starts, ends, side="right") - 1; inb = (ends >= b0) & (ends < b1)
    hit = lambda ch: (lambda h: int(h[0]) if len(h) else None)(np.flatnonzero(ts == ch))
    fence = hit(b.start(0))
    if fence is None: return None, "fence not on a token boundary"
    cl = code.split("\n"); c2b = {}
    for tag, i1, i2, j1, _ in difflib.SequenceMatcher(None, [asc(x) for x in cl], [asc(x) for x in bl], autojunk=False).get_opcodes():
        if tag == "equal": c2b.update({i1 + t: j1 + t for t in range(i2 - i1)})
    ci = err_line - 1
    if ci < n_stmt: return None, "error in statement lines"
    if ci not in c2b or not asc(cl[ci]): return None, "error line not in model block"
    body = [c2b[i] for i in range(n_stmt, len(cl)) if i in c2b and asc(cl[i]) and (inb & (tline == c2b[i])).any()]
    if c2b[ci] not in body: return None, "error line has no tokens"
    k = body.index(c2b[ci])
    at = [hit(starts[j]) for j in body]
    if at[k] is None: return None, "LOCAL cut not on a token boundary"
    if k < back_lines: return None, "error less than back_lines proof lines in"
    if at[k - back_lines] is None: return None, "BACK cut not on a token boundary"
    e, why = statement_end(b.group(1))
    if e is None: return None, why
    ps = hit(b0 + e)
    if ps is None: return None, "proof start not on a token boundary"
    if ps > at[k - back_lines]: return None, "BACK cut before the proof start"
    return dict(fence=fence, proof_start=ps, line_at=at, err_index=k, cut_local=at[k], cut_back=at[k - back_lines]), None

def _rng(*key): return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8], "little"))

def seed_of(rid): return int.from_bytes(hashlib.sha256(rid.encode()).digest()[:4], "little") & 0x7FFFFFFF

def build_arms(E, stage, back_lines=3):
    """E: attempts with attempt, target, ids_file and 'loc' (from locate). Adds nothing random that isn't keyed by stage and
    attempt, so a rerun gives the same requests. Returns {(attempt, arm): {"kept": [[ids_file, a, b], ...]}}."""
    by_t = {}
    for e in E: by_t.setdefault(e["target"], []).append(e)
    out = {}
    for e in E:
        L, f, n = e["loc"], e["ids_file"], e["attempt"]
        out[n, "none"] = {"kept": [[f, L["fence"], L["proof_start"]]]}
        out[n, "prefix"] = {"kept": [[f, L["fence"], L["cut_back"]]]}
        out[n, "block"] = {"kept": [[f, 0, L["proof_start"]]]}
        out[n, "back"] = {"kept": [[f, 0, L["cut_back"]]]}
        others = sorted((o for o in by_t[e["target"]] if o["attempt"] != n), key=lambda o: o["attempt"])
        if others:
            o = others[_rng(stage, n, "swap").integers(len(others))]
            out[n, "swap"] = {"kept": [[o["ids_file"], 0, o["loc"]["fence"]], [f, L["fence"], L["cut_back"]]], "donor": o["attempt"]}
        usable = [k for k in range(L["err_index"] + 1) if L["line_at"][k] is not None and L["line_at"][k] >= L["proof_start"]]
        if usable:      # a cut after the error is hopeless (amendment 2), so RANDOM is uniform over the lines up to the error line
            k = usable[_rng(stage, n, "random").integers(len(usable))]
            out[n, "random"] = {"kept": [[f, 0, L["line_at"][k]]], "line": k, "lines_kept_before_error": L["err_index"] - k}
    return out

def kept_ids(kept, load):
    ids = []
    for f, a, b in kept: ids += load(f)[a:b].tolist()
    return ids

def chat_suffix(tok):
    """What the chat template puts after the user's text when a reply is requested."""
    return tok.apply_chat_template([{"role": "user", "content": "@@X@@"}], tokenize=False, add_generation_prompt=True).split("@@X@@")[1]

def think_prefix_prompt(prompt_text, partial, suffix):
    assert prompt_text.endswith(suffix), "prompt does not end with the chat template's suffix"
    return (prompt_text[: -len(suffix)] + "\n\nHere is the beginning of a proof. Lean reported no error in these lines. "
            "Your proof must start with exactly these lines and then complete the proof.\n\n```lean4\n" + partial.rstrip("\n") + "\n```" + suffix)

def feedback_prompt(prompt_text, model_output, err_str, template, suffix, tok):
    """The correction round's prompt (choose.py): the original prompt, the failed answer, the error message."""
    assert prompt_text.endswith(suffix)
    turn = tok.apply_chat_template([{"role": "user", "content": "@@U@@"}, {"role": "assistant", "content": "@@A@@"}, {"role": "user", "content": "@@F@@"}],
                                   tokenize=False, add_generation_prompt=True)
    mid = turn.split("@@U@@")[1].split("@@A@@"); tail = mid[1].split("@@F@@") 
    return prompt_text[: -len(suffix)] + mid[0] + model_output + tail[0] + template.format(prev_round_num=0, error_message_for_prev_round=err_str, informal_prefix="") + tail[1]

def nt_header(statement):
    """The opening of the answer the prompt asks for: import, statement, no proof."""
    s = re.sub(r"(:=\s*(?:by)?)\s*sorry\s*$", r"\1", statement.rstrip()).rstrip()
    s = s if re.search(r":=\s*by$", s) else re.sub(r":=$", ":= by", s)
    return "import Mathlib\n\n" + s + "\n"

def nt_prompts(prompt_text, statement, suffix):
    assert prompt_text.endswith(suffix)
    h = nt_header(statement)
    return {"nt_fresh": (prompt_text + "```lean4\n" + h, "```lean4\n" + h),          # (prompt, what is already in the answer)
            "nt_prompt": (prompt_text[: -len(suffix)] + "\n\nDo not write any analysis or explanation. Output only the Lean 4 code block." + suffix, "")}
