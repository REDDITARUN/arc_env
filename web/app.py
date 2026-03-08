#!/usr/bin/env python3
"""ARC Collective — Web UI v4

Fixes: task data always in prompt, thinking filtered, grid static, full-width.
"""
from __future__ import annotations
import json, os, re, time
from typing import Any, Optional, Generator
import gradio as gr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from arc_collab_env.models import ArcCollabAction, AGENT_TOOLS
from arc_collab_env.server.arc_collab_environment import ArcCollabEnvironment
from arc_collab_env.server.task_loader import list_task_ids, format_task_for_agents
from arc_collab_env.server.prompts import AGENT_PROMPTS

try:
    from openai import OpenAI; HAS_OPENAI = True
except ImportError: HAS_OPENAI = False

ARC_COLORS = {0:"#0d0d0d",1:"#0074D9",2:"#FF4136",3:"#2ECC40",4:"#FFDC00",
              5:"#AAAAAA",6:"#F012BE",7:"#FF851B",8:"#7FDBFF",9:"#870C25"}
AGENT_CLR = {"vision":"#00f0ff","reasoner":"#b967ff","coder":"#00ff41","environment":"#555"}
AGENT_TAG = {"vision":"VIS","reasoner":"RSN","coder":"COD","environment":"ENV"}
PHASE_SYM = {"perceive":">>","discuss":"<>","plan":"##","execute":"!!","verify":"??"}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&display=swap');
* { font-family: 'JetBrains Mono', monospace !important; }
.gradio-container { background:#0a0a0f !important; max-width:100% !important; padding:8px !important; }
h1,h2,h3,h4,label,.label-wrap,span { color:#c0c0c0 !important; }
.convo-box { background:#0d0f14; border:1px solid #1a1f2e; border-radius:6px;
    padding:8px; max-height:520px; overflow-y:auto; font-size:12px; line-height:1.5; }
.convo-box::-webkit-scrollbar { width:5px; }
.convo-box::-webkit-scrollbar-thumb { background:#1a1f2e; border-radius:3px; }
.msg { padding:3px 0; border-bottom:1px solid #111318; }
.msg-tag { display:inline-block; font-weight:700; font-size:11px; padding:1px 5px;
    border-radius:3px; margin-right:5px; letter-spacing:0.5px; }
.msg-content { color:#b0b8c8; font-size:12px; white-space:pre-wrap; word-break:break-word; }
.msg-reward { font-size:11px; float:right; font-weight:600; }
.msg-reward.pos { color:#00ff41; } .msg-reward.neg { color:#ff4136; }
.ph { padding:3px 10px; border-radius:3px; font-size:11px; font-weight:600;
    letter-spacing:1px; border:1px solid #1a1f2e; display:inline-block; margin:1px; }
.ph-active { background:#00ff4118; border-color:#00ff41; color:#00ff41; }
.ph-done { background:#1a1f2e; color:#555; } .ph-pending { color:#333; border-color:#1a1f2e; }
.panel { background:#0d0f14; border:1px solid #1a1f2e; border-radius:6px; padding:6px 10px; font-size:11px; }
.tool-chip { display:inline-block; padding:1px 6px; border-radius:3px; font-size:10px; margin:1px; border:1px solid; }
.neon-green { color:#00ff41 !important; } .neon-cyan { color:#00f0ff !important; }
.neon-purple { color:#b967ff !important; } .neon-red { color:#ff4136 !important; }
.typing-cursor { display:inline-block; width:6px; height:12px; background:#00ff41;
    animation:blink .7s infinite; vertical-align:text-bottom; margin-left:2px; }
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0} }
"""

# ── LLM ──────────────────────────────────────────────────────────────────
AGENT_CFG = {
    "vision":   {"model":"qwen3-vl-4b-thinking","base_url":"http://localhost:8001/v1",
                 "api_key":"none","temperature":0.7,"max_tokens":512,"fmt":"qwen3"},
    "reasoner": {"model":"phi4-mini-reasoning","base_url":"http://localhost:8002/v1",
                 "api_key":"none","temperature":0.7,"max_tokens":512,"fmt":"phi4"},
    "coder":    {"model":"glm-4.7-flash","base_url":"http://localhost:8003/v1",
                 "api_key":"none","temperature":0.7,"max_tokens":512,"fmt":"glm4"},
}
LLM_CLIENTS: dict[str, OpenAI] = {}

def init_clients():
    global LLM_CLIENTS
    if not HAS_OPENAI: return
    for aid, cfg in AGENT_CFG.items():
        try: LLM_CLIENTS[aid] = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"])
        except: pass

def model_alive(aid):
    if aid not in LLM_CLIENTS: return False
    try: LLM_CLIENTS[aid].models.list(); return True
    except: return False

def strip_think(text):
    """Extract the answer after </think>. If no close tag, extract last meaningful paragraph from thinking."""
    # Has completed think block → return what's after it
    m = re.match(r"<think>[\s\S]*?</think>\s*([\s\S]*)", text)
    if m:
        answer = m.group(1).strip()
        if answer:
            return answer
    # Remove any completed think blocks
    cleaned = re.sub(r"<think>[\s\S]*?</think>\s*", "", text).strip()
    if cleaned:
        return cleaned
    # No </think> tag — model ran out of tokens mid-think
    # Extract the last substantive paragraph from the thinking as a fallback
    inner = re.sub(r"<think>\s*", "", text).strip()
    if inner:
        paragraphs = [p.strip() for p in inner.split("\n\n") if p.strip()]
        if paragraphs:
            return paragraphs[-1][:500]
    return text.replace("<think>", "").replace("</think>", "").strip()[:500]

def format_with_thinking(text, streaming=True):
    """Clean up any residual think tags. With thinking off, this is mostly passthrough."""
    clean = re.sub(r"</?think>\s*", "", text)
    clean = re.sub(r"^/nothink\s*", "", clean)
    return _esc(clean.strip())


def _build_prompt(aid, session_obj, conversation, phase):
    """Build prompt with arc-judge style staged input.

    Stage 1 (perceive): Training examples ONLY — no test input.
    Stage 2 (discuss/plan): Training + test input REVEALED + agreed interpretation.
    Stage 3 (execute/verify): Training + test + rule + checklist.
    Always: both decoded (color names) and encoded (numeric) formats.
    """
    from arc_collab_env.server.task_loader import format_training_only, format_test_input

    cfg = AGENT_CFG[aid]
    fmt = cfg["fmt"]
    system = AGENT_PROMPTS.get(aid, "You are a helpful agent.")

    # --- Stage-dependent task context (like arc-judge) ---
    if phase == "perceive":
        # Stage 1: Training ONLY — force agents to focus on the rule
        task_block = format_training_only(session_obj.task_data, session_obj.obs.task_id)
        stage_inst = {
            "vision": (
                "STAGE 1: UNDERSTANDING\n"
                "Study the training input→output pairs above in BOTH decoded (color names) and encoded (numbers) formats.\n"
                "Describe: What objects/patterns exist? How do they change? Are there color changes, spatial moves, "
                "reflections, rotations, tiling, scaling, fills? Does the grid change size?\n"
                "Be specific — cite (row, col) coordinates and color names."
            ),
            "reasoner": (
                "STAGE 1: UNDERSTANDING\n"
                "Based on the training pairs, form a hypothesis about the transformation rule.\n"
                "Be precise: describe exactly what happens to each cell/region.\n"
                "Verify your rule against ALL training examples. If it fails any, revise."
            ),
            "coder": (
                "STAGE 1: UNDERSTANDING\n"
                "Look at the training pairs. What computational pattern do you see?\n"
                "Think about array operations: copy, tile, rotate, mask, fill, scale."
            ),
        }.get(aid, "Analyze the training examples.")

    elif phase in ("discuss", "plan"):
        # Stage 2: REVEAL test input + pass agreed interpretation
        training = format_training_only(session_obj.task_data, session_obj.obs.task_id)
        test = format_test_input(session_obj.task_data)
        task_block = f"{training}\n\n{test}"
        if phase == "discuss":
            stage_inst = {
                "vision": "STAGE 2: DISCUSSION\nEvaluate proposed rules. Do they match ALL training examples? Vote (VOTE_FOR: R1) or challenge.",
                "reasoner": "STAGE 2: DISCUSSION\nPropose a formal rule with propose_rule. Or vote for existing rules. Be specific and testable.",
                "coder": "STAGE 2: DISCUSSION\nEvaluate if proposed rules are implementable. Vote or suggest corrections.",
            }.get(aid, "Discuss and vote on the transformation rule.")
        else:
            agreed = session_obj.phase_summary or "No formal agreement yet."
            stage_inst = (
                f"STAGE 2: PLANNING\n"
                f"AGREED INTERPRETATION:\n{agreed}\n\n"
                f"Create a NUMBERED CHECKLIST of specific steps to transform the test input into the output.\n"
                f"Each step should be concrete enough to implement mechanically."
            )

    else:  # execute, verify
        # Stage 3: Full context + rule + checklist
        training = format_training_only(session_obj.task_data, session_obj.obs.task_id)
        test = format_test_input(session_obj.task_data)
        task_block = f"{training}\n\n{test}"
        agreed = session_obj.phase_summary or "No formal agreement."
        if phase == "execute":
            stage_inst = {
                "coder": (
                    f"STAGE 3: EXECUTION\n"
                    f"AGREED RULE:\n{agreed}\n\n"
                    f"Write Python code: def transform(input_grid) -> output_grid.\n"
                    f"Use numpy. Store the test output in variable `result`.\n"
                    f"IMPORTANT: Use test_on_train FIRST to verify your code against ALL training examples."
                ),
                "reasoner": f"STAGE 3: EXECUTION\nAGREED RULE:\n{agreed}\n\nReview the coder's output. Does it match the rule?",
                "vision": f"STAGE 3: EXECUTION\nAGREED RULE:\n{agreed}\n\nReview the code output visually. Does it look right?",
            }.get(aid, "Review the execution.")
        else:  # verify
            stage_inst = {
                "reasoner": f"STAGE 3: VERIFICATION\nAGREED RULE:\n{agreed}\n\nIf the output grid is correct, say SUBMIT. If wrong, explain which cells are wrong and why.",
                "coder": "STAGE 3: VERIFICATION\nIf test_on_train passed all examples, use submit to submit the answer.",
                "vision": f"STAGE 3: VERIFICATION\nAGREED RULE:\n{agreed}\n\nCompare the predicted output to what the rule should produce. Confirm or explain mismatch.",
            }.get(aid, "Verify the output.")

    # --- Recent conversation (last 6, skip system msg at index 0) ---
    recent = [m for m in conversation[1:] if m.get("content","").strip()][-6:]
    convo_text = "\n".join(
        f"[{AGENT_TAG.get(m.get('agent','env'), 'ENV')}]: {m['content'][:400]}"
        for m in recent
    )

    # --- Prior decisions from completed phases ---
    prior = session_obj.phase_summary
    prior_block = f"\nPRIOR DECISIONS:\n{prior}\n" if prior else ""

    convo_block = f"\nCONVERSATION SO FAR:\n{convo_text}\n" if convo_text else ""
    user_content = (
        f"{task_block}\n"
        f"{prior_block}"
        f"{convo_block}"
        f"\n{stage_inst}\n"
        f"\nAnswer directly in 2-4 sentences. Reference specific cells (row,col) and colors. No preamble, no filler."
    )

    if fmt == "qwen3":
        return (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user_content}<|im_end|>\n"
                f"<|im_start|>assistant\n/nothink\n")
    elif fmt == "phi4":
        return (f"<|system|>{system}<|end|>"
                f"<|user|>{user_content}<|end|>"
                f"<|assistant|>")
    elif fmt == "glm4":
        return f"<|system|>\n{system}\n<|user|>\n{user_content}\n<|assistant|>\n"
    return f"System: {system}\nUser: {user_content}\nAssistant: "


def stream_llm(aid, session_obj, conversation, phase):
    """Stream tokens. Yields (display_text, raw_text) tuples."""
    if aid not in LLM_CLIENTS:
        yield "[MODEL NOT AVAILABLE]", "[MODEL NOT AVAILABLE]"; return
    cfg = AGENT_CFG[aid]
    prompt = _build_prompt(aid, session_obj, conversation, phase)
    accumulated = ""
    try:
        stream = LLM_CLIENTS[aid].completions.create(
            model=cfg["model"], prompt=prompt,
            temperature=cfg["temperature"], max_tokens=cfg["max_tokens"],
            stream=True,
            stop=["<|im_end|>","<|end|>","<|endoftext|>","<|user|>"],
        )
        for chunk in stream:
            delta = chunk.choices[0].text or ""
            accumulated += delta
            display = format_with_thinking(accumulated)
            if display:
                yield display, accumulated
        display = format_with_thinking(accumulated)
        yield display, accumulated
    except Exception as e:
        yield f"[LLM ERROR: {e}]", f"[LLM ERROR: {e}]"


def parse_action(aid, text, phase, obs):
    text = text.strip()
    tools = AGENT_TOOLS.get(aid, [])
    code_match = re.search(r"```(?:python)?\s*\n([\s\S]*?)```", text)
    if aid == "coder" and code_match and phase == "execute":
        code = code_match.group(1).strip()
        if not obs.test_results and "def transform" in code and "test_on_train" in tools:
            return ArcCollabAction(agent_id=aid, action_type="test_on_train", content=code)
        if "code" in tools:
            return ArcCollabAction(agent_id=aid, action_type="code", content=code)
    if "SUBMIT" in text.upper() and "submit" in tools and phase == "verify":
        return ArcCollabAction(agent_id=aid, action_type="submit", content=text)
    if re.search(r"\bpropose.rule\b", text.lower()) and "propose_rule" in tools:
        return ArcCollabAction(agent_id=aid, action_type="propose_rule", content=text)
    if re.search(r"\bvote\b.*\bR\d", text, re.IGNORECASE) and "vote" in tools:
        return ArcCollabAction(agent_id=aid, action_type="vote", content=text)
    if re.search(r"\bchallenge\b", text.lower()) and "challenge" in tools:
        return ArcCollabAction(agent_id=aid, action_type="challenge", content=text)
    if re.search(r"\brequest.code|coder.*implement", text.lower()) and "request_code" in tools:
        return ArcCollabAction(agent_id=aid, action_type="request_code", content=text)
    if aid == "vision" and phase == "perceive" and "describe_grid" in tools:
        return ArcCollabAction(agent_id=aid, action_type="describe_grid", content=text)
    return ArcCollabAction(agent_id=aid, action_type="discuss", content=text)

# ── Grid render ──────────────────────────────────────────────────────────
def render_grids(task, predicted=None):
    grids, titles = [], []
    for i, p in enumerate(task["train"]):
        grids.append(p["input"]); titles.append(f"T{i+1} in")
        grids.append(p["output"]); titles.append(f"T{i+1} out")
    for i, p in enumerate(task["test"]):
        grids.append(p["input"]); titles.append("Test in")
    if predicted:
        grids.append(predicted); titles.append("Predicted")
    n = len(grids); cols = min(n, 4); rows = max(1, (n + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*2.2, rows*2.2))
    fig.patch.set_facecolor("#0a0a0f")
    flat = [axes] if (rows==1 and cols==1) else (list(axes) if rows==1 else [a for r in axes for a in r])
    for idx in range(n):
        ax=flat[idx]; g=grids[idx]; rr,cc=len(g),len(g[0]) if g else 0
        ax.set_xlim(0,cc); ax.set_ylim(0,rr); ax.set_aspect("equal")
        ax.invert_yaxis(); ax.axis("off"); ax.set_facecolor("#0a0a0f")
        ax.set_title(titles[idx],fontsize=9,fontweight="600",color="#666",fontfamily="monospace",pad=3)
        for r in range(rr):
            for c in range(cc):
                ax.add_patch(mpatches.Rectangle((c,r),1,1,facecolor=ARC_COLORS.get(g[r][c],"#FFF"),edgecolor="#1a1f2e",linewidth=.4))
    for idx in range(n, len(flat)):
        flat[idx].set_facecolor("#0a0a0f"); flat[idx].axis("off")
    plt.tight_layout(pad=0.3); return fig

# ── HTML ─────────────────────────────────────────────────────────────────
def _esc(s): return s.replace("<","&lt;").replace(">","&gt;")

def fmt_msg(msg, reward=0.0):
    agent=msg.get("agent","environment"); clr=AGENT_CLR.get(agent,"#555"); tag=AGENT_TAG.get(agent,"?")
    raw = msg["content"]
    if not raw.strip(): return ""
    # Format thinking in stored messages (agent msgs may have <think> blocks)
    if agent != "environment" and "<think>" in raw:
        content = format_with_thinking(raw, streaming=False)
    else:
        content = _esc(raw)
    lines=content.split("\n")
    if len(lines)>8: content="\n".join(lines[:8])+f"\n<span style='color:#333'>... +{len(lines)-8} lines</span>"
    content=content.replace("\n","<br>")
    rw = f'<span class="msg-reward {"pos" if reward>0 else "neg"}">{reward:+.1f}</span>' if reward!=0 else ""
    return (f'<div class="msg"><span class="msg-tag" style="background:{clr}15;color:{clr};'
            f'border:1px solid {clr}40">{tag}</span>{rw}<span class="msg-content">{content}</span></div>')

def fmt_streaming(aid, text, done=False):
    clr=AGENT_CLR.get(aid,"#555"); tag=AGENT_TAG.get(aid,"?")
    # text is already HTML-formatted by format_with_thinking — don't escape it
    content = text.replace("\n","<br>")
    cursor = "" if done else '<span class="typing-cursor"></span>'
    return (f'<div class="msg" style="border-left:2px solid {clr}"><span class="msg-tag" '
            f'style="background:{clr}15;color:{clr};border:1px solid {clr}40">{tag}</span>'
            f'<span class="msg-content">{content}{cursor}</span></div>')

def fmt_phases(cur):
    out=[]
    found=False
    for p in ["perceive","discuss","plan","execute","verify"]:
        s=PHASE_SYM.get(p,"")
        if p==cur: out.append(f'<span class="ph ph-active">{s} {p.upper()}</span>'); found=True
        elif not found: out.append(f'<span class="ph ph-done">{s} {p}</span>')
        else: out.append(f'<span class="ph ph-pending">{s} {p}</span>')
    return "".join(out)

def fmt_tools():
    lines=[]
    for a in ["vision","reasoner","coder"]:
        clr=AGENT_CLR[a]; alive=model_alive(a)
        dot='<span style="color:#00ff41">●</span>' if alive else '<span style="color:#ff4136">○</span>'
        chips=" ".join(f'<span class="tool-chip" style="border-color:{clr}40;color:{clr}">{t}</span>' for t in AGENT_TOOLS.get(a,[]))
        lines.append(f'{dot} <span style="color:{clr};font-weight:700">{AGENT_TAG[a]}</span> {chips}')
    return "<br>".join(lines)

def fmt_votes(votes,rules):
    if not rules: return '<span style="color:#444">no rules proposed</span>'
    lines=[]
    for r in rules:
        cnt=sum(1 for v in (votes or {}).values() if v==r["id"])
        bar=f'<span style="color:#00ff41">{"█"*cnt}</span><span style="color:#1a1f2e">{"█"*(3-cnt)}</span>'
        lines.append(f'<span class="neon-purple" style="font-weight:700">{r["id"]}</span> {bar} <span style="color:#777">{r["description"][:100]}</span>')
    return "<br>".join(lines)

def fmt_rlog(hist):
    if not hist: return '<span style="color:#333">no actions yet</span>'
    lines=[]
    for e in hist[-12:]:
        clr=AGENT_CLR.get(e["agent"],"#555"); r=e["reward"]
        cls="pos" if r>0 else ("neg" if r<0 else "")
        rs=f'<span class="msg-reward {cls}">{r:+.2f}</span>' if r!=0 else '<span style="color:#333">+0.00</span>'
        lines.append(f'<span style="color:#444">{e["step"]:>2}.</span> <span style="color:{clr}">{AGENT_TAG.get(e["agent"],"?")}</span> <span style="color:#555">{e["tool"]:<14}</span> {rs}')
    return "<br>".join(lines)

# ── Session ──────────────────────────────────────────────────────────────
class Session:
    def __init__(self):
        self.env = ArcCollabEnvironment()
        self.obs = None; self.task_data = None; self.step_count = 0
        self.reward_history = []; self.cumulative = 0.0
        self._grid_fig = None
        self.task_description = ""
        self.phase_summary = ""
        self.round_in_phase = 0      # track rounds per phase
        self._current_phase = ""     # detect phase changes

    def reset(self, task_id):
        self.obs = self.env.reset(task_id=task_id)
        self.task_data = self.env._task; self.step_count = 0
        self.reward_history = []; self.cumulative = 0.0
        self._grid_fig = render_grids(self.task_data) if self.task_data else None
        self.task_description = self.env._task_description
        self.phase_summary = ""
        self.round_in_phase = 0
        self._current_phase = "perceive"

    def is_parallel_round(self):
        """Round 1 of any phase should run all agents in parallel (no bias)."""
        return self.round_in_phase == 0

    def finalize_step(self, aid, full_text):
        if not self.obs or self.obs.done: return
        prev_phase = self.obs.phase
        action = parse_action(aid, full_text, self.obs.phase, self.obs)
        self.obs = self.env.step(action)
        reward = self.obs.reward or 0.0
        self.cumulative += reward; self.step_count += 1
        self.reward_history.append({"step":self.step_count, "agent":action.agent_id,
                                     "tool":action.action_type, "reward":reward})
        if self.obs.current_answer and self.task_data:
            self._grid_fig = render_grids(self.task_data, self.obs.current_answer)
        # Track phase transitions + round count
        if self.obs.phase != prev_phase:
            self._compress_phase(prev_phase)
            self.round_in_phase = 0
            self._current_phase = self.obs.phase

    def _compress_phase(self, ended_phase):
        """After a phase ends, summarize key decisions for future context."""
        key_msgs = []
        for m in self.obs.conversation:
            if m.get("phase") == ended_phase and m.get("agent") != "environment":
                content = m["content"][:200]
                if content.strip():
                    key_msgs.append(f"[{AGENT_TAG.get(m['agent'],'?')}]: {content}")
        if key_msgs:
            summary = f"\n--- {ended_phase.upper()} summary ---\n" + "\n".join(key_msgs[-3:])
            self.phase_summary += summary

    def render_convo(self, streaming_aid=None, streaming_text=None):
        if not self.obs: return '<div class="panel" style="color:#444">select a task + click reset</div>'
        rmap = {e["step"]:e["reward"] for e in self.reward_history}
        msgs = []
        for i,m in enumerate(self.obs.conversation):
            html = fmt_msg(m, rmap.get(i,0))
            if html: msgs.append(html)
        if streaming_aid and streaming_text:
            msgs.append(fmt_streaming(streaming_aid, streaming_text))
        visible = msgs[-15:]
        hidden = len(msgs)-len(visible)
        hn = f'<div style="color:#333;text-align:center;font-size:10px">... {hidden} earlier ...</div>' if hidden else ""
        return f'<div class="convo-box">{hn}{"".join(visible)}</div>'

    def render_status(self, error=""):
        obs = self.obs
        if not obs: return '<div class="panel" style="color:#444">—</div>'
        meta = obs.metadata or {}; solved = meta.get("solved", False)
        s = '<span class="neon-green">SOLVED</span>' if solved else ('<span class="neon-red">FAILED</span>' if obs.done else '<span style="color:#777">running</span>')
        r_cls = "neon-green" if self.cumulative>0 else ("neon-red" if self.cumulative<0 else "")
        cons = '<span class="neon-green">yes</span>' if meta.get("consensus_reached") else '<span style="color:#444">no</span>'
        err = f' <span class="neon-red">{error}</span>' if error else ""
        nxt_clr=AGENT_CLR.get(obs.active_agent,"#555"); nxt_tag=AGENT_TAG.get(obs.active_agent,"?")
        return (f'<div class="panel"><b>step</b> {self.step_count} · <b>phase</b> <span class="neon-cyan">{obs.phase}</span> · {s} · '
                f'<b>reward</b> <span class="{r_cls}">{self.cumulative:+.1f}</span> · '
                f'<b>attempts</b> {3-obs.attempts_left}/3 · <b>consensus</b> {cons} · '
                f'<b>next</b> <span style="color:{nxt_clr}">{nxt_tag}</span>{err}</div>')

session = Session()

# ── Gradio ───────────────────────────────────────────────────────────────
def get_tasks():
    try: return list_task_ids(subset="training")[:100]
    except: return ["007bbfb7"]

def on_reset(task_id):
    session.reset(task_id)
    return _full_render()

def _stream_one_agent(aid, phase):
    """Stream one agent and finalize. Yields partial renders."""
    display_text = ""; raw_text = ""
    for display, raw in stream_llm(aid, session, session.obs.conversation, phase):
        display_text = display; raw_text = raw
        yield (session._grid_fig, session.render_status(), fmt_phases(phase),
               session.render_convo(streaming_aid=aid, streaming_text=display),
               f'<div class="panel">{fmt_votes(session.obs.votes, session.obs.proposed_rules)}</div>',
               f'<div class="panel">{fmt_rlog(session.reward_history)}</div>',
               f'<div class="panel">{fmt_tools()}</div>')
    clean = strip_think(raw_text) or display_text
    session.finalize_step(aid, clean)

def on_step():
    """One step = one agent turn. But Round 1 of each phase runs ALL 3 in parallel (independent opinions)."""
    if not session.obs or session.obs.done:
        yield _full_render(); return

    phase = session.obs.phase

    if session.is_parallel_round():
        # ROUND 1: All agents form independent opinions (no one sees others' responses)
        # We stream them sequentially in the UI but each gets the SAME conversation snapshot
        frozen_convo = list(session.obs.conversation)  # snapshot before any responses
        for aid in ["vision", "reasoner", "coder"]:
            if session.obs.done: break
            display_text = ""; raw_text = ""
            for display, raw in stream_llm(aid, session, frozen_convo, phase):
                display_text = display; raw_text = raw
                yield (session._grid_fig, session.render_status(), fmt_phases(phase),
                       session.render_convo(streaming_aid=aid, streaming_text=display),
                       f'<div class="panel">{fmt_votes(session.obs.votes, session.obs.proposed_rules)}</div>',
                       f'<div class="panel">{fmt_rlog(session.reward_history)}</div>',
                       f'<div class="panel">{fmt_tools()}</div>')
            clean = strip_think(raw_text) or display_text
            session.finalize_step(aid, clean)
            yield _full_render()
        session.round_in_phase = 1
    else:
        # ROUND 2+: Sequential — each agent sees prior responses
        aid = session.obs.active_agent
        yield from _stream_one_agent(aid, phase)
        session.round_in_phase += 1

    yield _full_render()

def on_run():
    if not session.obs: yield _full_render(); return
    for _ in range(50):
        if session.obs.done: break
        phase = session.obs.phase
        if session.is_parallel_round():
            frozen_convo = list(session.obs.conversation)
            for aid in ["vision", "reasoner", "coder"]:
                if session.obs.done: break
                display_text = ""; raw_text = ""
                for display, raw in stream_llm(aid, session, frozen_convo, phase):
                    display_text = display; raw_text = raw
                    yield (session._grid_fig, session.render_status(), fmt_phases(phase),
                           session.render_convo(streaming_aid=aid, streaming_text=display),
                           f'<div class="panel">{fmt_votes(session.obs.votes, session.obs.proposed_rules)}</div>',
                           f'<div class="panel">{fmt_rlog(session.reward_history)}</div>',
                           f'<div class="panel">{fmt_tools()}</div>')
                clean = strip_think(raw_text) or display_text
                session.finalize_step(aid, clean)
                yield _full_render()
            session.round_in_phase = 1
        else:
            aid = session.obs.active_agent
            yield from _stream_one_agent(aid, phase)
            session.round_in_phase += 1
        yield _full_render()

def _full_render(error=""):
    obs = session.obs
    if not obs:
        b='<div class="panel" style="color:#444">select a task + click reset</div>'
        return None,b,b,b,b,b,b
    return (session._grid_fig, session.render_status(error), fmt_phases(obs.phase),
            session.render_convo(),
            f'<div class="panel">{fmt_votes(obs.votes, obs.proposed_rules)}</div>',
            f'<div class="panel">{fmt_rlog(session.reward_history)}</div>',
            f'<div class="panel">{fmt_tools()}</div>')

def build_app():
    init_clients()
    task_ids = get_tasks()
    with gr.Blocks(title="ARC Collective") as app:
        gr.Markdown("# `>_ ARC COLLECTIVE`\n"
            "<span style='color:#555;font-size:13px'>multi-agent ARC-AGI solver · "
            "<span style='color:#00f0ff'>VIS</span> Qwen3-VL-4B · "
            "<span style='color:#b967ff'>RSN</span> Phi-4-mini · "
            "<span style='color:#00ff41'>COD</span> GLM-4.7-Flash</span>")
        with gr.Row():
            task_dd = gr.Dropdown(choices=task_ids, value=task_ids[0], label="task", scale=2)
            reset_btn = gr.Button("⟳ reset", variant="primary", scale=1)
            step_btn = gr.Button("▸ step", scale=1)
            run_btn = gr.Button("▸▸ run", variant="secondary", scale=1)
        status_out = gr.HTML()
        phase_out = gr.HTML()
        with gr.Row():
            with gr.Column(scale=5):
                gr.Markdown("#### `conversation`")
                convo_out = gr.HTML()
                gr.Markdown("#### `reward log`")
                rlog_out = gr.HTML()
            with gr.Column(scale=3):
                gr.Markdown("#### `grids`")
                grid_out = gr.Plot(show_label=False)
                gr.Markdown("#### `rules & votes`")
                votes_out = gr.HTML()
                gr.Markdown("#### `agents`")
                tools_out = gr.HTML()
        outs = [grid_out, status_out, phase_out, convo_out, votes_out, rlog_out, tools_out]
        reset_btn.click(on_reset, [task_dd], outs)
        step_btn.click(on_step, [], outs)
        run_btn.click(on_run, [], outs)
    return app

if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860, css=CSS,
        theme=gr.themes.Base(primary_hue=gr.themes.colors.green,
            secondary_hue=gr.themes.colors.purple, neutral_hue=gr.themes.colors.gray,
            font=gr.themes.GoogleFont("JetBrains Mono")))
