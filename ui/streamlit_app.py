
import html
import os

import requests
import streamlit as st

from  agentic_enterprise_rag.ui_helpers import answer_badges, citation_label, money, parse_sse

API = os.environ.get("ERAG_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="RK Knowledge Copilot", page_icon="📚", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1150px}
.hero {background: linear-gradient(120deg,#0F172A 0%,#1E3A8A 55%,#0E7C66 100%); color: white; border-radius: 16px;
       padding: 22px 28px; margin-bottom: 18px}
.hero h1 {margin: 0; font-size: 1.7rem; color: white} .hero p {margin: 4px 0 0 0; opacity: .85}
.card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 12px 16px; margin-bottom: 10px}
.step {border-left: 3px solid #1D4ED8; padding: 4px 12px; margin: 6px 0}
</style>
<div class="hero"><h1>📚 Knowledge Copilot</h1><p>Answers from your documents, with citations, access control and an audit trail.</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Connection")
    key = st.text_input("API key", type="password", help="Created with `agentic_enterprise_rag key create` or POST /v1/keys")
    st.caption(f"API: {API}")
    use_cache = st.toggle("Use answer cache", value=True)
    top_k = st.slider("Passages to retrieve", 1, 10, 4)


def call(method, path, **kw):
    try:
        r = requests.request(method, API + path, headers={"Authorization": f"Bearer {key}"}, timeout=90, **kw)
    except requests.RequestException as exc:
        st.error(f"Cannot reach the API: {exc}")
        return None
    if r.status_code >= 400:
        try:
            detail = r.json().get("error") or r.json().get("detail")
        except ValueError:
            detail = r.text[:200]
        st.error(f"{r.status_code}: {detail}")
        return None
    return r.json()


if not key:
    st.info("Enter your API key in the sidebar to start. (The first deployment's admin key is the ERAG_BOOTSTRAP_ADMIN_KEY you set.)")
    st.stop()

chat_tab, search_tab, agent_tab, research_tab, docs_tab, admin_tab = st.tabs(
    ["💬 Chat", "🔎 Search", "🤖 Agent", "👥 Multi-agent", "📚 Documents", "🛠 Admin"])

# ---------------------------------------------------------------- chat
with chat_tab:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("conversation_id", None)
    cols = st.columns([6, 1])
    if cols[1].button("New chat"):
        st.session_state.messages, st.session_state.conversation_id = [], None
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                st.markdown(answer_badges(m.get("meta", {})), unsafe_allow_html=True)
                for c in m.get("meta", {}).get("citations", []):
                    st.caption(citation_label(c))
    question = st.chat_input("Ask a question about your documents")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            meta = {}

            def stream():
                try:
                    with requests.post(API + "/v1/chat/stream", headers={"Authorization": f"Bearer {key}"}, stream=True,
                                       timeout=90, json={"question": question, "conversation_id": st.session_state.conversation_id,
                                                         "top_k": top_k, "use_cache": use_cache}) as r:
                        if r.status_code >= 400:
                            yield f"(error {r.status_code}: {r.text[:200]})"
                            return
                        for event, data in parse_sse(line.decode() for line in r.iter_lines() if line is not None):
                            if event == "meta":
                                meta.update(data)
                            elif event == "token":
                                yield data
                except requests.RequestException as exc:
                    yield f"(cannot reach the API: {exc})"
            text = st.write_stream(stream())
            if meta:
                st.session_state.conversation_id = meta.get("conversation_id")
                st.markdown(answer_badges(meta), unsafe_allow_html=True)
                for c in meta.get("citations", []):
                    st.caption(citation_label(c))
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Latency", f"{meta.get('latency_ms', 0):.0f} ms")
                c2.metric("Tokens", meta.get("tokens_in", 0) + meta.get("tokens_out", 0))
                c3.metric("Cost", money(meta.get("cost_usd", 0)))
                c4.metric("Model", meta.get("model") or "none")
                with st.expander("Retrieved passages"):
                    for ctx in meta.get("contexts", []):
                        st.markdown(f"**{html.escape(ctx['doc_id'])}**")
                        st.write(ctx["text"])
                fb = st.columns([1, 1, 8])
                if meta.get("message_id"):
                    if fb[0].button("👍", key=f"up{meta['message_id']}"):
                        call("POST", "/v1/feedback", json={"message_id": meta["message_id"], "rating": 1})
                    if fb[1].button("👎", key=f"down{meta['message_id']}"):
                        call("POST", "/v1/feedback", json={"message_id": meta["message_id"], "rating": -1})
        st.session_state.messages.append({"role": "assistant", "content": text, "meta": meta})

# ---------------------------------------------------------------- search
with search_tab:
    q = st.text_input("Search the knowledge base", key="search_q")
    mode = st.radio("Mode", ["hybrid", "vector", "bm25"], horizontal=True)
    if q:
        res = call("POST", "/v1/search", json={"query": q, "top_k": 6, "mode": mode})
        for r in (res or {}).get("results", []):
            st.markdown(f"<div class='card'><b>{html.escape(r['doc_id'])}</b> &nbsp; score {r['score']}"
                        f"<br><small>{html.escape(r['heading'])}</small></div>", unsafe_allow_html=True)
            st.write(r["text"])

# ---------------------------------------------------------------- agent
with agent_tab:
    st.caption("A tool-using agent: it decides when to search, read a document or calculate. Every step is shown.")
    aq = st.text_input("Task for the agent", key="agent_q", placeholder="What is 15% of 240?")
    if aq and st.button("Run agent"):
        with st.status("Agent working...", expanded=True) as status:
            res = call("POST", "/v1/agent", json={"question": aq})
            if res:
                for s in res["steps"]:
                    st.markdown(f"<div class='step'><b>Step {s['n']}</b> · {html.escape(s['tool'])}"
                                f"<br><small>{html.escape(str(s['args']))}</small></div>", unsafe_allow_html=True)
                    st.code((s["error"] or s["observation"])[:400])
                status.update(label=f"Finished ({res['stopped']})", state="complete")
        if res:
            st.markdown(res["answer"])

# ---------------------------------------------------------------- multi-agent
with research_tab:
    st.caption("Supervisor, researchers, analyst and critic work on a multi-part question.")
    rq = st.text_input("Multi-part question", key="research_q",
                       placeholder="How are retries configured and how do I authenticate requests?")
    if rq and st.button("Run research team"):
        res = call("POST", "/v1/research", json={"question": rq})
        if res:
            st.success(f"Verdict: {res['verdict']}")
            for e in res["events"]:
                st.markdown(f"<div class='step'><b>{html.escape(e['agent'])}</b>: {html.escape(e['detail'])}</div>",
                            unsafe_allow_html=True)
            st.markdown(res["answer"])

# ---------------------------------------------------------------- documents
with docs_tab:
    listing = call("GET", "/v1/documents")
    if listing:
        st.dataframe(listing["documents"], hide_index=True)
    st.subheader("Add documents (editor or admin key)")
    files = st.file_uploader("Markdown or text files", type=["md", "txt"], accept_multiple_files=True)
    groups = st.text_input("Restrict to groups (comma separated; empty = everyone in the tenant)")
    if files and st.button("Upload and index"):
        access = [g.strip().lower() for g in groups.split(",") if g.strip()]
        docs = [{"source": f.name, "text": f.getvalue().decode("utf-8", errors="replace"), "access": access} for f in files]
        res = call("POST", "/v1/documents", json={"documents": docs})
        if res:
            st.success(res["summary"])

# ---------------------------------------------------------------- admin
with admin_tab:
    stats = call("GET", "/v1/stats")
    if stats:
        cols = st.columns(4)
        cols[0].metric("Documents", stats["documents"])
        cols[1].metric("Chunks", stats["chunks"])
        cols[2].metric("Conversations", stats["conversations"])
        cols[3].metric("👍 / 👎", f"{stats['feedback_up']} / {stats['feedback_down']}")
        st.caption(f"Embedder: {stats['embedder']} · corpus version {stats['corpus_version']}")
        st.subheader("Audit log")
        st.dataframe((call("GET", "/v1/audit") or {}).get("events", []), hide_index=True)
        st.subheader("Create an API key")
        role = st.selectbox("Role", ["viewer", "editor", "admin"])
        kgroups = st.text_input("Access groups", key="kgroups")
        if st.button("Create key"):
            res = call("POST", "/v1/keys", json={"role": role, "groups": [g.strip() for g in kgroups.split(",") if g.strip()]})
            if res:
                st.code(res["key"])
                st.warning("Copy it now: it is shown once.")
