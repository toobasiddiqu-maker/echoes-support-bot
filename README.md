# Echoes Of Gratitude — Customer Support Chatbot

A RAG chatbot that answers customer questions only from the public help
documents in `docs/` — products, delivery, access codes, Echoes Diary
install/activation, Smart Plate, and the refund policy. It shows its source
document, gives Gumroad product links, and politely refuses anything not in
the documents. It never reveals access codes or buyer-only links (they are
not in the documents at all).

Tech: Streamlit + sentence-transformers (`all-MiniLM-L6-v2`) embeddings +
FAISS semantic search, combined with keyword matching for product names and
prices. Answers are written by Groq (`openai/gpt-oss-120b`). Embeddings are
built automatically from `docs/` on first run and cached; copies are saved
to `vector_store/` (`index.faiss` + `chunks.json`) when the filesystem allows.
If the embedding libraries fail to load, the app falls back to keyword search
instead of crashing.

## Deploy steps (for Tooba)

1. **GitHub:** Create a new public repository named `echoes-support-bot` on
   github.com (account `toobasiddiqu-maker`), then upload all files from this
   folder — `app.py`, `rag.py`, `requirements.txt`, `README.md`, `.gitignore`
   and the whole `docs/` folder. (Do not upload `.venv-test/` if present.)
2. **Streamlit Cloud:** Go to share.streamlit.io → "Create app" → choose the
   `echoes-support-bot` repo, branch `main`, main file `app.py`. Pick a nice
   subdomain, e.g. `echoes-support`.
3. **Secret key:** In the app's Settings → Secrets, paste exactly:
   `GROQ_API_KEY = "..."` with your own Groq key between the quotes, typed by you only.
   Never put the key in code, GitHub or chat. Then Save and reboot the app
   (Manage app → Reboot) so Streamlit picks up the secret.
4. **Test it:** Ask "Can I get a refund?", "I paid but didn't get my access
   code" and "What is the weather today?" — the first two should answer from
   the documents with a source line; the weather question should politely
   refuse and link to the store.
5. **Share the link:** Add the app link to the Facebook Page bio/pinned post,
   product post first comments ("Questions? Ask our assistant 👉 link") and
   Pinterest descriptions.

First load takes a minute or two while embeddings build; after that it is
cached. Streamlit free apps sleep after inactivity and wake in about a minute.

## Updating answers later
Edit the markdown files in `docs/` on GitHub and reboot the app — embeddings
rebuild from the new text automatically. The refund policy lives in
`docs/06-refund-policy.md` (decided 2026-12-25: no change-of-mind refunds,
try free versions first, access problems get fixed).

## Safety rules baked in
- Documents contain public information only: no access codes, no buyer-only
  app links, no private emails.
- Bot answers only from retrieved documents; off-topic questions get a clean
  refusal plus the store link.
- Refunds: kind no-refund policy + free-version suggestion + access-fix route
  via Gumroad receipt reply.
- Smart Plate: estimates only, not medical advice, never branded "WW".
