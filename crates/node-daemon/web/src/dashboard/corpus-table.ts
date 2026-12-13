import { apiDeleteDocument, apiListDocuments } from "../shared/api-client.js";
import { escapeHtml } from "../chat/message-list.js";

export async function refreshCorpusTable(
  corpusBodyEl: HTMLElement,
  onDeleted?: () => Promise<void>,
): Promise<void> {
  const data = await apiListDocuments();
  const docs = Array.isArray(data.documents) ? data.documents : [];
  if (!docs.length) {
    corpusBodyEl.innerHTML = `<tr><td colspan="8">No indexed documents in swarm corpus</td></tr>`;
    return;
  }
  corpusBodyEl.innerHTML = docs
    .map((doc) => {
      const tags = Array.isArray(doc.tags) && doc.tags.length ? doc.tags.join(", ") : "-";
      const ready = doc.vectors_ready
        ? `<span class="dash-badge ok">READY</span>`
        : `<span class="dash-badge warn">LEXICAL</span>`;
      const hashShort = `${String(doc.document_id || "").slice(0, 8)} (${String(doc.blake3 || "").slice(0, 12)}…)`;
      return `
        <tr>
          <td>${escapeHtml(doc.filename)}</td>
          <td>${escapeHtml(hashShort)}</td>
          <td>${Number(doc.chunks || 0)}</td>
          <td>${Number(doc.compressed_bytes || 0).toLocaleString()} B</td>
          <td>${escapeHtml(String(doc.source_peer || "").slice(0, 12))}</td>
          <td>${ready}</td>
          <td>${escapeHtml(tags)}</td>
          <td><button type="button" class="btn corpus-del" data-doc-id="${escapeHtml(doc.document_id)}">Delete</button></td>
        </tr>
      `;
    })
    .join("");

  for (const btn of Array.from(corpusBodyEl.querySelectorAll<HTMLButtonElement>(".corpus-del"))) {
    btn.addEventListener("click", () => {
      const id = btn.dataset.docId;
      if (!id) return;
      btn.disabled = true;
      void (async () => {
        try {
          await apiDeleteDocument(id);
          if (onDeleted) await onDeleted();
        } catch {
          btn.disabled = false;
        }
      })();
    });
  }
}
