import { apiDeleteDocument, apiListDocuments } from "../shared/api-client.js";
import { escapeHtml } from "../chat/message-list.js";

export async function refreshCorpusTable(
  corpusBodyEl: HTMLElement,
  onDeleted?: () => Promise<void>,
): Promise<void> {
  const data = await apiListDocuments();
  const docs = Array.isArray(data.documents) ? data.documents : [];
  if (!docs.length) {
    corpusBodyEl.innerHTML = `<tr><td colspan="8">No indexed documents in swarm corpus. Upload documents from the Chat console.</td></tr>`;
    return;
  }
  corpusBodyEl.innerHTML = docs
    .map((doc) => {
      const tags = Array.isArray(doc.tags) && doc.tags.length ? doc.tags.join(", ") : "-";
      const ready = doc.vectors_ready
        ? `<span class="status-cell ok">Ready</span>`
        : `<span class="status-cell warn">Lexical</span>`;
      const fullHash = String(doc.blake3 || doc.document_id || "");
      const hashShort = `${String(doc.document_id || "").slice(0, 8)} (${String(doc.blake3 || "").slice(0, 10)}...)`;
      return `
        <tr>
          <td>${escapeHtml(doc.filename)}</td>
          <td><button type="button" class="copy-hash-btn" data-copy-hash="${escapeHtml(fullHash)}" title="Copy full BLAKE3 hash">${escapeHtml(hashShort)}</button></td>
          <td class="tabular-nums">${Number(doc.chunks || 0)}</td>
          <td class="tabular-nums">${Number(doc.compressed_bytes || 0).toLocaleString()} B</td>
          <td class="mono">${escapeHtml(String(doc.source_peer || "").slice(0, 12))}</td>
          <td>${ready}</td>
          <td>${escapeHtml(tags)}</td>
          <td>
            <div class="corpus-action-wrap">
              <button type="button" class="btn corpus-del" data-doc-id="${escapeHtml(doc.document_id)}">Delete</button>
              <span class="corpus-confirm" hidden>
                <button type="button" class="btn-primary corpus-del-confirm" data-doc-id="${escapeHtml(doc.document_id)}">Confirm</button>
                <button type="button" class="btn corpus-del-cancel">Cancel</button>
              </span>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");

  for (const hashBtn of Array.from(corpusBodyEl.querySelectorAll<HTMLButtonElement>(".copy-hash-btn"))) {
    hashBtn.addEventListener("click", () => {
      const hash = hashBtn.dataset.copyHash;
      if (!hash || !navigator.clipboard) return;
      const orig = hashBtn.textContent;
      void navigator.clipboard.writeText(hash).then(() => {
        hashBtn.textContent = "Copied";
        setTimeout(() => {
          hashBtn.textContent = orig;
        }, 1200);
      }).catch(() => {});
    });
  }

  for (const btn of Array.from(corpusBodyEl.querySelectorAll<HTMLButtonElement>(".corpus-del"))) {
    btn.addEventListener("click", () => {
      const wrap = btn.closest(".corpus-action-wrap");
      const confirmSpan = wrap?.querySelector<HTMLElement>(".corpus-confirm");
      if (confirmSpan) {
        btn.hidden = true;
        confirmSpan.hidden = false;
      }
    });
  }

  for (const cancelBtn of Array.from(corpusBodyEl.querySelectorAll<HTMLButtonElement>(".corpus-del-cancel"))) {
    cancelBtn.addEventListener("click", () => {
      const wrap = cancelBtn.closest(".corpus-action-wrap");
      const delBtn = wrap?.querySelector<HTMLButtonElement>(".corpus-del");
      const confirmSpan = wrap?.querySelector<HTMLElement>(".corpus-confirm");
      if (delBtn && confirmSpan) {
        confirmSpan.hidden = true;
        delBtn.hidden = false;
      }
    });
  }

  for (const confirmBtn of Array.from(corpusBodyEl.querySelectorAll<HTMLButtonElement>(".corpus-del-confirm"))) {
    confirmBtn.addEventListener("click", () => {
      const id = confirmBtn.dataset.docId;
      if (!id) return;
      confirmBtn.disabled = true;
      void (async () => {
        try {
          await apiDeleteDocument(id);
          if (onDeleted) await onDeleted();
        } catch {
          confirmBtn.disabled = false;
        }
      })();
    });
  }
}

