import {
  ApiError,
  apiDeleteDocument,
  apiIngestDocumentJson,
  apiListDocuments,
  apiUploadDocumentFile,
  mustGetElementById,
} from "../shared/api-client.js";
import type { AttachedFileRef, IndexedDocument, QueryMode } from "../shared/types.js";
import { escapeHtml } from "./message-list.js";

export interface ContextDrawerOptions {
  onDocumentsChanged: () => void;
  onLayoutChange: () => void;
  onUnauthorized?: (message: string) => void;
  onDocumentAttached?: (file: AttachedFileRef) => void;
  onAttachmentsChanged?: (attachedIds: string[], attachedFiles: AttachedFileRef[]) => void;
  onDocumentDeleted?: (documentId: string) => void;
}

export class ContextDrawerController {
  private readonly drawer: HTMLElement;
  private readonly dropzone: HTMLElement;
  private readonly fileInput: HTMLInputElement;
  private readonly docPills: HTMLElement;
  private readonly uploadStatus: HTMLElement;
  private readonly pasteBtn: HTMLButtonElement;
  private readonly modal: HTMLElement;
  private readonly filenameEl: HTMLInputElement;
  private readonly contentEl: HTMLTextAreaElement;
  private readonly tagsEl: HTMLInputElement;
  private readonly submitBtn: HTMLButtonElement;
  private readonly cancelBtn: HTMLButtonElement;

  private pinnedOpen = false;
  private documentsList: IndexedDocument[] = [];
  private readonly attachedIds = new Set<string>();
  private dedupCount = 0;

  constructor(private readonly options: ContextDrawerOptions) {
    this.drawer = mustGetElementById("context-drawer");
    this.dropzone = mustGetElementById("context-dropzone");
    this.fileInput = mustGetElementById<HTMLInputElement>("context-file-input");
    this.docPills = mustGetElementById("context-doc-pills");
    this.uploadStatus = mustGetElementById("context-upload-status");
    this.pasteBtn = mustGetElementById<HTMLButtonElement>("paste-snippet-btn");
    this.modal = mustGetElementById("snippet-modal");
    this.filenameEl = mustGetElementById<HTMLInputElement>("snippet-filename");
    this.contentEl = mustGetElementById<HTMLTextAreaElement>("snippet-content");
    this.tagsEl = mustGetElementById<HTMLInputElement>("snippet-tags");
    this.submitBtn = mustGetElementById<HTMLButtonElement>("snippet-submit");
    this.cancelBtn = mustGetElementById<HTMLButtonElement>("snippet-cancel");

    this.bindEvents();
  }

  public syncVisibility(mode: QueryMode): void {
    this.drawer.hidden = !(this.pinnedOpen || mode === "rag" || mode === "research");
    this.options.onLayoutChange();
  }

  public togglePinned(mode: QueryMode): void {
    this.pinnedOpen = !this.pinnedOpen;
    this.syncVisibility(mode);
    if (!this.drawer.hidden) {
      void this.refreshDocuments(false);
    }
  }

  public getDocuments(): readonly IndexedDocument[] {
    return this.documentsList;
  }

  public getAttachedDocumentIds(): string[] {
    return Array.from(this.attachedIds);
  }

  public getAttachedFiles(): AttachedFileRef[] {
    return Array.from(this.attachedIds).map((id) => {
      const doc = this.documentsList.find((d) => d.document_id === id);
      return {
        documentId: id,
        filename: doc?.filename || id,
        chunks: doc?.chunks,
        compressedBytes: doc?.compressed_bytes,
      };
    });
  }

  public setAttachedDocumentIds(ids: readonly string[]): void {
    this.attachedIds.clear();
    for (const id of ids) {
      if (id) this.attachedIds.add(id);
    }
    this.renderPills();
    this.options.onDocumentsChanged();
  }

  public setPinnedOpen(open: boolean, mode: QueryMode): void {
    this.pinnedOpen = open;
    this.syncVisibility(mode);
  }

  public getTotalTokens(): number {
    return this.documentsList
      .filter((doc) => this.attachedIds.has(doc.document_id))
      .reduce(
        (sum, doc) =>
          sum + Math.max(Number(doc.chunks || 0) * 120, Math.ceil(Number(doc.compressed_bytes || 0) * 0.75)),
        0,
      );
  }

  public getDedupCount(): number {
    return this.dedupCount;
  }

  public async refreshDocuments(autoAttachNew = false): Promise<void> {
    try {
      const data = await apiListDocuments();
      const next = Array.isArray(data.documents) ? data.documents : [];
      const prevIds = new Set(this.documentsList.map((d) => d.document_id));
      this.documentsList = next;
      const valid = new Set(next.map((d) => d.document_id));
      for (const id of Array.from(this.attachedIds)) {
        if (!valid.has(id)) this.attachedIds.delete(id);
      }
      if (autoAttachNew) {
        for (const doc of next) {
          if (!prevIds.has(doc.document_id)) this.attachedIds.add(doc.document_id);
        }
      }
      this.renderPills();
      this.options.onDocumentsChanged();
      this.options.onLayoutChange();
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        this.options.onUnauthorized?.(err.message);
      }
      // Keep last known pills when gateway is unreachable
    }
  }

  private renderPills(): void {
    this.docPills.innerHTML = this.documentsList
      .map((doc) => {
        const isAttached = this.attachedIds.has(doc.document_id);
        const cls = isAttached ? "doc-pill attached" : "doc-pill";
        const tag = isAttached ? "attached" : "corpus";
        return `<span class="${cls}" data-doc-id="${escapeHtml(doc.document_id)}">${escapeHtml(doc.filename)} · ${doc.chunks} ch · ${tag} <button type="button" class="doc-remove" data-delete-id="${escapeHtml(doc.document_id)}" aria-label="Remove document">×</button></span>`;
      })
      .join("");
  }

  private async uploadFile(file: File): Promise<void> {
    this.uploadStatus.textContent = `Ingesting ${file.name}...`;
    try {
      const data = await apiUploadDocumentFile(file);
      if (data.deduplicated) this.dedupCount += 1;
      if (data.document_id) this.attachedIds.add(data.document_id);
      this.uploadStatus.textContent = data.deduplicated
        ? `Deduplicated ${data.filename || file.name} (${data.chunks_indexed ?? 0} chunks)`
        : `Indexed ${data.filename || file.name} (${data.chunks_indexed ?? 0} chunks)`;
      if (data.document_id) {
        this.options.onDocumentAttached?.({
          documentId: data.document_id,
          filename: data.filename || file.name,
          chunks: data.chunks_indexed,
          sizeBytes: file.size,
        });
      }
      await this.refreshDocuments(false);
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        this.options.onUnauthorized?.(err.message);
      }
      const msg = err instanceof Error ? err.message : String(err);
      this.uploadStatus.textContent = `Upload failed (${file.name}): ${msg}`;
    }
  }

  private async uploadFiles(files: FileList | File[] | null | undefined): Promise<void> {
    for (const file of Array.from(files ?? [])) {
      await this.uploadFile(file);
    }
  }

  private bindEvents(): void {
    this.dropzone.addEventListener("click", (e) => {
      if (!(e.target as HTMLElement | null)?.closest("#paste-snippet-btn")) {
        this.fileInput.click();
      }
    });
    this.dropzone.addEventListener("keydown", (e) => {
      if (
        (e.key === "Enter" || e.key === " ") &&
        !(e.target as HTMLElement | null)?.closest("#paste-snippet-btn")
      ) {
        e.preventDefault();
        this.fileInput.click();
      }
    });
    this.fileInput.addEventListener("change", () => {
      if (this.fileInput.files?.length) {
        void this.uploadFiles(this.fileInput.files).then(() => {
          this.fileInput.value = "";
        });
      }
    });
    this.dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      this.dropzone.classList.add("dragover");
    });
    this.dropzone.addEventListener("dragleave", () => {
      this.dropzone.classList.remove("dragover");
    });
    this.dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      this.dropzone.classList.remove("dragover");
      if (e.dataTransfer?.files?.length) {
        void this.uploadFiles(e.dataTransfer.files);
      }
    });

    // Properly closed paste handler so pill/modal listeners bind synchronously in constructor.
    window.addEventListener("paste", (e) => {
      if (document.body.classList.contains("auth-locked")) return;
      const files = e.clipboardData?.files;
      if (!files?.length) return;
      e.preventDefault();
      this.pinnedOpen = true;
      this.drawer.hidden = false;
      this.options.onLayoutChange();
      void (async () => {
        for (const file of Array.from(files)) {
          const ext = file.type?.includes("/") ? (file.type.split("/")[1]?.split(";")[0] ?? "png") : "png";
          const named =
            !file.name || file.name === "image.png"
              ? new File([file], `clipboard-${Date.now()}.${ext || "png"}`, {
                  type: file.type || "image/png",
                })
              : file;
          await this.uploadFile(named);
        }
      })();
    });

    this.docPills.addEventListener("click", (e) => {
      const target = e.target as HTMLElement | null;
      const delBtn = target?.closest<HTMLElement>(".doc-remove");
      if (delBtn) {
        e.stopPropagation();
        const id = delBtn.dataset.deleteId;
        if (!id) return;
        void (async () => {
          try {
            await apiDeleteDocument(id);
            this.attachedIds.delete(id);
            this.options.onDocumentDeleted?.(id);
            await this.refreshDocuments(false);
          } catch (err) {
            if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
              this.options.onUnauthorized?.(err.message);
            }
            // Retain state on transient error
          }
        })();
        return;
      }
      const pill = target?.closest<HTMLElement>(".doc-pill");
      if (pill?.dataset.docId) {
        const id = pill.dataset.docId;
        if (this.attachedIds.has(id)) this.attachedIds.delete(id);
        else this.attachedIds.add(id);
        this.renderPills();
        this.options.onDocumentsChanged();
        this.options.onAttachmentsChanged?.(this.getAttachedDocumentIds(), this.getAttachedFiles());
        this.options.onLayoutChange();
      }
    });

    this.pasteBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this.modal.hidden = false;
      this.filenameEl.focus();
    });
    this.cancelBtn.addEventListener("click", () => {
      this.modal.hidden = true;
    });
    this.submitBtn.addEventListener("click", () => {
      const filename = this.filenameEl.value.trim() || `snippet-${Date.now()}.md`;
      const content = this.contentEl.value;
      if (!content.trim()) return;
      const tags = this.tagsEl.value
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean);
      void (async () => {
        try {
          const data = await apiIngestDocumentJson({ filename, content, tags });
          if (data.deduplicated) this.dedupCount += 1;
          if (data.document_id) this.attachedIds.add(data.document_id);
          this.uploadStatus.textContent = data.deduplicated
            ? `Deduplicated ${data.filename || filename}`
            : `Indexed ${data.filename || filename} (${data.chunks_indexed ?? 0} chunks)`;
          this.filenameEl.value = "";
          this.contentEl.value = "";
          this.tagsEl.value = "";
          this.modal.hidden = true;
          if (data.document_id) {
            this.options.onDocumentAttached?.({
              documentId: data.document_id,
              filename: data.filename || filename,
              chunks: data.chunks_indexed,
              sizeBytes: content.length,
            });
          }
          await this.refreshDocuments(false);
        } catch (err) {
          if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
            this.options.onUnauthorized?.(err.message);
          }
          const msg = err instanceof Error ? err.message : String(err);
          this.uploadStatus.textContent = `Snippet failed: ${msg}`;
        }
      })();
    });
  }
}
