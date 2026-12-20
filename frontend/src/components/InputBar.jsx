import { useState } from 'react'
import {
  AlertCircle, AlertTriangle, Check, FileText, Image as ImageIcon,
  LoaderCircle, RotateCcw, UploadCloud, X,
} from 'lucide-react'
import { formatFileSize } from '../utils/documentUpload'

function isImageFilename(name = '') {
  return /\.(png|jpe?g|webp)$/i.test(name)
}

export default function InputBar({
  inputRef,
  value,
  onChange,
  onSubmit,
  onAttach,
  onDropFiles,
  onVoice,
  listening,
  busy,
  uploading,
  placeholder,
  compact = false,
  stagedFiles = [],
  onRemoveStagedFile,
  onRetryStagedFile,
  isCombinedTruncated = false,
  activeDocName = null,
  onClearActiveDoc,
  isGuest = false,
  PaperclipIcon,
  MicIcon,
  SendIcon,
}) {
  const [dragActive, setDragActive] = useState(false)

  const handleDragOver = (event) => {
    event.preventDefault()
    event.stopPropagation()
    if (!busy && !dragActive) {
      setDragActive(true)
    }
  }

  const handleDragLeave = (event) => {
    event.preventDefault()
    event.stopPropagation()
    if (!event.currentTarget.contains(event.relatedTarget)) {
      setDragActive(false)
    }
  }

  const handleDrop = (event) => {
    event.preventDefault()
    event.stopPropagation()
    setDragActive(false)
    if (busy) return
    const files = event.dataTransfer?.files
    if (files && files.length > 0 && onDropFiles) {
      onDropFiles(files)
    }
  }

  return (
    <div
      className={`composer-dropzone ${dragActive ? 'composer-drag-active' : ''}`}
      onDragEnter={handleDragOver}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      {dragActive && (
        <div className="composer-drop-overlay" aria-hidden="true">
          <UploadCloud size={18} />
          <span>Drop PDF or image files (max 30 MB/file, 60 MB total)</span>
        </div>
      )}

      {stagedFiles.length > 0 && (
        <div className="staged-files-tray" aria-label="Attached documents">
          {stagedFiles.map((item) => {
            const isImg = isImageFilename(item.name)
            return (
              <div
                key={item.id}
                className={`staged-pill staged-pill-${item.status}`}
                title={item.error || item.name}
              >
                <span className="staged-pill-icon">
                  {isImg ? <ImageIcon size={14} /> : <FileText size={14} />}
                </span>

                <div className="staged-pill-meta">
                  <div className="staged-pill-top">
                    <span className="staged-pill-name" title={item.name}>
                      {item.name}
                    </span>
                    <span className="staged-pill-size">{formatFileSize(item.size)}</span>
                  </div>

                  <div className="staged-pill-status-row">
                    {(item.status === 'uploading' || item.status === 'queued') && (
                      <span className="staged-status staged-status-loading">
                        <LoaderCircle className="spin" size={12} />
                        <span>
                          {item.status === 'queued' ? 'Queued...' : 'Uploading / Scanning...'}
                        </span>
                      </span>
                    )}

                    {item.status === 'ready' && (
                      <span className="staged-status staged-status-ready">
                        <Check size={12} />
                        <span>Ready</span>
                      </span>
                    )}

                    {item.status === 'ready' && item.truncated && (
                      <span
                        className="staged-trunc-badge"
                        title="Truncated at 30k chars — later pages omitted"
                      >
                        <AlertTriangle size={11} />
                        <span>Truncated at 30k chars</span>
                      </span>
                    )}

                    {item.status === 'error' && (
                      <span className="staged-status staged-status-error">
                        <AlertCircle size={12} />
                        <span title={item.error}>
                          {item.error || 'Upload failed'}
                        </span>
                      </span>
                    )}
                  </div>
                </div>

                <div className="staged-pill-actions">
                  {item.status === 'error' && onRetryStagedFile && (
                    <button
                      type="button"
                      className="staged-action-btn staged-retry-btn"
                      onClick={() => onRetryStagedFile(item.id)}
                      disabled={busy}
                      aria-label={`Retry ${item.name}`}
                      title="Retry upload"
                    >
                      <RotateCcw size={13} />
                    </button>
                  )}
                  <button
                    type="button"
                    className="staged-action-btn staged-remove-btn"
                    onClick={() => onRemoveStagedFile?.(item.id)}
                    disabled={busy}
                    aria-label={`Remove ${item.name}`}
                    title="Remove file"
                  >
                    <X size={13} />
                  </button>
                </div>
              </div>
            )
          })}
        </div>
      )}

      {isCombinedTruncated && (
        <div className="combined-trunc-notice" role="status">
          <AlertTriangle size={13} />
          <span>
            Combined text exceeds 30,000 chars — shorter docs are kept in full and longer docs are fair-share trimmed before sending.
          </span>
        </div>
      )}

      {activeDocName && stagedFiles.length === 0 && (
        <div className="active-docs-bar">
          <span className="active-docs-dot" />
          <span className="active-docs-text" title={activeDocName}>
            Active document(s): <strong>{activeDocName}</strong>
          </span>
          <button
            type="button"
            className="active-docs-replace"
            onClick={onAttach}
            disabled={busy}
            title="Attach new document(s)"
          >
            Replace
          </button>
          {onClearActiveDoc && (
            <button
              type="button"
              className="active-docs-clear"
              onClick={onClearActiveDoc}
              disabled={busy}
              aria-label={isGuest ? 'Clear active documents' : 'Detach active documents'}
              title={
                isGuest
                  ? 'Clear active document context'
                  : 'Clear active indicator (start New chat to detach saved session history)'
              }
            >
              <X size={13} />
            </button>
          )}
        </div>
      )}

      <form
        className={`glass-pill ${compact ? 'glass-pill-compact' : ''}`}
        onSubmit={(event) => {
          event.preventDefault()
          onSubmit()
        }}
      >
        <button
          type="button"
          className="pill-icon-btn"
          onClick={onAttach}
          disabled={busy}
          aria-label="Attach documents"
          title="Attach PDF or image files (up to 30 MB each)"
        >
          <PaperclipIcon />
        </button>

        <input
          ref={inputRef}
          type="text"
          className="pill-input"
          value={value}
          onChange={(event) => onChange(event.target.value)}
          placeholder={placeholder}
          aria-label="Ask a legal question"
          disabled={busy}
        />

        <div className="pill-actions">
          <button
            type="button"
            className={`pill-icon-btn mic-btn ${listening ? 'listening' : ''}`}
            onClick={onVoice}
            aria-label="Voice input"
            title="Voice input"
          >
            <MicIcon />
          </button>

          <button
            type="submit"
            className="pill-send-btn"
            disabled={busy || uploading}
            aria-label="Send message"
            title={uploading ? 'Waiting for file upload to finish...' : 'Send message'}
          >
            {busy ? <LoaderCircle className="spin" size={19} /> : <SendIcon />}
          </button>
        </div>
      </form>
    </div>
  )
}
